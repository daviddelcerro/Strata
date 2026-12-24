// src/kernels/cpu/expert_recode_store_test.cpp - the store of recoded copies under load: publish, evict, give back.
//
// The dispatch thread computes experts on the engine's pool as decode does, from a copy where there is one, while the worker
// makes and drops copies as fast as it can (a cap far under the set, a busy set that moves).  Every output is compared bit for
// bit with the expert's GGUF rows.  Also: the byte cap, the RAM margin (all copies go back, and return later), a copy that is
// held while it is taken out, an original that cannot be read, and an end in the middle of the work.
// No model, no GPU.  77 = this CPU does not use the recoded rows.  Built for ThreadSanitizer too (STRATA_RECODE_TEST_ROUNDS lowers the work).
#include "strata/kernels/cpu/expert_recode_store.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::printf("FAIL: %s\n", what);
}

struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

constexpr int64_t kEmbd = 2048, kFfn = 512, kExperts = 12;
constexpr int kToks = 2;

template <class F>
bool wait_for(F f, int ms = 60000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!f()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

}  // namespace

int main() {
    const char* why = nullptr;
    if (!cpu::recode_cpu_ok(&why)) {
        std::printf("expert_recode_store_test: skipped, %s\n", why);
        return 77;
    }
    const char* r_env = std::getenv("STRATA_RECODE_TEST_ROUNDS");
    const int rounds = r_env != nullptr ? std::max(1, std::atoi(r_env)) : 2000;
    // the layer types of a mixed file; the last layer has no recoded form at all
    const int types[][2] = {{21, 21}, {22, 21}, {29, 18}, {29, 29}};
    const int64_t L = 4;
    Rng g{0xfeedface12345678ull};
    std::vector<cpu::NativeFmt> fmt((size_t) L);
    std::vector<std::vector<uint8_t>> blobs;
    for (int64_t l = 0; l < L; ++l) {
        std::string err;
        if (!cpu::native_fmt(types[l][0], types[l][1], kEmbd, kFfn, fmt[(size_t) l], err)) { std::printf("%s\n", err.c_str()); return 1; }
        const cpu::NativeFmt& f = fmt[(size_t) l];
        for (int64_t e = 0; e < kExperts; ++e) {
            std::vector<uint8_t> b(f.bytes);
            for (size_t i = 0; i + 8 <= b.size(); i += 8) { const uint64_t v = g.next(); std::memcpy(&b[i], &v, 8); }
            const auto scale = [&](size_t at, size_t n, int type) {
                const size_t bb = type == 29 ? 56 : cpu::recode_source_block_bytes(type);
                for (size_t k = at; k < at + n; k += bb) {
                    if (type == 29) b[k + 55] = (uint8_t) ((b[k + 55] & 0x8f) | 0x20);
                    else b[k + 1] = (uint8_t) ((b[k + 1] & 0x80) | 0x0c);
                }
            };
            scale(0, f.down_off, f.gu_type);
            scale(f.down_off, (size_t) f.n_embd * f.d_row, f.d_type);
            blobs.push_back(std::move(b));
        }
    }
    const auto blob = [&](int64_t l, int64_t e) { return blobs[(size_t) (l * kExperts + e)].data(); };

    std::vector<std::vector<uint8_t>> act((size_t) kToks, std::vector<uint8_t>(cpu::kNativeActBytes));
    for (int t = 0; t < kToks; ++t) {
        std::vector<float> x((size_t) kEmbd);
        for (int64_t i = 0; i < kEmbd; ++i) x[(size_t) i] = std::sin((float) (i + 7 * t) * 0.031f);
        cpu::native_quant_act(fmt[0], x.data(), act[(size_t) t].data());
    }
    cpu::ExpertPool pool(1, false, true);   // (two threads and the worker: a small CI machine has that)
    std::vector<cpu::ExpertJobMulti> jobs(4);
    std::vector<float> out(4 * kToks * (size_t) kEmbd);
    const auto job = [&](int j, const uint8_t* data, const cpu::NativeFmt* f) {
        jobs[(size_t) j] = cpu::ExpertJobMulti();
        jobs[(size_t) j].blob = data;
        jobs[(size_t) j].fmt = f;
        jobs[(size_t) j].nt = kToks;
        for (int t = 0; t < kToks; ++t) {
            jobs[(size_t) j].nact[t] = act[(size_t) t].data();
            jobs[(size_t) j].out[t] = &out[(size_t) ((j * kToks + t) * kEmbd)];
        }
    };
    std::vector<std::vector<float>> want;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < kExperts; ++e) {
            job(0, blob(l, e), nullptr);
            pool.run_split_multi_native(fmt[(size_t) l], jobs.data(), 1);
            want.emplace_back(out.begin(), out.begin() + kToks * kEmbd);
        }

    std::atomic<uint64_t> ram{uint64_t{64} << 30};
    std::atomic<bool> unreadable{false};
    cpu::RecodeStoreOptions opt;
    opt.cap_bytes = uint64_t{14} << 20;   // eight or nine copies of 36
    opt.half_life_windows = 20;
    opt.duty = 1;
    opt.low_priority = false;
    opt.available_ram = [&](uint64_t& a) { a = ram.load(); return true; };
    opt.blob = [&](int64_t l, int64_t e) -> const uint8_t* { return unreadable.load() && e == 0 ? nullptr : blob(l, e); };
    std::string msg;

    const auto window = [&](cpu::RecodeStore& s, int64_t shift) {
        for (int64_t l = 0; l < L; ++l) {
            s.begin_layer(l);
            cpu::RecodeStore::Copy* held[4] = {};
            int64_t ids[4];
            for (int j = 0; j < 4; ++j) {   // three of the busy experts of now, one of any
                ids[j] = j < 3 ? (shift + j + (int64_t) (g.next() % 2)) % kExperts : (int64_t) (g.next() % (uint64_t) kExperts);
                held[j] = s.acquire(l, ids[j]);
                job(j, held[j] != nullptr ? held[j]->data : blob(l, ids[j]), held[j] != nullptr ? s.fmt(l) : nullptr);
            }
            pool.run_split_multi_native(fmt[(size_t) l], jobs.data(), 4);
            for (int j = 0; j < 4; ++j) {
                if (held[j] != nullptr) cpu::RecodeStore::release(held[j]);
                check(std::memcmp(&out[(size_t) (j * kToks * kEmbd)], want[(size_t) (l * kExperts + ids[j])].data(),
                                  sizeof(float) * (size_t) (kToks * kEmbd)) == 0,
                      "an output differs from the GGUF rows");
            }
        }
    };

    {
        auto s = cpu::RecodeStore::create(fmt, kExperts, opt, msg);
        if (s == nullptr) { std::printf("FAIL: no store: %s\n", msg.c_str()); return 1; }
        for (int r = 0; r < rounds; ++r) window(*s, r / 40);
        const auto st = s->stats();
        std::printf("%s\n", s->summary().c_str());
        check(st.peak_bytes <= opt.cap_bytes, "the cap was passed");
        check(st.made > 0 && st.hits > 0, "no copy was made or used");
        if (rounds >= 1000) check(st.evicted > 5, "too few copies were replaced to say anything");
        check(st.refused == 0, "an expert was refused");
        for (int64_t e = 0; e < kExperts; ++e) check(s->acquire(3, e) == nullptr, "a layer without a recoded form has a copy");

        // a copy held by a job stays whole while everything is taken out
        cpu::RecodeStore::Copy* c = nullptr;
        int64_t cl = 0, ce = 0;
        check(wait_for([&] {
            for (cl = 0; cl < 3; ++cl)
                for (ce = 0; ce < kExperts; ++ce)
                    if ((c = s->acquire(cl, ce)) != nullptr) return true;
            return false;
        }), "no copy to hold");
        if (c != nullptr) {
            ram.store(0);
            check(wait_for([&] { return s->stats().copies == 0; }), "the copies were not given back");
            check(s->stats().bytes > 0, "the held copy's memory was given back");
            check(cpu::recode_blocks_equal(fmt[(size_t) cl].d_type, blob(cl, ce) + fmt[(size_t) cl].down_off, 2 * 2048,
                                           c->data + s->fmt(cl)->down_off), "the held copy changed");
            cpu::RecodeStore::release(c);
            check(wait_for([&] { return s->stats().bytes == 0; }), "the last copy's memory was not given back");
        }
        for (int r = 0; r < std::min(rounds, 200); ++r) window(*s, 0);   // no RAM: everything from the GGUF rows
        check(s->stats().copies == 0, "a copy was made without RAM for it");
        ram.store((uint64_t{4} << 30) + (uint64_t{100} << 20));   // over the margin, under the slack
        for (int r = 0; r < std::min(rounds, 200); ++r) window(*s, 0);
        check(s->stats().copies == 0, "a copy was made in the slack over the margin");
        ram.store(uint64_t{64} << 30);
        int64_t shift = 0;
        check(wait_for([&] { window(*s, shift); return s->stats().copies > 0; }), "the copies did not come back");
        // the end comes while the worker is busy
    }
    {
        unreadable.store(true);
        auto s = cpu::RecodeStore::create(fmt, kExperts, opt, msg);
        check(wait_for([&] { window(*s, 0); return s->stats().refused > 0 && s->stats().copies > 0; }), "an unreadable expert was not refused");
        for (int64_t l = 0; l < 3; ++l) check(s->acquire(l, 0) == nullptr, "an unreadable expert has a copy");
    }
    {
        auto none = opt;
        none.cap_bytes = 0;
        check(cpu::RecodeStore::create(fmt, kExperts, none, msg) == nullptr, "a store without a cap");
        check(cpu::RecodeStore::create({fmt[3]}, kExperts, opt, msg) == nullptr, "a store without a layer to recode");
    }
    std::printf("expert_recode_store_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
