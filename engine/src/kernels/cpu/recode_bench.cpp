// src/kernels/cpu/recode_bench.cpp - does the recoded form of the CPU's i-quant experts pay on THIS computer?  No model, no GPU.
//
//     recode_bench [--threads 1,4,8] [--nt 1,2] [--types iq3_s,iq2_s] [--mb 500] [--rounds 8] [--experts 3]
//
// The engine's own thread pool computes random experts of the 2048 x 512 shape out of RAM (each format's set is far
// bigger than an L3), first from the GGUF rows, then from the recoded copy (expert_recode.hpp), in A B B A order.  It
// prints ms per expert and GB/s for both, a plain RAM read rate at the same thread counts, whether the two outputs are the
// same bits, and one verdict line.  It takes about a minute and about 1.3 GB of RAM.  Close other programs first.
//
// Two rules decide the verdict, both at the largest thread count and one token:
//   measured: the recoded IQ3_S expert must be at least 1.25x as fast (below 1.10x: no);
//   indirect: GGUF IQ3_S rows under 30 GB/s leave room in the RAM, over 38 GB/s they do not.
// The measured one wins; the indirect one is printed because it was set before the new rows existed.  IQ2_S has its own line:
// its copies are 29% longer than its GGUF rows, so with many cores on two RAM channels they can gain nothing.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/expert_recode.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int64_t kEmbd = 2048, kFfn = 512;

struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    size_t at = 0;
    while (at <= s.size()) {
        const size_t c = std::min(s.find(',', at), s.size());
        if (c > at) v.push_back(s.substr(at, c - at));
        at = c + 1;
    }
    return v;
}

int type_of(const std::string& n) {
    return n == "iq3_s" ? 21 : n == "iq2_s" ? 22 : n == "iq3_xxs" ? 18 : n == "iq2_xxs" ? 16 : n == "iq2_xs" ? 17 : -1;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n == 0 ? 0 : n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct ReadJob {
    const uint64_t* p;
    size_t words_per_task;
    std::vector<uint64_t> sums;
};
void read_task(void* ctx, int task) {
    ReadJob& j = *(ReadJob*) ctx;
    const uint64_t* p = j.p + (size_t) task * j.words_per_task;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    for (size_t i = 0; i + 32 <= j.words_per_task; i += 32) {   // one word of every 64-byte line: the RAM sends the whole line
        a += p[i];
        b += p[i + 8];
        c += p[i + 16];
        d += p[i + 24];
    }
    j.sums[(size_t) task * 8] = a + b + c + d;
}

std::unique_ptr<cpu::ExpertPool> make_pool(int threads) {
    // as the engine: the host thread computes too and has its own core; one thread = one worker
    if (threads <= 1) return std::make_unique<cpu::ExpertPool>(1, true, false);
    return std::make_unique<cpu::ExpertPool>(threads - 1, true, true);
}

}  // namespace

int main(int argc, char** argv) {
    std::string threads_arg = "1,4,8", nt_arg = "1,2", types_arg = "iq3_s,iq2_s";
    double mb = 500;
    int rounds = 8, per_call = 3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--threads") threads_arg = v;
        else if (a == "--nt") nt_arg = v;
        else if (a == "--types") types_arg = v;
        else if (a == "--mb") mb = std::atof(v.c_str());
        else if (a == "--rounds") rounds = std::max(1, std::atoi(v.c_str()));
        else if (a == "--experts") per_call = std::clamp(std::atoi(v.c_str()), 1, 32);
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    // the engine's default on the RTX 30 cards (nv_defaults.cpp): the fast one-token rows are the baseline to beat
    if (std::getenv("STRATA_CPU_IQ_ALL_EXACT1") == nullptr) {
#if defined(_WIN32)
        _putenv_s("STRATA_CPU_IQ_ALL_EXACT1", "1");
#else
        setenv("STRATA_CPU_IQ_ALL_EXACT1", "1", 1);
#endif
    }
    if (kEmbd > cpu::H || kFfn > cpu::FF) { std::fprintf(stderr, "this build's experts are smaller than 2048 x 512\n"); return 2; }
    std::printf("recode_bench: %s\n", cpu::cpu_name().c_str());
    const char* why = nullptr;
    if (!cpu::recode_cpu_ok(&why)) {
        std::printf("NOT APPLICABLE: %s; the recoded experts are not used on this computer.\n", why);
        return 2;
    }
    const int cores = (int) cpu::physical_cores(false).size();
    std::vector<int> threads;
    for (const auto& s : split(threads_arg)) {
        const int t = std::atoi(s.c_str());
        if (t < 1) continue;
        if (cores > 0 && t > cores) { std::printf("(%d threads left out: %d physical cores)\n", t, cores); continue; }
        threads.push_back(t);
    }
    if (threads.empty()) threads.push_back(1);
    const int top = *std::max_element(threads.begin(), threads.end());

    double ref_gain = 0, ref_gbs = 0, iq2_gain = 0;
    bool same = true;
    std::vector<double> ram(threads.size(), 0);
    for (const std::string& name : split(types_arg)) {
        const int type = type_of(name);
        cpu::NativeFmt f, r;
        std::string err;
        if (type < 0 || !cpu::native_fmt(type, type, kEmbd, kFfn, f, err) || !cpu::recode_fmt(f, r)) {
            std::fprintf(stderr, "%s: no recoded form %s\n", name.c_str(), err.c_str());
            return 2;
        }
        const size_t E = std::max<size_t>(8, (size_t) (mb * 1e6 / (double) f.bytes));
        const size_t sa = (f.bytes + 63) & ~(size_t) 63, sb = (r.bytes + 63) & ~(size_t) 63;
        std::vector<uint8_t> A(E * sa + 64), B(E * sb + 64);
        uint8_t* pa = A.data() + (64 - (uintptr_t) A.data() % 64) % 64;
        uint8_t* pb = B.data() + (64 - (uintptr_t) B.data() % 64) % 64;
        // experts differ; their blocks are random bits with a sane block scale
        Rng g{0x9E3779B97F4A7C15ull + (uint64_t) type};
        for (size_t i = 0; i + 8 <= E * sa; i += 8) { const uint64_t v = g.next(); std::memcpy(pa + i, &v, 8); }
        const size_t bb = cpu::recode_source_block_bytes(type), blocks = f.bytes / bb;
        for (size_t e = 0; e < E; ++e)
            for (size_t k = 0; k < blocks; ++k) pa[e * sa + k * bb + 1] = (uint8_t) ((pa[e * sa + k * bb + 1] & 0x80) | 0x0c);
        const double t0 = now_ms();
        for (size_t e = 0; e < E; ++e)
            if (!cpu::recode_expert(f, r, pa + e * sa, pb + e * sb)) { std::printf("%s: an expert could not be recoded\n", name.c_str()); return 1; }
        std::printf("\n%s: %zu experts, %.2f MB each, %.2f MB recoded (%.1f ms to recode and check one)\n", name.c_str(), E,
                    (double) f.bytes / 1e6, (double) r.bytes / 1e6, (now_ms() - t0) / (double) E);

        constexpr int kT = 4;
        std::vector<std::vector<uint8_t>> act((size_t) kT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<float> x((size_t) kEmbd);
        for (int t = 0; t < kT; ++t) {
            for (int64_t i = 0; i < kEmbd; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t) * 0.031f) * std::cos((float) i * 0.0113f);
            cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
        }
        std::vector<float> oa((size_t) (per_call * kT * kEmbd)), ob(oa.size());
        std::vector<cpu::ExpertJobMulti> jobs((size_t) per_call);
        std::vector<uint32_t> order(E);
        for (size_t i = 0; i < E; ++i) order[i] = (uint32_t) i;
        for (size_t i = E - 1; i > 0; --i) std::swap(order[i], order[g.next() % (i + 1)]);

        for (size_t ti = 0; ti < threads.size(); ++ti) {
            const int th = threads[ti];
            auto pool = make_pool(th);
            const cpu::ThreadAffinity before = cpu::pin_current_thread(th > 1 ? cpu::planned_host_core() : -1);
            auto call = [&](bool rec, size_t at, int n, int nt, std::vector<float>& out) {
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j = cpu::ExpertJobMulti();
                    const size_t id = order[at + (size_t) e];
                    j.blob = rec ? pb + id * sb : pa + id * sa;
                    j.fmt = rec ? &r : nullptr;
                    j.nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        j.nact[t] = act[(size_t) t].data();
                        j.out[t] = out.data() + (size_t) ((e * kT + t) * kEmbd);
                    }
                }
                pool->run_split_multi_native(f, jobs.data(), n);
            };
            if (ram[ti] == 0) {   // the plain read, over this format's blobs
                ReadJob rj{(const uint64_t*) pa, 0, {}};
                const int tasks = th * 8;
                rj.words_per_task = E * sa / 8 / (size_t) tasks;
                rj.sums.assign((size_t) tasks * 8, 0);
                std::vector<double> v;
                for (int k = 0; k < 6; ++k) {
                    const double a = now_ms();
                    pool->run_range(tasks, read_task, &rj);
                    v.push_back((double) (rj.words_per_task * 8 * (size_t) tasks) / (now_ms() - a) / 1e6);
                }
                ram[ti] = median(v);
                std::printf("  RAM read, %d thread%s: %.1f GB/s\n", th, th == 1 ? "" : "s", ram[ti]);
            }
            for (const auto& ns : split(nt_arg)) {
                const int nt = std::clamp(std::atoi(ns.c_str()), 1, kT);
                for (size_t at = 0; at + (size_t) per_call <= std::min<size_t>(E, 24); at += (size_t) per_call) {
                    call(false, at, per_call, nt, oa);
                    call(true, at, per_call, nt, ob);
                    for (int e = 0; e < per_call; ++e)
                        same = same && std::memcmp(&oa[(size_t) (e * kT * kEmbd)], &ob[(size_t) (e * kT * kEmbd)],
                                                   sizeof(float) * (size_t) (nt * kEmbd)) == 0;
                }
                std::vector<double> ma, mbv;
                const size_t span = th == 1 ? E / 2 : E;   // (one thread: half the set, still far over an L3)
                for (int k = 0; k < 2 * rounds; ++k) {
                    const bool rec = (k & 3) == 1 || (k & 3) == 2;
                    size_t n = 0;
                    const double a = now_ms();
                    for (; n + (size_t) per_call <= span; n += (size_t) per_call) call(rec, n, per_call, nt, rec ? ob : oa);
                    (rec ? mbv : ma).push_back((now_ms() - a) / (double) n);
                }
                const double a = median(ma), b = median(mbv), gain = a / b;
                std::printf("  %d thread%s, %d token%s: GGUF rows %.4f ms/expert [%.4f-%.4f] %.1f GB/s | recoded %.4f [%.4f-%.4f] %.1f GB/s | %.2fx\n",
                            th, th == 1 ? " " : "s", nt, nt == 1 ? " " : "s", a, *std::min_element(ma.begin(), ma.end()),
                            *std::max_element(ma.begin(), ma.end()), (double) f.bytes / a / 1e6, b, *std::min_element(mbv.begin(), mbv.end()),
                            *std::max_element(mbv.begin(), mbv.end()), (double) r.bytes / b / 1e6, gain);
                std::fflush(stdout);
                if (type == 22 && th == top && nt == 1) iq2_gain = gain;
                if (type == 21 && th == top && nt == 1) { ref_gain = gain; ref_gbs = (double) f.bytes / a / 1e6; }
            }
            cpu::restore_thread_affinity(before);
        }
    }
    std::printf("\noutput of the two forms: %s\n", same ? "the same bits" : "DIFFERENT");
    if (!same) { std::printf("VERDICT: NO-GO (the outputs differ: please report this)\n"); return 1; }
    if (ref_gain <= 0) { std::printf("VERDICT: none (needs iq3_s and one token)\n"); return 0; }
    std::printf("indirect rule: GGUF IQ3_S rows at %d threads read %.1f GB/s: %s\n", top, ref_gbs,
                ref_gbs < 30 ? "go (under 30)" : ref_gbs > 38 ? "no-go (over 38)" : "undecided (30 to 38)");
    std::printf("VERDICT: %s (recoded IQ3_S at %d threads, 1 token: %.2fx; go from 1.25x, no-go under 1.10x)\n",
                ref_gain >= 1.25 ? "GO" : ref_gain < 1.10 ? "NO-GO" : "WEAK", top, ref_gain);
    if (iq2_gain > 0) std::printf("IQ2 rows: %s (IQ2_S %.2fx, same limits)\n", iq2_gain >= 1.25 ? "go too" : "leave them out", iq2_gain);
    if (ref_gain >= 1.25)
        std::printf("to try it: STRATA_CPU_RECODE_MIB=4096%s (MiB of extra RAM; 4 GiB stay free whatever you set)\n", iq2_gain >= 1.25 ? ":all" : "");
    return 0;
}
