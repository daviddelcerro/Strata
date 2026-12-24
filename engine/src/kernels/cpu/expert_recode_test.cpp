// src/kernels/cpu/expert_recode_test.cpp - the recoded i-quant experts (expert_recode.hpp) against the GGUF rows, bit for bit.
//
// For every gate/up type x down type of a mixed i-quant file (IQ1_M, which keeps its GGUF rows, included): random experts are
// recoded, decoded back and compared weight by weight, then the engine's own row functions run on both forms for 1 to 8 tokens,
// in both arithmetics, over split row ranges.  Activations: ordinary ones, one with zero blocks, and one that holds -128.
// Also: a changed code, scale or block scale is noticed by the check, and a layout that cannot be recoded is refused.
// No model, no GPU.  77 = this CPU does not use the recoded rows.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/expert_recode.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    if (failures <= 20) std::printf("FAIL: %s\n", what.c_str());
}

struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uni() { return (float) ((next() >> 40) / 16777216.0 * 2.0 - 1.0); }
};

constexpr int64_t kEmbd = 2048, kFfn = 512;
constexpr int kMaxT = 8;

size_t block_bytes(int t) { return t == 29 ? 56 : cpu::recode_source_block_bytes(t); }

// random bits with finite block scales of both signs, some zero or subnormal
void fill(std::vector<uint8_t>& v, const cpu::NativeFmt& f, Rng& g) {
    v.assign(f.bytes, 0);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) { const uint64_t r = g.next(); std::memcpy(&v[i], &r, 8); }
    const auto scales = [&](size_t at, size_t bytes, int type) {
        for (size_t k = at; k < at + bytes; k += block_bytes(type)) {
            const int e = (int) (g.next() % 14);   // exponent 0 (zero / subnormal) to 13
            if (type == 29) v[k + 55] = (uint8_t) ((v[k + 55] & 0x8f) | ((e >> 1) << 4 & 0x70));   // the fp16's top nibble: never inf / nan
            else v[k + 1] = (uint8_t) ((v[k + 1] & 0x83) | (e << 2));
        }
    };
    scales(0, f.down_off, f.gu_type);
    scales(f.down_off, (size_t) f.n_embd * f.d_row, f.d_type);
}

struct Q8KHead { float d; int8_t qs[256]; int16_t bsums[16]; };

std::vector<uint8_t> activation(const cpu::NativeFmt& f, int64_t n, int kind, Rng& g) {
    std::vector<float> x((size_t) n);
    for (auto& e : x) e = g.uni() * g.uni() * 3.0f;
    if (kind == 1) std::fill(x.begin(), x.begin() + 256, 0.0f);
    std::vector<uint8_t> q(cpu::kNativeActBytes, 0);
    if (n == f.n_embd) cpu::native_quant_act(f, x.data(), q.data());
    else cpu::native_quant_h(f, x.data(), q.data());
    if (kind == 2) {
        auto* b = (Q8KHead*) q.data();
        for (int64_t i = 0; i < n / 256; ++i)
            for (int k = 0; k < 256; k += 5) b[i].qs[(size_t) (k + i) % 256] = -128;
    }
    return q;
}

std::string name(int t) {
    return t == 16 ? "IQ2_XXS" : t == 17 ? "IQ2_XS" : t == 18 ? "IQ3_XXS" : t == 21 ? "IQ3_S" : t == 22 ? "IQ2_S" : "IQ1_M";
}

}  // namespace

int main() {
    const char* why = nullptr;
    if (!cpu::recode_cpu_ok(&why)) {
        std::printf("expert_recode_test: skipped, %s\n", why);
        return 77;
    }
    static_assert(sizeof(Q8KHead) == 292);
    Rng g{0x1234567890abcdefull};
    const int gus[] = {29, 16, 17, 22, 18, 21}, dns[] = {16, 17, 22, 18, 21, 29};
    long long compared = 0;
    int pairs = 0;
    for (int gt : gus)
        for (int dt : dns) {
            cpu::NativeFmt f, r;
            std::string err;
            const std::string pair = name(gt) + " / " + name(dt);
            if (!cpu::native_fmt(gt, dt, kEmbd, kFfn, f, err)) { check(false, pair + ": " + err); continue; }
            const bool can = cpu::recode_fmt(f, r);
            check(can == !(gt == 29 && dt == 29), pair + ": recode_fmt");
            if (!can) continue;
            ++pairs;
            std::vector<uint8_t> blob, rec(r.bytes);
            fill(blob, f, g);
            check(cpu::recode_expert(f, r, blob.data(), rec.data()), pair + ": recode_expert");
            for (int kind = 0; kind < 3; ++kind)
                for (int nt = 1; nt <= kMaxT; ++nt) {
                    std::vector<std::vector<uint8_t>> a, h;
                    const void* ap[kMaxT];
                    const void* hp[kMaxT];
                    for (int t = 0; t < nt; ++t) {
                        a.push_back(activation(f, kEmbd, t % 2 ? 0 : kind, g));
                        h.push_back(activation(f, kFfn, t % 2 ? 0 : kind, g));
                    }
                    for (int t = 0; t < nt; ++t) { ap[t] = a[(size_t) t].data(); hp[t] = h[(size_t) t].data(); }
                    for (int inv = 0; inv < 2; ++inv) {
                        std::vector<float> f0((size_t) (nt * kFfn)), f1 = f0, o0((size_t) (nt * kEmbd)), o1 = o0;
                        float *F0[kMaxT], *F1[kMaxT], *O0[kMaxT], *O1[kMaxT];
                        for (int t = 0; t < nt; ++t) {
                            F0[t] = &f0[(size_t) (t * kFfn)]; F1[t] = &f1[(size_t) (t * kFfn)];
                            O0[t] = &o0[(size_t) (t * kEmbd)]; O1[t] = &o1[(size_t) (t * kEmbd)];
                        }
                        const auto gu = inv ? cpu::native_gu_rows_invariant : cpu::native_gu_rows;
                        const auto dn = inv ? cpu::native_down_rows_invariant : cpu::native_down_rows;
                        gu(f, blob.data(), ap, nt, F0, 0, (int) kFfn);
                        dn(f, blob.data(), hp, nt, O0, 0, (int) kEmbd);
                        const int c1 = 1 + (int) (g.next() % (kFfn - 1)), c2 = 1 + (int) (g.next() % (kEmbd - 1));
                        gu(r, rec.data(), ap, nt, F1, 0, c1);
                        gu(r, rec.data(), ap, nt, F1, c1, (int) kFfn);
                        dn(r, rec.data(), hp, nt, O1, 0, c2);
                        dn(r, rec.data(), hp, nt, O1, c2, (int) kEmbd);
                        const std::string at = pair + ", " + std::to_string(nt) + " tokens, activation " + std::to_string(kind) +
                                               (inv ? ", invariant" : "");
                        check(std::memcmp(f0.data(), f1.data(), f0.size() * 4) == 0, at + ": gate/up rows differ");
                        check(std::memcmp(o0.data(), o1.data(), o0.size() * 4) == 0, at + ": down rows differ");
                        compared += (long long) (f0.size() + o0.size());
                    }
                }
        }
    // the check notices any changed bit of a recoded block (3-bit codes 3 and 7 do not occur, so flips are seen as weights too)
    for (int t : {16, 17, 18, 21, 22}) {
        std::vector<uint8_t> src(cpu::recode_source_block_bytes(t) * 4), rec(cpu::recode_block_bytes(t) * 4);
        for (auto& b : src) b = (uint8_t) g.next();
        check(cpu::recode_blocks(t, src.data(), 4, rec.data()), name(t) + ": recode_blocks");
        check(cpu::recode_blocks_equal(t, src.data(), 4, rec.data()), name(t) + ": equal");
        int missed = 0;
        for (size_t i = 0; i < rec.size() * 8; ++i) {
            rec[i / 8] ^= (uint8_t) (1u << (i % 8));
            if (cpu::recode_blocks_equal(t, src.data(), 4, rec.data())) ++missed;
            rec[i / 8] ^= (uint8_t) (1u << (i % 8));
        }
        check(missed == 0, name(t) + ": " + std::to_string(missed) + " flipped bits not noticed");
    }
    // every codebook entry, once
    for (int t : {16, 17, 18, 21, 22}) {
        const size_t sb = cpu::recode_source_block_bytes(t), n = 4096;
        std::vector<uint8_t> src(sb * n), rec(cpu::recode_block_bytes(t) * n);
        for (auto& b : src) b = (uint8_t) (g.next() >> 13);
        check(cpu::recode_blocks(t, src.data(), n, rec.data()) && cpu::recode_blocks_equal(t, src.data(), n, rec.data()),
              name(t) + ": a codebook entry was not recoded");
    }
    cpu::NativeFmt f, r;
    std::string err;
    check(cpu::native_fmt(21, 21, kEmbd, kFfn, f, err), err);
    cpu::NativeFmt odd = f;
    odd.up_off += 64;   // the GGUF read in place: three tensors, no packed blob
    check(!cpu::recode_fmt(odd, r), "a layout that is not packed must be refused");
    odd = f;
    odd.tail_off = f.bytes;
    check(!cpu::recode_fmt(odd, r), "a blob with a tail must be refused");
    check(!cpu::recode_type_supported(29) && !cpu::recode_type_supported(12), "types without a recoded form");
    cpu::NativeFmt mixed;
    check(cpu::native_fmt(22, 21, kEmbd, kFfn, mixed, err), err);
    check(cpu::recode_fmt(mixed, r, cpu::kRecodeIq3) && r.gu_type == 22 && r.d_type == cpu::kRecodeTypeBase + 21, "IQ3 only: the IQ2 rows stay");
    check(!cpu::recode_fmt(mixed, r, 0), "no format asked for");
    uint64_t bytes = 0;
    unsigned types = 0;
    check(cpu::recode_parse_setting("4096", bytes, types) && bytes == uint64_t{4} << 30 && types == cpu::kRecodeIq3, "setting: 4096");
    check(cpu::recode_parse_setting("512:all", bytes, types) && bytes == uint64_t{512} << 20 && types == cpu::kRecodeAll, "setting: 512:all");
    for (const char* bad : {"", "0", "-1", "4G", "4096:", "4096:iq", ":all", "99999999999999999999"})
        check(!cpu::recode_parse_setting(bad, bytes, types), std::string("setting refused: ") + bad);
    std::printf("expert_recode_test: %d type pairs, %lld floats compared, %d failures\n", pairs, compared, failures);
    return failures == 0 ? 0 : 1;
}
