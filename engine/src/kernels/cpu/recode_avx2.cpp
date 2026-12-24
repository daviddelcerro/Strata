// src/kernels/cpu/recode_avx2.cpp - the row kernels of the recoded i-quant experts (expert_recode.hpp), AVX2 + FMA.
//
// Per 32 weights: isolate the codes, one byte shuffle to (weight + offset) >= 0, and per token a maddubs against the
// activation, the offset's share taken off again (a table made once per call), the integer scale, an add.  The int16
// pair sums are exactly those of the GGUF rows: |weight| <= 62 and |y| <= 127, so weight + offset <= 124 and no pair
// saturates.  The int32 lanes and the float steps after them are the same too.
//
// The GGUF rows negate the activation with a byte sign, where -128 stays -128.  The quantizer makes no -128 from
// ordinary numbers (its largest magnitude maps to -127), but an activation that holds one takes a second form of the
// loop that does what the GGUF rows do (WRAP).
//
// Compiled for AVX2 and called only behind recode_cpu_ok(): no runtime initializer at namespace scope (#391).
#include "strata/kernels/cpu/expert_recode.hpp"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#define RECODE_INLINE __forceinline
#else
#define RECODE_INLINE inline __attribute__((always_inline))
#endif

namespace strata::kernels::cpu {
namespace {

constexpr int kMaxNt = 4;        // tokens of one pass; larger groups are run in passes
constexpr int kMaxBlocks = kRecodeMaxRow / 256;   // recode_fmt takes no wider row

struct Scales {
    int16_t s32[16][16];    // one scale for 32 weights: 2s+1 in every lane
    int16_t s16[256][16];   // two scales of 16 weights: the low nibble in lanes 0-7
    constexpr Scales() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
alignas(32) constexpr Scales kScales{};

// code -> weight + offset, code -> |weight| and code -> the weight's sign (1 or -1), 16 entries each.  A 3-bit code is
// repeated in the upper half.
struct Lut {
    int offset;
    float k;   // the format's constant factor
    uint8_t biased[16], mag[16];
    int8_t sign[16];
};
constexpr Lut make_lut(const int* mags, int n, int bits, float k) {
    Lut l{};
    l.offset = mags[n - 1];
    l.k = k;
    const int half = 1 << (bits - 1), all = 1 << bits;
    for (int i = 0; i < 16; ++i) {
        const int c = i % all, m = c % half;
        const int v = m < n ? mags[m] : 0;
        const bool neg = c >= half;
        l.biased[i] = (uint8_t) (l.offset + (neg ? -v : v));
        l.mag[i] = (uint8_t) v;
        l.sign[i] = neg ? -1 : 1;
    }
    return l;
}
constexpr int kMag3s[8] = {1, 3, 5, 7, 9, 11, 13, 15};
constexpr int kMag3x[8] = {4, 12, 20, 28, 36, 44, 52, 62};
constexpr int kMag2[3] = {8, 25, 43};
constexpr Lut kLut3s = make_lut(kMag3s, 8, 4, 1.0f);
constexpr Lut kLut3x = make_lut(kMag3x, 8, 4, 0.25f);
constexpr Lut kLut2 = make_lut(kMag2, 3, 3, 0.125f);

const Lut& lut_of(int type) { return type == 21 ? kLut3s : type == 18 ? kLut3x : kLut2; }

RECODE_INLINE float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// the two horizontal sums of iq_avx2.cpp, step for step
RECODE_INLINE float hsum_exact(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
RECODE_INLINE float hsum_legacy(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// STRATA_IQ_PREFETCH, the distance the GGUF rows use (iq_avx2.cpp): bytes ahead, 0 = off
int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

struct Ctx {
    __m256i biased, mag, sign;
    float k;
    int pf;
};

// one chunk of 32 weights against one token: `w` is weight + offset (WRAP: the codes)
template <bool WRAP>
RECODE_INLINE __m256i chunk(const Ctx& cx, __m256i w, const int16_t* sc, int c, const int8_t* q8, const int16_t* off) {
    const __m256i yv = _mm256_loadu_si256((const __m256i*) (q8 + 32 * c));
    const __m256i s = _mm256_load_si256((const __m256i*) sc);
    if constexpr (WRAP) {
        const __m256i m = _mm256_shuffle_epi8(cx.mag, w), sg = _mm256_shuffle_epi8(cx.sign, w);
        return _mm256_madd_epi16(_mm256_maddubs_epi16(m, _mm256_sign_epi8(yv, sg)), s);
    } else {
        const __m256i o = _mm256_loadu_si256((const __m256i*) (off + 16 * c));
        return _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(w, yv), o), s);
    }
}

template <bool WRAP>
RECODE_INLINE __m256i weights(const Ctx& cx, __m256i code) {
    if constexpr (WRAP) return code;
    else return _mm256_shuffle_epi8(cx.biased, code);
}

// Named vectors, no lambdas and no arrays of accumulators inside a block: MSVC keeps such arrays in memory, and a sum that
// goes through memory at every step would cost more than the arithmetic.
template <bool N4, int NT, bool LEGACY, bool WRAP>
RECODE_INLINE void row_dot(const Ctx& cx, const uint8_t* row, int nb, const block_q8_K* const* y,
                           const int16_t* const* off, float* res) {
    constexpr size_t kBytes = N4 ? 134 : 106;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = row + (size_t) i * kBytes;
        if (cx.pf > 0) {
            _mm_prefetch((const char*) b + cx.pf, _MM_HINT_T0);
            _mm_prefetch((const char*) b + cx.pf + 64, _MM_HINT_T0);
            if constexpr (N4) _mm_prefetch((const char*) b + cx.pf + 128, _MM_HINT_T0);
        }
        const uint8_t* s = b + 2;
        __m256i w0, w1, w2, w3, w4, w5, w6, w7;
        const int16_t *s0, *s1, *s2, *s3, *s4, *s5, *s6, *s7;
        if constexpr (N4) {
            const __m256i m = _mm256_set1_epi8(15);
            const __m256i* v = (const __m256i*) (b + 6);
            const __m256i v0 = _mm256_loadu_si256(v), v1 = _mm256_loadu_si256(v + 1), v2 = _mm256_loadu_si256(v + 2), v3 = _mm256_loadu_si256(v + 3);
            w0 = weights<WRAP>(cx, _mm256_and_si256(v0, m));
            w1 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v0, 4), m));
            w2 = weights<WRAP>(cx, _mm256_and_si256(v1, m));
            w3 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v1, 4), m));
            w4 = weights<WRAP>(cx, _mm256_and_si256(v2, m));
            w5 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v2, 4), m));
            w6 = weights<WRAP>(cx, _mm256_and_si256(v3, m));
            w7 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v3, 4), m));
            s0 = kScales.s32[s[0] & 15]; s1 = kScales.s32[s[0] >> 4];
            s2 = kScales.s32[s[1] & 15]; s3 = kScales.s32[s[1] >> 4];
            s4 = kScales.s32[s[2] & 15]; s5 = kScales.s32[s[2] >> 4];
            s6 = kScales.s32[s[3] & 15]; s7 = kScales.s32[s[3] >> 4];
        } else {
            const __m256i m7 = _mm256_set1_epi8(7), m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4);
            const __m256i v0 = _mm256_loadu_si256((const __m256i*) (b + 10)), v1 = _mm256_loadu_si256((const __m256i*) (b + 42)),
                          v2 = _mm256_loadu_si256((const __m256i*) (b + 74));
            w0 = weights<WRAP>(cx, _mm256_and_si256(v0, m7));
            w1 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v0, 3), m7));
            w2 = weights<WRAP>(cx, _mm256_and_si256(v1, m7));
            w3 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v1, 3), m7));
            w4 = weights<WRAP>(cx, _mm256_and_si256(v2, m7));
            w5 = weights<WRAP>(cx, _mm256_and_si256(_mm256_srli_epi16(v2, 3), m7));
            w6 = weights<WRAP>(cx, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 6), m3), _mm256_and_si256(_mm256_srli_epi16(v1, 4), m4)));
            w7 = weights<WRAP>(cx, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v2, 6), m3), _mm256_and_si256(_mm256_srli_epi16(v1, 5), m4)));
            s0 = kScales.s16[s[0]]; s1 = kScales.s16[s[1]]; s2 = kScales.s16[s[2]]; s3 = kScales.s16[s[3]];
            s4 = kScales.s16[s[4]]; s5 = kScales.s16[s[5]]; s6 = kScales.s16[s[6]]; s7 = kScales.s16[s[7]];
        }
        uint16_t h;
        std::memcpy(&h, b, 2);
        const float d = LEGACY ? h2f(h) * cx.k : h2f(h);
        for (int t = 0; t < NT; ++t) {
            const int8_t* q = y[t][i].qs;
            const int16_t* o = off[t] + (size_t) i * 128;
            const __m256i a = _mm256_add_epi32(_mm256_add_epi32(chunk<WRAP>(cx, w0, s0, 0, q, o), chunk<WRAP>(cx, w1, s1, 1, q, o)),
                                               _mm256_add_epi32(chunk<WRAP>(cx, w2, s2, 2, q, o), chunk<WRAP>(cx, w3, s3, 3, q, o)));
            const __m256i c = _mm256_add_epi32(_mm256_add_epi32(chunk<WRAP>(cx, w4, s4, 4, q, o), chunk<WRAP>(cx, w5, s5, 5, q, o)),
                                               _mm256_add_epi32(chunk<WRAP>(cx, w6, s6, 6, q, o), chunk<WRAP>(cx, w7, s7, 7, q, o)));
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(a, c)), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = LEGACY ? hsum_legacy(accf[t]) : cx.k * hsum_exact(accf[t]);
}

// one pass of NT tokens over the rows [r0, r1); with GU the up row is `up_off` behind the gate row and out is SwiGLU's
template <bool N4, int NT, bool LEGACY, bool WRAP, bool GU>
void rows_pass(const Ctx& cx, const uint8_t* w, size_t row_bytes, size_t up_off, int nb, const block_q8_K* const* y,
               const int16_t* const* off, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        float g[NT];
        row_dot<N4, NT, LEGACY, WRAP>(cx, w + (size_t) r * row_bytes, nb, y, off, g);
        if constexpr (GU) {
            float u[NT];
            row_dot<N4, NT, LEGACY, WRAP>(cx, w + up_off + (size_t) r * row_bytes, nb, y, off, u);
            for (int t = 0; t < NT; ++t) out[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        } else {
            for (int t = 0; t < NT; ++t) out[t][r] = g[t];
        }
    }
}

template <bool N4, bool LEGACY, bool WRAP, bool GU>
void rows_nt(const Ctx& cx, const uint8_t* w, size_t row_bytes, size_t up_off, int nb, const block_q8_K* const* y,
             const int16_t* const* off, int nt, float* const* out, int r0, int r1) {
    if (nt == 1) rows_pass<N4, 1, LEGACY, WRAP, GU>(cx, w, row_bytes, up_off, nb, y, off, out, r0, r1);
    else if (nt == 2) rows_pass<N4, 2, LEGACY, WRAP, GU>(cx, w, row_bytes, up_off, nb, y, off, out, r0, r1);
    else if (nt == 3) rows_pass<N4, 3, LEGACY, WRAP, GU>(cx, w, row_bytes, up_off, nb, y, off, out, r0, r1);
    else rows_pass<N4, 4, LEGACY, WRAP, GU>(cx, w, row_bytes, up_off, nb, y, off, out, r0, r1);
}

template <bool GU>
void rows(int type, bool legacy, const uint8_t* w, size_t row_bytes, size_t up_off, int n, const void* const* act, int nt,
          float* const* out, int r0, int r1) {
    const int nb = n / 256;
    const Lut& l = lut_of(type);
    const auto rep = [](const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); };
    const Ctx cx{rep(l.biased), rep(l.mag), rep(l.sign), l.k, prefetch_distance()};
    const bool n4 = type == 18 || type == 21;
    // seven or more tokens of a down row, IQ3_S apart, are iq256x_rows' wide form, which multiplies a -128 as it is
    const bool wide = !GU && nt >= 7 && type != 21;
    alignas(32) int16_t stack[kMaxNt][kMaxBlocks * 128];
    const __m256i o = _mm256_set1_epi8((char) l.offset), lowest = _mm256_set1_epi8(-128);
    for (int t0 = 0; t0 < nt; t0 += kMaxNt) {
        const int k = nt - t0 < kMaxNt ? nt - t0 : kMaxNt;
        const block_q8_K* y[kMaxNt];
        const int16_t* off[kMaxNt];
        __m256i wrap = _mm256_setzero_si256();
        for (int t = 0; t < k; ++t) {   // the offset's share of every int16 pair sum, once for the rows of this call
            y[t] = (const block_q8_K*) act[t0 + t];
            int16_t* p = stack[t];
            off[t] = p;
            for (int i = 0; i < nb; ++i)
                for (int c = 0; c < 8; ++c) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + 32 * c));
                    wrap = _mm256_or_si256(wrap, _mm256_cmpeq_epi8(yv, lowest));
                    _mm256_storeu_si256((__m256i*) (p + ((size_t) i * 8 + (size_t) c) * 16), _mm256_maddubs_epi16(o, yv));
                }
        }
        const bool wr = !wide && _mm256_testz_si256(wrap, wrap) == 0;
        float* const* ot = out + t0;
        if (n4) {
            if (wr) { if (legacy) rows_nt<true, true, true, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
                      else rows_nt<true, false, true, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1); }
            else if (legacy) rows_nt<true, true, false, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
            else rows_nt<true, false, false, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
        } else {
            if (wr) { if (legacy) rows_nt<false, true, true, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
                      else rows_nt<false, false, true, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1); }
            else if (legacy) rows_nt<false, true, false, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
            else rows_nt<false, false, false, GU>(cx, w, row_bytes, up_off, nb, y, off, k, ot, r0, r1);
        }
    }
}

}  // namespace

void recode256_gu_rows(int type, bool legacy, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                       int nt, float* const* ff, int r0, int r1) {
    rows<true>(type, legacy, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void recode256_rows(int type, bool legacy, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                    float* const* out, int r0, int r1) {
    rows<false>(type, legacy, w, row_bytes, 0, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu
