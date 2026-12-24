// src/kernels/cpu/expert_recode.cpp - GGUF i-quant blocks -> the recoded form of expert_recode.hpp, and back for the check.
// Plain C++, no SIMD: it runs on a background thread and is compiled for the build's baseline.
#include "strata/kernels/cpu/expert_recode.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr uint8_t kBad = 0x80;   // a table byte whose magnitude has no code
constexpr int kMag3s[8] = {1, 3, 5, 7, 9, 11, 13, 15};
constexpr int kMag3x[8] = {4, 12, 20, 28, 36, 44, 52, 62};
constexpr int kMag2[3] = {8, 25, 43};

constexpr bool four_bit(int type) { return type == 18 || type == 21; }

uint8_t code_of(int type, int mag) {
    const int* m = type == 21 ? kMag3s : type == 18 ? kMag3x : kMag2;
    const int n = four_bit(type) ? 8 : 3;
    for (int i = 0; i < n; ++i)
        if (m[i] == mag) return (uint8_t) i;
    return kBad;
}

uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// the codebooks with every magnitude byte replaced by its code
struct CodeTables {
    uint64_t xxs2[256], xs2[512], s2[1024];
    uint32_t xxs3[256], s3[512];
    uint64_t spread[256];   // byte k = bit k
    CodeTables() {
        const auto conv = [](int type, const void* from, void* to, int n) {
            for (int i = 0; i < n; ++i) ((uint8_t*) to)[i] = code_of(type, ((const uint8_t*) from)[i]);
        };
        for (int i = 0; i < 256; ++i) conv(16, &iq2xxs_grid[i], &xxs2[i], 8);
        for (int i = 0; i < 512; ++i) conv(17, &iq2xs_grid[i], &xs2[i], 8);
        for (int i = 0; i < 1024; ++i) conv(22, &iq2s_grid[i], &s2[i], 8);
        for (int i = 0; i < 256; ++i) conv(18, &iq3xxs_grid[i], &xxs3[i], 4);
        for (int i = 0; i < 512; ++i) conv(21, &iq3s_grid[i], &s3[i], 4);
        for (int b = 0; b < 256; ++b) {
            uint8_t v[8];
            for (int k = 0; k < 8; ++k) v[k] = (uint8_t) ((b >> k) & 1);
            std::memcpy(&spread[b], v, 8);
        }
    }
};
const CodeTables& tables() {
    static const CodeTables t;
    return t;
}

// 32 weights (chunk h of a block): magnitude codes (4 x 8 bytes), sign bits, the two scales
void chunk_codes(int type, const uint8_t* b, int h, const CodeTables& T, uint64_t* m, uint32_t& sign, int& sa, int& sb) {
    const auto pair = [&](int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, const uint32_t* g) {
        const uint32_t v[8] = {g[i0], g[i1], g[i2], g[i3], g[i4], g[i5], g[i6], g[i7]};
        std::memcpy(m, v, 32);
    };
    sign = 0;
    if (type == 16) {
        const uint8_t* q = b + 2 + 8 * h;
        const uint32_t w = rd32(q + 4);
        for (int k = 0; k < 4; ++k) {
            m[k] = T.xxs2[q[k]];
            sign |= (uint32_t) ksigns_iq2xs[(w >> (7 * k)) & 127] << (8 * k);
        }
        sa = sb = (int) (w >> 28);
    } else if (type == 17) {
        for (int k = 0; k < 4; ++k) {
            const uint16_t v = rd16(b + 2 + 8 * h + 2 * k);
            m[k] = T.xs2[v & 511];
            sign |= (uint32_t) ksigns_iq2xs[v >> 9] << (8 * k);
        }
        sa = b[66 + h] & 15;
        sb = b[66 + h] >> 4;
    } else if (type == 22) {
        const int hi = b[66 + h];
        for (int k = 0; k < 4; ++k) m[k] = T.s2[b[2 + 4 * h + k] | (((hi >> (2 * k)) & 3) << 8)];
        sign = rd32(b + 34 + 4 * h);
        sa = b[74 + h] & 15;
        sb = b[74 + h] >> 4;
    } else if (type == 18) {
        const uint8_t* q = b + 2 + 8 * h;
        pair(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], T.xxs3);
        const uint32_t w = rd32(b + 66 + 4 * h);
        for (int k = 0; k < 4; ++k) sign |= (uint32_t) ksigns_iq2xs[(w >> (7 * k)) & 127] << (8 * k);
        sa = sb = (int) (w >> 28);
    } else {
        const uint8_t* q = b + 2 + 8 * h;
        const int hi = b[66 + h];
        const auto ix = [&](int k) { return q[k] | (((hi >> k) & 1) << 8); };
        pair(ix(0), ix(1), ix(2), ix(3), ix(4), ix(5), ix(6), ix(7), T.s3);
        sign = rd32(b + 74 + 4 * h);
        const int s = b[106 + h / 2];
        sa = sb = (h & 1) ? s >> 4 : s & 15;
    }
}

// the check's own decoders, written apart from the encoder: signed weights and one integer scale per 16 weights, from each form
template <int type>
void source_weights(const uint8_t* b, int8_t* w, uint8_t* sc) {
    for (int g8 = 0; g8 < 32; ++g8) {   // 8 weights: their magnitudes and their sign byte
        const int h = g8 / 4, k = g8 % 4;
        uint8_t mag[8];
        int neg, s0, s1;
        if constexpr (type == 16) {
            const uint32_t u = rd32(b + 6 + 8 * h);
            std::memcpy(mag, &iq2xxs_grid[b[2 + 8 * h + k]], 8);
            neg = ksigns_iq2xs[(u >> (7 * k)) & 127];
            s0 = s1 = (int) (u >> 28);
        } else if constexpr (type == 17) {
            const uint16_t u = rd16(b + 2 + 2 * g8);
            std::memcpy(mag, &iq2xs_grid[u & 511], 8);
            neg = ksigns_iq2xs[u >> 9];
            s0 = b[66 + h] & 15;
            s1 = b[66 + h] >> 4;
        } else if constexpr (type == 22) {
            std::memcpy(mag, &iq2s_grid[b[2 + g8] | (((b[66 + h] >> (2 * k)) & 3) << 8)], 8);
            neg = b[34 + g8];
            s0 = b[74 + h] & 15;
            s1 = b[74 + h] >> 4;
        } else if constexpr (type == 18) {
            const uint32_t u = rd32(b + 66 + 4 * h);
            std::memcpy(mag, &iq3xxs_grid[b[2 + 2 * g8]], 4);
            std::memcpy(mag + 4, &iq3xxs_grid[b[3 + 2 * g8]], 4);
            neg = ksigns_iq2xs[(u >> (7 * k)) & 127];
            s0 = s1 = (int) (u >> 28);
        } else {
            const int hi = b[66 + h] >> (2 * k);
            std::memcpy(mag, &iq3s_grid[b[2 + 2 * g8] | ((hi & 1) << 8)], 4);
            std::memcpy(mag + 4, &iq3s_grid[b[3 + 2 * g8] | ((hi & 2) << 7)], 4);
            neg = b[74 + g8];
            s0 = s1 = (b[106 + h / 2] >> (4 * (h % 2))) & 15;
        }
        for (int i = 0; i < 8; ++i) {
            const int n = -((neg >> i) & 1);
            w[8 * g8 + i] = (int8_t) ((mag[i] ^ n) - n);
        }
        if (k == 0) {
            sc[2 * h] = (uint8_t) s0;
            sc[2 * h + 1] = (uint8_t) s1;
        }
    }
}

template <int type>
void recoded_weights(const uint8_t* r, int8_t* w, uint8_t* sc) {
    if constexpr (four_bit(type)) {
        static constexpr int8_t k3s[16] = {1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15};
        static constexpr int8_t k3x[16] = {4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62};
        const int8_t* m = type == 21 ? k3s : k3x;
        for (int g = 0; g < 4; ++g)
            for (int k = 0; k < 32; ++k) {
                const uint8_t v = r[6 + 32 * g + k];
                w[64 * g + k] = m[v & 15];
                w[64 * g + 32 + k] = m[v >> 4];
            }
        for (int k = 0; k < 16; ++k) sc[k] = (r[2 + k / 4] >> (4 * ((k / 2) % 2))) & 15;
    } else {
        static constexpr int8_t m[8] = {8, 25, 43, 0, -8, -25, -43, 0};
        const uint8_t* v = r + 10;
        for (int k = 0; k < 32; ++k) {
            const int a = v[k], b = v[32 + k], c = v[64 + k];
            w[k] = m[a & 7];
            w[32 + k] = m[(a >> 3) & 7];
            w[64 + k] = m[b & 7];
            w[96 + k] = m[(b >> 3) & 7];
            w[128 + k] = m[c & 7];
            w[160 + k] = m[(c >> 3) & 7];
            w[192 + k] = m[(a >> 6) | ((b >> 4) & 4)];
            w[224 + k] = m[(c >> 6) | ((b >> 5) & 4)];
        }
        for (int k = 0; k < 16; ++k) sc[k] = (r[2 + k / 2] >> (4 * (k % 2))) & 15;
    }
}

template <int type>
bool equal_blocks(const uint8_t* src, size_t blocks, const uint8_t* rec) {
    const size_t sb = recode_source_block_bytes(type), rb = recode_block_bytes(type);
    for (size_t n = 0; n < blocks; ++n, src += sb, rec += rb) {
        int8_t a[256], b[256];
        uint8_t sa[16], s2[16];
        source_weights<type>(src, a, sa);
        recoded_weights<type>(rec, b, s2);
        if (std::memcmp(a, b, sizeof a) != 0 || std::memcmp(sa, s2, sizeof sa) != 0 || std::memcmp(src, rec, 2) != 0) return false;
    }
    return true;
}

}  // namespace

bool recode_type_supported(int t) noexcept { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }
size_t recode_block_bytes(int t) noexcept { return !recode_type_supported(t) ? 0 : four_bit(t) ? 134 : 106; }
size_t recode_source_block_bytes(int t) noexcept {
    return t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 21 ? 110 : t == 22 ? 82 : 0;
}

bool recode_blocks(int type, const uint8_t* src, size_t blocks, uint8_t* dst) {
    if (!recode_type_supported(type)) return false;
    const CodeTables& T = tables();
    const size_t sb = recode_source_block_bytes(type), rb = recode_block_bytes(type);
    const int sign_shift = four_bit(type) ? 3 : 2;
    uint64_t seen = 0;
    for (size_t n = 0; n < blocks; ++n, src += sb, dst += rb) {
        uint64_t c[32];
        uint8_t sc[8];
        for (int h = 0; h < 8; ++h) {
            uint32_t sign;
            int sa, s2;
            chunk_codes(type, src, h, T, c + 4 * h, sign, sa, s2);
            for (int k = 0; k < 4; ++k) {
                seen |= c[4 * h + k];
                c[4 * h + k] |= T.spread[(sign >> (8 * k)) & 255] << sign_shift;
            }
            sc[h] = (uint8_t) (sa | (s2 << 4));
        }
        std::memcpy(dst, src, 2);   // d, the fp16's own bits
        if (four_bit(type)) {
            for (int g = 0; g < 4; ++g) dst[2 + g] = (uint8_t) ((sc[2 * g] & 15) | (sc[2 * g + 1] & 0xf0));
            for (int g = 0; g < 4; ++g)
                for (int k = 0; k < 4; ++k) {
                    const uint64_t v = c[8 * g + k] | (c[8 * g + 4 + k] << 4);
                    std::memcpy(dst + 6 + 32 * g + 8 * k, &v, 8);
                }
        } else {
            std::memcpy(dst + 2, sc, 8);
            constexpr uint64_t lo2 = 0x0303030303030303ull, bit2 = 0x0404040404040404ull;
            for (int k = 0; k < 4; ++k) {
                const uint64_t c6 = c[24 + k], c7 = c[28 + k];
                const uint64_t v0 = c[k] | (c[4 + k] << 3) | ((c6 & lo2) << 6);
                const uint64_t v1 = c[8 + k] | (c[12 + k] << 3) | ((c6 & bit2) << 4) | ((c7 & bit2) << 5);
                const uint64_t v2 = c[16 + k] | (c[20 + k] << 3) | ((c7 & lo2) << 6);
                std::memcpy(dst + 10 + 8 * k, &v0, 8);
                std::memcpy(dst + 42 + 8 * k, &v1, 8);
                std::memcpy(dst + 74 + 8 * k, &v2, 8);
            }
        }
    }
    return (seen & 0x8080808080808080ull) == 0;
}

bool recode_blocks_equal(int type, const uint8_t* src, size_t blocks, const uint8_t* rec) {
    switch (type) {
        case 16: return equal_blocks<16>(src, blocks, rec);
        case 17: return equal_blocks<17>(src, blocks, rec);
        case 18: return equal_blocks<18>(src, blocks, rec);
        case 21: return equal_blocks<21>(src, blocks, rec);
        case 22: return equal_blocks<22>(src, blocks, rec);
        default: return false;
    }
}

bool recode_parse_setting(const char* text, uint64_t& bytes, unsigned& types) {
    bytes = 0;
    types = kRecodeIq3;
    if (text == nullptr) return false;
    uint64_t mib = 0;
    const char* p = text;
    for (; *p >= '0' && *p <= '9'; ++p) {
        mib = mib * 10 + (uint64_t) (*p - '0');
        if (mib > (uint64_t{1} << 30)) return false;
    }
    if (p == text || mib == 0) return false;
    if (std::strcmp(p, ":all") == 0) types = kRecodeAll;
    else if (*p != '\0') return false;
    bytes = mib << 20;
    return true;
}

bool recode_fmt(const NativeFmt& f, NativeFmt& out, unsigned types) {
    const auto wanted = [&](int t) { return recode_type_supported(t) && (types & (four_bit(t) ? kRecodeIq3 : kRecodeIq2)) != 0; };
    const bool gu = wanted(f.gu_type), dn = wanted(f.d_type);
    if ((!gu && !dn) || f.tail_off != 0 || f.n_embd <= 0 || f.n_ff <= 0 || f.n_embd % 256 != 0 || f.n_ff % 256 != 0 ||
        f.n_embd > kRecodeMaxRow || f.n_ff > kRecodeMaxRow)
        return false;
    // only the packed layout [gate rows | up rows | down rows] with rows of whole blocks
    if (f.up_off != (size_t) f.n_ff * f.gu_row || f.down_off != 2 * (size_t) f.n_ff * f.gu_row ||
        f.bytes < f.down_off + (size_t) f.n_embd * f.d_row)
        return false;
    if (gu && f.gu_row != (size_t) (f.n_embd / 256) * recode_source_block_bytes(f.gu_type)) return false;
    if (dn && f.d_row != (size_t) (f.n_ff / 256) * recode_source_block_bytes(f.d_type)) return false;
    out = f;
    if (gu) {
        out.gu_type = kRecodeTypeBase + f.gu_type;
        out.gu_row = (size_t) (f.n_embd / 256) * recode_block_bytes(f.gu_type);
    }
    if (dn) {
        out.d_type = kRecodeTypeBase + f.d_type;
        out.d_row = (size_t) (f.n_ff / 256) * recode_block_bytes(f.d_type);
    }
    out.up_off = (size_t) f.n_ff * out.gu_row;
    out.down_off = 2 * out.up_off;
    out.bytes = out.down_off + (size_t) f.n_embd * out.d_row;
    return true;
}

bool recode_expert(const NativeFmt& f, const NativeFmt& r, const uint8_t* blob, uint8_t* dst) {
    if (blob == nullptr || dst == nullptr) return false;
    const auto part = [](int type, int rtype, const uint8_t* s, uint8_t* d, size_t rows, size_t row_bytes) {
        if (!recode_is(rtype)) {
            std::memcpy(d, s, rows * row_bytes);
            return true;
        }
        const size_t blocks = rows * (row_bytes / recode_source_block_bytes(type));
        return recode_blocks(type, s, blocks, d) && recode_blocks_equal(type, s, blocks, d);
    };
    return part(f.gu_type, r.gu_type, blob, dst, 2 * (size_t) f.n_ff, f.gu_row) &&
           part(f.d_type, r.d_type, blob + f.down_off, dst + r.down_off, (size_t) f.n_embd, f.d_row);
}

}  // namespace strata::kernels::cpu
