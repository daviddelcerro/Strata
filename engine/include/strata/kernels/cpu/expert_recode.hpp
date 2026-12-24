// include/strata/kernels/cpu/expert_recode.hpp - a second, faster form of an i-quant expert for the CPU pool.
//
// On an AVX2 CPU without AVX-512 the i-quant row dots spend most of their time on the codebook: eight (IQ3) or four
// (IQ2) scalar table loads and a sign vector for every 32 weights.  But every weight of these formats is one of a few
// signed values: 16 for IQ3_S and IQ3_XXS (+-8 magnitudes), 6 for IQ2_XXS, IQ2_XS and IQ2_S (+-8, +-25, +-43).  So the
// weights can be stored as small codes without loss and decoded with one byte shuffle per 32 weights:
//
//   IQ3_S, IQ3_XXS          4 bits a weight, 134 bytes per 256 weights (IQ3_S 110, IQ3_XXS 98)
//     [d: fp16] [4 bytes: a 4-bit scale per 32 weights] [4 x 32 bytes: weights 64g..64g+31 in the low nibbles, 64g+32..63 in the high ones]
//   IQ2_XXS, IQ2_XS, IQ2_S  3 bits a weight, 106 bytes per 256 weights (66 / 74 / 82)
//     [d: fp16] [8 bytes: a 4-bit scale per 16 weights] [3 x 32 bytes: two codes in bits 0-5; the top bits hold the last 64 weights]
//
// The block scale and the integer scales are the format's own, the integer sums are the same, and the float steps are
// taken in the order of the kernel each group of tokens has today: the output is bit for bit that of the GGUF rows.
// The recoded expert is bigger, so it pays only where the CPU is held up by the decode and not by the RAM.
//
// This is a copy beside the GGUF blob (expert_recode_store.hpp): the GPU and the prompt path keep reading the original.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>

// The files of this feature are in the x86 pool only (not the Metal build's, whose Macs have no AVX2 anyway), and only in a build
// with native experts.
#if defined(STRATA_NATIVE_EXPERTS) && (defined(__x86_64__) || defined(_M_X64)) && !defined(__APPLE__)
#define STRATA_CPU_RECODE_BUILT 1
#endif

namespace strata::kernels::cpu {

/// NativeFmt::gu_type / d_type of a recoded part: this plus the ggml type it was made from.
constexpr int kRecodeTypeBase = 1000;
constexpr int kRecodeMaxRow = 8192;   ///< the widest row (n_embd or n_ff) that is recoded
constexpr bool recode_is(int type) { return type >= kRecodeTypeBase && type < kRecodeTypeBase + 64; }
constexpr int recode_source_type(int type) { return recode_is(type) ? type - kRecodeTypeBase : type; }

/// Whether this ggml type has a recoded form (IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21, IQ2_S 22).
bool recode_type_supported(int ggml_type) noexcept;
/// Bytes of a 256-weight block in the recoded form, and in the GGUF; 0 for a type without one.
size_t recode_block_bytes(int ggml_type) noexcept;
size_t recode_source_block_bytes(int ggml_type) noexcept;

/// Whether this CPU runs the recoded rows with the output of its own GGUF rows: x86 with AVX2, no AVX-512 i-quant
/// kernels (those round in another order) and none of the switches that take the AVX2 i-quant rows away.  `why` says
/// what is missing.
bool recode_cpu_ok(const char** why = nullptr);

/// The layout of a recoded expert of a layer with layout `f`: each part whose type has a recoded form takes it, the
/// other (IQ1_M, say) keeps its GGUF rows.  False when neither part has one or the layout is not a plain i-quant one.
/// `types`: which formats take it.  A recoded IQ2 row is 29% (IQ2_S) to 61% (IQ2_XXS) longer than its GGUF row, so where the
/// RAM and not the cores set the pace it can lose; recode_bench measures that.
enum : unsigned { kRecodeIq3 = 1, kRecodeIq2 = 2, kRecodeAll = 3 };
bool recode_fmt(const NativeFmt& f, NativeFmt& out, unsigned types = kRecodeAll);
/// The value of STRATA_CPU_RECODE_MIB: "4096" (IQ3 rows only) or "4096:all" (IQ2 rows too).  False: off, or not understood.
bool recode_parse_setting(const char* text, uint64_t& bytes, unsigned& types);

/// `blocks` GGUF blocks -> recoded blocks.  False when a weight has a value the codes cannot hold; `dst` is then not
/// to be used.  Plain scalar code, any thread.
bool recode_blocks(int ggml_type, const uint8_t* src, size_t blocks, uint8_t* dst);
/// Decodes both forms with separate code and compares every signed weight, every integer scale and `d`.
bool recode_blocks_equal(int ggml_type, const uint8_t* src, size_t blocks, const uint8_t* recoded);
/// A whole expert: `blob` in layout `f` -> `dst` (r.bytes) in layout `r` (from recode_fmt), decoded back and compared.
bool recode_expert(const NativeFmt& f, const NativeFmt& r, const uint8_t* blob, uint8_t* dst);

/// The row kernels (recode_avx2.cpp; call them only where recode_cpu_ok()).  `legacy` picks the float order: false =
/// the one-token dot's (block scale times y.d, the format's constant after the sum), true = the multi-token gate/up
/// rows' (the constant folded into the block scale).  Any number of tokens; a token's result never depends on the rest.
void recode256_gu_rows(int ggml_type, bool legacy, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);
void recode256_rows(int ggml_type, bool legacy, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                    int nt, float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
