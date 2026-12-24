#pragma once
// The decode miss split between the CPU pool and the PCIe link (PcieAuto): the share of a layer's missed experts the link carries is
// link / (link + k R), R the CPU pool's rate in GB/s of expert bytes, rounded to 0.05 and kept between 0.10 and a ceiling.
// 0.2.10.1 (HYBRID, round 0211): the ceiling is 0.95 and k falls with R, on a discrete card; STRATA_PCIE_SHARE_MAX and STRATA_PCIE_K_RULE
// set either by hand, STRATA_PCIE_AUTO_SPLIT=0/1 decides whether a CUDA layer split refines its shares too.  #4007: on by default on discrete
// gfx103x (pcie_auto_hip_default).  Pure functions, no GPU.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "strata/kernels/gfx_arch.hpp"

namespace strata {

/// The shipped ceiling and the 0.95 of the rule that follows the pool.
inline constexpr double kPcieCeilingShipped = 0.60;
inline constexpr double kPcieCeilingFollow  = 0.95;

/// The factor k.  1.85 (shipped; fits a strong pool whose reads compete with the uploads for RAM bandwidth) at R >= 30 GB/s of expert bytes,
/// falling linearly to 0.8 at R <= 12 (a compute-bound weak pool: 4 workers settled best at 0.85 where 1.85 gave 0.70).  k_rule false: 1.85.
inline double pcie_pool_k(double r, bool k_rule) {
    if (!k_rule || r >= 30.0) return 1.85;
    if (r <= 12.0) return 0.8;
    return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
}

/// The share for a link of `link` GB/s against a pool of `r` GB/s, rounded to 0.05, between 0.10 and `ceiling`.
inline double pcie_share_for(double link, double r, double ceiling, bool k_rule) {
    const double raw = link / (link + pcie_pool_k(r, k_rule) * r);
    return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

/// Does PcieAuto also refine a layer split's shares?  `env` is STRATA_PCIE_AUTO_SPLIT (nullptr when unset): an explicit value wins either way.
/// Unset: on for a discrete CUDA card (2 x RTX PRO 6000, 12 GB per card: +12% decode), off on HIP (opt-in; measured on 2 x R9700 with mixed
/// results), off on an integrated GPU and under the master switch 026.
inline bool pcie_auto_split_default(bool hip_build, bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::atoi(env) != 0;
    return !hip_build && discrete && !v026;
}

/// The pool-rate factor on?  STRATA_PCIE_K_RULE (nullptr unset) wins; unset: on for a discrete card, off for an integrated GPU (its "link" is the
/// shared memory, not PCIe) and under the master switch 026.
inline bool pcie_k_rule_default(bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::atoi(env) != 0;
    return discrete && !v026;
}

/// PcieAuto on a HIP part outside gfx12 (gfx12 has it through the decode defaults).  `env` is STRATA_PCIE_FRAC_DEFAULT (nullptr unset): "auto"
/// turns it on for any HIP part; any other value (for example "old", which the caller also reads to keep the start-up rule) leaves it off.
/// Unset: on for discrete gfx103x (RX 6000) and discrete RDNA3 (gfx1100 / gfx1101 / gfx1102: RX 7000 / W7000), off for every other part,
/// for an integrated GPU (gfx1035 / gfx1036 / gfx1103 / gfx115x APUs share the host's RAM) and under the master switch 026.
inline bool pcie_auto_hip_default(const char* gcn_arch, bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::strcmp(env, "auto") == 0;
    return discrete && !v026 && gcn_arch != nullptr &&
           (std::strncmp(gcn_arch, "gfx103", 6) == 0 || strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch));
}

/// The ceiling.  STRATA_PCIE_SHARE_MAX (nullptr unset) wins (clamped 0.10..1.0); unset: 0.95 on a discrete card, 0.60 otherwise.
inline double pcie_share_ceiling(bool discrete, bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::min(1.0, std::max(0.10, std::atof(env)));
    return discrete && !v026 ? kPcieCeilingFollow : kPcieCeilingShipped;
}

/// Opt-in STRATA_PCIE_FAST_LINK=1: on a discrete GPU with a fast PCIe link (>= 20 GB/s H2D),
/// allow PcieAuto and the start-up rule to jump to pcie_frac = 1.0 (0 CPU experts) instead of
/// stopping at kPcieCeilingFollow (0.95) or splitting misses across the CPU pool (which pays a
/// per-layer CPU barrier/dispatch stall on partial-VRAM MoE packs like IQ3_S and UD-Q4_K_XL).
/// Slow links (e.g. PCIe x4/x2 < 20 GB/s), integrated GPUs, and STRATA_DEFAULTS=026 stay unchanged.
inline constexpr double kPcieFastLinkMinGbps = 20.0;
inline constexpr double kPcieFastLinkRatio   = 0.75;

inline bool pcie_fast_link_on(bool discrete, bool v026, const char* env) {
    return discrete && !v026 && env != nullptr && env[0] != 0 && std::atoi(env) != 0;
}

inline double pcie_share_for_fast(double link, double r, double ceiling, bool k_rule, bool fast_link) {
    if (fast_link && link >= kPcieFastLinkMinGbps && (r <= 0.0 || link >= kPcieFastLinkRatio * r))
        return 1.0;
    return pcie_share_for(link, r, ceiling, k_rule);
}

inline double pcie_start_frac_fast(double gbps, double base, bool fast_link) {
    if (fast_link && gbps >= kPcieFastLinkMinGbps) return 1.0;
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// ---- Opt-in STRATA_PCIE_DMA_RULE=1 (CpuMoeMissPool, links of at least kPcieFastLinkMinGbps): is PCIe alone faster than the hybrid share?
// Both sides are predicted per layer with the same k as the share, in whole experts: the dispatch gives the link floor(misses * share), so the
// CPU pool gets at least one of a layer's misses at any share below 1, and waits one whole expert for it.  That whole expert is what makes a
// very slow pool lose; comparing the raw speeds (the rule without the switch) leaves the hybrid split long before that point.

/// What a layer with a CPU miss costs the host whatever the number of misses: waking the pool, claiming, parking, quantizing the input rows.
/// 7 us measured on a 4-thread AVX2 run; the pool's time per expert already holds about 3 us of it, so the sum leans towards PCIe alone.
inline constexpr double kPcieHybridLayerFixedUs = 7.0;
/// PCIe alone must be predicted this much faster than the hybrid split before the CPU pool is left without work.  The prediction leaves out
/// that the pool starts beside the layer's VRAM hits and the link after them, which favours the hybrid split; hence not a small margin.
inline constexpr double kPcieDmaOnlyMargin = 0.20;

/// Predicted time (us) a layer waits for its misses at `share`: max(link, pool) plus the fixed cost when the pool has work, averaged over a
/// Poisson number of misses with mean `misses`.  `blob` in bytes, `link` and `r` in GB/s, `staging`: the most blobs the link takes per layer.
inline double pcie_layer_us(double link, double r, double share, double blob, bool k_rule, double misses, int staging) {
    if (!(link > 0.0) || !(r > 0.0) || !(blob > 0.0) || !(misses > 0.0)) return 0.0;
    const double t_link = pcie_pool_k(r, k_rule) * blob / link * 1e-3, t_cpu = blob / r * 1e-3;
    const int num = std::max(0, std::min(256, (int) (share * 256.0 + 0.5)));
    const double mean = std::min(misses, 48.0);
    double p = std::exp(-mean), sum = 0.0;
    for (int n = 1; n <= 128; ++n) {
        p *= mean / n;
        const int m = std::min(staging, (n * num) >> 8), c = n - m;
        sum += p * std::max(m * t_link, c > 0 ? c * t_cpu + kPcieHybridLayerFixedUs : 0.0);
    }
    return sum;
}

/// PCIe alone beats the hybrid `share` by the margin?
inline bool pcie_dma_only_wins(double link, double r, double share, double blob, bool k_rule, double misses, int staging) {
    const double dma = pcie_layer_us(link, r, 1.0, blob, k_rule, misses, staging);
    return dma > 0.0 && dma < (1.0 - kPcieDmaOnlyMargin) * pcie_layer_us(link, r, share, blob, k_rule, misses, staging);
}

}  // namespace strata
