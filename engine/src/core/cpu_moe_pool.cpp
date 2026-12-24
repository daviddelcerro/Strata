// src/core/cpu_moe_pool.cpp - Universal Concurrent CPU-Miss MoE Policy & Online Calibrator.
#include "strata/core/cpu_moe_pool.hpp"

#include "strata/core/pcie_share_rule.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {

bool eq_icase(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

double clamp01(double v) noexcept {
    return std::max(0.0, std::min(1.0, v));
}

double estimate_initial_share(double link_gbs, int cpu_workers, bool discrete, bool defaults_026,
                              bool k_rule_on, const CpuMoePolicyThresholds& thr) noexcept {
    const double ceiling = (discrete && !defaults_026) ? thr.share_ceiling : strata::kPcieCeilingShipped;
    const double floor_v = thr.share_floor;
    if (!(link_gbs > 0.0)) return clamp01(std::min(ceiling, std::max(floor_v, 0.25)));
    // Conservative startup throughput model for CPU-miss workers (~4.0 GB/s of expert bytes per core, capped at 65 GB/s).
    const double r_est = std::min(65.0, std::max(4.0, 4.0 * (double) std::max(1, cpu_workers)));
    const double share = strata::pcie_share_for(link_gbs, r_est, ceiling, k_rule_on);
    return std::min(ceiling, std::max(floor_v, share));
}

// STRATA_PCIE_DMA_RULE=1 (CpuMoeMissPool::follow_window)
constexpr int kFollowFirstWin   = 12;     // windows of the first reading, and of one that checks the reading before it
constexpr int kFollowWin        = 48;     // windows of the others
constexpr int kFollowJobs       = 240;    // CPU experts a reading needs
constexpr int kProbeWin         = 4;      // a probe reads after this many windows ...
constexpr int kProbeJobs        = 120;    // ... with this many CPU experts,
constexpr int kProbeMaxWin      = 24;     // and gives up here
constexpr int kProbeGapFirst    = 480;    // windows of PCIe alone before the first probe; doubled by each probe that confirms it,
constexpr int kProbeGapMax      = 3840;   // up to this
constexpr double kFollowMinMove = 0.075;  // after the first reading the share moves by two 0.05 steps or more

}  // namespace

int default_auto_cpu_miss_workers(int detected_workers, int max_auto_workers) noexcept {
    if (max_auto_workers <= 0 || detected_workers <= max_auto_workers) return 0;
    return max_auto_workers;
}

CpuExpertsConfig parse_cpu_experts_env(const char* env) noexcept {
    CpuExpertsConfig cfg{};
    if (env == nullptr) return cfg;
    while (*env && std::isspace((unsigned char) *env)) ++env;
    if (*env == '\0' || eq_icase(env, "auto") || eq_icase(env, "default")) {
        cfg.mode = CpuExpertsMode::Auto;
        return cfg;
    }
    if (eq_icase(env, "0") || eq_icase(env, "off") || eq_icase(env, "false") || eq_icase(env, "no")) {
        cfg.mode = CpuExpertsMode::Off;
        cfg.forced_threads = 0;
        return cfg;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end != env) {
        while (*end && std::isspace((unsigned char) *end)) ++end;
        if (*end == '\0') {
            if (val <= 0) {
                cfg.mode = CpuExpertsMode::Off;
                cfg.forced_threads = 0;
            } else {
                cfg.mode = CpuExpertsMode::Fixed;
                cfg.forced_threads = (int) std::min<long>(256, val);
            }
            return cfg;
        }
    }
    cfg.mode = CpuExpertsMode::Auto;
    return cfg;
}

CpuMoeActivationPlan plan_cpu_moe_activation(const CpuMoeActivationInput& in) noexcept {
    CpuMoeActivationPlan p{};
    const double pool_frac = clamp01(in.pool_frac);

    if (in.cfg.mode == CpuExpertsMode::Fixed && in.cfg.forced_threads > 0) {
        p.worker_override = in.cfg.forced_threads;
    }

    // 1. Zero-overhead dormant path: when 100% (or >= cpu_on_pool_frac) of experts fit in VRAM,
    //    never activate CPU-miss execution or launch worker threads.
    if (pool_frac >= in.thr.cpu_on_pool_frac) {
        p.dormant = true;
        p.cpu_miss_enabled = false;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : 0.0;
        p.reason = "all-resident (dormant, 0 overhead)";
        return p;
    }

    p.dormant = false;

    // 2. Deterministic mode: keep GPU-only PCIe execution (unchanged contract).
    if (in.deterministic) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.self_calibrate = false;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = "deterministic mode";
        return p;
    }

    // 3. Explicit STRATA_CPU_EXPERTS=0 (Off): prefer 100% GPU PCIe DMA for pinned misses;
    //    only fall back to CPU for experts that cannot be PCIe-DMA'd (unpinned / SSD / SYCL pageable).
    if (in.cfg.mode == CpuExpertsMode::Off) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.self_calibrate = false;
        p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits && in.pcie_capable;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = in.pcie_capable ? "STRATA_CPU_EXPERTS=0 (GPU PCIe DMA)" : "STRATA_CPU_EXPERTS=0 (unpinned fallback)";
        return p;
    }

    // 4. Explicit user --pcie-frac always wins on share; keep CPU-miss enabled whenever share < 1.0 or unpinned.
    if (in.pcie_explicit) {
        p.initial_pcie_frac = clamp01(in.explicit_pcie_frac);
        p.cpu_miss_enabled = (p.initial_pcie_frac < 0.999) || !in.pcie_capable;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.reason = "explicit --pcie-frac";
        return p;
    }

    // 5. Explicit user STRATA_VERIFY_DEVICE_HITS=1 (C1 single-slot): user wants on-device VRAM hit plan + 100% CPU misses.
    if (in.user_device_hits && in.batch_slots <= 0) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = 0.0;
        p.reason = "explicit STRATA_VERIFY_DEVICE_HITS=1 (GPU hits + CPU misses)";
        return p;
    }

    // 6. Source cannot PCIe-DMA (e.g. SYCL xe/Battlemage without --stream-experts, or unpinned host tier):
    //    100% concurrent CPU-miss execution alongside GPU VRAM hits (zero PCIe faults!).
    if (!in.pcie_capable) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = 0.0;
        p.reason = "concurrent CPU-miss (host experts unpinned / non-PCIe)";
        return p;
    }

    // 7. Rollback switches (STRATA_DEFAULTS=026 or STRATA_PCIE_FRAC_DEFAULT=old): preserve legacy share without online calibration.
    if (in.defaults_026 || in.pcie_frac_old) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = clamp01(in.fallback_pcie_frac);
        p.reason = in.defaults_026 ? "STRATA_DEFAULTS=026 rollback" : "STRATA_PCIE_FRAC_DEFAULT=old";
        return p;
    }

    // 8. Universal Dynamic Spill Mode (Auto or Fixed N):
    //    Applies identically to 8-16 GB cards AND 24-32 GB cards (5090 / 4090 / 3090 / R9700 / B70)
    //    when C1 heavy quants, long context, or C8/C16/C32 concurrent batches spill experts out of VRAM!
    p.cpu_miss_enabled = true;
    p.self_calibrate = in.link_gbs > 0.0;

    // On >16 GiB NVIDIA cards, nv_defaults auto-injects STRATA_VERIFY_DEVICE_HITS=1 assuming full residency.
    // When spilling (pool_frac < 0.99) with a PCIe-capable host tier, yield auto-injected DEVICE_HITS so
    // GPU hits + PCIe DMA + concurrent CPU-miss workers overlap and self-calibrate (preventing both the
    // GGUF 0% PCIe stall AND the Q4S accidental pcie_frac=1.00 CPU-miss shutoff!).
    p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits;

    const int eff_workers = (p.worker_override > 0) ? p.worker_override : std::max(1, in.cpu_workers);
    if (in.link_gbs > 0.0) {
        p.initial_pcie_frac = estimate_initial_share(
            in.link_gbs, eff_workers, in.discrete_gpu, in.defaults_026, in.k_rule_on, in.thr);
    } else {
        p.initial_pcie_frac = clamp01(in.fallback_pcie_frac);
    }

    if (in.cfg.mode == CpuExpertsMode::Fixed) {
        p.reason = "STRATA_CPU_EXPERTS=N (forced concurrent CPU-miss + calibration)";
    } else if (in.batch_slots >= 2) {
        p.reason = "universal concurrent CPU-miss (batch spill + self-calibration)";
    } else if (in.link_gbs > 0.0 && in.link_gbs < in.thr.cpu_off_link_gbs) {
        p.reason = "universal concurrent CPU-miss (slow PCIe link + self-calibration)";
    } else {
        p.reason = "universal concurrent CPU-miss (spill + fast-link self-calibration)";
    }
    return p;
}

void CpuMoeMissPool::configure(const CpuMoeActivationPlan& plan, double link_gbs, double avg_blob_bytes,
                               int batch_slots, int staging_cap, bool discrete_gpu, bool defaults_026,
                               bool k_rule_on, bool force_cpu_on,
                               const CpuMoePolicyThresholds& thr) noexcept {
    dormant_          = plan.dormant;
    cpu_miss_enabled_ = plan.cpu_miss_enabled;
    calib_on_         = !plan.dormant && plan.self_calibrate && link_gbs > 0.0 && avg_blob_bytes > 0.0;
    discrete_         = discrete_gpu;
    defaults_026_     = defaults_026;
    k_rule_on_        = k_rule_on;
    force_cpu_on_     = force_cpu_on;
    batch_slots_      = batch_slots;
    staging_cap_      = std::max(1, staging_cap);
    link_gbs_         = link_gbs;
    blob_bytes_       = avg_blob_bytes;
    cur_pcie_frac_    = clamp01(plan.initial_pcie_frac);
    thr_              = thr;
    mark_ms_          = 0.0;
    mark_jobs_        = 0;
    acc_ms_           = 0.0;
    acc_jobs_         = 0;
    acc_rows_         = 0;
    acc_win_          = 0;
    updates_          = 0;
    follow_           = calib_on_ && thr.dma_rule && thr.n_layers > 0 && discrete_gpu && !defaults_026 &&
                        link_gbs >= strata::kPcieFastLinkMinGbps;
    dma_only_         = false;
    probing_          = false;
    dma_votes_        = 0;
    move_             = 0;
    probe_gap_        = kProbeGapFirst;
    mark_pcie_        = 0;
    acc_pcie_         = 0;
    hybrid_           = cur_pcie_frac_;
    last_tc_          = 0.0;
    last_gbs_         = 0.0;
}

int CpuMoeMissPool::current_pcie_num() const noexcept {
    return std::max(0, std::min(256, (int) (cur_pcie_frac_ * 256.0 + 0.5)));
}

void CpuMoeMissPool::mark(double ms_run, int64_t jobs, int64_t pcie_jobs) noexcept {
    mark_ms_ = ms_run;
    mark_jobs_ = jobs;
    mark_pcie_ = pcie_jobs;
}

void CpuMoeMissPool::force_share(double pcie_frac) noexcept {
    calib_on_ = false;
    follow_ = false;
    cur_pcie_frac_ = clamp01(pcie_frac);
}

void CpuMoeMissPool::clear_reading() noexcept {
    acc_ms_ = 0.0;
    acc_jobs_ = 0;
    acc_pcie_ = 0;
    acc_rows_ = 0;
    acc_win_ = 0;
}

double CpuMoeMissPool::follow_window(double d_ms, int64_t d_jobs, int64_t d_pcie, double cur_frac, int rows,
                                     double* out_tc_us, double* out_cpu_gbs, bool* out_dma_won) noexcept {
    ++acc_win_;
    const auto go = [&](double frac) {
        clear_reading();
        if (out_tc_us != nullptr) *out_tc_us = last_tc_;
        if (out_cpu_gbs != nullptr) *out_cpu_gbs = last_gbs_;
        if (out_dma_won != nullptr) *out_dma_won = dma_only_;
        cur_pcie_frac_ = frac;
        return std::fabs(frac - cur_frac) < 0.025 ? -1.0 : frac;
    };
    if (dma_only_) {   // the pool has no work to time: every probe_gap_ windows, a few at the hybrid share
        if (acc_win_ < probe_gap_) return -1.0;
        dma_only_ = false;
        probing_ = true;
        return go(hybrid_);
    }
    if (d_ms >= 0.0) acc_ms_ += d_ms;
    if (d_jobs > 0) acc_jobs_ += d_jobs;
    if (d_pcie > 0) acc_pcie_ += d_pcie;
    acc_rows_ += std::max(1, rows);
    const bool check = updates_ == 0 || dma_votes_ > 0 || move_ != 0;
    if (acc_win_ < (probing_ ? kProbeWin : check ? kFollowFirstWin : kFollowWin)) return -1.0;
    if (acc_jobs_ < (probing_ ? kProbeJobs : kFollowJobs)) {
        if (probing_ && acc_win_ >= kProbeMaxWin) {   // hardly any misses: nothing to learn, and nothing to lose
            probing_ = false;
            dma_only_ = true;
            return go(1.0);
        }
        if (acc_win_ >= 2000) clear_reading();   // too thin and too old to be one reading
        return -1.0;
    }

    const double tc_us = acc_ms_ * 1000.0 / (double) acc_jobs_;
    if (!(tc_us > 1.0)) { clear_reading(); return -1.0; }
    const double cpu_gbs = blob_bytes_ / (tc_us * 1e-6) / 1e9;
    const double misses = (double) (acc_jobs_ + acc_pcie_) / ((double) acc_win_ * thr_.n_layers);
    const bool narrow = (double) acc_rows_ <= (double) thr_.batch_dma_max_rows * acc_win_;
    const bool first = updates_ == 0;
    ++updates_;
    last_tc_ = tc_us;
    last_gbs_ = cpu_gbs;
    hybrid_ = std::min(thr_.share_ceiling, std::max(thr_.share_floor,
                  strata::pcie_share_for(link_gbs_, cpu_gbs, thr_.share_ceiling, k_rule_on_)));

    if (narrow && !force_cpu_on_ &&
        strata::pcie_dma_only_wins(link_gbs_, cpu_gbs, hybrid_, blob_bytes_, k_rule_on_, misses, staging_cap_)) {
        if (probing_ || ++dma_votes_ >= 2) {
            probe_gap_ = probing_ ? std::min(kProbeGapMax, probe_gap_ * 2) : kProbeGapFirst;
            probing_ = false;
            dma_only_ = true;
            dma_votes_ = 0;
            move_ = 0;
            return go(1.0);
        }
    } else {
        dma_votes_ = probing_ ? 1 : 0;   // the pool looks fast again: stay, but one reading against it goes back
        probing_ = false;
    }

    // The hybrid share: at once from the first reading, later only when two readings in a row want it on the same side.
    const double d = hybrid_ - cur_frac;
    const int side = std::fabs(d) < kFollowMinMove ? 0 : d > 0.0 ? 1 : -1;
    if (first || (side != 0 && side == move_)) {
        move_ = 0;
        return go(hybrid_);
    }
    move_ = side;
    return go(cur_frac);
}

double CpuMoeMissPool::on_window(double ms_run, int64_t jobs, double cur_frac,
                                 double* out_tc_us, double* out_cpu_gbs,
                                 bool* out_dma_won, int active_batch_rows, int64_t pcie_jobs) noexcept {
    if (out_dma_won != nullptr) *out_dma_won = false;
    if (!calib_on_) return -1.0;

    const double d_ms = ms_run - mark_ms_;
    const int64_t d_jobs = jobs - mark_jobs_;
    const int64_t d_pcie = pcie_jobs - mark_pcie_;
    mark(ms_run, jobs, pcie_jobs);
    if (follow_) return follow_window(d_ms, d_jobs, d_pcie, cur_frac, active_batch_rows, out_tc_us, out_cpu_gbs, out_dma_won);
    if (d_ms >= 0.0) acc_ms_ += d_ms;
    if (d_jobs > 0) acc_jobs_ += d_jobs;
    acc_rows_ += std::max(1, active_batch_rows);
    ++acc_win_;

    // Fast initial convergence: 8 windows in batch mode (high misses/window) or 12 in C1; then 36 / 48.
    const int first_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 8 : 12;
    const int later_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 32 : 48;
    const int need_win = (updates_ == 0) ? first_win : later_win;
    if (acc_win_ < need_win) return -1.0;

    // Require enough missed experts to get a clean CPU throughput reading.
    if (acc_jobs_ < 240) {
        if (acc_win_ >= 2000) calib_on_ = false;
        return -1.0;
    }

    const double tc_us = acc_ms_ * 1000.0 / (double) acc_jobs_;
    const double avg_rows = (double) acc_rows_ / (double) std::max(1, acc_win_);
    acc_ms_ = 0.0;
    acc_jobs_ = 0;
    acc_rows_ = 0;
    acc_win_ = 0;
    if (++updates_ >= 3) calib_on_ = false;

    if (!(tc_us > 1.0) || !(blob_bytes_ > 0.0) || !(link_gbs_ > 0.0)) return -1.0;

    // Effective expert-byte throughput of the CPU pool (GB/s of distinct missed expert blobs).
    // In batched windows (C8/C16/C32), each distinct missed expert serves multiple tokens while being
    // read once from RAM, and GPU PCIe staging also copies each distinct blob once -- so both sides
    // amortize blob bytes identically and link_gbs vs cpu_gbs remains directly comparable!
    const double cpu_gbs = blob_bytes_ / (tc_us * 1e-6) / 1e9;
    const double ceiling = (discrete_ && !defaults_026_) ? thr_.share_ceiling : strata::kPcieCeilingShipped;

    // Self-calibration guard for PCIe 3.0/4.0/5.0 links (>= cpu_off_link_gbs, default 10 GB/s):
    // When the host CPU pool is substantially slower than the PCIe link AND the window is narrow enough
    // that PCIe staging absorbs misses without overflowing staging_cap, shift to 100% GPU PCIe DMA so a
    // slow CPU pool never stalls decode (#10761).  On very fast PCIe 4/5 links (>= 20 GB/s) use
    // fast_link_ratio (0.80) because thread-wake latency favors DMA; on 10-20 GB/s links (PCIe 3.0 x16
    // / PCIe 4.0 x8) require link >= 1.50 * cpu_gbs so a competitive CPU pool (e.g. 10-12 GB/s alongside
    // a 12.7 GB/s link, ~23 GB/s combined) still runs hybrid instead of dropping to pure 12.7 GB/s DMA,
    // while genuinely slow CPU pools (e.g. 2.8-6.8 GB/s vs 13.5 GB/s in #10761) still switch to pure DMA.
    // Conversely, under wide batches (C8/C16/C32 where active_batch_rows > batch_dma_max_rows), per-layer
    // misses exceed staging_cap so keeping CPU workers concurrently active ALWAYS adds throughput.
    const bool link_beats_cpu = (link_gbs_ >= 20.0)
        ? (link_gbs_ >= thr_.fast_link_ratio * cpu_gbs && (cpu_gbs < 18.0 || link_gbs_ >= 1.35 * cpu_gbs))
        : (link_gbs_ >= 1.50 * cpu_gbs);
    const bool fast_dma_wins = discrete_ && !defaults_026_ && !force_cpu_on_ &&
                               link_gbs_ >= thr_.cpu_off_link_gbs &&
                               avg_rows <= (double) thr_.batch_dma_max_rows &&
                               link_beats_cpu;

    double next_frac = 0.0;
    if (fast_dma_wins) {
        next_frac = 1.0;
        calib_on_ = false;   // settled on pure DMA; no further CPU misses needed
        if (out_dma_won != nullptr) *out_dma_won = true;
    } else {
        next_frac = strata::pcie_share_for(link_gbs_, cpu_gbs, ceiling, k_rule_on_);
        next_frac = std::min(ceiling, std::max(thr_.share_floor, next_frac));
    }

    if (out_tc_us != nullptr) *out_tc_us = tc_us;
    if (out_cpu_gbs != nullptr) *out_cpu_gbs = cpu_gbs;
    cur_pcie_frac_ = next_frac;
    return std::fabs(next_frac - cur_frac) < 0.025 ? -1.0 : next_frac;
}

}  // namespace strata::core
