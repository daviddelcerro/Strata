// src/core/cpu_moe_pool_test.cpp - Unit tests for universal concurrent CPU-miss MoE policy & calibrator.
#include "strata/core/cpu_moe_pool.hpp"
#include "strata/core/pcie_share_rule.hpp"

#include <cmath>
#include <cstdio>

namespace {

int fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++fails;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

bool near(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

/// Decode windows for a pool of `us` per expert: 40 layers, 185 missed experts of 1.18 MB per window, split as the share says.
struct Feed {
    strata::core::CpuMoeMissPool pool;
    double frac = 0.5, ms = 0.0, tc = 0.0;
    int64_t jobs = 0, pcie = 0;
    int windows = 0, dma_windows = 0, to_dma = 0, probes = 0, moves = 0;

    Feed(bool rule, double link, bool force_cpu = false, bool v026 = false) {
        strata::core::CpuMoeActivationInput in;
        in.pool_frac = 0.225;
        in.link_gbs = link;
        in.cpu_workers = 8;
        strata::core::CpuMoePolicyThresholds thr;
        thr.dma_rule = rule;
        thr.n_layers = 40;
        pool.configure(strata::core::plan_cpu_moe_activation(in), link, 1.18e6, 0, 16, true, v026, true, force_cpu, thr);
    }
    /// One window; returns what on_window returned.
    double step(double us, int rows = 1) {
        const int64_t p = (185 * (int64_t) (frac * 256.0 + 0.5)) >> 8, c = 185 - p;
        pcie += p;
        jobs += c;
        ms += (double) c * us / 1000.0;
        ++windows;
        dma_windows += frac >= 0.999;
        bool won = false;
        const double nf = pool.on_window(ms, jobs, frac, &tc, nullptr, &won, rows, pcie);
        if (nf >= 0.0) {
            ++moves;
            to_dma += won;
            probes += pool.probing();
            frac = nf;
        }
        return nf;
    }
    void run(double us, int n, int rows = 1) { for (int i = 0; i < n; ++i) (void) step(us, rows); }
};

}  // namespace

int main() {
    using namespace strata::core;

    // 1. STRATA_CPU_EXPERTS parser
    {
        auto c0 = parse_cpu_experts_env(nullptr);
        CHECK(c0.mode == CpuExpertsMode::Auto && c0.forced_threads == 0);
        auto c1 = parse_cpu_experts_env("auto");
        CHECK(c1.mode == CpuExpertsMode::Auto);
        auto c2 = parse_cpu_experts_env("AUTO");
        CHECK(c2.mode == CpuExpertsMode::Auto);
        auto c3 = parse_cpu_experts_env("0");
        CHECK(c3.mode == CpuExpertsMode::Off && c3.forced_threads == 0);
        auto c4 = parse_cpu_experts_env("off");
        CHECK(c4.mode == CpuExpertsMode::Off);
        auto c5 = parse_cpu_experts_env("12");
        CHECK(c5.mode == CpuExpertsMode::Fixed && c5.forced_threads == 12);
        auto c6 = parse_cpu_experts_env(" 8 ");
        CHECK(c6.mode == CpuExpertsMode::Fixed && c6.forced_threads == 8);
        auto c7 = parse_cpu_experts_env("bogus");
        CHECK(c7.mode == CpuExpertsMode::Auto);
        CHECK(default_auto_cpu_miss_workers(6) == 0);
        CHECK(default_auto_cpu_miss_workers(16) == 0);
        CHECK(default_auto_cpu_miss_workers(32) == 16);
        CHECK(default_auto_cpu_miss_workers(44) == 16);
    }

    // 2. Zero-overhead dormant mode when 100% resident (pool_frac >= 0.99)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 1.0;
        in.link_gbs = 28.0;
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(p.dormant);
        CHECK(!p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(!p.override_auto_devhits);

        in.pool_frac = 0.992;
        p = plan_cpu_moe_activation(in);
        CHECK(p.dormant);
        CHECK(!p.cpu_miss_enabled);
    }

    // 3. 24-32 GB card spilling (e.g. RTX 5090 / 4090 / 3090 under UD-Q8_K_XL or C8/C32)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;        // PCIe 5.0 x16
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        in.user_device_hits = false;
        in.pcie_capable = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(p.self_calibrate);
        CHECK(p.override_auto_devhits);   // fixes the >16 GiB auto-DEVICE_HITS spill bug
        CHECK(p.initial_pcie_frac >= 0.10 && p.initial_pcie_frac <= 0.95);

        // Explicit user STRATA_VERIFY_DEVICE_HITS=1 must still be respected at C1
        in.user_device_hits = true;
        auto p_user = plan_cpu_moe_activation(in);
        CHECK(!p_user.dormant);
        CHECK(p_user.cpu_miss_enabled);
        CHECK(!p_user.self_calibrate);
        CHECK(!p_user.override_auto_devhits);
        CHECK(near(p_user.initial_pcie_frac, 0.0));
    }

    // 4. Universal C8/C16/C32 batch spill activation (CUDA, HIP R9700, SYCL Arc Pro B70)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.55;
        in.link_gbs = 27.5;
        in.cpu_workers = 12;
        in.batch_slots = 16;
        in.sycl_build = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(p.self_calibrate);
        CHECK(p.initial_pcie_frac >= 0.10 && p.initial_pcie_frac < 0.95);
    }

    // 5. Unpinned / SYCL xe without --stream-experts: 100% concurrent CPU-miss, zero PCIe faults
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.45;
        in.link_gbs = 26.0;
        in.cpu_workers = 16;
        in.pcie_capable = false;
        in.sycl_build = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(near(p.initial_pcie_frac, 0.0));
    }

    // 6. Explicit STRATA_CPU_EXPERTS=0 -> GPU PCIe DMA (1.0)
    {
        CpuMoeActivationInput in;
        in.cfg = parse_cpu_experts_env("0");
        in.pool_frac = 0.30;
        in.link_gbs = 12.0;
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(!p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(p.override_auto_devhits);
        CHECK(near(p.initial_pcie_frac, 1.0));
    }

    // 7. Online self-calibration: fast PCIe 5.0 link + weak CPU at C1 -> DMA copy wins (pcie_frac -> 1.0)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;
        in.cpu_workers = 4;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 52.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        CHECK(pool.calibrating());
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        // 12 windows, 40 misses/win = 480 jobs; 2 MB / 140 us = 14.3 GB/s CPU vs 52 GB/s PCIe 5.0 -> DMA wins!
        for (int w = 1; w <= 12; ++w) {
            nf = pool.on_window(w * 40 * 0.140, w * 40, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(!pool.calibrating());
    }

    // 8. Online self-calibration: SAME fast PCIe 5.0 link + weak CPU under C16 batch -> keeps hybrid CPU+PCIe!
    //    (because 16-slot batch misses exceed staging_cap, concurrent CPU-miss adds throughput!)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;
        in.cpu_workers = 4;
        in.batch_slots = 16;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 52.0, 2.0e6, /*batch_slots=*/16, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        for (int w = 1; w <= 8; ++w) {
            nf = pool.on_window(w * 80 * 0.140, w * 80, pool.current_pcie_frac(), &tc, &rate, &dma_won, 16);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() <= 0.95);
        CHECK(pool.current_pcie_frac() >= 0.50);
    }

    // 9. Online self-calibration: slow PCIe 3.0 link (12 GB/s) + strong CPU (45 GB/s) -> favors CPU-miss!
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.30;
        in.link_gbs = 12.0;
        in.cpu_workers = 12;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 12.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        // 2 MB / 44 us = 45.5 GB/s CPU vs 12 GB/s PCIe -> 12 / (12 + 1.85*45.5) = 0.125 -> 0.15
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 40 * 0.044, w * 40, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() >= 0.10 && pool.current_pcie_frac() <= 0.20);
    }

    // 10. #10761: PCIe 3.0/4.0 link (13.5 GB/s) + slow CPU pool (6.8 GB/s) -> DMA wins (pcie_frac -> 1.0)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.354;
        in.link_gbs = 13.5;
        in.cpu_workers = 8;
        in.hip_build = true;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        const double blob = 6.8e9 * 308e-6;
        pool.configure(plan, 13.5, blob, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        for (int w = 1; w <= 12; ++w) {
            nf = pool.on_window(w * 30 * 0.308, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(!pool.calibrating());
    }

    // 11. PCIe 3.0 link (12.0 GB/s) + faster CPU (14.5 GB/s) -> keeps hybrid CPU+PCIe
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.35;
        in.link_gbs = 12.0;
        in.cpu_workers = 8;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 12.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 30 * 0.138, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() < 1.0);
    }

    // 12. PCIe 4.0 x8 / 3.0 x16 link (12.7 GB/s) + competitive CPU (10.3 GB/s, ratio 1.23 < 1.50)
    //     -> keeps concurrent hybrid CPU+PCIe (~23 GB/s combined) instead of dropping to pure DMA
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.261;
        in.link_gbs = 12.7;
        in.cpu_workers = 10;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        const double blob = 10.3e9 * 115e-6;
        pool.configure(plan, 12.7, blob, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 30 * 0.115, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() >= 0.40 && pool.current_pcie_frac() <= 0.75);
    }

    // ---- STRATA_PCIE_DMA_RULE (CpuMoePolicyThresholds::dma_rule) ----
    // 13. Without the switch: a 26.3 GB/s link stays hybrid at 60 us per expert, leaves the CPU for good at 62, and does so on one slow reading
    {
        Feed a(false, 26.3), b(false, 26.3), c(false, 26.3);
        a.run(60.0, 400);
        CHECK(!a.pool.following() && a.frac < 0.95 && a.to_dma == 0 && !a.pool.calibrating());
        b.run(62.0, 12);
        CHECK(near(b.frac, 1.0) && b.to_dma == 1 && !b.pool.calibrating());
        c.run(63.0, 12);
        c.run(40.0, 5000);
        CHECK(near(c.frac, 1.0) && c.moves == 1);
    }

    // 14. With it: the same readings keep the hybrid share the k rule gives, and the reading at 40 us moves it
    {
        Feed f(true, 26.3);
        CHECK(f.pool.following() && f.pool.calibrating());
        f.run(63.0, 12);
        CHECK(near(f.frac, 0.55) && f.to_dma == 0);
        f.run(40.0, 500);
        CHECK(near(f.frac, strata::pcie_share_for(26.3, 1180.0 / 40.0, 0.95, true)));
        CHECK(f.dma_windows == 0 && f.pool.calibrating());
        Feed g(true, 26.3);
        g.run(62.0, 3000);
        CHECK(g.dma_windows == 0 && g.moves <= 1);
    }

    // 15. The boundary: PCIe alone only when predicted 20 % faster, a threshold in the pool's speed, and more misses per layer lower it
    {
        const auto wins = [](double r, double n) {
            return strata::pcie_dma_only_wins(26.3, r, strata::pcie_share_for(26.3, r, 0.95, true), 1.18e6, true, n, 16);
        };
        CHECK(!wins(19.4, 4.6) && !wins(18.0, 4.6) && !wins(12.0, 4.6));
        CHECK(wins(4.0, 4.6) && wins(2.0, 4.6));
        CHECK(!wins(0.0, 4.6) && !wins(4.0, 0.0));
        double prev = 1e9;
        for (const double n : {1.0, 2.0, 4.6, 8.0}) {
            double last = 0.0;
            for (double r = 0.5; r < 40.0; r += 0.1) if (wins(r, n)) last = r;
            CHECK(last > 2.0 && last <= prev);
            prev = last;
        }
        // the hybrid split's fixed cost is in the sum: with one miss a layer and no share for the link it is all there is on top of the pool
        const double p_any = 1.0 - std::exp(-0.01);
        CHECK(near(strata::pcie_layer_us(26.3, 20.0, 0.0, 1.18e6, true, 0.01, 16) / p_any, 59.0 + strata::kPcieHybridLayerFixedUs, 0.5));
        // more misses than the staging buffer holds: the pool is needed at any share
        CHECK(strata::pcie_layer_us(26.3, 4.0, 1.0, 1.18e6, true, 40.0, 16) > strata::pcie_layer_us(26.3, 4.0, 1.0, 1.18e6, true, 40.0, 64));
    }

    // 16. A really slow pool (400 us per expert) leaves after two readings, is probed at growing gaps, and the probes stay cheap
    {
        Feed f(true, 26.3);
        f.run(400.0, 12);
        CHECK(f.to_dma == 0 && f.frac < 1.0);
        f.run(400.0, 100);
        CHECK(near(f.frac, 1.0) && f.to_dma == 1);
        const int w0 = f.windows, d0 = f.dma_windows;
        f.run(400.0, 20000);
        CHECK(near(f.frac, 1.0) && f.probes >= 6 && f.probes <= 9);
        CHECK((f.windows - w0) - (f.dma_windows - d0) <= 200);   // at most 1 % of the windows
        CHECK(f.pool.calibrating());
        // one slow reading alone does not do it
        Feed g(true, 26.3);
        g.run(400.0, 12);
        g.run(45.0, 2000);
        CHECK(g.to_dma == 0 && g.frac < 0.6);
    }

    // 17. The pool's speed changes during the run: both ways, from PCIe alone too
    {
        Feed f(true, 26.3);
        f.run(70.0, 1000);
        CHECK(near(f.frac, 0.60));
        f.run(35.0, 150);
        CHECK(near(f.frac, strata::pcie_share_for(26.3, 1180.0 / 35.0, 0.95, true)));
        f.run(70.0, 150);
        CHECK(near(f.frac, 0.60) && f.to_dma == 0 && f.moves == 3);
        Feed g(true, 26.3);
        g.run(400.0, 200);
        CHECK(near(g.frac, 1.0));
        g.run(50.0, 600);   // the first probe comes 480 windows after the switch
        CHECK(g.frac < 0.6 && g.to_dma == 1);
        const int d = g.dma_windows;
        g.run(50.0, 5000);
        CHECK(g.dma_windows == d);
    }

    // 18. Links under 20 GB/s, STRATA_CPU_EXPERTS=N, 026 and an unknown layer count: window for window what they are without the switch
    {
        for (const double link : {6.0, 12.7, 13.5, 19.9})
            for (const double us : {25.0, 60.0, 90.0, 115.0, 200.0, 400.0}) {
                Feed on(true, link), off(false, link);
                CHECK(!on.pool.following());
                bool same = true;
                for (int i = 0; i < 600; ++i) {
                    const double u = us * (1.0 + 0.2 * (i % 7 - 3) / 3.0);
                    same = same && on.step(u) == off.step(u) && on.pool.calibrating() == off.pool.calibrating();
                }
                CHECK(same);
            }
        CHECK(!Feed(true, 26.3, false, true).pool.following());
        Feed forced(true, 26.3, true);
        forced.run(400.0, 1000);
        CHECK(forced.pool.following() && forced.dma_windows == 0);   // STRATA_CPU_EXPERTS=N keeps the pool working
        Feed wide(true, 26.3);
        wide.run(400.0, 1000, 16);
        CHECK(wide.dma_windows == 0);
        Feed fixed(true, 26.3);
        fixed.pool.force_share(0.4);
        CHECK(!fixed.pool.following() && !fixed.pool.calibrating() && fixed.step(400.0) < 0.0);
    }

    if (fails == 0) std::printf("cpu_moe_pool_test: ok\n");
    return fails == 0 ? 0 : 1;
}
