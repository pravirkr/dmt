#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "cfdmt_behaviour.hpp"
#include "cfdmt_estimate_cases.hpp"
#include "cfdmt_mask_behaviour.hpp"
#include "test_helpers.hpp"

namespace dmt {

using plans::CohFDMTPlan;

using namespace test::cfdmt; // NOLINT(google-build-using-namespace)

TEST_CASE("CohFDMTPlan geometry and exact coarse grid", "[cfdmt][cpu]") {
    const CohFDMTPlan plan(small_config());
    const auto n_p = plan.get_n_p();
    CHECK(n_p == 4);
    CHECK(plan.get_nchans() == 64);
    CHECK(plan.get_tbin() == Catch::Approx(1.0E-6));
    CHECK(plan.get_tsamp() == Catch::Approx(4.0E-6));
    CHECK(plan.get_lead_in_nsamps() == 0);
    const auto freqs = plan.get_channel_frequencies();
    REQUIRE(freqs.size() == plan.get_nchans());
    for (SizeType c = 0; c < freqs.size(); ++c) {
        CHECK(freqs[c] ==
              Catch::Approx(static_cast<double>(plan.get_f_min()) +
                            ((static_cast<double>(c) + 0.5) *
                             static_cast<double>(plan.get_bw_chan()))));
    }
    REQUIRE(plan.get_ndm_coh() > 1);

    SECTION("coarse windows tile [dm_min, dm_max]") {
        const auto& coh = plan.get_dm_grid_coh();
        const auto step = plan.get_dm_step_coh();
        CHECK(coh.front() - (step / 2) == Catch::Approx(10.0F));
        CHECK(coh.back() + (step / 2) == Catch::Approx(11.0F));
        for (SizeType k = 1; k < coh.size(); ++k) {
            CHECK(coh[k] - coh[k - 1] == Catch::Approx(step));
        }
        // No gaps between consecutive trials' fine rows.
        const auto nfine      = plan.get_ndm_fine();
        const auto& fin       = plan.get_dm_grid_final();
        const float fine_step = fin[1] - fin[0];
        for (SizeType k = 1; k < coh.size(); ++k) {
            CHECK(fin[(k * nfine) - 1] >= fin[k * nfine] - fine_step);
        }
    }

    SECTION("residual intra-channel smearing <= smear_tol in every channel") {
        const double half = plan.get_dm_step_coh() / 2.0;
        double worst      = 0.0;
        for (SizeType c = 0; c < plan.get_nchans(); ++c) {
            const double lo = plan.get_f_min() +
                              (static_cast<double>(c) * plan.get_bw_chan());
            const double smear =
                (disp(half, lo) - disp(half, lo + plan.get_bw_chan())) /
                plan.get_tsamp();
            worst = std::max(worst, smear);
        }
        CHECK(worst <= 1.0 + 1.0E-4);
        CHECK(worst ==
              Catch::Approx(plan.get_intra_channel_smear()).epsilon(1e-3));
        // The grid is as coarse as the criterion allows: one trial fewer
        // would exceed it.
        const double wider = (plan.get_dm_max() - plan.get_dm_min()) /
                             static_cast<double>(plan.get_ndm_coh() - 1) / 2.0;
        const double lo    = plan.get_f_min();
        CHECK((disp(wider, lo) - disp(wider, lo + plan.get_bw_chan())) /
                  plan.get_tsamp() >
              1.0);
    }

    SECTION("block bookkeeping") {
        const auto nov = plan.get_noverlap();
        const auto lc  = plan.get_mbin() - (2 * nov / n_p);
        CHECK(nov % n_p == 0);
        CHECK(plan.get_nbin() == n_p * plan.get_mbin());
        CHECK(plan.get_block_nsamps() ==
              (plan.get_nfft() * lc * n_p) + (2 * nov));
        CHECK(plan.get_stride_nsamps() + plan.get_overlap_nsamps() ==
              plan.get_block_nsamps());
        CHECK(plan.get_stride_nsamps() == plan.get_output_nsamps() * n_p);
        CHECK(plan.get_output_nsamps() % lc == 0);
        CHECK(plan.get_output_nsamps() > 0);
        CHECK(plan.get_msamp() >=
              plan.get_output_nsamps() + plan.get_max_delay());
        CHECK(plan.get_dmt_size() == plan.get_ndm() * plan.get_output_nsamps());
        CHECK(plan.get_input_size() == 4 * plan.get_block_nsamps() * 16);
    }

    SECTION("noise statistics grids") {
        const auto var   = plan.get_effective_variance_grid();
        const auto var16 = plan.get_effective_variance_grid(16);
        const auto cnt   = plan.get_cumulative_count_grid();
        REQUIRE(var.size() == plan.get_ndm());
        // Box means: every channel's box of L samples is weighted by
        // ~1/L (fdmt_box_weights.hpp), so the white-noise floor of a row is
        // sum_c w_c^2 L_c ~ sum_c 1/L_c and its DC gain sum_c w_c L_c ~
        // nchans (within the weights' 1/8 rounding).
        const auto& fplan   = plan.get_fdmt_plan();
        const auto nchans   = plan.get_nchans();
        const auto nfine    = fplan.get_dmt_ndms();
        const auto smearing = fplan.get_smearing_grid_final();
        for (SizeType i = 0; i < var.size(); ++i) {
            double floor = 0.0;
            for (SizeType c = 0; c < nchans; ++c) {
                const auto len = static_cast<SizeType>(std::lround(
                                     smearing[((i % nfine) * nchans) + c])) +
                                 1;
                const double w = test::box_mean_weight(fplan, len);
                floor += w * w * static_cast<double>(len);
            }
            // Positive lag correlation: at least the white-noise floor.
            CHECK(var[i] >= 0.999 * floor);
            CHECK(std::abs(cnt[i] - static_cast<float>(nchans)) <=
                  static_cast<float>(nchans) / 8.0F);
            // Positive lag correlation: more than 16x the w=1 variance.
            CHECK(var16[i] > 16.0F * var[i]);
        }
        const auto r = plan.get_lag_correlation(4);
        CHECK(r[0] == Catch::Approx(1.0));
        CHECK(r[1] > 0.0);
        CHECK(r[1] < 0.01);
    }
}

TEST_CASE("CohFDMTPlan multi-subband grid is ~nsub/2 coarser than the "
          "single-band rule",
          "[cfdmt][cpu]") {
    // GUPPI node: 64 x 2.9296875 MHz at 1.4 GHz, t_p = 10 us, DM 50-60.
    const CohFDMTConfig cfg{.f_center     = 1406.25F,
                            .bw_sub       = 1500.0F / 512.0F,
                            .nsub         = 64,
                            .t_p          = 10.0E-6F,
                            .dm_min       = 0.0F,
                            .dm_max       = 500.0F,
                            .block_nsamps = 0,
                            // The plan only: the grid, whatever its memory.
                            .max_memory_bytes = 0};
    const CohFDMTPlan plan(cfg);
    // Old rule: ceil(delay * tbin / (2 t_p^2)) with the subband tbin.
    const double delay =
        disp(500.0, plan.get_f_min()) - disp(500.0, plan.get_f_max());
    const double old =
        std::ceil(delay * plan.get_tbin() / (2.0 * 1.0E-5 * 1.0E-5));
    INFO("old " << old << " new " << plan.get_ndm_coh());
    CHECK(old / static_cast<double>(plan.get_ndm_coh()) > 64.0 / 4.0);
    CHECK(plan.get_intra_channel_smear() <= 1.0F);
}

TEST_CASE("CohFDMTPlan rejects invalid configurations", "[cfdmt][cpu]") {
    auto bad = small_config();
    bad.nsub = 0;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad        = small_config();
    bad.dm_max = 5.0F;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad              = small_config();
    bad.format.order = "PRIT";
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad              = small_config();
    bad.format.nbits = 16;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad                = small_config();
    bad.subband_groups = {4, 4};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad              = small_config();
    bad.block_nsamps = 1000; // shorter than the dispersion sweep
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad      = small_config();
    bad.nbin = 1001;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad          = small_config();
    bad.f_center = 5.0F;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad                = small_config();
    bad.filter_leakage = 0.0F;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    // Automatic nbin: filter overlap exceeding the 2^20 mbin search cap must
    // throw instead of leaving m_mbin == 0 and dividing by zero.
    CohFDMTConfig huge_overlap;
    huge_overlap.f_center     = 150.0F;
    huge_overlap.bw_sub       = 20.0F;
    huge_overlap.nsub         = 2;
    huge_overlap.t_p          = 5.0E-8F;
    huge_overlap.dm_min       = 2000.0F;
    huge_overlap.dm_max       = 2000.0F;
    huge_overlap.nbin         = 0;
    huge_overlap.block_nsamps = 0;
    CHECK_THROWS_AS(CohFDMTPlan(huge_overlap), std::invalid_argument);
    // One subband of one channel (n_p = 1): a clear CohFDMT error, not the
    // fine FDMT's.
    bad      = small_config();
    bad.nsub = 1;
    bad.t_p  = 1.0E-6F;
    CHECK_THROWS_WITH(CohFDMTPlan(bad),
                      Catch::Matchers::StartsWith("CohFDMT: nsub * n_p = 1"));
    // Products beyond the index type are rejected before any allocation.
    bad          = small_config();
    bad.nsub     = SizeType{1} << 62U;
    bad.bw_sub   = 1.0E-6F; // tbin 1 s
    bad.f_center = 1.0E13F;
    bad.t_p      = 4.0F; // n_p = 4
    CHECK_THROWS_WITH(CohFDMTPlan(bad),
                      Catch::Matchers::ContainsSubstring("overflows"));
    bad              = small_config();
    bad.block_nsamps = SizeType{1} << 61U;
    CHECK_THROWS_WITH(CohFDMTPlan(bad),
                      Catch::Matchers::ContainsSubstring("too large"));
    // Huge manual nbin, 2-bit block spectrum/waterfall byte wrap, wrapped
    // subband_groups sum, float band-edge overflow, and extreme delay/overlap
    // conversions must all reject with std::invalid_argument before allocating.
    bad = CohFDMTConfig{.f_center     = 1400.0F,
                        .bw_sub       = 1.0F,
                        .nsub         = 2,
                        .t_p          = 1.0E-6F,
                        .dm_min       = 0.0F,
                        .dm_max       = 0.0F,
                        .block_nsamps = 0,
                        .nbin         = SizeType{1} << 59U};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad              = CohFDMTConfig{.f_center     = 400.0F,
                                     .bw_sub       = 1.0F,
                                     .nsub         = 4,
                                     .t_p          = 1.0E-6F,
                                     .dm_min       = 10.0F,
                                     .dm_max       = 10.0F,
                                     .block_nsamps = SizeType{1} << 58U};
    bad.format.nbits = 2;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad                = small_config();
    bad.nsub           = 2;
    bad.subband_groups = {2, SizeType{1} << 63U, SizeType{1} << 63U};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad          = small_config();
    bad.f_center = 3.0E38F;
    bad.bw_sub   = 2.0E38F;
    bad.nsub     = 1;
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad = CohFDMTConfig{.f_center  = 100.0F,
                        .bw_sub    = 10.0F,
                        .nsub      = 2,
                        .t_p       = 1.0E-6F,
                        .dm_min    = 0.0F,
                        .dm_max    = 1000.0F,
                        .smear_tol = 1.0E-20F};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad = CohFDMTConfig{.f_center = 100.0001F,
                        .bw_sub   = 100.0F,
                        .nsub     = 2,
                        .t_p      = 1.0E-8F,
                        .dm_min   = 1000.0F,
                        .dm_max   = 1000.0F};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
    bad = CohFDMTConfig{.f_center = 100.001F,
                        .bw_sub   = 100.0F,
                        .nsub     = 2,
                        .t_p      = 1.0E-8F,
                        .dm_min   = 2224.0F,
                        .dm_max   = 2224.0F,
                        .nbin     = 256};
    CHECK_THROWS_AS(CohFDMTPlan(bad), std::invalid_argument);
}

TEST_CASE("CohFDMTPlan summary names the block for 80% valid output",
          "[cfdmt][cpu]") {
    const CohFDMTPlan auto_plan(small_config());
    CHECK(auto_plan.summary().find("Note:") == std::string::npos);
    // The shortest legal block: one FFT block of valid output.
    const auto n_p = auto_plan.get_n_p();
    const auto l =
        (auto_plan.get_mbin() - (2 * (auto_plan.get_noverlap() / n_p))) * n_p;
    auto cfg         = small_config();
    cfg.block_nsamps = auto_plan.get_overlap_nsamps() + l;
    const CohFDMTPlan short_plan(cfg);
    REQUIRE(2 * short_plan.get_stride_nsamps() < short_plan.get_block_nsamps());
    const auto text = short_plan.summary();
    CAPTURE(text);
    const auto at = text.find("Note: only ");
    REQUIRE(at != std::string::npos);
    // The block it names gives 80% valid output.
    const auto key = text.find("block_nsamps=", at);
    REQUIRE(key != std::string::npos);
    cfg.block_nsamps = std::stoull(text.substr(key + 13));
    const CohFDMTPlan p80(cfg);
    CHECK(5 * p80.get_stride_nsamps() >= 4 * p80.get_block_nsamps());
    CHECK(p80.summary().find("Note:") == std::string::npos);
}

DMT_BACKEND_TEST("CohFDMT recovers an injected dispersed impulse",
                 "[cfdmt][long]",
                 check_impulse_recovery)

DMT_BACKEND_TEST("CohFDMT fractional-delay ramp keeps sub-sample impulses",
                 "[cfdmt][long]",
                 check_phase_ramp)

DMT_BACKEND_TEST("CohFDMT execute_tail searches a zero-padded last block",
                 "[cfdmt][long]",
                 [](const Exec& exec) {
                     check_tail(exec);
                     check_tail_statistics(exec);
                     check_tail_skewed(exec);
                 })

DMT_BACKEND_TEST("CohFDMT complex float input equals int8 input",
                 "[cfdmt]",
                 check_complex_float_input)

DMT_BACKEND_TEST(
    "CohFDMT impulse response does not depend on position in the block",
    "[cfdmt][long]",
    check_position_independence)

DMT_BACKEND_TEST("CohFDMT skipback blocks tile one long block",
                 "[cfdmt][long]",
                 check_skipback_tiling)

DMT_BACKEND_TEST("CohFDMT normalised noise matches the variance grid",
                 "[cfdmt][long]",
                 check_noise_statistics)

DMT_BACKEND_TEST(
    "CohFDMT output is independent of layout, encoding and grouping",
    "[cfdmt][long]",
    check_layout_independence)

DMT_BACKEND_TEST("CohFDMT reads descending and lower-sideband subbands",
                 "[cfdmt][long]",
                 check_sideband_and_order)

DMT_BACKEND_TEST("CohFDMT 4-bit input and dt_step recover the pulse",
                 "[cfdmt]",
                 check_4bit_dt_step)

DMT_BACKEND_TEST("CohFDMT execute validates buffers",
                 "[cfdmt]",
                 check_validation)

DMT_BACKEND_TEST("CohFDMT trimmed filter margin matches a 1e-6 margin",
                 "[cfdmt][long]",
                 check_filter_leakage)

DMT_BACKEND_TEST("CohFDMT n_p = 1 with a 1026-point channel FFT",
                 "[cfdmt]",
                 check_np1_odd_fft_length)

DMT_BACKEND_TEST("CohFDMT single DM (dm_min == dm_max)",
                 "[cfdmt]",
                 check_single_dm)

DMT_BACKEND_TEST("CohFDMT 2-bit input recovers the pulse",
                 "[cfdmt]",
                 check_2bit)

DMT_BACKEND_TEST("CohFDMT smear_tol sets the coarse grid",
                 "[cfdmt]",
                 check_smear_tol)

DMT_BACKEND_TEST("CohFDMT skewed input matches unskewed input",
                 "[cfdmt][long]",
                 [](const Exec& exec) {
                     for (const float dm_min : {0.0F, 10.0F}) {
                         check_skewed_equivalence(exec, 1, false, dm_min);
                     }
                     check_skewed_equivalence(exec, 2, true, 10.0F);
                 })

DMT_BACKEND_TEST("CohFDMT skewed input recovers a pulse at DM 500",
                 "[cfdmt][long]",
                 check_skewed_high_dm)

DMT_BACKEND_TEST("CohFDMT useful-fraction floor and memory budget",
                 "[cfdmt]",
                 check_useful_floor_and_budget)

TEST_CASE("CohFDMTPlan skewed 820 MHz search fits in 1.1 GiB of spectrum",
          "[cfdmt][cpu]") {
    // The GBT 820 MHz live band: 96 subbands at 801.46 MHz, DM 500-520.
    for (const float n_p : {64.0F, 32.0F}) {
        CAPTURE(n_p);
        const CohFDMTConfig cfg{.f_center     = 801.46484375F,
                                .bw_sub       = 2.9296875F,
                                .nsub         = 96,
                                .t_p          = n_p / 2.9296875E6F,
                                .dm_min       = 500.0F,
                                .dm_max       = 520.0F,
                                .skewed_input = true,
                                .format = BasebandFormat{.order = "FTPRI"}};
        const CohFDMTPlan plan(cfg);
        CHECK(plan.get_n_p() == static_cast<SizeType>(n_p));
        CHECK(plan.get_memory_estimate().spectrum <=
              static_cast<SizeType>(1.1 * static_cast<double>(1ULL << 30U)));
        CHECK(static_cast<double>(plan.get_stride_nsamps()) >=
              0.25 * static_cast<double>(plan.get_block_nsamps()));
        const auto& off = plan.get_subband_read_offsets();
        REQUIRE(off.size() == 96);
        CHECK(off.back() == 0);
        CHECK(std::ranges::is_sorted(off, std::ranges::greater{}));
    }
}

TEST_CASE("CohFDMTPlan prefers mbin 4096 only when the block stays useful",
          "[cfdmt][cpu]") {
    // The GBT 820 MHz live band, skewed, DM (520 - dDM)-520.
    const auto config = [](float n_p, float ddm, SizeType budget) {
        return CohFDMTConfig{.f_center         = 801.46484375F,
                             .bw_sub           = 2.9296875F,
                             .nsub             = 96,
                             .t_p              = n_p / 2.9296875E6F,
                             .dm_min           = 520.0F - ddm,
                             .dm_max           = 520.0F,
                             .skewed_input     = true,
                             .max_memory_bytes = budget,
                             .format = BasebandFormat{.order = "FTPRI"}};
    };
    const auto useful = [](const CohFDMTPlan& plan) {
        return static_cast<double>(plan.get_stride_nsamps()) /
               static_cast<double>(plan.get_block_nsamps());
    };
    SECTION("n_p 16 and 12 at dDM 5 take the fused length") {
        for (const float n_p : {16.0F, 12.0F}) {
            CAPTURE(n_p);
            const CohFDMTPlan plan(config(n_p, 5.0F, 0));
            CHECK(plan.get_mbin() == 4096);
            CHECK(useful(plan) >= 0.25);
        }
    }
    SECTION("every ladder plan clears the floor") {
        for (const float ddm : {20.0F, 5.0F, 2.0F}) {
            for (const float n_p :
                 {64.0F, 32.0F, 28.0F, 24.0F, 16.0F, 12.0F, 8.0F, 6.0F}) {
                CAPTURE(ddm, n_p);
                const CohFDMTPlan plan(config(n_p, ddm, 0));
                CHECK(useful(plan) >= 0.25);
            }
        }
    }
    SECTION("a budget the 4096 block misses keeps the longer FFT") {
        // n_p 8, dDM 20: the 4096 plan reaches the floor only with a longer
        // block, which needs more memory than the 8192 plan. Between the
        // two the preference yields to the plan without it.
        const CohFDMTPlan fused(config(8.0F, 20.0F, 0));
        REQUIRE(fused.get_mbin() == 4096);
        auto long_cfg = config(8.0F, 20.0F, 0);
        long_cfg.nbin = 8 * 8192;
        const CohFDMTPlan longer(long_cfg);
        const SizeType need_fused = fused.get_memory_estimate().total();
        const SizeType need_long  = longer.get_memory_estimate().total();
        REQUIRE(need_long < need_fused);
        const SizeType budget = (need_long + need_fused) / 2;
        const CohFDMTPlan plan(config(8.0F, 20.0F, budget));
        CHECK(plan.get_mbin() == 8192);
        CHECK(plan.get_block_nsamps() == longer.get_block_nsamps());
        CHECK(useful(plan) >= 0.25);
        CHECK(plan.get_memory_estimate().total() <= budget);
    }
}

TEST_CASE("CohFDMTPlan get_dm resolves adjacent rows at DM 520",
          "[cfdmt][cpu]") {
    // 100 x 4 MHz at 700-1100 MHz, n_p 1: fine rows 1e-5 pc/cc apart, below
    // float resolution at DM 520 (6e-5).
    const CohFDMTConfig cfg{.f_center     = 900.0F,
                            .bw_sub       = 4.0F,
                            .nsub         = 100,
                            .t_p          = 0.25E-6F,
                            .dm_min       = 519.99F,
                            .dm_max       = 520.0F,
                            .skewed_input = true,
                            // The plan only: the grid, whatever its memory.
                            .max_memory_bytes = 0,
                            .format = BasebandFormat{.order = "FTPRI"}};
    const CohFDMTPlan plan(cfg);
    REQUIRE(plan.get_n_p() == 1);
    const auto nfine    = plan.get_ndm_fine();
    const auto& grid    = plan.get_dm_grid_final();
    SizeType float_ties = 0;
    for (SizeType k = 0; k < plan.get_ndm_coh(); ++k) {
        for (SizeType r = 0; r < nfine; ++r) {
            const double dm = plan.get_dm(k, r);
            CHECK(std::abs(dm - grid[(k * nfine) + r]) <= 1.0E-4);
            if (r + 1 < nfine) {
                CHECK(plan.get_dm(k, r + 1) > dm);
                float_ties +=
                    grid[(k * nfine) + r + 1] <= grid[(k * nfine) + r] ? 1 : 0;
            }
        }
    }
    CHECK(float_ties > 0); // the float grid alone cannot tell them apart
    CHECK_THROWS_AS(plan.get_dm(plan.get_ndm_coh(), 0), std::out_of_range);
    CHECK_THROWS_AS(plan.get_dm(0, nfine), std::out_of_range);
}

TEST_CASE("CohFDMTPlan owns every DM once across coarse seams",
          "[cfdmt][cpu]") {
    auto skewed         = small_config();
    skewed.skewed_input = true;
    for (const auto& base : {small_config(), skewed}) {
        for (const SizeType dt_step : {1, 2, 4}) {
            auto cfg    = base;
            cfg.dt_step = dt_step;
            CAPTURE(cfg.skewed_input, dt_step);
            const CohFDMTPlan plan(cfg);
            const auto ncoh  = plan.get_ndm_coh();
            const auto nfine = plan.get_ndm_fine();
            const auto& own  = plan.get_row_owned();
            REQUIRE(ncoh >= 3);
            REQUIRE(own.size() == plan.get_ndm());
            const double dm_min = cfg.dm_min;
            const double dm_max = cfg.dm_max;
            const double step   = (dm_max - dm_min) / static_cast<double>(ncoh);
            const double fine   = plan.get_dm(0, 1) - plan.get_dm(0, 0);
            const double tol    = 1.0E-9 * dm_max;
            std::vector<double> owned;
            for (SizeType k = 0; k < ncoh; ++k) {
                SizeType n = 0;
                for (SizeType r = 0; r < nfine; ++r) {
                    if (own[(k * nfine) + r] == 0) {
                        continue;
                    }
                    ++n;
                    const double dm = plan.get_dm(k, r);
                    const double lo = dm_min + (static_cast<double>(k) * step);
                    // In its own cell (ties to the lower trial).
                    CHECK(dm >= lo - tol);
                    CHECK(dm <= lo + step + tol);
                    owned.push_back(dm);
                }
                CHECK(n > 0);
            }
            // Strictly increasing over the grid order: no DM owned twice.
            for (SizeType i = 1; i < owned.size(); ++i) {
                CHECK(owned[i] > owned[i - 1]);
            }
            // No hole: every row inside [dm_min, dm_max) has an owned row
            // within one fine step; the owned rows reach both ends.
            CHECK(owned.front() <= dm_min + fine + tol);
            CHECK(owned.back() >= dm_max - fine - tol);
            for (SizeType k = 0; k < ncoh; ++k) {
                for (SizeType r = 0; r < nfine; ++r) {
                    const double dm = plan.get_dm(k, r);
                    if (dm < dm_min || dm >= dm_max) {
                        continue;
                    }
                    const auto it = std::ranges::lower_bound(owned, dm);
                    double near   = std::numeric_limits<double>::max();
                    if (it != owned.end()) {
                        near = *it - dm;
                    }
                    if (it != owned.begin()) {
                        near = std::min(near, dm - *std::prev(it));
                    }
                    CHECK(near <= fine + tol);
                }
            }
        }
    }
}

TEST_CASE("CohFDMTPlan keeps the variance grids it computed", "[cfdmt][cpu]") {
    const CohFDMTPlan plan(small_config());
    const auto nchans = plan.get_nchans();
    std::vector<uint8_t> all(nchans, 1);
    std::vector<uint8_t> half(nchans, 1);
    std::fill_n(half.begin(), nchans / 2, 0);
    std::vector<uint8_t> half7 = half; // nonzero = live, as for live masks
    std::ranges::replace(half7, uint8_t{1}, uint8_t{7});
    const auto g1 = plan.get_effective_variance_grid(4);
    CHECK(plan.get_effective_variance_grid(4) == g1);
    CHECK(plan.get_effective_variance_grid(4, all) == g1);
    const auto gh = plan.get_effective_variance_grid(4, half);
    CHECK(gh != g1);
    CHECK(plan.get_effective_variance_grid(4, half7) == gh);
    CHECK(plan.get_effective_variance_grid(4) == g1);
    // A copy computes the same grids from an empty cache.
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    const CohFDMTPlan copy(plan);
    CHECK(copy.get_effective_variance_grid(4, half) == gh);
    CHECK(copy.get_effective_variance_grid(1) ==
          plan.get_effective_variance_grid(1));
}

TEST_CASE("CohFDMTPlan masked variance grid equals a direct sum",
          "[cfdmt][cpu]") {
    const CohFDMTPlan plan(small_config());
    const auto& fplan   = plan.get_fdmt_plan();
    const auto nchans   = plan.get_nchans();
    const auto nfine    = fplan.get_dmt_ndms();
    const auto smearing = fplan.get_smearing_grid_final();

    // Direct sum over live channels of wt(s)^2 sum_{j,k} h_j h_k r[|j - k|],
    // h = box of s samples (box smearing) convolved with the boxcar of w.
    const auto direct = [&](SizeType w, const std::vector<uint8_t>& live) {
        SizeType s_max = 1;
        for (const float sm : smearing) {
            s_max = std::max(s_max, static_cast<SizeType>(std::lround(sm)) + 1);
        }
        const auto r = plan.get_lag_correlation(s_max + w);
        std::vector<double> wt(s_max + 1, 0.0);
        for (SizeType len = 1; len <= s_max; ++len) {
            wt[len] = test::box_mean_weight(fplan, len);
        }
        std::vector<double> fine(nfine, 0.0);
        for (SizeType i = 0; i < nfine; ++i) {
            for (SizeType c = 0; c < nchans; ++c) {
                if (!live.empty() && live[c] == 0) {
                    continue;
                }
                const auto s = static_cast<SizeType>(
                                   std::lround(smearing[(i * nchans) + c])) +
                               1;
                std::vector<double> h(s + w - 1, 0.0);
                for (SizeType a = 0; a < s; ++a) {
                    for (SizeType b = 0; b < w; ++b) {
                        h[a + b] += 1.0;
                    }
                }
                double v = 0.0;
                for (SizeType j = 0; j < h.size(); ++j) {
                    for (SizeType k = 0; k < h.size(); ++k) {
                        v += h[j] * h[k] * r[j > k ? j - k : k - j];
                    }
                }
                fine[i] += wt[s] * wt[s] * v;
            }
        }
        return fine;
    };

    std::vector<uint8_t> random(nchans);
    std::mt19937 gen(20261202);
    std::bernoulli_distribution keep(0.7);
    for (auto& m : random) {
        m = keep(gen) ? 1 : 0;
    }
    std::vector<uint8_t> alternating(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        alternating[c] = static_cast<uint8_t>(c % 2);
    }
    std::vector<uint8_t> single(nchans, 0);
    single[nchans / 3]                              = 1;
    const std::array<std::vector<uint8_t>, 4> masks = {
        std::vector<uint8_t>{}, random, alternating, single};

    for (const SizeType w : {SizeType{1}, SizeType{4}, SizeType{16}}) {
        CAPTURE(w);
        // A, B, C, D, then A and B again: cached and recomputed grids.
        for (const SizeType m : {0, 1, 2, 3, 0, 1}) {
            CAPTURE(m);
            const auto want = direct(w, masks[m]);
            const auto got  = plan.get_effective_variance_grid(w, masks[m]);
            REQUIRE(got.size() == plan.get_ndm());
            double worst = 0.0;
            for (SizeType i = 0; i < got.size(); ++i) {
                const double ref = want[i % nfine];
                worst = std::max(worst,
                                 std::abs(static_cast<double>(got[i]) - ref) /
                                     std::max(ref, 1.0E-30));
            }
            CAPTURE(worst);
            CHECK(worst <= 1.0E-6);
        }
    }
}

DMT_BACKEND_TEST(
    "CohFDMT noise with a quarter of the channels killed matches the live grid",
    "[cfdmt][mask][long]",
    check_kill_quarter)

DMT_BACKEND_TEST("CohFDMT equalises unequal polarisations",
                 "[cfdmt][mask][long]",
                 check_pol_equalisation)

DMT_BACKEND_TEST("CohFDMT dead channels and an all-zero block",
                 "[cfdmt][mask][long]",
                 check_dead_channels)

DMT_BACKEND_TEST("CohFDMT per-call mask equals the constructor mask",
                 "[cfdmt][mask]",
                 check_call_mask_matches_ctor)

DMT_BACKEND_TEST("CohFDMT correlated polarisations keep unit variance",
                 "[cfdmt][mask][long]",
                 check_correlated_pols)

DMT_BACKEND_TEST("CohFDMT notch removes a tone and keeps the noise model",
                 "[cfdmt][mask][long]",
                 check_notch)

DMT_BACKEND_TEST(
    "CohFDMT notch is the same under lower sideband and descending order",
    "[cfdmt][mask][long]",
    check_notch_sideband_and_order)

DMT_BACKEND_TEST("CohFDMT block statistics count the raw samples",
                 "[cfdmt][mask]",
                 check_block_stats_counts)

TEST_CASE("CohFDMT estimate_memory equals the constructed instance (cpu)",
          "[cfdmt][cpu][budget]") {
    cfdmt_estimate::check_all(Exec::cpu());
    cfdmt_estimate::check_impossible_cpu();
}

DMT_BACKEND_TEST(
    "CohFDMT notch sliver auto-kill, remove_dc, stats and estimate_plan",
    "[cfdmt][mask]",
    [](const Exec& exec) {
        check_notch_sliver_autokill(exec);
        check_remove_dc(exec);
        check_pre_execute_stats_and_validation(exec);
        check_estimate_plan_and_tsamp(exec);
    })

TEST_CASE("simulate_baseband conserves fluence for Gaussian widths > 0",
          "[cfdmt][cpu][simulate]") {
    constexpr float kFCenter = 1400.0F;
    constexpr float kBwSub   = 4.0F;
    constexpr SizeType kNsub = 2;
    constexpr SizeType kN    = 16384;
    for (const double width : {0.0, 10.0E-6, 50.0E-6}) {
        const double target_fluence = 1234.5;
        const utils::BasebandPulse p{.dm        = 10.0,
                                     .t_arrival = 2.0E-3,
                                     .fluence   = target_fluence,
                                     .width     = width};
        const auto v = utils::simulate_baseband(kFCenter, kBwSub, kNsub, kN,
                                                std::span(&p, 1), 0.0F, 1, 1);
        for (SizeType pol = 0; pol < 2; ++pol) {
            for (SizeType s = 0; s < kNsub; ++s) {
                double energy          = 0.0;
                const ComplexType* row = v.data() + (((pol * kNsub) + s) * kN);
                for (SizeType t = 0; t < kN; ++t) {
                    energy += static_cast<double>(std::norm(row[t]));
                }
                CAPTURE(width, pol, s, energy);
                CHECK(energy == Catch::Approx(target_fluence).epsilon(1.0E-4));
            }
        }
        // Pol 0 and pol 1 are bit-identical when noise_sigma == 0.
        CHECK(std::equal(v.begin(),
                         v.begin() + static_cast<std::ptrdiff_t>(kNsub * kN),
                         v.begin() + static_cast<std::ptrdiff_t>(kNsub * kN)));
    }
}

} // namespace dmt
