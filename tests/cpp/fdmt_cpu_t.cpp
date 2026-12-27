#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/utils/simulate.hpp"

#include "lib/internal/fdmt_history.hpp"

#include "test_helpers.hpp"
#include "test_random.hpp"

namespace dmt {

using algorithms::FDMT;

TEST_CASE("FDMT", "[fdmt_cpu][cpu]") {
    const float f_min   = 1000.0F;
    const float f_max   = 1500.0F;
    const size_t nchans = 500;
    const size_t nsamps = 1024;
    const float tsamp   = 0.001F;
    const size_t dt_max = 512;
    const size_t dt_min = 0;

    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min);

    SECTION("subband inspection at remaining_levels = 2 and 1") {
        std::vector<float> waterfall(nchans * nsamps, 1.0F);
        std::vector<float> dmt(fdmt.get_plan().get_buffer_size(), 0.0F);
        fdmt.reset(waterfall, dmt);
        CHECK(fdmt.current_level() == 0);
        CHECK(fdmt.total_levels() == fdmt.get_plan().get_niters() + 1);
        CHECK(fdmt.remaining_levels() == fdmt.total_levels() - 1);
        CHECK_FALSE(fdmt.is_finished());

        // 4 children
        fdmt.advance_until_remaining(2);
        CHECK(fdmt.remaining_levels() == 2);
        CHECK(fdmt.num_subbands() == 4);
        for (size_t s = 0; s < 4; ++s) {
            auto sub = fdmt.view_subband(s);
            CHECK(sub.subband_idx == s);
            CHECK(sub.data.size() == sub.ndt * sub.nsamps);
        }
        CHECK_THROWS_AS(fdmt.view_subband(4), std::out_of_range);
        CHECK_THROWS_AS(fdmt.view_subband_data(4), std::out_of_range);

        // 2 children
        fdmt.advance_until_remaining(1);
        CHECK(fdmt.remaining_levels() == 1);
        CHECK(fdmt.num_subbands() == 2);

        auto sub0 = fdmt.view_subband(0);
        auto sub1 = fdmt.view_subband(1);

        CHECK(sub0.subband_idx == 0);
        CHECK(sub1.subband_idx == 1);
        CHECK(sub0.ndt > 0);
        CHECK(sub1.ndt > 0);
        CHECK(sub0.nsamps > 0);
        CHECK(sub0.f_start == Catch::Approx(f_min));
        CHECK(sub1.f_end == Catch::Approx(f_max));
        CHECK(sub0.f_end == Catch::Approx(sub1.f_start));
        CHECK(sub0.data.size() == sub0.ndt * sub0.nsamps);
        CHECK(sub1.data.size() == sub1.ndt * sub1.nsamps);
        CHECK(!sub0.dt_grid.empty());
        CHECK(!sub1.dt_grid.empty());

        // view_subband_data gives identical slice
        auto sub0_data = fdmt.view_subband_data(0);
        CHECK(sub0_data.data() == sub0.data.data());
        CHECK(sub0_data.size() == sub0.data.size());

        // view_level_data covers all subbands at this level
        auto level_data = fdmt.view_level_data();
        CHECK(level_data.size() == sub0.data.size() + sub1.data.size());

        // Finalize to root
        fdmt.finalize();
        CHECK_FALSE(fdmt.is_finished()); // reset after finalize
        CHECK(dmt[0] == Catch::Approx(static_cast<float>(nchans)));
    }

    SECTION("stepper lifecycle and error handling") {
        std::vector<float> waterfall(nchans * nsamps, 1.0F);
        std::vector<float> dmt(fdmt.get_plan().get_buffer_size(), 0.0F);

        // Calling advance or view before reset should throw
        CHECK_THROWS_AS(fdmt.advance(), std::logic_error);
        CHECK_THROWS_AS(fdmt.advance_until_remaining(1), std::logic_error);
        CHECK_THROWS_AS(fdmt.view_level_data(), std::logic_error);
        CHECK_THROWS_AS(fdmt.view_subband(0), std::logic_error);
        CHECK_THROWS_AS(fdmt.view_subband_data(0), std::logic_error);
        CHECK_THROWS_AS(fdmt.num_subbands(), std::logic_error);
        CHECK_THROWS_AS(fdmt.finalize(), std::logic_error);

        // Invalid buffer sizes should throw invalid_argument
        std::vector<float> bad_wf(10, 1.0F);
        std::vector<float> bad_dmt(10, 0.0F);
        CHECK_THROWS_AS(fdmt.reset(bad_wf, dmt), std::invalid_argument);
        CHECK_THROWS_AS(fdmt.reset(waterfall, bad_dmt), std::invalid_argument);

        fdmt.reset(waterfall, dmt);
        // Advancing more than remaining levels stops cleanly at root
        fdmt.advance(100);
        CHECK(fdmt.is_finished());
        CHECK(fdmt.remaining_levels() == 0);

        REQUIRE_NOTHROW(fdmt.finalize());
    }
}

TEST_CASE("FDMT modes and smearing matrix", "[fdmt_cpu][cpu]") {
    const float f_min   = 1000.0F;
    const float f_max   = 1500.0F;
    const float tsamp   = 0.001F;
    const size_t dt_min = 0;

    struct Config {
        size_t nchans;
        size_t nsamps;
        size_t dt_max;
    };
    // 13, 63 and 500 channels give odd divisions (the copy path).
    const std::vector<Config> configs = {
        {64, 256, 32}, {13, 256, 32}, {63, 256, 32}, {500, 1024, 512}};
    const std::vector<std::string> modes = {"full", "roll", "valid"};

    for (const auto& [nchans, nsamps, dt_max] : configs) {
        for (const auto& mode : modes) {
            for (const bool smearing : {true, false}) {
                DYNAMIC_SECTION("nchans: " << nchans << ", Mode: " << mode
                                           << ", Smearing: " << smearing) {
                    FDMT fdmt_sync(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                                   dt_min, 1, smearing, mode);
                    const auto& plan = fdmt_sync.get_plan();

                    if (mode == "full") {
                        CHECK(plan.get_dmt_nsamps() == nsamps + dt_max);
                    } else {
                        CHECK(plan.get_dmt_nsamps() == nsamps);
                    }

                    std::vector<float> waterfall(nchans * nsamps);
                    for (size_t i = 0; i < waterfall.size(); ++i) {
                        waterfall[i] = static_cast<float>((i % 13) + 1);
                    }

                    // Synchronous execution
                    std::vector<float> dmt_sync(plan.get_buffer_size(), 0.0F);
                    fdmt_sync.execute(waterfall, dmt_sync);

                    // Verify output has non-zero values
                    const auto dmt_size = plan.get_dmt_size();
                    const auto dmt_view = test::prefix(dmt_sync, dmt_size);
                    const float sum_sync =
                        std::accumulate(dmt_view.begin(), dmt_view.end(), 0.0F);
                    CHECK(sum_sync > 0.0F);

                    // Stepper execution, level by level, with a fresh instance
                    // (matching cold-start state). The output starts dirty to
                    // catch padding leaks.
                    FDMT fdmt_stepped(f_min, f_max, nchans, nsamps, tsamp,
                                      dt_max, dt_min, 1, smearing, mode);
                    std::vector<float> dmt_stepped(plan.get_buffer_size(),
                                                   999.0F);
                    fdmt_stepped.reset(waterfall, dmt_stepped);
                    while (!fdmt_stepped.is_finished()) {
                        fdmt_stepped.advance(1);
                    }
                    CHECK(fdmt_stepped.remaining_levels() == 0);
                    fdmt_stepped.finalize();
                    test::require_exact(dmt_stepped, dmt_sync, dmt_size);

                    // The second block is bit-exact too.
                    std::vector<float> dmt_sync2(plan.get_buffer_size(), 0.0F);
                    fdmt_sync.execute(waterfall, dmt_sync2);

                    std::vector<float> dmt_stepped2(plan.get_buffer_size(),
                                                    -888.0F);
                    fdmt_stepped.reset(waterfall, dmt_stepped2);
                    fdmt_stepped.advance_until_remaining(0);
                    CHECK(fdmt_stepped.is_finished());
                    fdmt_stepped.finalize();
                    test::require_exact(dmt_stepped2, dmt_sync2, dmt_size);

                    // The stepper on an instance that has executed blocks: a
                    // cold stream again after reset_history().
                    fdmt_sync.reset_history();
                    std::ranges::fill(dmt_stepped, -42.0F);
                    fdmt_sync.reset(waterfall, dmt_stepped);
                    fdmt_sync.finalize();
                    test::require_exact(dmt_stepped, dmt_sync, dmt_size);
                }
            }
        }
    }
}

TEST_CASE("FDMT sparse grids give the dense rows", "[fdmt_cpu][cpu]") {
    const float f_min   = 1000.0F;
    const float f_max   = 1500.0F;
    const size_t nchans = 64;
    const size_t nsamps = 256;
    const float tsamp   = 0.001F;

    std::vector<float> waterfall(nchans * nsamps);
    for (size_t i = 0; i < waterfall.size(); ++i) {
        waterfall[i] = static_cast<float>((i % 29) + 1);
    }
    const auto check = [&](FDMT sparse, const std::vector<IndexType>& dts) {
        FDMT dense(f_min, f_max, nchans, nsamps, tsamp, dts.back(), 0, 1, false,
                   "full");
        std::vector<float> dmt_dense(dense.get_plan().get_buffer_size(), 0.0F);
        dense.execute(waterfall, dmt_dense);
        std::vector<float> dmt_sparse(sparse.get_plan().get_buffer_size(),
                                      0.0F);
        sparse.execute(waterfall, dmt_sparse);

        const auto nout = dense.get_plan().get_dmt_nsamps();
        REQUIRE(sparse.get_plan().get_dmt_nsamps() == nout);
        REQUIRE(sparse.get_plan().get_dt_grid_final() == dts);
        const auto& dense_dts = dense.get_plan().get_dt_grid_final();
        for (size_t i = 0; i < dts.size(); ++i) {
            CAPTURE(dts[i]);
            const auto it = std::ranges::find(dense_dts, dts[i]);
            REQUIRE(it != dense_dts.end());
            const auto row = static_cast<size_t>(it - dense_dts.begin());
            REQUIRE(std::ranges::equal(
                std::span(dmt_sparse).subspan(i * nout, nout),
                std::span(dmt_dense).subspan(row * nout, nout)));
        }
    };
    SECTION("dt_min = 16, dt_step = 4") {
        check(
            FDMT(f_min, f_max, nchans, nsamps, tsamp, 64, 16, 4, false, "full"),
            {16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64});
    }
    SECTION("dt_min = 20, dt_step = 4, dt_max = 100") {
        check(FDMT(f_min, f_max, nchans, nsamps, tsamp, 100, 20, 4, false,
                   "full"),
              {20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
               64, 68, 72, 76, 80, 84, 88, 92, 96, 100});
    }
    SECTION("custom dt_grid") {
        const std::vector<IndexType> dts = {12, 23, 37, 49, 64};
        check(FDMT(f_min, f_max, nchans, nsamps, tsamp, dts, false, "full"),
              dts);
    }
}

TEST_CASE("FDMT physical FRB detection test", "[fdmt_cpu][cpu]") {
    const float f_min          = 1000.0F;
    const float f_max          = 1500.0F;
    const SizeType nchans      = 64;
    const SizeType nsamps      = 512;
    const float tsamp          = 0.001F;
    const SizeType injected_dt = 40;
    const float pulse_toa      = 200.0F;

    // Generate pure dispersed FRB
    const auto [waterfall, nsamps_dispersed] = utils::generate_pure_frb(
        nchans, nsamps, f_min, f_max, injected_dt, pulse_toa, 10.0F);
    REQUIRE(nsamps_dispersed > 0);

    // Dedisperse using custom grid containing injected_dt and other off-target
    // trials
    const std::vector<IndexType> target_dts = {10, 25, 40, 55, 70};
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, target_dts, false, "full");

    std::vector<float> dmt(fdmt.get_plan().get_buffer_size(), 0.0F);
    fdmt.execute(waterfall, dmt);

    const auto dmt_nsamps = fdmt.get_plan().get_dmt_nsamps();

    // Find row index for injected_dt = 40
    size_t row_idx_40 = 0;
    for (size_t i = 0; i < target_dts.size(); ++i) {
        if (target_dts[i] == injected_dt) {
            row_idx_40 = i;
            break;
        }
    }

    const float* row_40 = dmt.data() + (row_idx_40 * dmt_nsamps);

    // Find peak sample in row 40
    float max_val    = 0.0F;
    size_t peak_samp = 0;
    for (size_t t = 0; t < dmt_nsamps; ++t) {
        if (row_40[t] > max_val) {
            max_val   = row_40[t];
            peak_samp = t;
        }
    }

    // The peak should align closely with pulse_toa
    const auto expected_toa_samp = static_cast<size_t>(pulse_toa);
    CHECK(peak_samp >= expected_toa_samp - 1);
    CHECK(peak_samp <= expected_toa_samp + 1);

    // Also verify that peak value at correct dt is significantly higher than
    // off-pulse delays
    for (size_t i = 0; i < target_dts.size(); ++i) {
        if (i == row_idx_40) {
            continue;
        }
        const float* off_row = dmt.data() + (i * dmt_nsamps);
        float off_max        = 0.0F;
        for (size_t t = 0; t < dmt_nsamps; ++t) {
            off_max = std::max(off_max, off_row[t]);
        }
        CHECK(max_val > off_max);
    }
}

TEST_CASE("FDMT negative and symmetric dispersion", "[fdmt_cpu][cpu]") {
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 64;
    const SizeType nsamps  = 512;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;

    SECTION("Symmetric range execution and variance queries") {
        FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1, false,
                  "full");

        CHECK(fdmt.get_plan().get_dt_min() == -32);
        CHECK(fdmt.get_plan().get_dt_max() == 32);
        CHECK(fdmt.get_effective_variance(0, 1) ==
              Catch::Approx(static_cast<float>(nchans)));

        const auto var_grid = fdmt.get_effective_variance_grid(2);
        REQUIRE(var_grid.size() == 65);
        for (const auto v : var_grid) {
            CHECK(v == Catch::Approx(static_cast<float>(nchans * 2)));
        }

        std::vector<float> waterfall(nchans * nsamps, 1.0F);
        std::vector<float> dmt(fdmt.get_plan().get_buffer_size(), 0.0F);
        REQUIRE_NOTHROW(fdmt.execute(waterfall, dmt));

        const auto dmt_nsamps = fdmt.get_plan().get_dmt_nsamps();
        const auto& dt_grid   = fdmt.get_plan().get_dt_grid_final();

        // Check symmetry on constant input:
        // For interior sample t = 200 (well within valid region [|dt_max|,
        // nsamps - 1]), both +dt and -dt should sum exactly nchans * 1.0F
        // = 64.0F.
        for (size_t i = 0; i < dt_grid.size() / 2; ++i) {
            const size_t opp_i   = dt_grid.size() - 1 - i;
            const float* row_neg = dmt.data() + (i * dmt_nsamps);
            const float* row_pos = dmt.data() + (opp_i * dmt_nsamps);
            CHECK(row_neg[200] == Catch::Approx(static_cast<float>(nchans)));
            CHECK(row_pos[200] == Catch::Approx(static_cast<float>(nchans)));
        }
    }

    SECTION("Negative DM pulse recovery") {
        FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1, false,
                  "full");

        std::vector<float> waterfall(nchans * nsamps, 0.0F);
        const IndexType target_dt = -16;
        const size_t t0           = 100;

        const float df          = (f_max - f_min) / static_cast<float>(nchans);
        const double f_min_inv2 = 1.0 / (static_cast<double>(f_min) * f_min);
        const double f_max_inv2 = 1.0 / (static_cast<double>(f_max) * f_max);

        for (size_t c = 0; c < nchans; ++c) {
            const double fc =
                static_cast<double>(f_min) +
                ((static_cast<double>(c) + 0.5) * static_cast<double>(df));
            const double fc_inv2 = 1.0 / (fc * fc);
            const auto tau       = static_cast<IndexType>(
                std::round(static_cast<double>(target_dt) *
                           (fc_inv2 - f_max_inv2) / (f_min_inv2 - f_max_inv2)));
            const auto t = static_cast<IndexType>(t0) + tau;
            if (t >= 0 && std::cmp_less(t, nsamps)) {
                waterfall[(c * nsamps) + static_cast<size_t>(t)] += 10.0F;
            }
        }

        std::vector<float> dmt(fdmt.get_plan().get_buffer_size(), 0.0F);
        fdmt.execute(waterfall, dmt);

        const auto dmt_nsamps = fdmt.get_plan().get_dmt_nsamps();
        const auto& dt_grid   = fdmt.get_plan().get_dt_grid_final();

        // Find global peak across entire DMT
        float max_val     = 0.0F;
        IndexType peak_dt = 0;
        size_t peak_samp  = 0;

        for (size_t d = 0; d < dt_grid.size(); ++d) {
            const float* row = dmt.data() + (d * dmt_nsamps);
            for (size_t t = 0; t < dmt_nsamps; ++t) {
                if (row[t] > max_val) {
                    max_val   = row[t];
                    peak_dt   = dt_grid[d];
                    peak_samp = t;
                }
            }
        }

        CHECK(std::abs(peak_dt - target_dt) <= 1);
        CHECK(peak_samp >= t0 - 1);
        CHECK(peak_samp <= t0 + 1);
    }
}

TEST_CASE("FDMT purely negative dt range", "[fdmt_cpu][cpu]") {
    // A range with no zero or positive trial.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 64;
    const SizeType nsamps  = 256;
    const float tsamp      = 0.001F;
    const IndexType dt_max = -10;
    const IndexType dt_min = -50;

    // use_box_smearing=false so a constant-1 waterfall sums to exactly
    // nchans regardless of trial dt (with smearing on, each row's value
    // depends on that trial's per-channel smearing width, which varies
    // continuously with dt -- not the point of this test).
    FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1, false);
    const auto& plan = fdmt.get_plan();
    CHECK(plan.get_dt_min() == -50);
    CHECK(plan.get_dt_max() == -10);
    const auto& dt_grid = plan.get_dt_grid_final();
    REQUIRE(dt_grid.size() == 41);
    CHECK(dt_grid.front() == -50);
    CHECK(dt_grid.back() == -10);
    for (const auto dt : dt_grid) {
        CHECK(dt <= 0);
    }

    std::vector<float> waterfall(nchans * nsamps, 1.0F);
    std::vector<float> dmt(plan.get_buffer_size(), 0.0F);
    REQUIRE_NOTHROW(fdmt.execute(waterfall, dmt));
    const auto dmt_nsamps = plan.get_dmt_nsamps();
    for (size_t d = 0; d < dt_grid.size(); ++d) {
        CHECK(dmt[(d * dmt_nsamps) + 200] ==
              Catch::Approx(static_cast<float>(nchans)));
    }
}

TEST_CASE("FDMT use_box_smearing=false with coarse channelization",
          "[fdmt_cpu][cpu]") {
    // With few channels a channel's own band spans several level-0 rows;
    // without box smearing each row must be shifted by its own |dt|.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nsamps  = 256;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 16;

    for (const SizeType nchans : {2U, 3U, 4U, 5U, 7U}) {
        DYNAMIC_SECTION("nchans=" << nchans) {
            FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, 0, 1, false);
            const auto& plan = fdmt.get_plan();
            const auto ndms  = plan.get_dmt_ndms();
            REQUIRE(ndms > 1);
            const SizeType target_idx = ndms / 2;
            const SizeType toffset    = 150;

            std::vector<float> waterfall(nchans * nsamps, 0.0F);
            algorithms::add_frb_track(waterfall, plan, target_idx, 1.0F,
                                      static_cast<IndexType>(toffset), 1);
            std::vector<float> dmt(plan.get_buffer_size(), 0.0F);
            fdmt.execute(waterfall, dmt);

            const auto dmt_nsamps = plan.get_dmt_nsamps();
            const auto value      = dmt[(target_idx * dmt_nsamps) + toffset];
            CHECK(value == Catch::Approx(static_cast<float>(nchans)));
        }
    }
}

TEST_CASE("FDMT add_frb_track / trace_dm exact recovery", "[fdmt_cpu][cpu]") {
    // For every injected channel, add_frb_track places a unit impulse at
    // exactly the sample trace_dm computes; running FDMT on that waterfall
    // must reproduce exactly the sum of the channels' level-0 weights (all
    // channels combining constructively, no partial/rounding loss) at
    // (dm_idx, toffset): nchans without box smearing, sum_c w(L_c) 2^-b with.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nsamps  = 512;
    const float tsamp      = 0.001F;
    const SizeType toffset = 150;

    struct Config {
        SizeType nchans;
        IndexType dt_max;
        IndexType dt_min;
        IndexType target_dt;
    };
    const std::vector<Config> configs = {
        {2, 16, 0, 1},    {8, 16, 0, 4},      {64, 32, 0, 10},
        {65, 32, 0, 10},  {64, 32, -32, -16}, {64, 32, -32, 16},
        {64, 32, -32, 0}, {64, 32, -32, -32}, {64, 32, -32, 32},
    };

    for (const auto& cfg : configs) {
        for (const bool use_box_smearing : {false, true}) {
            DYNAMIC_SECTION("nchans=" << cfg.nchans << " dt=" << cfg.target_dt
                                      << " smear=" << use_box_smearing) {
                FDMT fdmt(f_min, f_max, cfg.nchans, nsamps, tsamp, cfg.dt_max,
                          cfg.dt_min, 1, use_box_smearing);
                const auto& plan    = fdmt.get_plan();
                const auto& dt_grid = plan.get_dt_grid_final();
                const auto it =
                    std::find(dt_grid.begin(), dt_grid.end(), cfg.target_dt);
                REQUIRE(it != dt_grid.end());
                const auto dm_idx =
                    static_cast<SizeType>(std::distance(dt_grid.begin(), it));

                std::vector<float> waterfall(cfg.nchans * nsamps, 0.0F);
                algorithms::add_frb_track(waterfall, plan, dm_idx, 1.0F,
                                          static_cast<IndexType>(toffset), 1);
                std::vector<float> dmt(plan.get_buffer_size(), 0.0F);
                fdmt.execute(waterfall, dmt);

                const auto dmt_nsamps = plan.get_dmt_nsamps();
                const auto value      = dmt[(dm_idx * dmt_nsamps) + toffset];
                CHECK(value == Catch::Approx(test::frb_track_gain(
                                   plan, dm_idx, use_box_smearing)));
            }
        }
    }
}

namespace {
// Streams `waterfall` (nchans x block_size*n_blocks) through `fdmt` in
// consecutive non-overlapping blocks, writing results into `streamed`
// (ndms x block_size*n_blocks). With `step`, each block runs through the
// stepper, stopping two levels before the root to inspect the four subbands.
void stream_blocks(FDMT& fdmt,
                   std::span<const float> waterfall,
                   SizeType nchans,
                   SizeType block_size,
                   SizeType n_blocks,
                   std::vector<float>& streamed,
                   bool step = false) {
    const auto& plan       = fdmt.get_plan();
    const auto ndms        = plan.get_dmt_ndms();
    const auto total_nsamp = block_size * n_blocks;
    streamed.assign(ndms * total_nsamp, 0.0F);
    std::vector<float> block(nchans * block_size);
    std::vector<float> dmt_block(plan.get_buffer_size(), 0.0F);
    for (SizeType b = 0; b < n_blocks; ++b) {
        for (SizeType c = 0; c < nchans; ++c) {
            std::copy_n(waterfall.data() + (c * total_nsamp) + (b * block_size),
                        block_size, block.data() + (c * block_size));
        }
        if (step) {
            fdmt.reset(block, dmt_block);
            fdmt.advance_until_remaining(2);
            REQUIRE(fdmt.num_subbands() == 4);
            for (SizeType s = 0; s < 4; ++s) {
                const auto sub = fdmt.view_subband(s);
                CHECK(sub.data.size() == sub.ndt * sub.nsamps);
            }
            fdmt.finalize();
        } else {
            fdmt.execute(block, dmt_block);
        }
        for (SizeType d = 0; d < ndms; ++d) {
            std::copy_n(dmt_block.data() + (d * block_size), block_size,
                        streamed.data() + (d * total_nsamp) + (b * block_size));
        }
    }
}
} // namespace

TEST_CASE("FDMT valid-mode streaming matches one full-mode call",
          "[fdmt_cpu][cpu]") {
    // Past the warm-up (t >= |dt|max) the streamed blocks equal one
    // mode="full" call on the whole input: the history carries the trailing
    // samples of level 0 and of every tree merge across the blocks.
    const float f_min = 1000.0F;
    const float f_max = 1500.0F;
    const float tsamp = 0.001F;

    struct Config {
        SizeType nchans;
        IndexType dt_max;
        IndexType dt_min;
        SizeType block_size;
        SizeType n_blocks;
        bool use_box_smearing;
        bool step = false;
    };
    const std::vector<Config> configs = {
        {32, 32, 0, 128, 5, false},
        {32, 32, -32, 128, 5, false},
        {32, 16, -32, 128, 5, false},
        // block_size < dt_max: the history FIFO spans several blocks.
        // n_blocks leaves samples beyond the warm-up to check.
        {32, 32, 0, 4, 40, false},
        {32, 32, -32, 4, 40, false},
        {32, 32, -32, 17, 10, false},
        // Box smearing and tree history combined
        {32, 32, 0, 256, 2, true},
        {32, 32, -32, 128, 5, true},
        {13, 32, -32, 128, 8, true},  // odd nchans: copies need no history
        {63, 32, -32, 100, 10, true}, // odd nchans, non-round block size
        {32, 32, -32, 128, 20, true}, // long chain: no slow drift
        {32, 32, -32, 40, 15, true},  // many small blocks
        {32, 32, -32, 4, 40, true},   // block_size << dt_max
        {32, 32, -32, 8, 30, true},   // block_size << dt_max
        {32, 32, -32, 17, 20, true},  // block_size just below dt_max
        {32, 32, -32, 31, 20, true},  // block_size == dt_max - 1
        {32, 32, -32, 33, 20, true},  // block_size == dt_max + 1
        {13, 32, -32, 3, 25, true},   // odd nchans, block_size << dt_max
        // 13 blocks before every history window holds only real samples
        {24, 100, -100, 8, 40, true},
        // Stepper: stopping before the root keeps the history intact.
        {32, 32, -32, 128, 6, true, true},
    };

    for (const auto& cfg : configs) {
        DYNAMIC_SECTION("nchans=" << cfg.nchans << " dt=[" << cfg.dt_min << ","
                                  << cfg.dt_max
                                  << "] block_size=" << cfg.block_size
                                  << " n_blocks=" << cfg.n_blocks
                                  << " smear=" << cfg.use_box_smearing
                                  << " step=" << cfg.step) {
            const auto total_nsamp = cfg.block_size * cfg.n_blocks;
            std::vector<float> waterfall(cfg.nchans * total_nsamp);
            for (size_t i = 0; i < waterfall.size(); ++i) {
                waterfall[i] = static_cast<float>((i % 23) + 1);
            }

            FDMT fdmt_full(f_min, f_max, cfg.nchans, total_nsamp, tsamp,
                           cfg.dt_max, cfg.dt_min, 1, cfg.use_box_smearing,
                           "full");
            std::vector<float> dmt_full(fdmt_full.get_plan().get_buffer_size(),
                                        0.0F);
            fdmt_full.execute(waterfall, dmt_full);
            const auto full_nsamps = fdmt_full.get_plan().get_dmt_nsamps();

            FDMT fdmt_valid(f_min, f_max, cfg.nchans, cfg.block_size, tsamp,
                            cfg.dt_max, cfg.dt_min, 1, cfg.use_box_smearing,
                            "valid");
            const auto ndms = fdmt_valid.get_plan().get_dmt_ndms();
            REQUIRE(ndms == fdmt_full.get_plan().get_dmt_ndms());
            std::vector<float> streamed;
            stream_blocks(fdmt_valid, waterfall, cfg.nchans, cfg.block_size,
                          cfg.n_blocks, streamed, cfg.step);

            // Without box smearing every sum is an exact integer.
            const double margin   = cfg.use_box_smearing ? 1e-3 : 0.0;
            const auto abs_dt_max = static_cast<SizeType>(
                std::max(std::abs(cfg.dt_min), std::abs(cfg.dt_max)));
            REQUIRE(abs_dt_max < total_nsamp);
            for (SizeType d = 0; d < ndms; ++d) {
                for (SizeType t = abs_dt_max; t < total_nsamp; ++t) {
                    CHECK(streamed[(d * total_nsamp) + t] ==
                          Catch::Approx(dmt_full[(d * full_nsamps) + t])
                              .margin(margin));
                }
            }
        }
    }
}

TEST_CASE("FDMT plain-tree history header identifies the configuration",
          "[fdmt_cpu][cpu][history]") {
    const SizeType nchans = 32;
    const SizeType block  = 96;
    const auto make       = [&](bool smearing, SizeType nbeams = 1) {
        return FDMT(test::kFMin, test::kFMax, nchans, block, test::kTsamp, 48,
                    -8, 1, smearing, "valid", Exec::cpu(1), nbeams);
    };
    uint64_t seed       = 5;
    const auto block_of = [&]() {
        return dmt::test_random::uniform_int<float>(nchans * block, seed++, 0,
                                                    7);
    };
    const auto wf0   = block_of();
    const auto wf1   = block_of();
    FDMT a           = make(true);
    const auto& plan = a.get_plan();
    std::vector<float> out(plan.get_dmt_size());
    std::vector<float> want(plan.get_dmt_size());
    REQUIRE(a.history_state_size() == algorithms::detail::kFDMTHistHeader +
                                          plan.get_history_size() +
                                          plan.get_tree_history_size());
    a.execute(wf0, out);
    std::vector<float> hist(a.history_state_size());
    a.save_history(hist);
    // Magic "TR", version 1, the stream position (one block) in words 6-9.
    CHECK(hist[0] ==
          static_cast<float>(algorithms::detail::kFDMTTreeHistMagic));
    CHECK(hist[1] == 1.0F);
    CHECK(hist[6] == static_cast<float>(block));
    CHECK(hist[7] == 0.0F);
    CHECK(std::all_of(hist.begin() + 10, hist.begin() + 16,
                      [](float v) { return v == 0.0F; }));
    a.execute(wf1, want);

    SECTION("the same configuration resumes the stream") {
        const bool smearing = GENERATE(true, false);
        CAPTURE(smearing);
        FDMT first = make(smearing);
        std::vector<float> cold(first.history_state_size());
        std::vector<float> saved(first.history_state_size());
        std::vector<float> want0(plan.get_dmt_size());
        first.save_history(cold);
        first.execute(wf0, want0);
        first.save_history(saved);
        first.execute(wf1, want);
        // Into a new engine, then into the same one after it has run other
        // blocks: a load replaces everything, back to a cold start too.
        FDMT b = make(smearing);
        for (int pass = 0; pass < 2; ++pass) {
            CAPTURE(pass);
            b.load_history(saved);
            b.execute(wf1, out);
            test::require_exact(out, want);
            // The position carries across the load.
            std::vector<float> again(b.history_state_size());
            b.save_history(again);
            CHECK(again[6] == static_cast<float>(2 * block));
            b.load_history(cold);
            b.execute(wf0, out);
            test::require_exact(out, want0);
        }
    }
    SECTION("a wrong buffer throws and leaves the stream as it was") {
        FDMT b = make(true);
        b.load_history(hist);
        const auto throws = [&](std::vector<float> bad, const char* what) {
            INFO(what);
            REQUIRE_THROWS_WITH(b.load_history(bad),
                                Catch::Matchers::ContainsSubstring(what));
        };
        // Box smearing scales every saved value: same size, other layout.
        FDMT other = make(false);
        REQUIRE(other.history_state_size() == hist.size());
        std::vector<float> other_hist(hist.size());
        other.save_history(other_hist);
        throws(other_hist, "different configuration");
        auto bad = hist;
        bad[3] += 1.0F; // the layout hash
        throws(bad, "different configuration");
        throws(std::vector<float>(hist.size(), 0.0F), "reset_history()");
        bad    = hist;
        bad[0] = 0.5F;
        throws(bad, "not an FDMT history");
        bad = hist;
        test::set_float_bits(bad[6], 0x7FC00000U); // quiet NaN
        throws(bad, "not an FDMT history");
        bad = hist;
        test::set_float_bits(bad[6], 0x7F800000U); // +infinity
        throws(bad, "not an FDMT history");
        bad    = hist;
        bad[0] = static_cast<float>(algorithms::detail::kFDMTSkewHistMagic);
        throws(bad, "skewed-window path");
        bad    = hist;
        bad[1] = 2.0F;
        throws(bad, "version 2");
        // A buffer without the header (the dmt < 0.8 layout).
        throws(std::vector<float>(hist.begin() + 16, hist.end()),
               "before dmt 0.8");
        FDMT two = make(true, 2);
        REQUIRE_THROWS_AS(two.load_history(hist), std::invalid_argument);
        // Nothing was replaced: b continues the loaded stream.
        b.execute(wf1, out);
        test::require_exact(out, want);
    }
}

TEST_CASE("FDMT plain-tree history hash follows the tree layout only",
          "[fdmt_cpu][cpu][history]") {
    using algorithms::detail::fdmt_tree_history_hash;
    const plans::FDMTPlan p(test::kFMin, test::kFMax, 64, 256, test::kTsamp, 64,
                            0, 1, "valid");
    const plans::FDMTPlan same(test::kFMin, test::kFMax, 64, 1024, test::kTsamp,
                               64, 0, 1, "valid");
    const plans::FDMTPlan grid(test::kFMin, test::kFMax, 64, 256, test::kTsamp,
                               64, 8, 1, "valid");
    const plans::FDMTPlan step(test::kFMin, test::kFMax, 64, 256, test::kTsamp,
                               64, 0, 2, "valid");
    const auto h = fdmt_tree_history_hash(p, 1, true);
    // The block length does not change the saved layout.
    CHECK(fdmt_tree_history_hash(same, 1, true) == h);
    CHECK(fdmt_tree_history_hash(p, 2, true) != h);
    CHECK(fdmt_tree_history_hash(p, 1, false) != h);
    CHECK(fdmt_tree_history_hash(grid, 1, true) != h);
    CHECK(fdmt_tree_history_hash(step, 1, true) != h);
}

TEST_CASE("FDMT reset_history() actually resets streaming state",
          "[fdmt_cpu][cpu]") {
    // reset_history() must make the *next* block behave exactly like a
    // brand-new instance's first block, not merely be callable.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 32;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;

    // 8 < dt_max: the history is still filling at the reset.
    for (const SizeType nsamps : {128, 8}) {
        DYNAMIC_SECTION("nsamps=" << nsamps) {
            std::vector<float> block1(nchans * nsamps);
            std::vector<float> block2(nchans * nsamps);
            for (size_t i = 0; i < block1.size(); ++i) {
                block1[i] = static_cast<float>((i % 17) + 1);
                block2[i] = static_cast<float>((i % 13) + 1);
            }

            FDMT fdmt(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, 1,
                      true, "valid");
            const auto buffer_size = fdmt.get_plan().get_buffer_size();
            std::vector<float> dmt1(buffer_size, 0.0F);
            std::vector<float> dmt2_with_history(buffer_size, 0.0F);
            fdmt.execute(block1, dmt1);
            fdmt.execute(block2, dmt2_with_history);

            fdmt.reset_history();
            std::vector<float> dmt2_after_reset(buffer_size, 0.0F);
            fdmt.execute(block2, dmt2_after_reset);

            FDMT fdmt_fresh(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                            1, true, "valid");
            std::vector<float> dmt2_fresh(buffer_size, 0.0F);
            fdmt_fresh.execute(block2, dmt2_fresh);

            const auto dmt_size = fdmt.get_plan().get_dmt_size();
            test::require_approx(dmt2_after_reset, dmt2_fresh, dmt_size);
            CHECK_FALSE(std::equal(dmt2_with_history.begin(),
                                   dmt2_with_history.begin() +
                                       static_cast<std::ptrdiff_t>(dmt_size),
                                   dmt2_after_reset.begin()));
        }
    }
}

TEST_CASE("FDMT add_frb_track recovery across a valid-mode block boundary",
          "[fdmt_cpu][cpu]") {
    // A dispersed pulse that straddles a block boundary is recovered at full
    // amplitude, for both signs of dt and at the |dt| extremes.
    const float f_min      = 1000.0F;
    const float f_max      = 1500.0F;
    const SizeType nchans  = 64;
    const float tsamp      = 0.001F;
    const IndexType dt_max = 32;
    const IndexType dt_min = -32;

    // The toffsets lie within [dt_max, block * n_blocks - 1 - dt_max]: the
    // per-channel shift (up to +-dt_max) never leaves the waterfall.
    struct Config {
        SizeType block_size;
        SizeType n_blocks;
        std::vector<SizeType> toffsets;
    };
    const std::vector<Config> configs = {
        {128, 4, {123, 128, 133, 253}},
        // block_size < dt_max: the sweep spans up to 4 blocks.
        {8, 20, {40, 45, 80, 120}},
    };
    for (const auto& [block_size, n_blocks, toffsets] : configs) {
        const auto total_nsamp = block_size * n_blocks;
        plans::FDMTPlan plan(f_min, f_max, nchans, total_nsamp, tsamp, dt_max,
                             dt_min);
        const auto& dt_grid = plan.get_dt_grid_final();
        for (const IndexType target_dt : {16, -16, 0, 32, -32}) {
            for (const auto toffset : toffsets) {
                DYNAMIC_SECTION("block_size=" << block_size
                                              << " dt=" << target_dt
                                              << " toffset=" << toffset) {
                    const auto it = std::ranges::find(dt_grid, target_dt);
                    REQUIRE(it != dt_grid.end());
                    const auto dm_idx = static_cast<SizeType>(
                        std::distance(dt_grid.begin(), it));

                    std::vector<float> waterfall(nchans * total_nsamp, 0.0F);
                    algorithms::add_frb_track(waterfall, plan, dm_idx, 1.0F,
                                              static_cast<IndexType>(toffset),
                                              1);

                    FDMT fdmt_valid(f_min, f_max, nchans, block_size, tsamp,
                                    dt_max, dt_min, 1, false, "valid");
                    std::vector<float> streamed;
                    stream_blocks(fdmt_valid, waterfall, nchans, block_size,
                                  n_blocks, streamed);

                    const auto value =
                        streamed[(dm_idx * total_nsamp) + toffset];
                    CHECK(value == Catch::Approx(static_cast<float>(nchans)));
                }
            }
        }
    }
}

TEST_CASE("FDMT valid-mode stepper must finish a block before the next",
          "[fdmt_cpu][cpu]") {
    const SizeType nchans = 32;
    const SizeType nsamps = 128;
    std::vector<float> block(nchans * nsamps, 1.0F);
    for (const std::string_view mode : {"valid", "full", "roll"}) {
        FDMT fdmt(1000.0F, 1500.0F, nchans, nsamps, 0.001F, 32, 0, 1, true,
                  mode);
        std::vector<float> dmt(fdmt.get_plan().get_buffer_size());
        fdmt.reset(block, dmt);
        fdmt.advance_until_remaining(2);
        if (mode == "valid") {
            // Silently starting the next block would lose the upper levels'
            // cross-block history.
            CHECK_THROWS_AS(fdmt.reset(block, dmt), std::logic_error);
            CHECK_THROWS_AS(fdmt.execute(block, dmt), std::logic_error);
            fdmt.reset_history(); // abandons the block and the stream
            CHECK_FALSE(fdmt.is_finished());
        }
        // No history in full/roll: a new block may replace an unfinished one.
        CHECK_NOTHROW(fdmt.reset(block, dmt));
        fdmt.finalize();
        CHECK_NOTHROW(fdmt.execute(block, dmt));
        CHECK_NOTHROW(fdmt.reset(block, dmt));
    }
}

TEST_CASE("FDMT rejects incompatible configurations", "[fdmt_cpu][cpu]") {
    SECTION("nbeams == 0") {
        CHECK_THROWS_AS(FDMT(1000.0F, 1500.0F, 32, 128, 0.001F, 32, 0, 1, true,
                             "valid", Exec::cpu(1), /*nbeams=*/0),
                        std::invalid_argument);
    }
    SECTION("negative frequency band") {
        CHECK_THROWS_AS(FDMT(-1500.0F, -1000.0F, 32, 128, 0.001F, 32),
                        std::invalid_argument);
    }
    SECTION("non-finite sample time") {
        float tsamp = 0.0F;
        test::set_float_bits(tsamp, 0x7FC00000U); // quiet NaN
        CHECK_THROWS_AS(FDMT(1000.0F, 1500.0F, 32, 128, tsamp, 32),
                        std::invalid_argument);
    }
    SECTION("level-0 box width >= 2^29 samples") {
        CHECK_THROWS_AS(plans::FDMTPlan(100.0F, 1.0E7F, 2, 16, 1.0E-3F,
                                        std::vector<IndexType>{600000000},
                                        "valid"),
                        std::invalid_argument);
        CHECK_THROWS_AS(plans::FDMTPlan(100.0F, 1.0E7F, 2, 16, 1.0E-3F,
                                        std::vector<IndexType>{0, 600000000},
                                        "valid"),
                        std::invalid_argument);
    }
}

TEST_CASE("FDMT nbeams>1 matches one single-beam engine per beam",
          "[fdmt_cpu][cpu]") {
    // Each beam of a multi-beam engine must equal a single-beam engine fed
    // with that beam alone, block after block: beams share no state and no
    // history.
    const float f_min = 1000.0F;
    const float f_max = 1500.0F;
    const float tsamp = 0.001F;

    struct Config {
        std::string_view mode;
        SizeType nchans;
        IndexType dt_max; // dt_min = -dt_max
        SizeType nbeams;
        SizeType block_size;
        SizeType n_blocks;
    };
    const std::vector<Config> configs = {
        {"valid", 16, 40, 3, 8, 15}, // block_size < dt_max: multi-block FIFO
        {"valid", 32, 32, 4, 200, 1},
        {"full", 32, 32, 4, 200, 1},
    };
    for (const auto& cfg : configs) {
        DYNAMIC_SECTION("mode=" << cfg.mode << " block=" << cfg.block_size) {
            FDMT multi(f_min, f_max, cfg.nchans, cfg.block_size, tsamp,
                       cfg.dt_max, -cfg.dt_max, 1, true, cfg.mode, Exec::cpu(1),
                       cfg.nbeams);
            CHECK(multi.get_nbeams() == cfg.nbeams);
            std::vector<FDMT> singles;
            for (SizeType b = 0; b < cfg.nbeams; ++b) {
                singles.emplace_back(f_min, f_max, cfg.nchans, cfg.block_size,
                                     tsamp, cfg.dt_max, -cfg.dt_max, 1, true,
                                     cfg.mode);
                CHECK(singles.back().get_nbeams() == 1); // the default
            }

            // Input and output beams are one block and dmt_size apart.
            const auto beam_size = cfg.nchans * cfg.block_size;
            const auto dmt_size  = multi.get_plan().get_dmt_size();
            for (SizeType blk = 0; blk < cfg.n_blocks; ++blk) {
                std::vector<float> wf_multi(cfg.nbeams * beam_size);
                for (size_t i = 0; i < wf_multi.size(); ++i) {
                    const auto beam = i / beam_size;
                    wf_multi[i]     = static_cast<float>(
                        (((i % beam_size) + (beam * 7) + (blk * 11)) % 29) + 1);
                }
                std::vector<float> dmt_multi(cfg.nbeams * dmt_size, 0.0F);
                multi.execute(wf_multi, dmt_multi);

                for (SizeType b = 0; b < cfg.nbeams; ++b) {
                    CAPTURE(blk, b);
                    std::vector<float> dmt_single(dmt_size, 0.0F);
                    singles[b].execute(std::span<const float>(wf_multi).subspan(
                                           b * beam_size, beam_size),
                                       dmt_single);
                    REQUIRE(std::ranges::equal(
                        std::span(dmt_multi).subspan(b * dmt_size, dmt_size),
                        dmt_single));
                }
            }
        }
    }
}

TEST_CASE("FDMT subband noise grids are the plan's with its smearing",
          "[fdmt_cpu][cpu]") {
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 12, 64, 0.001F, 20, 0, 1,
                               "valid", 1);
    const auto niters = plan.get_niters();
    const auto& pc    = plan.get_container();
    for (const bool smear : {true, false}) {
        CAPTURE(smear);
        const FDMT eng(plan, smear, Exec::cpu());
        CHECK(eng.get_subband_variance_grid(niters, 0, 3) ==
              eng.get_effective_variance_grid(3));
        for (SizeType l = 0; l <= niters; ++l) {
            for (SizeType s = 0; s < pc.grids[l].size(); ++s) {
                CHECK(eng.get_subband_variance_grid(l, s, 2) ==
                      plan.get_subband_variance_grid(l, s, 2, smear));
                CHECK(eng.get_subband_sigma_grid(l, s, 2) ==
                      plan.get_subband_sigma_grid(l, s, 2, smear));
            }
        }
    }
}

} // namespace dmt
