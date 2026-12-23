#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/sdmt.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/utils/simulate.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/bitslice_csa.hpp"
#include "dmt/dm_utils.hpp"

#include "ddmt_estimate_cases.hpp"
#include "delay_table_helper.hpp"
#include "test_helpers.hpp"
#include "test_random.hpp"

namespace dmt {

using algorithms::DDMT;
using algorithms::SDMT;
using plans::DDMTPlan;

TEST_CASE("DDMTPlan construction and getters", "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 16;
    const float tsamp     = 0.001F;

    SECTION("regular DM grid") {
        DDMTPlan plan(f_min, f_max, nchans, tsamp, 20.0F, 5.0F, 0.0F);
        CHECK(plan.get_f_min() == f_min);
        CHECK(plan.get_f_max() == f_max);
        CHECK(plan.get_nchans() == nchans);
        CHECK(plan.get_tsamp() == tsamp);
        CHECK(plan.get_dm_arr().size() > 1);
        CHECK(plan.get_container().nchans == nchans);
        CHECK(plan.compute_delay_table().size() ==
              plan.get_dm_arr().size() * nchans);
        CHECK(plan.get_max_delay() == plan.get_container().max_delay);
        REQUIRE_THAT(plan.get_dm_grid(),
                     Catch::Matchers::Equals(plan.get_dm_arr()));
    }

    SECTION("custom dm_arr") {
        const std::vector<float> dms = {0.0F, 5.0F, 12.5F};
        DDMTPlan plan(f_min, f_max, nchans, tsamp, dms);
        REQUIRE_THAT(plan.get_dm_arr(), Catch::Matchers::Equals(dms));
    }
}

TEST_CASE("DDMTPlan delay table refers times to f_min", "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 16;
    const float tsamp     = 0.001F;

    DDMTPlan plan(f_min, f_max, nchans, tsamp, 20.0F, 5.0F, 0.0F);
    const auto delay_table = plan.compute_delay_table();
    const auto dm_arr      = plan.get_dm_arr();
    CHECK(plan.get_f_ref() == f_min);

    // Channel c is centred at f_min + (c + 1/2) df and lags f_min by
    // K dm (f_min^-2 - f_c^-2) / tsamp; the table holds offset - lag, with
    // offset the ceiling of the largest lag (top channel, largest DM).
    const double df = (static_cast<double>(f_max) - f_min) / nchans;
    const auto lag  = [&](double dm, SizeType c) {
        const double f = f_min + (df * (static_cast<double>(c) + 0.5));
        return kDispConst / static_cast<double>(tsamp) * dm *
               ((1.0 / (static_cast<double>(f_min) * f_min)) - (1.0 / (f * f)));
    };
    const auto offset = plan.get_time_offset();
    CHECK(offset ==
          static_cast<SizeType>(std::ceil(lag(dm_arr.back(), nchans - 1))));
    CHECK(offset > 0);
    for (SizeType idm = 0; idm < dm_arr.size(); ++idm) {
        SizeType prev = 0;
        for (SizeType c = 0; c < nchans; ++c) {
            const auto delay = delay_table[(idm * nchans) + c];
            // Higher channels lag f_min more: their delay is smaller.
            if (c > 0) {
                CHECK(delay <= prev);
            }
            prev = delay;
            CHECK(delay == offset - static_cast<SizeType>(
                                        std::nearbyint(lag(dm_arr[idm], c))));
        }
    }
    // DM 0: every channel at the offset.
    for (SizeType c = 0; c < nchans; ++c) {
        CHECK(delay_table[c] == offset);
    }
    // The fractional table is d(delay)/d(DM) <= 0.
    const auto frac = plan.get_fractional_delay_table();
    for (SizeType c = 0; c < nchans; ++c) {
        CHECK(frac[c] <= 0.0F);
        CHECK(-static_cast<double>(frac[c]) ==
              Catch::Approx(lag(1.0, c)).epsilon(1e-5));
    }
    // The kill mask does not move the time reference.
    DDMTPlan masked(
        f_min, f_max, nchans, tsamp, 20.0F, 5.0F, 0.0F, 32,
        std::vector<uint8_t>{0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0});
    CHECK(masked.get_time_offset() == offset);
}

TEST_CASE("DDMT output sample k is f_ref arrival at input k + time_offset",
          "[ddmt][cpu]") {
    const float f_min            = 1100.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 32;
    const float tsamp            = 0.001F;
    const SizeType nsamps        = 3072;
    const std::vector<float> dms = {0.0F, 30.0F, 60.0F};
    const double df        = (static_cast<double>(f_max) - f_min) / nchans;
    const auto nan_f       = std::bit_cast<float>(0x7FC00000U);
    const auto inf_f       = std::bit_cast<float>(0x7F800000U);
    const float top_centre = f_max - static_cast<float>(df / 2);
    for (const std::optional<float> f_ref :
         {std::optional<float>{}, std::optional<float>{f_min},
          std::optional<float>{f_max}}) {
        const double fr      = f_ref.value_or(f_min);
        const double inv_ref = 1.0 / (fr * fr);
        for (const bool sdmt : {false, true}) {
            DYNAMIC_SECTION("f_ref=" << fr << " sdmt=" << sdmt) {
                std::unique_ptr<DDMT> eng;
                if (sdmt) {
                    eng = std::make_unique<SDMT>(
                        f_min, f_max, nchans, tsamp, dms, Exec::cpu(), 32,
                        std::span<const uint8_t>{}, 1, f_ref);
                } else {
                    eng = std::make_unique<DDMT>(
                        f_min, f_max, nchans, tsamp, dms, Exec::cpu(), 32,
                        std::span<const uint8_t>{}, 1, f_ref);
                }
                const auto& plan  = eng->get_plan();
                const auto offset = plan.get_time_offset();
                CHECK(plan.get_f_ref() == static_cast<float>(fr));
                // At f_max nothing arrives before f_ref.
                if (fr == static_cast<double>(f_max)) {
                    CHECK(offset == 0);
                } else {
                    CHECK(offset > 0);
                }
                const auto n_out = eng->get_output_nsamps(nsamps);
                for (SizeType idm = 0; idm < dms.size(); ++idm) {
                    // A one-sample pulse arriving at f_ref at sample s.
                    const SizeType s = 1500;
                    std::vector<float> wf(nchans * nsamps, 0.0F);
                    for (SizeType c = 0; c < nchans; ++c) {
                        const double f =
                            f_min + (df * (static_cast<double>(c) + 0.5));
                        const double delay =
                            kDispConst / static_cast<double>(tsamp) * dms[idm] *
                            ((1.0 / (f * f)) - inv_ref);
                        const auto at =
                            static_cast<int64_t>(s) +
                            static_cast<int64_t>(std::nearbyint(delay));
                        REQUIRE(at >= 0);
                        REQUIRE(at < static_cast<int64_t>(nsamps));
                        wf[(c * nsamps) + static_cast<SizeType>(at)] = 1.0F;
                    }
                    eng->reset_history();
                    std::vector<float> out(dms.size() * n_out);
                    eng->execute(wf, out);
                    REQUIRE(s >= offset);
                    REQUIRE(s - offset < n_out);
                    INFO("dm " << dms[idm]);
                    CHECK(out[(idm * n_out) + s - offset] ==
                          static_cast<float>(nchans));
                }
            }
        }
    }
    // Only f_min and f_max are valid reference frequencies.
    for (const float bad_ref :
         {0.0F, -10.0F, top_centre, 1300.0F, nan_f, inf_f}) {
        CHECK_THROWS_AS(
            DDMTPlan(f_min, f_max, nchans, tsamp, dms, 32, {}, bad_ref),
            std::invalid_argument);
    }
}

TEST_CASE("DDMT execute recovers a zero-DM ones waterfall", "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 8;
    const SizeType nsamps = 64;
    const float tsamp     = 0.001F;

    DDMT ddmt(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F);
    const auto& plan_c   = ddmt.get_plan().get_container();
    const auto max_delay = plan_c.max_delay;
    REQUIRE(nsamps > max_delay);
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = plan_c.dm_arr.size();

    std::vector<float> waterfall(nchans * nsamps, 1.0F);
    std::vector<float> dmt(dm_count * nsamps_reduced, 0.0F);
    ddmt.execute(waterfall, dmt);

    // DM 0 has zero delay on every channel, so each output sample is nchans.
    std::vector<float> dm0(
        dmt.begin(), dmt.begin() + static_cast<std::ptrdiff_t>(nsamps_reduced));
    REQUIRE_THAT(dm0, Catch::Matchers::Equals(std::vector<float>(
                          nsamps_reduced, static_cast<float>(nchans))));
}

TEST_CASE("DDMT custom dm_arr and mismatched output throws", "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 32;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 2.0F};

    DDMT ddmt(f_min, f_max, nchans, tsamp, dms);
    std::vector<float> waterfall(nchans * nsamps, 1.0F);
    std::vector<float> bad(4, 42.0F);
    CHECK_THROWS_AS(ddmt.execute(waterfall, bad), std::invalid_argument);
    // The buffer is left untouched.
    REQUIRE_THAT(bad, Catch::Matchers::Equals(std::vector<float>(4, 42.0F)));
}

TEST_CASE("DDMT packed-integer execute matches the float path", "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 16;
    const SizeType nsamps        = 96;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 5.0F, 12.0F};

    // Deterministic 0-255 pattern, exactly representable as float.
    std::vector<float> waterfall_f(nchans * nsamps);
    std::vector<uint8_t> waterfall_u8(nchans * nsamps);
    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        for (SizeType isamp = 0; isamp < nsamps; ++isamp) {
            const auto val =
                static_cast<uint8_t>(((ichan * 7) + (isamp * 3)) % 256);
            waterfall_f[(ichan * nsamps) + isamp]  = static_cast<float>(val);
            waterfall_u8[(ichan * nsamps) + isamp] = val;
        }
    }

    DDMT ddmt_f(f_min, f_max, nchans, tsamp, dms);
    DDMT ddmt_i(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                /*nbits=*/8);
    CHECK(ddmt_i.get_plan().get_nbits() == 8);

    const auto max_delay      = ddmt_f.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = dms.size();

    std::vector<float> dmt_f(dm_count * nsamps_reduced, 0.0F);
    std::vector<int32_t> dmt_i(dm_count * nsamps_reduced, 0);
    ddmt_f.execute(waterfall_f, dmt_f);
    ddmt_i.execute(waterfall_u8, nsamps, dmt_i);

    for (SizeType i = 0; i < dmt_f.size(); ++i) {
        CHECK(static_cast<float>(dmt_i[i]) == dmt_f[i]);
    }
}

TEST_CASE("DDMT 8-bit sums are exact across channel groups and flushes",
          "[ddmt][cpu]") {
    // Channels are summed 16 at a time into uint16, which holds at most 257
    // full-range channels before it is flushed to int32. nsamps leaves more
    // than one 512-sample time tile, the last one partial.
    const SizeType nchans =
        GENERATE(15, 16, 17, 64, 256, 257, 258, 512, 513, 1024);
    const bool saturated = GENERATE(false, true);
    CAPTURE(nchans, saturated);
    const SizeType nsamps        = 700;
    const std::vector<float> dms = {0.0F, 5.0F, 12.0F, 40.0F};

    std::vector<uint8_t> waterfall(nchans * nsamps, 255);
    if (!saturated) {
        std::mt19937 rng(42);
        for (auto& x : waterfall) {
            x = static_cast<uint8_t>(rng() & 0xFFU);
        }
    }

    const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, /*nbits=*/8);
    const auto delays         = plan.compute_delay_table();
    const auto nsamps_reduced = nsamps - plan.get_max_delay();
    REQUIRE(nsamps_reduced > 512);

    std::vector<int32_t> expected(dms.size() * nsamps_reduced, 0);
    for (SizeType idm = 0; idm < dms.size(); ++idm) {
        for (SizeType ichan = 0; ichan < nchans; ++ichan) {
            const auto* row = waterfall.data() + (ichan * nsamps) +
                              delays[(idm * nchans) + ichan];
            for (SizeType i = 0; i < nsamps_reduced; ++i) {
                expected[(idm * nsamps_reduced) + i] += row[i];
            }
        }
    }

    DDMT ddmt(plan, Exec::cpu(1));
    std::vector<int32_t> dmt(expected.size(), -1);
    ddmt.execute(waterfall, nsamps, dmt);
    CHECK(std::ranges::equal(dmt, expected));
}

TEST_CASE("DDMT wrong execute overload for the configured nbits throws",
          "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 8;
    const SizeType nsamps = 32;
    const float tsamp     = 0.001F;

    DDMT ddmt_float(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F);
    std::vector<uint8_t> packed(nchans * nsamps, 1);
    std::vector<int32_t> bad_out(4, 42);
    CHECK_THROWS_AS(ddmt_float.execute(packed, nsamps, bad_out),
                    std::invalid_argument);
    REQUIRE_THAT(bad_out, Catch::Matchers::Equals(std::vector<int32_t>(4, 42)));

    DDMT ddmt_packed(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F,
                     Exec::cpu(1), /*nbits=*/8);
    std::vector<float> float_waterfall(nchans * nsamps, 1.0F);
    std::vector<float> bad_out_f(4, 42.0F);
    CHECK_THROWS_AS(ddmt_packed.execute(float_waterfall, bad_out_f),
                    std::invalid_argument);
    REQUIRE_THAT(bad_out_f,
                 Catch::Matchers::Equals(std::vector<float>(4, 42.0F)));
}

TEST_CASE("DDMT kill_mask excludes masked channels from the sum",
          "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 8;
    const SizeType nsamps = 64;
    const float tsamp     = 0.001F;

    std::vector<uint8_t> kill_mask(nchans, 1);
    kill_mask[0] = 0; // mask out channel 0

    DDMT ddmt(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F, Exec::cpu(1),
              /*nbits=*/32, kill_mask);
    REQUIRE_THAT(ddmt.get_plan().get_kill_mask(),
                 Catch::Matchers::Equals(kill_mask));

    const auto& plan_c        = ddmt.get_plan().get_container();
    const auto max_delay      = plan_c.max_delay;
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = plan_c.dm_arr.size();

    std::vector<float> waterfall(nchans * nsamps, 1.0F);
    std::vector<float> dmt(dm_count * nsamps_reduced, 0.0F);
    ddmt.execute(waterfall, dmt);

    // DM 0: masked channel excluded, so each output sample is nchans - 1.
    std::vector<float> dm0(
        dmt.begin(), dmt.begin() + static_cast<std::ptrdiff_t>(nsamps_reduced));
    REQUIRE_THAT(dm0, Catch::Matchers::Equals(std::vector<float>(
                          nsamps_reduced, static_cast<float>(nchans - 1))));
}

TEST_CASE("DDMTPlan effective variance tracks active channel count",
          "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 8;
    const float tsamp     = 0.001F;

    DDMTPlan plan(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F);
    CHECK(plan.get_effective_variance() == Catch::Approx(nchans));
    CHECK(plan.get_effective_sigma() ==
          Catch::Approx(std::sqrt(static_cast<float>(nchans))));
    const auto grid = plan.get_effective_variance_grid();
    REQUIRE(grid.size() == plan.get_dm_arr().size());
    for (const auto& v : grid) {
        CHECK(v == Catch::Approx(nchans));
    }

    std::vector<uint8_t> kill_mask(nchans, 1);
    kill_mask[0] = 0;
    kill_mask[1] = 0;
    plan.set_kill_mask(kill_mask);
    CHECK(plan.get_effective_variance() == Catch::Approx(nchans - 2));
}

TEST_CASE("DDMTPlan stores nonzero mask bytes as live channels",
          "[ddmt][cpu]") {
    DDMTPlan plan(1000.0F, 1500.0F, 4, 0.001F, 10.0F, 5.0F);
    plan.set_kill_mask(std::vector<uint8_t>{2, 2, 0, 255});
    REQUIRE_THAT(plan.get_kill_mask(),
                 Catch::Matchers::Equals(std::vector<uint8_t>{1, 1, 0, 1}));
    CHECK(plan.get_effective_variance() == Catch::Approx(3.0F));
}

TEST_CASE("DDMTPlan rejects a band or DM the delay table cannot represent",
          "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 8;
    const float tsamp     = 0.001F;
    // Bit patterns, not numeric_limits: Release builds use -ffast-math, which
    // treats a written infinity as undefined and may delete the check.
    const auto nan = std::bit_cast<float>(std::uint32_t{0x7FC00000});
    const auto inf = std::bit_cast<float>(std::uint32_t{0x7F800000});

    CHECK_THROWS_AS(DDMTPlan(-1500.0F, -1000.0F, nchans, tsamp, 10.0F, 5.0F),
                    std::invalid_argument);
    CHECK_THROWS_AS(DDMTPlan(nan, f_max, nchans, tsamp, 10.0F, 5.0F),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        DDMTPlan(f_min, f_max, nchans, tsamp, std::vector<float>{nan}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        DDMTPlan(f_min, f_max, nchans, tsamp, std::vector<float>{-1.0F}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        DDMTPlan(f_min, f_max, nchans, tsamp, std::vector<float>{inf}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        DDMTPlan(f_min, f_max, nchans, tsamp, std::vector<float>{1.0e20F}),
        std::invalid_argument);
    CHECK_THROWS_AS(DDMT(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F,
                         Exec::cpu(1), 32, {}, 0),
                    std::invalid_argument);
    CHECK_THROWS_AS(SDMT(f_min, f_max, nchans, tsamp, 10.0F, 5.0F, 0.0F,
                         Exec::cpu(1), 32, {}, 0),
                    std::invalid_argument);
}

TEST_CASE("A bound DDMT plan keeps the mask it was built with", "[ddmt][cpu]") {
    const SizeType nchans = 4;
    DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, 10.0F, 5.0F);
    DDMT engine(plan, Exec::cpu(1), 1);

    plan.set_kill_mask(std::vector<uint8_t>{0, 1, 1, 1});
    CHECK(plan.get_effective_variance() == Catch::Approx(3.0F));
    CHECK(engine.get_plan().get_effective_variance() == Catch::Approx(4.0F));

    DDMTPlan sealed = engine.get_plan();
    CHECK_THROWS_AS(sealed.set_kill_mask(std::vector<uint8_t>(nchans, 0)),
                    std::invalid_argument);

    std::vector<float> waterfall(nchans * 64 + 1, 1.0F);
    std::vector<float> out(1, 0.0F);
    CHECK_THROWS_AS(engine.execute(waterfall, out), std::invalid_argument);
}

TEST_CASE("DDMT streaming reproduces a monolithic call", "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 200;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 3.0F, 7.0F};

    std::vector<float> waterfall(nchans * nsamps);
    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        for (SizeType isamp = 0; isamp < nsamps; ++isamp) {
            waterfall[(ichan * nsamps) + isamp] =
                static_cast<float>(std::sin(0.1 * static_cast<double>(isamp)) +
                                   (0.01 * static_cast<double>(ichan)));
        }
    }

    DDMT monolithic(f_min, f_max, nchans, tsamp, dms);
    const auto max_delay      = monolithic.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    std::vector<float> dmt_mono(dms.size() * nsamps_reduced, 0.0F);
    monolithic.execute(waterfall, dmt_mono);

    // Same data delivered as two unequal chunks to a fresh, history-aware
    // instance; concatenated output must match the monolithic call exactly.
    DDMT streamed(f_min, f_max, nchans, tsamp, dms);
    const SizeType split = 70;
    std::vector<float> chunk1(nchans * split);
    std::vector<float> chunk2(nchans * (nsamps - split));
    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        std::copy_n(&waterfall[ichan * nsamps], split, &chunk1[ichan * split]);
        std::copy_n(&waterfall[(ichan * nsamps) + split], nsamps - split,
                    &chunk2[ichan * (nsamps - split)]);
    }

    const auto n_out1 = streamed.get_output_nsamps(split);
    std::vector<float> dmt1(dms.size() * n_out1, 0.0F);
    streamed.execute(chunk1, dmt1);

    const auto n_out2 = streamed.get_output_nsamps(nsamps - split);
    std::vector<float> dmt2(dms.size() * n_out2, 0.0F);
    streamed.execute(chunk2, dmt2);

    REQUIRE(n_out1 + n_out2 == nsamps_reduced);

    // Reassemble per-DM rows (streamed output is chunked in time, not
    // concatenated flat, since each chunk's output is itself DM-major).
    std::vector<float> dmt_streamed(dms.size() * nsamps_reduced, 0.0F);
    for (SizeType idm = 0; idm < dms.size(); ++idm) {
        std::copy_n(&dmt1[idm * n_out1], n_out1,
                    &dmt_streamed[idm * nsamps_reduced]);
        std::copy_n(&dmt2[idm * n_out2], n_out2,
                    &dmt_streamed[(idm * nsamps_reduced) + n_out1]);
    }

    for (SizeType i = 0; i < dmt_mono.size(); ++i) {
        CHECK(dmt_streamed[i] == Catch::Approx(dmt_mono[i]).margin(1e-5));
    }

    // reset_history() returns execute() to cold, one-shot behavior.
    streamed.reset_history();
    CHECK(streamed.get_output_nsamps(split) == split - max_delay);
}

TEST_CASE("DDMT save_history/load_history multiplex two streams",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 4.0F};

    DDMT ddmt(f_min, f_max, nchans, tsamp, dms);
    const auto max_delay = ddmt.get_max_delay();
    REQUIRE(max_delay > 0);

    // Warm up stream A.
    const SizeType n0 = max_delay + 10;
    std::vector<float> block_a0(nchans * n0, 1.0F);
    std::vector<float> out_a0(dms.size() * ddmt.get_output_nsamps(n0), 0.0F);
    ddmt.execute(block_a0, out_a0);
    REQUIRE(ddmt.history_state_size() == 16 + (nchans * max_delay));

    std::vector<float> state_a(ddmt.history_state_size());
    ddmt.save_history(state_a);

    // Reuse the same instance for a differently-warmed stream B.
    ddmt.reset_history();
    const SizeType n1 = max_delay + 5;
    std::vector<float> block_b0(nchans * n1, 2.0F);
    std::vector<float> out_b0(dms.size() * ddmt.get_output_nsamps(n1), 0.0F);
    ddmt.execute(block_b0, out_b0);
    std::vector<float> state_b(ddmt.history_state_size());
    ddmt.save_history(state_b);
    CHECK_FALSE(std::ranges::equal(state_a, state_b));

    // Resume stream A and confirm its history round-tripped correctly: DM=0
    // continuing on all-ones input should keep producing nchans exactly.
    ddmt.load_history(state_a);
    std::vector<float> block_a1(nchans * 5, 1.0F);
    std::vector<float> out_a1(dms.size() * ddmt.get_output_nsamps(5), 0.0F);
    ddmt.execute(block_a1, out_a1);
    for (SizeType i = 0; i < ddmt.get_output_nsamps(5); ++i) {
        CHECK(out_a1[i] == Catch::Approx(static_cast<float>(nchans)));
    }
}

TEST_CASE("DDMT add_frb_track-style peak on the injected DM", "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 16;
    const SizeType nsamps = 128;
    const float tsamp     = 0.001F;
    const SizeType dt     = 8;
    const float toa       = 40.0F;

    const auto [waterfall, n_disp] =
        utils::generate_pure_frb(nchans, nsamps, f_min, f_max, dt, toa, 1.0F);
    REQUIRE(n_disp > 0);

    const auto dm =
        static_cast<float>(static_cast<double>(dt) * tsamp /
                           (kDispConst * (std::pow(f_min, kDispCoeff) -
                                          std::pow(f_max, kDispCoeff))));
    DDMT ddmt(f_min, f_max, nchans, tsamp, std::vector<float>{0.0F, dm});
    const auto& plan_c        = ddmt.get_plan().get_container();
    const auto max_delay      = plan_c.max_delay;
    const auto nsamps_reduced = nsamps - max_delay;
    std::vector<float> dmt(plan_c.dm_arr.size() * nsamps_reduced, 0.0F);
    ddmt.execute(waterfall, dmt);

    const auto* row0 = dmt.data();
    const auto* row1 = dmt.data() + nsamps_reduced;
    const auto peak0 = *std::max_element(row0, row0 + nsamps_reduced);
    const auto peak1 = *std::max_element(row1, row1 + nsamps_reduced);
    CHECK(peak1 >= peak0);
    CHECK(peak1 > 0.0F);
}

TEST_CASE("DDMTPlan and DDMT with LevinConfig", "[ddmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 16;
    const float tsamp     = 0.001F;

    plans::LevinConfig levin{
        .dm_start    = 0.0F,
        .dm_end      = 50.0F,
        .pulse_width = 0.001F,
        .tol         = 1.25F,
    };

    const auto grid = DDMTPlan::generate_levin_dm_grid(
        levin.dm_start, levin.dm_end, tsamp, levin.pulse_width, f_min, f_max,
        nchans, levin.tol);
    REQUIRE(grid.size() > 1);
    CHECK(grid.front() == 0.0F);
    CHECK(grid.back() >= levin.dm_end);

    // Verify grid is strictly monotonically increasing
    for (size_t i = 1; i < grid.size(); ++i) {
        CHECK(grid[i] > grid[i - 1]);
    }

    DDMTPlan plan(f_min, f_max, nchans, tsamp, levin);
    REQUIRE_THAT(plan.get_dm_arr(), Catch::Matchers::Equals(grid));

    DDMT ddmt(f_min, f_max, nchans, tsamp, levin);
    REQUIRE_THAT(ddmt.get_plan().get_dm_arr(), Catch::Matchers::Equals(grid));

    DDMT ddmt_from_plan(plan, Exec::cpu());
    REQUIRE_THAT(ddmt_from_plan.get_plan().get_dm_arr(),
                 Catch::Matchers::Equals(grid));
}

TEST_CASE("DDMT execute_time_major matches channel-major packed",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 16;
    const SizeType nsamps        = 64;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 5.0F, 15.0F};

    const auto test_bits = [&](unsigned nbits) {
        DYNAMIC_SECTION("nbits = " << nbits) {
            DDMTPlan plan(f_min, f_max, nchans, tsamp, dms, nbits);
            DDMT ddmt(plan);

            const auto max_delay      = plan.get_max_delay();
            const auto nsamps_reduced = nsamps - max_delay;
            const auto dm_count       = dms.size();

            // Prepare pseudo-random samples in range [0, (1<<nbits)-1]
            const auto mask = test::max_sample_value(nbits);
            std::vector<uint32_t> raw_data(nchans * nsamps);
            for (size_t i = 0; i < raw_data.size(); ++i) {
                raw_data[i] = static_cast<uint32_t>((i * 37 + 11) & mask);
            }

            // 1. Channel-major packing: row per channel
            const auto chan_major =
                test::pack_rows(raw_data, nchans, nsamps, nbits);

            // 2. Time-major packing: channels packed per time sample
            std::vector<uint32_t> raw_tm(nchans * nsamps);
            for (SizeType s = 0; s < nsamps; ++s) {
                for (SizeType c = 0; c < nchans; ++c) {
                    raw_tm[(s * nchans) + c] = raw_data[(c * nsamps) + s];
                }
            }
            const auto time_major =
                test::pack_rows(raw_tm, nsamps, nchans, nbits);

            std::vector<int32_t> out_chan(dm_count * nsamps_reduced, 0);
            std::vector<int32_t> out_time(dm_count * nsamps_reduced, 0);

            ddmt.execute(chan_major, nsamps, out_chan);
            // Both calls share one stream history; start the second cold.
            ddmt.reset_history();
            ddmt.execute_time_major(time_major, nsamps, out_time);

            REQUIRE_THAT(out_time, Catch::Matchers::Equals(out_chan));
        }
    };

    test_bits(1);
    test_bits(2);
    test_bits(4);
    test_bits(8);
    test_bits(16);
}

TEST_CASE("DDMT multi-beam float execute matches per-beam single-beam calls",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 64;
    const SizeType nbeams        = 3;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 5.0F, 10.0F};

    // Distinct, deterministic data per beam so beams can't trivially agree.
    std::vector<float> waterfall(nbeams * nchans * nsamps);
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        for (SizeType ichan = 0; ichan < nchans; ++ichan) {
            for (SizeType isamp = 0; isamp < nsamps; ++isamp) {
                const auto idx = (((ibeam * nchans) + ichan) * nsamps) + isamp;
                waterfall[idx] = static_cast<float>(((ibeam + 1) * 100) +
                                                    (ichan * 7) + isamp);
            }
        }
    }

    DDMT ddmt_multi(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                    /*nbits=*/32, /*kill_mask=*/{}, nbeams);
    CHECK(ddmt_multi.get_nbeams() == nbeams);
    const auto max_delay      = ddmt_multi.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = dms.size();

    std::vector<float> dmt_multi(nbeams * dm_count * nsamps_reduced, 0.0F);
    ddmt_multi.execute(waterfall, dmt_multi);

    // execute(float) retains streaming history across calls by design (see
    // reset_history()'s doc comment) -- a fresh instance per beam avoids
    // beam N's reference computation being contaminated by beam N-1's tail.
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        DDMT ddmt_single(f_min, f_max, nchans, tsamp, dms);
        std::vector<float> beam_waterfall(
            waterfall.begin() +
                static_cast<std::ptrdiff_t>(ibeam * nchans * nsamps),
            waterfall.begin() +
                static_cast<std::ptrdiff_t>((ibeam + 1) * nchans * nsamps));
        std::vector<float> dmt_single(dm_count * nsamps_reduced, 0.0F);
        ddmt_single.execute(beam_waterfall, dmt_single);

        const auto* beam_out =
            dmt_multi.data() + (ibeam * dm_count * nsamps_reduced);
        for (SizeType i = 0; i < dmt_single.size(); ++i) {
            CHECK(beam_out[i] == dmt_single[i]);
        }
    }
}

TEST_CASE("DDMT multi-beam packed execute matches per-beam single-beam calls",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 64;
    const SizeType nbeams        = 2;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 6.0F};

    std::vector<uint8_t> waterfall(nbeams * nchans * nsamps);
    for (SizeType i = 0; i < waterfall.size(); ++i) {
        waterfall[i] = static_cast<uint8_t>((i * 13 + 5) % 256);
    }

    DDMT ddmt_multi(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                    /*nbits=*/8, /*kill_mask=*/{}, nbeams);
    const auto max_delay      = ddmt_multi.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = dms.size();
    const auto row_bytes      = nsamps; // nbits == 8

    std::vector<int32_t> dmt_multi(nbeams * dm_count * nsamps_reduced, 0);
    ddmt_multi.execute(waterfall, nsamps, dmt_multi);

    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        DDMT ddmt_single(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                         /*nbits=*/8);
        std::vector<uint8_t> beam_waterfall(
            waterfall.begin() +
                static_cast<std::ptrdiff_t>(ibeam * nchans * row_bytes),
            waterfall.begin() +
                static_cast<std::ptrdiff_t>((ibeam + 1) * nchans * row_bytes));
        std::vector<int32_t> dmt_single(dm_count * nsamps_reduced, 0);
        ddmt_single.execute(beam_waterfall, nsamps, dmt_single);

        const auto* beam_out =
            dmt_multi.data() + (ibeam * dm_count * nsamps_reduced);
        for (SizeType i = 0; i < dmt_single.size(); ++i) {
            CHECK(beam_out[i] == dmt_single[i]);
        }
    }
}

TEST_CASE("DDMT multi-beam time-major matches per-beam single-beam calls",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 48;
    const SizeType nbeams        = 2;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 4.0F};
    const auto samp_bytes        = nchans; // nbits == 8

    std::vector<uint8_t> filterbank(nbeams * nsamps * samp_bytes);
    for (SizeType i = 0; i < filterbank.size(); ++i) {
        filterbank[i] = static_cast<uint8_t>((i * 17 + 3) % 256);
    }

    DDMT ddmt_multi(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                    /*nbits=*/8, /*kill_mask=*/{}, nbeams);
    const auto max_delay      = ddmt_multi.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = dms.size();

    std::vector<int32_t> dmt_multi(nbeams * dm_count * nsamps_reduced, 0);
    ddmt_multi.execute_time_major(filterbank, nsamps, dmt_multi);

    DDMT ddmt_single(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                     /*nbits=*/8);
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        std::vector<uint8_t> beam_filterbank(
            filterbank.begin() +
                static_cast<std::ptrdiff_t>(ibeam * nsamps * samp_bytes),
            filterbank.begin() +
                static_cast<std::ptrdiff_t>((ibeam + 1) * nsamps * samp_bytes));
        std::vector<int32_t> dmt_single(dm_count * nsamps_reduced, 0);
        ddmt_single.reset_history(); // each beam is an independent stream
        ddmt_single.execute_time_major(beam_filterbank, nsamps, dmt_single);

        const auto* beam_out =
            dmt_multi.data() + (ibeam * dm_count * nsamps_reduced);
        for (SizeType i = 0; i < dmt_single.size(); ++i) {
            CHECK(beam_out[i] == dmt_single[i]);
        }
    }
}

TEST_CASE("DDMT multi-beam streaming reproduces a monolithic call",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const SizeType nsamps        = 200;
    const SizeType nbeams        = 2;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 3.0F, 7.0F};

    std::vector<float> waterfall(nbeams * nchans * nsamps);
    for (SizeType i = 0; i < waterfall.size(); ++i) {
        waterfall[i] =
            static_cast<float>(std::sin(0.1 * static_cast<double>(i % nsamps)) +
                               (0.01 * static_cast<double>(i)));
    }

    DDMT monolithic(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                    /*nbits=*/32, /*kill_mask=*/{}, nbeams);
    const auto max_delay      = monolithic.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    std::vector<float> dmt_mono(nbeams * dms.size() * nsamps_reduced, 0.0F);
    monolithic.execute(waterfall, dmt_mono);

    DDMT streamed(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1),
                  /*nbits=*/32, /*kill_mask=*/{}, nbeams);
    const SizeType split = 70;
    std::vector<float> chunk1(nbeams * nchans * split);
    std::vector<float> chunk2(nbeams * nchans * (nsamps - split));
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        for (SizeType ichan = 0; ichan < nchans; ++ichan) {
            const auto row = (ibeam * nchans) + ichan;
            std::copy_n(&waterfall[(row * nsamps)], split,
                        &chunk1[row * split]);
            std::copy_n(&waterfall[(row * nsamps) + split], nsamps - split,
                        &chunk2[row * (nsamps - split)]);
        }
    }

    const auto n_out1 = streamed.get_output_nsamps(split);
    std::vector<float> dmt1(nbeams * dms.size() * n_out1, 0.0F);
    streamed.execute(chunk1, dmt1);

    const auto n_out2 = streamed.get_output_nsamps(nsamps - split);
    std::vector<float> dmt2(nbeams * dms.size() * n_out2, 0.0F);
    streamed.execute(chunk2, dmt2);

    REQUIRE(n_out1 + n_out2 == nsamps_reduced);

    std::vector<float> dmt_streamed(nbeams * dms.size() * nsamps_reduced, 0.0F);
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        for (SizeType idm = 0; idm < dms.size(); ++idm) {
            const auto row = (ibeam * dms.size()) + idm;
            std::copy_n(&dmt1[row * n_out1], n_out1,
                        &dmt_streamed[(row * nsamps_reduced)]);
            std::copy_n(&dmt2[row * n_out2], n_out2,
                        &dmt_streamed[(row * nsamps_reduced) + n_out1]);
        }
    }

    for (SizeType i = 0; i < dmt_mono.size(); ++i) {
        CHECK(dmt_streamed[i] == Catch::Approx(dmt_mono[i]).margin(1e-5));
    }
}

TEST_CASE("DDMT packed streaming matches monolithic execution across all "
          "bit widths",
          "[ddmt][cpu][packed][streaming]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 8;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 5.0F, 10.0F};

    const auto test_nbits = [&](SizeType nbits) {
        INFO("Testing nbits = " << nbits);
        const SizeType nsamps = 120;
        // 67 is not a multiple of 8, 4, or 2, guaranteeing unaligned sub-byte
        // boundaries.
        const SizeType split = 67;

        DDMT ddmt_mono(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
        const auto max_delay      = ddmt_mono.get_max_delay();
        const auto nsamps_reduced = nsamps - max_delay;
        const auto dm_count       = dms.size();

        const auto mono_row_bytes =
            bit_pack_utils::packed_row_bytes(nsamps, nbits);
        const auto chunk1_row_bytes =
            bit_pack_utils::packed_row_bytes(split, nbits);
        const auto chunk2_row_bytes =
            bit_pack_utils::packed_row_bytes(nsamps - split, nbits);

        std::vector<uint8_t> mono_waterfall(nchans * mono_row_bytes, 0);
        std::vector<uint8_t> chunk1(nchans * chunk1_row_bytes, 0);
        std::vector<uint8_t> chunk2(nchans * chunk2_row_bytes, 0);

        const auto max_val = bit_pack_utils::max_sample_value(nbits);
        for (SizeType ichan = 0; ichan < nchans; ++ichan) {
            auto* mono_row = mono_waterfall.data() + (ichan * mono_row_bytes);
            auto* c1_row   = chunk1.data() + (ichan * chunk1_row_bytes);
            auto* c2_row   = chunk2.data() + (ichan * chunk2_row_bytes);

            for (SizeType isamp = 0; isamp < nsamps; ++isamp) {
                const auto val = static_cast<uint32_t>(
                    ((ichan * 31) + (isamp * 17) + 7) & max_val);
                auto write_sample = [&]<unsigned NB>() {
                    bit_pack_utils::write_packed_sample<NB>(mono_row, isamp,
                                                            val);
                    if (isamp < split) {
                        bit_pack_utils::write_packed_sample<NB>(c1_row, isamp,
                                                                val);
                    } else {
                        bit_pack_utils::write_packed_sample<NB>(
                            c2_row, isamp - split, val);
                    }
                };
                switch (nbits) {
                case 1:
                    write_sample.template operator()<1>();
                    break;
                case 2:
                    write_sample.template operator()<2>();
                    break;
                case 4:
                    write_sample.template operator()<4>();
                    break;
                case 8:
                    write_sample.template operator()<8>();
                    break;
                case 16:
                    write_sample.template operator()<16>();
                    break;
                }
            }
        }

        std::vector<int32_t> dmt_mono(dm_count * nsamps_reduced, 0);
        ddmt_mono.execute(mono_waterfall, nsamps, dmt_mono);

        DDMT ddmt_stream(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
        const auto n_out1 = ddmt_stream.get_output_nsamps(split);
        REQUIRE(n_out1 == (split > max_delay ? split - max_delay : 0));
        std::vector<int32_t> dmt1(dm_count * n_out1, 0);
        ddmt_stream.execute(chunk1, split, dmt1);

        const auto n_out2 = ddmt_stream.get_output_nsamps(nsamps - split);
        REQUIRE(n_out1 + n_out2 == nsamps_reduced);
        std::vector<int32_t> dmt2(dm_count * n_out2, 0);
        ddmt_stream.execute(chunk2, nsamps - split, dmt2);

        std::vector<int32_t> dmt_streamed(dm_count * nsamps_reduced, 0);
        for (SizeType idm = 0; idm < dm_count; ++idm) {
            std::copy_n(&dmt1[idm * n_out1], n_out1,
                        &dmt_streamed[idm * nsamps_reduced]);
            std::copy_n(&dmt2[idm * n_out2], n_out2,
                        &dmt_streamed[(idm * nsamps_reduced) + n_out1]);
        }

        for (SizeType i = 0; i < dmt_mono.size(); ++i) {
            CHECK(dmt_streamed[i] == dmt_mono[i]);
        }
    };

    for (SizeType nb : {1, 2, 4, 8, 16}) {
        test_nbits(nb);
    }
}

TEST_CASE(
    "DDMT packed sub-byte alignment stress test with multi-chunk streaming",
    "[ddmt][cpu][packed][streaming]") {
    const float f_min            = 800.0F;
    const float f_max            = 1200.0F;
    const SizeType nchans        = 4;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 7.0F};

    // Use irregular, odd chunk sizes specifically designed to test unaligned
    // bit offsets.
    const std::vector<SizeType> chunk_sizes = {37, 29, 43};
    SizeType total_samps                    = 0;
    for (auto sz : chunk_sizes)
        total_samps += sz;

    for (SizeType nbits : {1, 2, 4}) {
        INFO("Stress test nbits = " << nbits);
        DDMT ddmt_mono(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
        const auto max_delay      = ddmt_mono.get_max_delay();
        const auto nsamps_reduced = total_samps - max_delay;
        const auto dm_count       = dms.size();

        const auto mono_row_bytes =
            bit_pack_utils::packed_row_bytes(total_samps, nbits);
        std::vector<uint8_t> mono_waterfall(nchans * mono_row_bytes, 0);

        const auto max_val = bit_pack_utils::max_sample_value(nbits);
        for (SizeType ichan = 0; ichan < nchans; ++ichan) {
            auto* row = mono_waterfall.data() + (ichan * mono_row_bytes);
            for (SizeType s = 0; s < total_samps; ++s) {
                const auto val = static_cast<uint32_t>(
                    ((ichan * 19) + (s * 11) + 3) & max_val);
                auto write_s = [&]<unsigned NB>() {
                    bit_pack_utils::write_packed_sample<NB>(row, s, val);
                };
                switch (nbits) {
                case 1:
                    write_s.template operator()<1>();
                    break;
                case 2:
                    write_s.template operator()<2>();
                    break;
                case 4:
                    write_s.template operator()<4>();
                    break;
                }
            }
        }

        std::vector<int32_t> dmt_mono(dm_count * nsamps_reduced, 0);
        ddmt_mono.execute(mono_waterfall, total_samps, dmt_mono);

        // Stream chunk by chunk
        DDMT ddmt_stream(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
        std::vector<int32_t> dmt_streamed(dm_count * nsamps_reduced, 0);
        SizeType curr_offset = 0;
        SizeType out_accum   = 0;

        for (auto chunk_len : chunk_sizes) {
            const auto chunk_row_bytes =
                bit_pack_utils::packed_row_bytes(chunk_len, nbits);
            std::vector<uint8_t> chunk(nchans * chunk_row_bytes, 0);
            for (SizeType ichan = 0; ichan < nchans; ++ichan) {
                const auto* src =
                    mono_waterfall.data() + (ichan * mono_row_bytes);
                auto* dst   = chunk.data() + (ichan * chunk_row_bytes);
                auto copy_s = [&]<unsigned NB>() {
                    bit_pack_utils::copy_packed_samples<NB>(src, curr_offset,
                                                            dst, 0, chunk_len);
                };
                switch (nbits) {
                case 1:
                    copy_s.template operator()<1>();
                    break;
                case 2:
                    copy_s.template operator()<2>();
                    break;
                case 4:
                    copy_s.template operator()<4>();
                    break;
                }
            }

            const auto out_len = ddmt_stream.get_output_nsamps(chunk_len);
            std::vector<int32_t> chunk_dmt(dm_count * out_len, 0);
            ddmt_stream.execute(chunk, chunk_len, chunk_dmt);

            for (SizeType idm = 0; idm < dm_count; ++idm) {
                std::copy_n(&chunk_dmt[idm * out_len], out_len,
                            &dmt_streamed[(idm * nsamps_reduced) + out_accum]);
            }
            curr_offset += chunk_len;
            out_accum += out_len;
        }

        REQUIRE(out_accum == nsamps_reduced);
        for (SizeType i = 0; i < dmt_mono.size(); ++i) {
            CHECK(dmt_streamed[i] == dmt_mono[i]);
        }
    }
}

TEST_CASE("DDMT packed multi-beam streaming matches monolithic execution",
          "[ddmt][cpu][packed][streaming]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 4;
    const SizeType nbeams        = 3;
    const SizeType nbits         = 2;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 4.0F, 8.0F};

    const SizeType nsamps = 95;
    const SizeType split  = 53;

    DDMT ddmt_mono(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits, {},
                   nbeams);
    const auto max_delay      = ddmt_mono.get_max_delay();
    const auto nsamps_reduced = nsamps - max_delay;
    const auto dm_count       = dms.size();

    const auto mono_row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
    const auto chunk1_row_bytes =
        bit_pack_utils::packed_row_bytes(split, nbits);
    const auto chunk2_row_bytes =
        bit_pack_utils::packed_row_bytes(nsamps - split, nbits);

    const auto in_rows = nbeams * nchans;
    std::vector<uint8_t> mono_waterfall(in_rows * mono_row_bytes, 0);
    std::vector<uint8_t> chunk1(in_rows * chunk1_row_bytes, 0);
    std::vector<uint8_t> chunk2(in_rows * chunk2_row_bytes, 0);

    const auto max_val = bit_pack_utils::max_sample_value(nbits);
    for (SizeType row = 0; row < in_rows; ++row) {
        auto* mono_row = mono_waterfall.data() + (row * mono_row_bytes);
        auto* c1_row   = chunk1.data() + (row * chunk1_row_bytes);
        auto* c2_row   = chunk2.data() + (row * chunk2_row_bytes);
        for (SizeType isamp = 0; isamp < nsamps; ++isamp) {
            const auto val = static_cast<uint32_t>(
                ((row * 23) + (isamp * 13) + 5) & max_val);
            bit_pack_utils::write_packed_sample<2>(mono_row, isamp, val);
            if (isamp < split) {
                bit_pack_utils::write_packed_sample<2>(c1_row, isamp, val);
            } else {
                bit_pack_utils::write_packed_sample<2>(c2_row, isamp - split,
                                                       val);
            }
        }
    }

    std::vector<int32_t> dmt_mono(nbeams * dm_count * nsamps_reduced, 0);
    ddmt_mono.execute(mono_waterfall, nsamps, dmt_mono);

    DDMT ddmt_stream(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits, {},
                     nbeams);
    const auto n_out1 = ddmt_stream.get_output_nsamps(split);
    std::vector<int32_t> dmt1(nbeams * dm_count * n_out1, 0);
    ddmt_stream.execute(chunk1, split, dmt1);

    const auto n_out2 = ddmt_stream.get_output_nsamps(nsamps - split);
    std::vector<int32_t> dmt2(nbeams * dm_count * n_out2, 0);
    ddmt_stream.execute(chunk2, nsamps - split, dmt2);

    REQUIRE(n_out1 + n_out2 == nsamps_reduced);

    std::vector<int32_t> dmt_streamed(nbeams * dm_count * nsamps_reduced, 0);
    for (SizeType ibeam = 0; ibeam < nbeams; ++ibeam) {
        for (SizeType idm = 0; idm < dm_count; ++idm) {
            const auto row = (ibeam * dm_count) + idm;
            std::copy_n(&dmt1[row * n_out1], n_out1,
                        &dmt_streamed[row * nsamps_reduced]);
            std::copy_n(&dmt2[row * n_out2], n_out2,
                        &dmt_streamed[(row * nsamps_reduced) + n_out1]);
        }
    }

    for (SizeType i = 0; i < dmt_mono.size(); ++i) {
        CHECK(dmt_streamed[i] == dmt_mono[i]);
    }
}

TEST_CASE("DDMT packed history snapshot save, load, and validation",
          "[ddmt][cpu][packed][history]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 4;
    const SizeType nbits         = 2;
    const float tsamp            = 0.001F;
    const std::vector<float> dms = {0.0F, 5.0F};

    DDMT ddmt1(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
    const auto max_delay   = ddmt1.get_max_delay();
    const auto state_bytes = ddmt1.history_state_size();
    const auto padded_row =
        ((bit_pack_utils::packed_row_bytes(max_delay, nbits) + 3) / 4) * 4;
    CHECK(state_bytes == 64 + (nchans * padded_row));

    std::vector<uint8_t> hist_buf(state_bytes, 0);

    // 1. Cold save succeeds (header records hist_len = 0), while loading an
    // all-zero buffer (no header) is rejected.
    CHECK_THROWS_AS(ddmt1.load_history(hist_buf), std::invalid_argument);
    CHECK_NOTHROW(ddmt1.save_history(hist_buf));
    CHECK_NOTHROW(ddmt1.load_history(hist_buf));
    CHECK(ddmt1.get_output_nsamps(32) == 32 - max_delay);

    // 2. float overload on packed plan throws
    std::vector<float> float_buf(state_bytes);
    CHECK_THROWS_AS(ddmt1.save_history(float_buf), std::invalid_argument);
    CHECK_THROWS_AS(ddmt1.load_history(float_buf), std::invalid_argument);

    // Warm up stream with chunk1
    const SizeType chunk1_len = 64;
    const auto c1_row_bytes =
        bit_pack_utils::packed_row_bytes(chunk1_len, nbits);
    std::vector<uint8_t> chunk1(nchans * c1_row_bytes, 0);
    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        auto* row = chunk1.data() + (ichan * c1_row_bytes);
        for (SizeType s = 0; s < chunk1_len; ++s) {
            bit_pack_utils::write_packed_sample<2>(row, s, (s + ichan) % 4);
        }
    }
    const auto out1 = ddmt1.get_output_nsamps(chunk1_len);
    std::vector<int32_t> dmt1(dms.size() * out1, 0);
    ddmt1.execute(chunk1, chunk1_len, dmt1);

    // 3. Save history succeeds now that stream is warm
    CHECK_NOTHROW(ddmt1.save_history(hist_buf));

    // Wrong size buffer throws
    std::vector<uint8_t> wrong_size_buf(state_bytes + 1, 0);
    CHECK_THROWS_AS(ddmt1.save_history(wrong_size_buf), std::invalid_argument);
    CHECK_THROWS_AS(ddmt1.load_history(wrong_size_buf), std::invalid_argument);

    // 4. Load history into fresh instance ddmt2
    DDMT ddmt2(f_min, f_max, nchans, tsamp, dms, Exec::cpu(1), nbits);
    CHECK(ddmt2.get_output_nsamps(32) == 32 - max_delay); // Cold state
    CHECK_NOTHROW(ddmt2.load_history(hist_buf));
    CHECK(ddmt2.get_output_nsamps(32) == 32); // Warm state!

    // 5. Feed chunk2 to both instances, verify exact match
    const SizeType chunk2_len = 48;
    const auto c2_row_bytes =
        bit_pack_utils::packed_row_bytes(chunk2_len, nbits);
    std::vector<uint8_t> chunk2(nchans * c2_row_bytes, 0);
    for (SizeType ichan = 0; ichan < nchans; ++ichan) {
        auto* row = chunk2.data() + (ichan * c2_row_bytes);
        for (SizeType s = 0; s < chunk2_len; ++s) {
            bit_pack_utils::write_packed_sample<2>(row, s, (s * 3 + ichan) % 4);
        }
    }
    std::vector<int32_t> out_dmt1(dms.size() * chunk2_len, 0);
    std::vector<int32_t> out_dmt2(dms.size() * chunk2_len, 0);
    ddmt1.execute(chunk2, chunk2_len, out_dmt1);
    ddmt2.execute(chunk2, chunk2_len, out_dmt2);

    for (SizeType i = 0; i < out_dmt1.size(); ++i) {
        CHECK(out_dmt1[i] == out_dmt2[i]);
    }

    // 6. reset_history clears state; cold save round-trips with hist_len = 0
    ddmt2.reset_history();
    CHECK(ddmt2.get_output_nsamps(32) == 32 - max_delay);
    CHECK_NOTHROW(ddmt2.save_history(hist_buf));
    ddmt1.load_history(hist_buf);
    CHECK(ddmt1.get_output_nsamps(32) == 32 - max_delay);
}

namespace {

void pack_sample(uint8_t* row, SizeType s, uint32_t v, SizeType nbits) {
    switch (nbits) {
    case 1:
        bit_pack_utils::write_packed_sample<1>(row, s, v);
        break;
    case 2:
        bit_pack_utils::write_packed_sample<2>(row, s, v);
        break;
    case 4:
        bit_pack_utils::write_packed_sample<4>(row, s, v);
        break;
    case 8:
        bit_pack_utils::write_packed_sample<8>(row, s, v);
        break;
    default:
        bit_pack_utils::write_packed_sample<16>(row, s, v);
        break;
    }
}

/**
 * Streams `values` (nbeams x nchans x nsamps, integer-valued unless nbits ==
 * 32) through `ddmt` in the given chunk lengths and checks the concatenated
 * output against sum_c values[c][t + delay(d, c)] over the active channels.
 * Integer inputs must match exactly; float to a relative tolerance.
 */
void check_against_reference(DDMT& ddmt,
                             const std::vector<double>& values,
                             SizeType nbeams,
                             SizeType nsamps,
                             const std::vector<SizeType>& chunks) {
    const auto& plan  = ddmt.get_plan();
    const auto& pc    = plan.get_container();
    const auto nchans = pc.nchans;
    const auto nbits  = pc.nbits;
    const auto ndm    = pc.dm_arr.size();
    const auto maxd   = plan.get_max_delay();
    const auto n_out  = nsamps - maxd;
    std::vector<double> ref(nbeams * ndm * n_out, 0.0);
    std::vector<double> mag(ref.size(), 0.0);
    for (SizeType b = 0; b < nbeams; ++b) {
        for (SizeType d = 0; d < ndm; ++d) {
            for (SizeType c = 0; c < nchans; ++c) {
                if (pc.kill_mask[c] == 0) {
                    continue;
                }
                const auto dl = plan.delay(d, c);
                const auto* x = values.data() + ((b * nchans + c) * nsamps);
                auto* r       = ref.data() + ((b * ndm + d) * n_out);
                auto* m       = mag.data() + ((b * ndm + d) * n_out);
                for (SizeType t = 0; t < n_out; ++t) {
                    // No std::abs call: unoptimized (coverage) builds call
                    // it once per term.
                    const double xv = x[t + dl];
                    r[t] += xv;
                    m[t] += xv < 0.0 ? -xv : xv;
                }
            }
        }
    }

    std::vector<double> got(ref.size(), 0.0);
    SizeType s0    = 0;
    SizeType t_out = 0;
    for (const auto len : chunks) {
        const auto n = ddmt.get_output_nsamps(len);
        std::vector<double> out(nbeams * ndm * n);
        if (nbits == 32) {
            std::vector<float> in(nbeams * nchans * len);
            for (SizeType r = 0; r < nbeams * nchans; ++r) {
                for (SizeType s = 0; s < len; ++s) {
                    in[(r * len) + s] =
                        static_cast<float>(values[(r * nsamps) + s0 + s]);
                }
            }
            std::vector<float> o(out.size());
            ddmt.execute(in, o);
            std::ranges::copy(o, out.begin());
        } else {
            const auto rb = bit_pack_utils::packed_row_bytes(len, nbits);
            std::vector<uint8_t> in(nbeams * nchans * rb, 0);
            for (SizeType r = 0; r < nbeams * nchans; ++r) {
                for (SizeType s = 0; s < len; ++s) {
                    pack_sample(
                        in.data() + (r * rb), s,
                        static_cast<uint32_t>(values[(r * nsamps) + s0 + s]),
                        nbits);
                }
            }
            std::vector<int32_t> o(out.size());
            ddmt.execute(in, len, o);
            std::ranges::copy(o, out.begin());
        }
        for (SizeType r = 0; r < nbeams * ndm; ++r) {
            std::copy_n(out.data() + (r * n), n,
                        got.data() + (r * n_out) + t_out);
        }
        s0 += len;
        t_out += n;
    }
    REQUIRE(s0 == nsamps);
    REQUIRE(t_out == n_out);

    SizeType bad = 0;
    for (SizeType i = 0; i < ref.size(); ++i) {
        const bool ok = nbits == 32
                            ? std::abs(got[i] - ref[i]) <= 1.0E-5 * (mag[i] + 1)
                            : got[i] == ref[i];
        if (!ok && bad++ < 5) {
            UNSCOPED_INFO("index " << i << ": got " << got[i] << ", expected "
                                   << ref[i]);
        }
    }
    CHECK(bad == 0);
}

} // namespace

TEST_CASE("DDMT and SDMT match a naive delay-and-sum reference",
          "[ddmt][sdmt][cpu]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const SizeType nchans = 300;
    const float tsamp     = 0.001F;
    const SizeType nbeams = 2;
    const SizeType nsamps = 1000;

    std::mt19937 gen(1234);
    std::vector<uint8_t> mask(nchans, 1);
    for (auto& m : mask) {
        m = std::uniform_int_distribution<int>(0, 9)(gen) == 0 ? 0 : 1;
    }

    std::vector<std::pair<std::string, std::vector<float>>> grids;
    {
        // Fine: consecutive trials differ by about one sample across the
        // band (the most shared partial sums); spans several DM tiles.
        std::vector<float> fine(300);
        for (SizeType i = 0; i < fine.size(); ++i) {
            fine[i] = 0.4F * static_cast<float>(i);
        }
        grids.emplace_back("fine", fine);
        std::vector<float> coarse(40);
        for (SizeType i = 0; i < coarse.size(); ++i) {
            coarse[i] = 5.0F * static_cast<float>(i);
        }
        grids.emplace_back("coarse", coarse);
        std::vector<float> sparse(50);
        for (auto& v : sparse) {
            v = std::uniform_real_distribution<float>(0.0F, 150.0F)(gen);
        }
        grids.emplace_back("unsorted-random", sparse);
    }

    for (const bool shared : {false, true}) {
        for (const auto& [name, dms] : grids) {
            for (const SizeType nbits : {1U, 2U, 4U, 8U, 16U, 32U}) {
                // Every grid at 8 and 32 bits; the other widths (their
                // packing paths) on the fine grid only.
                if (name != "fine" && nbits != 8 && nbits != 32) {
                    continue;
                }
                DYNAMIC_SECTION((shared ? "SDMT, " : "DDMT, ")
                                << name << ", nbits = " << nbits) {
                    std::unique_ptr<DDMT> engine =
                        shared ? std::make_unique<SDMT>(f_min, f_max, nchans,
                                                        tsamp, dms, Exec::cpu(),
                                                        nbits, mask, nbeams)
                               : std::make_unique<DDMT>(f_min, f_max, nchans,
                                                        tsamp, dms, Exec::cpu(),
                                                        nbits, mask, nbeams);
                    DDMT& ddmt      = *engine;
                    const auto maxd = ddmt.get_max_delay();
                    REQUIRE(maxd > 40);
                    REQUIRE(maxd < 600);
                    const SizeType nvals = nbeams * nchans * nsamps;
                    const auto seed      = gen();
                    const auto values =
                        nbits == 32
                            ? dmt::test_random::uniform_real<double>(
                                  nvals, seed, -1.0, 3.0)
                            : dmt::test_random::uniform_int<double>(
                                  nvals, seed, 0,
                                  static_cast<int64_t>((1U << nbits) - 1));
                    // Uneven chunks, one shorter than the maximum delay.
                    const SizeType c0 = nsamps * 7 / 20;
                    const SizeType c2 = nsamps * 9 / 20;
                    check_against_reference(
                        ddmt, values, nbeams, nsamps,
                        {c0, 37, c2, nsamps - c0 - c2 - 37});
                }
            }
        }
    }
}

TEST_CASE("SDMT integer output equals DDMT exactly", "[sdmt][cpu]") {
    // A dense grid (about one sample per trial across the band), where most
    // partial sums are shared.
    const SizeType nchans = 512;
    const SizeType nsamps = 3000;
    const float tsamp     = 0.001F;
    std::vector<float> dms(600);
    for (SizeType i = 0; i < dms.size(); ++i) {
        dms[i] = 0.4F * static_cast<float>(i);
    }
    DDMT ddmt(1000.0F, 1500.0F, nchans, tsamp, dms, Exec::cpu(), 8);
    SDMT sdmt(1000.0F, 1500.0F, nchans, tsamp, dms, Exec::cpu(), 8);
    std::mt19937 gen(99);
    std::vector<uint8_t> in(nchans * nsamps);
    for (auto& v : in) {
        v = static_cast<uint8_t>(gen());
    }
    const auto n = ddmt.get_output_nsamps(nsamps);
    REQUIRE(sdmt.get_output_nsamps(nsamps) == n);
    std::vector<int32_t> out_d(dms.size() * n);
    std::vector<int32_t> out_s(dms.size() * n);
    ddmt.execute(in, nsamps, out_d);
    sdmt.execute(in, nsamps, out_s);
    REQUIRE_THAT(out_s, Catch::Matchers::Equals(out_d));
}

TEST_CASE("SDMT reports its backend; unavailable backends throw",
          "[sdmt][cpu]") {
    const std::vector<float> dms = {0.0F, 5.0F};
    const SDMT sdmt(1000.0F, 1500.0F, 16, 0.001F, dms, Exec::cpu());
    CHECK(sdmt.backend() == Backend::kCPU);
    CHECK(sdmt.nthreads() == 1);
    const auto backends = available_backends();
    if (std::ranges::find(backends, Backend::kCUDA) == backends.end()) {
        CHECK_THROWS_AS(SDMT(1000.0F, 1500.0F, 16, 0.001F, dms, Exec::cuda(0)),
                        std::invalid_argument);
    }
}

TEST_CASE("DDMT and SDMT estimate_memory equal the instance (cpu)",
          "[ddmt_cpu][cpu][budget]") {
    ddmt_estimate::check_host(Exec::cpu());
    ddmt_estimate::check_sdmt_differs(Exec::cpu());
    // The estimate allocates nothing: a history of over 1 TiB (2^30 beams)
    // is sized, never allocated (an allocation would throw). Estimate only,
    // as ASan aborts on allocations that large instead of throwing.
    const auto big = ddmt_estimate::many_beams(SizeType{1} << 30);
    for (const bool sdmt : {false, true}) {
        CHECK_THROWS_AS(ddmt_estimate::estimate(sdmt, big, Exec::cpu()),
                        MemoryBudgetError);
        const auto e = ddmt_estimate::estimate(sdmt, big, Exec::cpu(), 0);
        CHECK(e.usage.history > (SizeType{1} << 40));
        CHECK(e.host_staging == 0);
    }
}

TEST_CASE("DDMTPlan lazy delays match generate_delay_table bit-exact",
          "[ddmt][cpu]") {
    const float f_min            = 1000.0F;
    const float f_max            = 1500.0F;
    const SizeType nchans        = 32;
    const float tsamp            = 0.0005F;
    const std::vector<float> dms = {15.0F, 0.0F, 42.5F, 7.25F, 0.0F, 100.0F};
    const double df =
        (static_cast<double>(f_max) - static_cast<double>(f_min)) /
        static_cast<double>(nchans);

    for (const float f_ref : {f_min, f_max}) {
        CAPTURE(f_ref);
        const DDMTPlan plan(f_min, f_max, nchans, tsamp, dms, /*nbits=*/32,
                            /*kill_mask=*/{}, f_ref);
        const auto ref = test::generate_delay_table(
            dms, nchans, f_min, df, tsamp, static_cast<double>(f_ref));
        const auto computed = plan.compute_delay_table();
        REQUIRE(computed == ref);

        SizeType ref_max = 0;
        for (SizeType idm = 0; idm < dms.size(); ++idm) {
            for (SizeType c = 0; c < nchans; ++c) {
                const int32_t d = plan.delay(idm, c);
                CHECK(static_cast<SizeType>(d) == ref[(idm * nchans) + c]);
                ref_max = std::max(ref_max, static_cast<SizeType>(d));
            }
        }
        CHECK(plan.get_max_delay() == ref_max);

        std::vector<int32_t> slice(2 * nchans);
        plan.fill_delays(1, 2, 0, nchans, slice);
        for (SizeType i = 0; i < 2 * nchans; ++i) {
            CHECK(static_cast<SizeType>(slice[i]) == ref[nchans + i]);
        }

        const std::vector<SizeType> dm_idx = {5, 1, 3};
        const std::vector<int> ch_idx      = {0, 7, 15, 31};
        std::vector<int32_t> sub(dm_idx.size() * ch_idx.size());
        plan.fill_delays_indexed(dm_idx, ch_idx, sub);
        for (SizeType i = 0; i < dm_idx.size(); ++i) {
            for (SizeType k = 0; k < ch_idx.size(); ++k) {
                CHECK(static_cast<SizeType>(sub[(i * ch_idx.size()) + k]) ==
                      ref[(dm_idx[i] * nchans) +
                          static_cast<SizeType>(ch_idx[k])]);
            }
        }

        CHECK_THROWS_AS(plan.delay(dms.size(), 0), std::out_of_range);
        CHECK_THROWS_AS(plan.delay(0, nchans), std::out_of_range);
        CHECK_THROWS_AS(plan.fill_delays(0, 2, 0, nchans,
                                         std::span<int32_t>(slice).first(1)),
                        std::invalid_argument);
    }
}

TEST_CASE("DDMT and SDMT cold and partial-warmup history snapshots (cpu)",
          "[ddmt][sdmt][cpu]") {
    const SizeType nchans        = 16;
    const std::vector<float> dms = {0.0F, 5.0F, 10.0F, 15.0F, 20.0F};

    SECTION(
        "float32 cold, partial warmup, DDMT-to-SDMT handoff, header checks") {
        const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms);
        const SizeType max_delay = plan.get_max_delay();
        REQUIRE(max_delay > 12);
        const SizeType b1    = max_delay / 3;
        const SizeType b2    = max_delay / 3;
        const SizeType b3    = max_delay + 17;
        const SizeType total = b1 + b2 + b3;
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
        std::vector<float> wf(nchans * total);
        for (auto& v : wf) {
            v = dist(gen);
        }
        auto slice_block = [&](SizeType off, SizeType len) {
            std::vector<float> blk(nchans * len);
            for (SizeType c = 0; c < nchans; ++c) {
                std::copy_n(wf.data() + (c * total) + off, len,
                            blk.data() + (c * len));
            }
            return blk;
        };

        DDMT ref(plan, Exec::cpu());
        const SizeType expected_n = ref.get_output_nsamps(total);
        std::vector<float> expected(dms.size() * expected_n);
        ref.execute(wf, expected);

        // Cold save and load keeps history_len == 0.
        DDMT cold_src(plan, Exec::cpu());
        std::vector<float> snap(cold_src.history_state_size());
        CHECK_NOTHROW(cold_src.save_history(snap));
        DDMT a(plan, Exec::cpu());
        CHECK_NOTHROW(a.load_history(snap));
        CHECK(a.get_output_nsamps(b1) == 0);

        // Feed partial block 1 (< max_delay), snapshot, load into SDMT,
        // feed partial block 2 (still < max_delay), snapshot, load into DDMT,
        // feed block 3 -> must match monolithic execution.
        const auto blk1 = slice_block(0, b1);
        const auto blk2 = slice_block(b1, b2);
        const auto blk3 = slice_block(b1 + b2, b3);
        std::vector<float> empty_out;
        a.execute(blk1, empty_out);
        a.save_history(snap);

        SDMT b(plan, Exec::cpu());
        b.load_history(snap);
        CHECK(b.get_output_nsamps(b2) == 0);
        b.execute(blk2, empty_out);
        b.save_history(snap);

        DDMT c(plan, Exec::cpu());
        c.load_history(snap);
        const SizeType n_out = c.get_output_nsamps(b3);
        REQUIRE(n_out == expected_n);
        std::vector<float> got(dms.size() * n_out);
        c.execute(blk3, got);
        for (SizeType i = 0; i < got.size(); ++i) {
            CHECK(got[i] == Catch::Approx(expected[i]).margin(1e-4F));
        }

        // Header validation rejects zeroed, corrupted, and mismatched buffers.
        std::vector<float> zeros(c.history_state_size(), 0.0F);
        CHECK_THROWS_AS(c.load_history(zeros), std::invalid_argument);
        auto bad_magic = snap;
        bad_magic[0]   = 1234.0F;
        CHECK_THROWS_AS(c.load_history(bad_magic), std::invalid_argument);
        auto bad_len = snap;
        bad_len[6]   = static_cast<float>(max_delay + 1);
        CHECK_THROWS_AS(c.load_history(bad_len), std::invalid_argument);

        // Perturb f_max slightly so max_delay and snapshot size stay identical
        // while the layout hash changes.
        const DDMTPlan other_plan(1000.0F, 1500.001F, nchans, 0.001F, dms);
        DDMT other_eng(other_plan, Exec::cpu());
        REQUIRE(other_eng.history_state_size() == snap.size());
        CHECK_THROWS_AS(other_eng.load_history(snap), std::invalid_argument);
    }

    SECTION("packed partial warmup across 1, 4, 8 bits") {
        for (const SizeType nbits : {SizeType{1}, SizeType{4}, SizeType{8}}) {
            CAPTURE(nbits);
            const DDMTPlan plan(1000.0F, 1500.0F, nchans, 0.001F, dms, nbits);
            const SizeType max_delay = plan.get_max_delay();
            const SizeType b1        = (max_delay / 2) + 1;
            const SizeType b2        = max_delay + 13;
            const SizeType total     = b1 + b2;
            const uint32_t mask      = (1U << nbits) - 1U;
            std::mt19937 gen(100 + static_cast<unsigned>(nbits));

            auto pack_slice = [&](const std::vector<uint32_t>& raw,
                                  SizeType off, SizeType len) {
                const SizeType rb =
                    bit_pack_utils::packed_row_bytes(len, nbits);
                std::vector<uint8_t> out(nchans * rb, 0);
                bit_pack_utils::dispatch_nbits(
                    nbits,
                    [&]<unsigned NB>() {
                        if constexpr (NB <= 16) {
                            for (SizeType ch = 0; ch < nchans; ++ch) {
                                for (SizeType s = 0; s < len; ++s) {
                                    bit_pack_utils::write_packed_sample<NB>(
                                        out.data() + (ch * rb), s,
                                        raw[(ch * total) + off + s]);
                                }
                            }
                        }
                    },
                    "test");
                return out;
            };

            std::vector<uint32_t> raw(nchans * total);
            for (auto& v : raw) {
                v = gen() & mask;
            }
            const auto all_p = pack_slice(raw, 0, total);
            const auto blk1  = pack_slice(raw, 0, b1);
            const auto blk2  = pack_slice(raw, b1, b2);

            DDMT ref(plan, Exec::cpu());
            std::vector<int32_t> expected(dms.size() *
                                          ref.get_output_nsamps(total));
            ref.execute(all_p, total, expected);

            DDMT a(plan, Exec::cpu());
            std::vector<int32_t> empty_out;
            a.execute(blk1, b1, empty_out);
            std::vector<uint8_t> snap(a.history_state_size());
            a.save_history(snap);

            SDMT b(plan, Exec::cpu());
            b.load_history(snap);
            std::vector<int32_t> got(dms.size() * b.get_output_nsamps(b2));
            b.execute(blk2, b2, got);
            CHECK(got == expected);

            std::vector<uint8_t> zeros(snap.size(), 0);
            CHECK_THROWS_AS(b.load_history(zeros), std::invalid_argument);
        }
    }
}

TEST_CASE("DDMT and SDMT edge geometries and budget errors (cpu)",
          "[ddmt][sdmt][cpu][budget]") {
    SECTION("max_delay == 0 streaming and history") {
        const std::vector<float> zero_dm = {0.0F};
        const DDMTPlan plan(1000.0F, 1500.0F, 8, 0.001F, zero_dm);
        REQUIRE(plan.get_max_delay() == 0);
        DDMT ddmt(plan, Exec::cpu());
        SDMT sdmt(plan, Exec::cpu());
        CHECK(ddmt.get_max_delay() == 0);
        CHECK(sdmt.get_max_delay() == 0);
        CHECK(ddmt.selected_path() == "direct");
        CHECK(ddmt.get_max_memory_bytes() == algorithms::kDDMTDefaultMaxMemory);

        std::vector<float> wf(8 * 16, 1.0F);
        std::vector<float> out_d(16);
        std::vector<float> out_s(16);
        ddmt.execute(wf, out_d);
        sdmt.execute(wf, out_s);
        for (SizeType i = 0; i < 16; ++i) {
            CHECK(out_d[i] == Catch::Approx(8.0F));
            CHECK(out_s[i] == Catch::Approx(8.0F));
        }
        std::vector<float> snap(ddmt.history_state_size());
        CHECK_NOTHROW(ddmt.save_history(snap));
        CHECK_NOTHROW(sdmt.load_history(snap));
    }

    SECTION("nchans == 1, all-masked kill_mask, and nsamps == 0") {
        const std::vector<float> dms = {0.0F, 10.0F};
        DDMT one_ch(1000.0F, 1500.0F, 1, 0.001F, dms, Exec::cpu());
        const SizeType ns1 = one_ch.get_max_delay() + 4;
        std::vector<float> wf1(ns1);
        for (SizeType i = 0; i < ns1; ++i) {
            wf1[i] = static_cast<float>(i + 1);
        }
        std::vector<float> out1(dms.size() * 4);
        one_ch.execute(wf1, out1);
        const int32_t d0 = one_ch.get_plan().delay(0, 0);
        const int32_t d1 = one_ch.get_plan().delay(1, 0);
        for (SizeType i = 0; i < 4; ++i) {
            CHECK(out1[i] == Catch::Approx(wf1[i + static_cast<SizeType>(d0)]));
            CHECK(out1[4 + i] ==
                  Catch::Approx(wf1[i + static_cast<SizeType>(d1)]));
        }

        const std::vector<uint8_t> all_zero_mask(8, 0);
        const DDMTPlan masked(1000.0F, 1500.0F, 8, 0.001F, dms, 32,
                              all_zero_mask);
        DDMT dm_eng(masked, Exec::cpu());
        SDMT sm_eng(masked, Exec::cpu());
        const SizeType ns = masked.get_max_delay() + 8;
        std::vector<float> wf(8 * ns, 3.0F);
        std::vector<float> out_d(dms.size() * dm_eng.get_output_nsamps(ns),
                                 9.0F);
        std::vector<float> out_s(dms.size() * sm_eng.get_output_nsamps(ns),
                                 9.0F);
        dm_eng.execute(wf, out_d);
        sm_eng.execute(wf, out_s);
        for (const float v : out_d) {
            CHECK(v == 0.0F);
        }
        for (const float v : out_s) {
            CHECK(v == 0.0F);
        }

        // nsamps == 0 is a no-op
        std::vector<float> empty_in;
        std::vector<float> empty_out;
        CHECK_NOTHROW(dm_eng.execute(empty_in, empty_out));
        CHECK_NOTHROW(sm_eng.execute(empty_in, empty_out));
    }

    SECTION("tight max_memory_bytes throws MemoryBudgetError") {
        const std::vector<float> dms = {0.0F, 10.0F, 20.0F};
        const DDMTPlan plan(1000.0F, 1500.0F, 32, 0.001F, dms);
        CHECK_THROWS_AS(DDMT(plan, Exec::cpu(), 1, /*max_memory_bytes=*/64),
                        MemoryBudgetError);
        CHECK_THROWS_AS(SDMT(plan, Exec::cpu(), 1, /*max_memory_bytes=*/64),
                        MemoryBudgetError);
    }
}

TEST_CASE("bitslice_csa funnel shifts, de-interleave, CSA counters, and "
          "16x16 transpose are exact across boundary counts",
          "[ddmt][bitslice][cpu]") {
    namespace bs = algorithms::bitslice;

    SECTION("funnel_r32 is exact for every shift residue") {
        const uint32_t lo32 = 0xA5C3F019U;
        const uint32_t hi32 = 0x5E2B8D47U;
        const uint64_t comb32 =
            static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32U);
        for (unsigned r = 0; r < 32U; ++r) {
            const uint32_t want = static_cast<uint32_t>(comb32 >> r);
            CHECK(bs::funnel_r32(lo32, hi32, r) == want);
        }
    }

    SECTION("deinterleave_2bit_32 and deinterleave_2bit_64 match bit layout") {
        std::mt19937 rng(12345);
        for (int iter = 0; iter < 16; ++iter) {
            const uint32_t lo = rng();
            const uint32_t hi = rng();
            uint32_t b0       = 0;
            uint32_t b1       = 0;
            bs::deinterleave_2bit_32(lo, hi, b0, b1);
            const uint64_t w =
                static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
            for (unsigned s = 0; s < 32U; ++s) {
                const unsigned v = static_cast<unsigned>((w >> (2U * s)) & 3U);
                CHECK(((b0 >> s) & 1U) == (v & 1U));
                CHECK(((b1 >> s) & 1U) == ((v >> 1U) & 1U));
            }
        }
    }

    SECTION("1-bit and 2-bit Harley-Seal counters + 16x16 transpose match "
            "naive sums across all boundary channel counts") {
        const std::vector<int> counts = {0,   1,    7,    15,   16,   17,
                                         31,  32,   33,   255,  256,  257,
                                         512, 4095, 4096, 4097, 10752};
        std::mt19937_64 rng(98765);
        for (const int nact : counts) {
            // 1-bit on uint32_t (32 samples) and uint64_t (64 samples),
            // including all-ones saturation on sample 0 and sample 31/63.
            std::vector<uint32_t> x32(static_cast<SizeType>(nact));
            std::vector<uint64_t> x64(static_cast<SizeType>(nact));
            std::array<int32_t, 32> ref32{};
            std::array<int32_t, 64> ref64{};
            for (int c = 0; c < nact; ++c) {
                uint64_t w = rng();
                w |= 1ULL;          // sample 0 always 1 -> max carry saturation
                w |= (1ULL << 31U); // sample 31 always 1
                w |= (1ULL << 63U); // sample 63 always 1
                w &= ~(1ULL << 15U); // sample 15 always 0
                x64[static_cast<SizeType>(c)] = w;
                x32[static_cast<SizeType>(c)] = static_cast<uint32_t>(w);
                for (int s = 0; s < 32; ++s) {
                    ref32[static_cast<SizeType>(s)] += static_cast<int32_t>(
                        (w >> static_cast<unsigned>(s)) & 1ULL);
                }
                for (int s = 0; s < 64; ++s) {
                    ref64[static_cast<SizeType>(s)] += static_cast<int32_t>(
                        (w >> static_cast<unsigned>(s)) & 1ULL);
                }
            }
            uint32_t p32[16]{};
            uint64_t p64[16]{};
            int c = 0;
            for (; c + 32 <= nact; c += 32) {
                bs::add_1bit_group32_fn<16>(p32, [&](int i) {
                    return x32[static_cast<SizeType>(c + i)];
                });
                bs::add_1bit_group32_fn<16>(p64, [&](int i) {
                    return x64[static_cast<SizeType>(c + i)];
                });
            }
            for (; c + 16 <= nact; c += 16) {
                bs::add_1bit_group16_fn<16>(p32, [&](int i) {
                    return x32[static_cast<SizeType>(c + i)];
                });
                bs::add_1bit_group16_fn<16>(p64, [&](int i) {
                    return x64[static_cast<SizeType>(c + i)];
                });
            }
            for (; c < nact; ++c) {
                bs::ripple_add<0, 16>(p32, x32[static_cast<SizeType>(c)]);
                bs::ripple_add<0, 16>(p64, x64[static_cast<SizeType>(c)]);
            }
            bs::transpose_16x16(p32);
            bs::transpose_16x16(p64);
            std::array<int32_t, 32> got32{};
            std::array<int32_t, 64> got64{};
            bs::extract_transposed_32(p32, got32.data());
            bs::extract_transposed_64(p64, got64.data());
            REQUIRE(got32 == ref32);
            REQUIRE(got64 == ref64);

            // 2-bit on uint32_t and uint64_t (all-3s saturation on sample 0)
            std::vector<uint32_t> b0_32(static_cast<SizeType>(nact));
            std::vector<uint32_t> b1_32(static_cast<SizeType>(nact));
            std::vector<uint64_t> b0_64(static_cast<SizeType>(nact));
            std::vector<uint64_t> b1_64(static_cast<SizeType>(nact));
            std::array<int32_t, 32> ref2_32{};
            std::array<int32_t, 64> ref2_64{};
            for (int ch = 0; ch < nact; ++ch) {
                uint64_t w0                      = rng() | 1ULL | (1ULL << 63U);
                uint64_t w1                      = rng() | 1ULL | (1ULL << 63U);
                b0_64[static_cast<SizeType>(ch)] = w0;
                b1_64[static_cast<SizeType>(ch)] = w1;
                b0_32[static_cast<SizeType>(ch)] = static_cast<uint32_t>(w0);
                b1_32[static_cast<SizeType>(ch)] = static_cast<uint32_t>(w1);
                for (int s = 0; s < 32; ++s) {
                    const int32_t v =
                        static_cast<int32_t>((w0 >> static_cast<unsigned>(s)) &
                                             1ULL) +
                        (2 * static_cast<int32_t>(
                                 (w1 >> static_cast<unsigned>(s)) & 1ULL));
                    ref2_32[static_cast<SizeType>(s)] += v;
                }
                for (int s = 0; s < 64; ++s) {
                    const int32_t v =
                        static_cast<int32_t>((w0 >> static_cast<unsigned>(s)) &
                                             1ULL) +
                        (2 * static_cast<int32_t>(
                                 (w1 >> static_cast<unsigned>(s)) & 1ULL));
                    ref2_64[static_cast<SizeType>(s)] += v;
                }
            }
            uint32_t q32[16]{};
            uint64_t q64[16]{};
            int ch = 0;
            for (; ch + 16 <= nact; ch += 16) {
                bs::add_2bit_group16_fn<16>(
                    q32,
                    [&](int i) { return b0_32[static_cast<SizeType>(ch + i)]; },
                    [&](int i) {
                        return b1_32[static_cast<SizeType>(ch + i)];
                    });
                bs::add_2bit_group16_fn<16>(
                    q64,
                    [&](int i) { return b0_64[static_cast<SizeType>(ch + i)]; },
                    [&](int i) {
                        return b1_64[static_cast<SizeType>(ch + i)];
                    });
            }
            for (; ch < nact; ++ch) {
                bs::ripple_add<0, 16>(q32, b0_32[static_cast<SizeType>(ch)]);
                bs::ripple_add<1, 16>(q32, b1_32[static_cast<SizeType>(ch)]);
                bs::ripple_add<0, 16>(q64, b0_64[static_cast<SizeType>(ch)]);
                bs::ripple_add<1, 16>(q64, b1_64[static_cast<SizeType>(ch)]);
            }
            bs::transpose_16x16(q32);
            bs::transpose_16x16(q64);
            bs::extract_transposed_32(q32, got32.data());
            bs::extract_transposed_64(q64, got64.data());
            REQUIRE(got32 == ref2_32);
            REQUIRE(got64 == ref2_64);
        }

#if defined(__AVX512F__)
        // Verify AVX-512 Vec512 512-sample CSA + 16x16 transpose!
        const int nact = 4097;
        std::vector<bs::Vec512> x512(static_cast<SizeType>(nact));
        std::vector<int32_t> ref512(512, 0);
        for (int ch = 0; ch < nact; ++ch) {
            alignas(64) uint64_t lanes[8];
            for (int l = 0; l < 8; ++l) {
                lanes[l] = rng() | (l == 0 ? 1ULL : 0ULL);
                for (int b = 0; b < 64; ++b) {
                    ref512[static_cast<SizeType>((l * 64) + b)] +=
                        static_cast<int32_t>(
                            (lanes[l] >> static_cast<unsigned>(b)) & 1ULL);
                }
            }
            x512[static_cast<SizeType>(ch)] =
                bs::Vec512{_mm512_load_si512(lanes)};
        }
        bs::Vec512 p512[16];
        for (auto& v : p512) {
            v = bs::WordOps<bs::Vec512>::zero();
        }
        int ch = 0;
        for (; ch + 32 <= nact; ch += 32) {
            bs::add_1bit_group32_fn<16>(p512, [&](int i) {
                return x512[static_cast<SizeType>(ch + i)];
            });
        }
        for (; ch + 16 <= nact; ch += 16) {
            bs::add_1bit_group16_fn<16>(p512, [&](int i) {
                return x512[static_cast<SizeType>(ch + i)];
            });
        }
        for (; ch < nact; ++ch) {
            bs::ripple_add<0, 16>(p512, x512[static_cast<SizeType>(ch)]);
        }
        bs::transpose_16x16(p512);
        std::vector<int32_t> got512(512, 0);
        bs::extract_transposed_512(p512, got512.data());
        REQUIRE(got512 == ref512);
#endif
    }
}

TEST_CASE("SDMT CPU construction respects the memory budget",
          "[sdmt][cpu][budget]") {
    const SizeType nchans = 1024;
    std::vector<float> dms(1024);
    for (SizeType i = 0; i < dms.size(); ++i) {
        dms[i] = 0.5F * static_cast<float>(i);
    }
    const DDMTPlan plan(856.0F, 1712.0F, nchans, 0.001F, dms, /*nbits=*/8);
    const SizeType min_mem =
        algorithms::SDMT::estimate_minimum_memory(plan, 1024, Exec::cpu(1), 1)
            .usage.total();
    REQUIRE(min_mem > 1);
    REQUIRE_THROWS_AS(algorithms::SDMT(plan, Exec::cpu(1), 1, min_mem - 1),
                      MemoryBudgetError);

    for (const SizeType budget : {min_mem, algorithms::kDDMTDefaultMaxMemory}) {
        INFO("budget=" << budget);
        const algorithms::SDMT eng(plan, Exec::cpu(1), 1, budget);
        REQUIRE(eng.get_memory_usage().total() <= budget);
    }
}

} // namespace dmt
