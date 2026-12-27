#include "lib/internal/dm_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_all.hpp>

#include "dmt/common/types.hpp"

#include "delay_table_helper.hpp"
#include "test_helpers.hpp"

namespace dmt {

TEST_CASE("cff", "[fdmt_utils][cpu][internal]") {
    REQUIRE(utils::cff(1000.0F, 1500.0F, 1000.0F, 1500.0F) == 1.0F);
    REQUIRE(utils::cff(1500.0F, 1000.0F, 1500.0F, 1000.0F) == 1.0F);
    REQUIRE(utils::cff(1000.0F, 1000.0F, 1000.0F, 1500.0F) == 0.0F);
}

TEST_CASE("find_nearest_sorted_idx", "[fdmt_utils][cpu][internal]") {
    CHECK_THROWS_AS(utils::find_nearest_sorted_idx(std::vector<SizeType>{}, 10),
                    std::invalid_argument);

    struct Case {
        std::vector<SizeType> arr;
        SizeType val;
        SizeType expected;
    };
    const std::vector<SizeType> five = {10, 20, 30, 40, 50};
    for (const auto& [arr, val, expected] : {
             Case{{10}, 10, 0},
             Case{{10}, 15, 0},
             Case{five, 30, 2},
             Case{five, 24, 1},                     // nearest below
             Case{five, 26, 2},                     // nearest above
             Case{five, 5, 0},                      // below all
             Case{five, 60, 4},                     // above all
             Case{{10, 20, 20, 30, 40, 50}, 20, 1}, // first duplicate
         }) {
        CAPTURE(arr, val);
        CHECK(utils::find_nearest_sorted_idx(arr, val) == expected);
    }
}

TEST_CASE("get_dmconv and delay tables", "[fdmt_utils][cpu][internal]") {
    const float f_min     = 1000.0F;
    const float f_max     = 1500.0F;
    const float tsamp     = 0.001F;
    const SizeType nchans = 8;

    SECTION("get_dmconv is positive for f_max > f_min") {
        const float conv = utils::get_dmconv(f_min, f_max, tsamp);
        CHECK(conv > 0.0F);
        CHECK(utils::get_dmconv(f_min, f_max, 2.0F * tsamp) ==
              Catch::Approx(2.0F * conv));
    }

    SECTION("generate_delay_table is ndm * nchans, offset at DM 0") {
        const std::vector<float> dm_arr = {0.0F, 10.0F};
        const float df    = (f_max - f_min) / static_cast<float>(nchans);
        const auto offset = utils::generate_delay_offset(dm_arr, nchans, f_min,
                                                         df, tsamp, f_min);
        const auto table =
            test::generate_delay_table(dm_arr, nchans, f_min, df, tsamp, f_min);
        REQUIRE(table.size() == dm_arr.size() * nchans);
        CHECK(offset > 0);
        // DM 0: no lag, every channel at the offset.
        REQUIRE_THAT(
            std::vector<SizeType>(table.begin(),
                                  table.begin() +
                                      static_cast<std::ptrdiff_t>(nchans)),
            Catch::Matchers::Equals(std::vector<SizeType>(nchans, offset)));
        // The top channel of the largest DM lags f_min the most (offset is
        // its lag rounded up); the bottom channel the least.
        CHECK(table.back() <= 1);
        CHECK(table[nchans] > table.back());
        CHECK(table[nchans] <= offset);
        // Descending or non-positive bands are rejected.
        CHECK_THROWS_AS(test::generate_delay_table(dm_arr, nchans, f_max, -df,
                                                   tsamp, f_min),
                        std::invalid_argument);
        CHECK_THROWS_AS(
            test::generate_delay_table(dm_arr, nchans, f_min, df, tsamp, -1.0),
            std::invalid_argument);
        double nan_d = 0.0;
        double inf_d = 0.0;
        test::set_double_bits(nan_d, 0x7FF8000000000000ULL);
        test::set_double_bits(inf_d, 0x7FF0000000000000ULL);
        CHECK_THROWS_AS(
            test::generate_delay_table(dm_arr, nchans, f_min, df, tsamp, nan_d),
            std::invalid_argument);
        CHECK_THROWS_AS(
            test::generate_delay_table(dm_arr, nchans, f_min, df, tsamp, inf_d),
            std::invalid_argument);
    }

    SECTION("f_ref at f_max needs no offset") {
        const std::vector<float> dm_arr = {0.0F, 10.0F};
        const float df    = (f_max - f_min) / static_cast<float>(nchans);
        const double fref = static_cast<double>(f_max);
        CHECK(utils::generate_delay_offset(dm_arr, nchans, f_min, df, tsamp,
                                           fref) == 0);
        const auto table =
            test::generate_delay_table(dm_arr, nchans, f_min, df, tsamp, fref);
        // Delays grow toward the bottom channel.
        CHECK(table[nchans] > table.back());
    }

    SECTION("generate_levin_dm_grid rejects non-finite parameters") {
        float nan_f = 0.0F;
        float inf_f = 0.0F;
        test::set_float_bits(nan_f, 0x7FC00000U);
        test::set_float_bits(inf_f, 0x7F800000U);
        CHECK_THROWS_AS(utils::generate_levin_dm_grid(0.0F, 100.0F, tsamp,
                                                      inf_f, f_min, f_max,
                                                      nchans, 1.25F),
                        std::invalid_argument);
        CHECK_THROWS_AS(utils::generate_levin_dm_grid(0.0F, inf_f, tsamp,
                                                      0.001F, f_min, f_max,
                                                      nchans, 1.25F),
                        std::invalid_argument);
        CHECK_THROWS_AS(utils::generate_levin_dm_grid(nan_f, 100.0F, tsamp,
                                                      0.001F, f_min, f_max,
                                                      nchans, 1.25F),
                        std::invalid_argument);
    }

    SECTION("generate_levin_dm_grid terminates and stays strictly ascending "
            "on sub-ULP steps") {
        // Tiny tol and high DM: steps below half a float32 ULP must still
        // advance the grid.
        const auto grid =
            utils::generate_levin_dm_grid(1000.0F, 1000.005F, 64e-6F, 0.0F,
                                          1200.0F, 1500.0F, 65536, 1.0000001F);
        REQUIRE(grid.size() >= 2);
        CHECK(grid.front() == 1000.0F);
        CHECK(grid.back() >= 1000.005F);
        for (SizeType i = 1; i < grid.size(); ++i) {
            REQUIRE(grid[i] > grid[i - 1]);
        }
    }

    SECTION("generate_levin_dm_grid_piecewise never emits duplicate float32 "
            "DMs under sub-ULP min_run refinement") {
        // Short high-DM span where (b - a) / min_run < ULP_f32(b).
        const auto pw = utils::generate_levin_dm_grid_piecewise(
            1000.0F, 1000.001F, 64e-6F, 0.0F, 1200.0F, 1500.0F, 65536,
            1.000001F, /*min_run=*/64);
        REQUIRE(pw.size() >= 2);
        CHECK(pw.front() == 1000.0F);
        CHECK(pw.back() >= 1000.001F);
        for (SizeType i = 1; i < pw.size(); ++i) {
            REQUIRE(pw[i] > pw[i - 1]);
        }
    }
}

} // namespace dmt
