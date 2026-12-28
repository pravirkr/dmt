#include <cstdint>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cfdmt_boxcar_behaviour.hpp"
#include "test_helpers.hpp"

namespace dmt {

using namespace test::cfdmt_boxcar; // NOLINT(google-build-using-namespace)

DMT_BACKEND_TEST("CohFDMTBoxcar finds each pulse of a stream once",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_stream)

DMT_BACKEND_TEST("CohFDMTBoxcar complex float input equals int8 input",
                 "[cfdmt][cfdmt_boxcar]",
                 check_complex_input)

DMT_BACKEND_TEST("CohFDMTBoxcar per-call masks equal constructor masks",
                 "[cfdmt][cfdmt_boxcar]",
                 check_masks)

DMT_BACKEND_TEST("CohFDMTBoxcar estimate_memory equals the instance",
                 "[cfdmt][cfdmt_boxcar]",
                 check_memory)

DMT_BACKEND_TEST("CohFDMTBoxcar execute_tail ends a stream",
                 "[cfdmt][cfdmt_boxcar]",
                 check_tail)

DMT_BACKEND_TEST("CohFDMTBoxcar execute_tail with skewed input",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_tail_skewed)

DMT_BACKEND_TEST(
    "CohFDMTBoxcar suppresses cold partial windows on later blocks",
    "[cfdmt][cfdmt_boxcar][long]",
    check_block_cold_prefix)

DMT_BACKEND_TEST("CohFDMTBoxcar refuses unsupported settings",
                 "[cfdmt][cfdmt_boxcar]",
                 check_refusals)

DMT_BACKEND_TEST(
    "CohFDMTBoxcar kKeepBrightestByWidth enforces Step-2 width split",
    "[cfdmt][cfdmt_boxcar][long]",
    check_keep_by_width)

DMT_BACKEND_TEST(
    "CohFDMTBoxcar fused flush, lead-in quota and finite-block variance",
    "[cfdmt][cfdmt_boxcar]",
    check_fused_flush_and_lead_quota)

DMT_BACKEND_TEST(
    "CohFDMTBoxcar tight-budget shrink matches explicit block noise LUTs",
    "[cfdmt][cfdmt_boxcar][long]",
    check_tight_budget_noise_tables)

TEST_CASE("CohFDMTBoxcar on the CPU refuses device memory",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    algorithms::CohFDMTBoxcar search(small_search_config(), Exec::cpu());
    const std::vector<uint8_t> bytes(search.get_input_size(), 0);
    const DeviceSpan<const uint8_t> d(bytes.data(), bytes.size());
    CHECK_THROWS_AS(search.execute<uint8_t>(d), std::invalid_argument);
    CHECK(search.get_searched_nsamps() == 0);
}

} // namespace dmt
