#include <cstdint>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "cfdmt_boxcar_behaviour.hpp"

namespace dmt {

using namespace test::cfdmt_boxcar; // NOLINT(google-build-using-namespace)

TEST_CASE("CohFDMTBoxcar finds each pulse of a stream once",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_stream(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar complex float input equals int8 input",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_complex_input(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar per-call masks equal constructor masks",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_masks(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar estimate_memory equals the instance",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_memory(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar execute_tail ends a stream",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tail(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar execute_tail with skewed input",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tail_skewed(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar suppresses cold partial windows on later blocks",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_block_cold_prefix(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar refuses unsupported settings",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_refusals(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar kKeepBrightestByWidth enforces Step-2 width split",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_keep_by_width(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar fused flush, lead-in quota and finite-block variance",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_fused_flush_and_lead_quota(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar tight-budget shrink matches explicit block noise LUTs",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tight_budget_noise_tables(Exec::cpu());
}

TEST_CASE("CohFDMTBoxcar on the CPU refuses device memory",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    algorithms::CohFDMTBoxcar search(small_search_config(), Exec::cpu());
    const std::vector<uint8_t> bytes(search.get_input_size(), 0);
    const DeviceSpan<const uint8_t> d(bytes.data(), bytes.size());
    CHECK_THROWS_AS(search.execute<uint8_t>(d), std::invalid_argument);
    CHECK(search.get_searched_nsamps() == 0);
}

} // namespace dmt
