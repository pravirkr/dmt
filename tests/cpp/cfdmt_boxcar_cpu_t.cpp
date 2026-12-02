#include <catch2/catch_test_macros.hpp>

#include "cfdmt_boxcar_cases.hpp"

namespace dmt {

// NOLINTNEXTLINE(google-build-using-namespace)
using namespace test::cfdmt_boxcar_cases;

TEST_CASE("CohFDMT block search equals thresholding the dense output",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_dense_agreement(Exec::cpu());
}

TEST_CASE("CohFDMT block search: a later block with a kill mask",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_later_masked_block(Exec::cpu());
}

TEST_CASE("CohFDMT block search: per-call masks at either edge",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_per_call_masks(Exec::cpu());
}

TEST_CASE("CohFDMT block search: masks and dead channels agree",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_mask_equivalence(Exec::cpu());
}

TEST_CASE("CohFDMT block search false alarms under changing masks",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_masked_false_alarms(Exec::cpu());
}

TEST_CASE("CohFDMT block search memory is flat under changing masks",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_mask_memory_flat(Exec::cpu());
}

TEST_CASE("CohFDMT block search: a tail block equals the dense tail",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tail_dense(Exec::cpu());
}

TEST_CASE("CohFDMT block search keeps at most max_candidates",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_overflow(Exec::cpu());
}

TEST_CASE("CohFDMT block search tiles the stream like one long block",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tiling_exact(Exec::cpu());
}

TEST_CASE("CohFDMT block search tiles noisy blocks within 3 percent",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_tiling_noisy(Exec::cpu());
}

TEST_CASE("CohFDMT block search: ownership leaves one copy of a seam DM",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_seam_ownership(Exec::cpu());
}

TEST_CASE("CohFDMT block search false alarms follow the Gamma tail",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_gamma_false_alarms(Exec::cpu());
}

TEST_CASE("CohFDMT block search refuses what it does not support",
          "[cfdmt][cpu][cfdmt_boxcar]") {
    check_refusals(Exec::cpu());
}

} // namespace dmt
