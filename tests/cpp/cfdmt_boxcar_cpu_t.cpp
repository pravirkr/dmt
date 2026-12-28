#include <catch2/catch_test_macros.hpp>

#include "cfdmt_boxcar_cases.hpp"
#include "test_helpers.hpp"

namespace dmt {

// NOLINTNEXTLINE(google-build-using-namespace)
using namespace test::cfdmt_boxcar_cases;

DMT_BACKEND_TEST("CohFDMT block search equals thresholding the dense output",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_dense_agreement)

DMT_BACKEND_TEST("CohFDMT block search: a later block with a kill mask",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_later_masked_block)

DMT_BACKEND_TEST("CohFDMT block search: per-call masks at either edge",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_per_call_masks)

DMT_BACKEND_TEST("CohFDMT block search: masks and dead channels agree",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_mask_equivalence)

DMT_BACKEND_TEST("CohFDMT block search false alarms under changing masks",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_masked_false_alarms)

DMT_BACKEND_TEST("CohFDMT block search memory is flat under changing masks",
                 "[cfdmt][cfdmt_boxcar]",
                 check_mask_memory_flat)

DMT_BACKEND_TEST("CohFDMT block search: a tail block equals the dense tail",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_tail_dense)

DMT_BACKEND_TEST("CohFDMT block search keeps at most max_candidates",
                 "[cfdmt][cfdmt_boxcar]",
                 check_overflow)

DMT_BACKEND_TEST("CohFDMT block search tiles the stream like one long block",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_tiling_exact)

DMT_BACKEND_TEST("CohFDMT block search tiles noisy blocks within 3 percent",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_tiling_noisy)

DMT_BACKEND_TEST("CohFDMT block search: ownership leaves one copy of a seam DM",
                 "[cfdmt][cfdmt_boxcar]",
                 check_seam_ownership)

DMT_BACKEND_TEST("CohFDMT block search false alarms follow the Gamma tail",
                 "[cfdmt][cfdmt_boxcar][long]",
                 check_gamma_false_alarms)

DMT_BACKEND_TEST("CohFDMT block search refuses what it does not support",
                 "[cfdmt][cfdmt_boxcar]",
                 check_refusals)

} // namespace dmt
