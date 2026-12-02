// FDMTBoxcarEngine::execute_driven() on the CPU (boxcar_driven_cases.hpp).

#include <catch2/catch_test_macros.hpp>

#include "boxcar_driven_cases.hpp"

TEST_CASE("FDMTBoxcar engine: a driven block equals execute()",
          "[boxcar][driven][cpu]") {
    boxcar_test::check_driven_equals_execute(dmt::Exec::cpu(1));
}
