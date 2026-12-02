#include <cstdint>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/algorithms/baseband_dechirp.hpp"

#include "baseband_dechirp_behaviour.hpp"

namespace dmt {

using algorithms::BasebandDechirp;

TEST_CASE("BasebandDechirp CPU behaviour", "[baseband_dechirp][cpu]") {
    test::dechirp::run_shared_behaviour(Exec::cpu(1));
}

TEST_CASE("BasebandDechirp CPU refuses device memory",
          "[baseband_dechirp][cpu]") {
    const BasebandDechirpConfig cfg{
        .f_center = 1400.0F, .bw_sub = 4.0F, .nsub = 4, .dm_ref = 10.0F};
    const BasebandDechirp dc(cfg, Exec::cpu(1));
    const DeviceSpan<const uint8_t> d_in{
        nullptr, dc.get_input_size(), {.backend = Backend::kCUDA, .id = 0}};
    const DeviceSpan<ComplexType> d_out{
        nullptr, dc.get_output_size(), {.backend = Backend::kCUDA, .id = 0}};
    CHECK_THROWS_AS(dc.execute<uint8_t>(d_in, d_out), std::invalid_argument);
}

} // namespace dmt
