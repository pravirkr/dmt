// FDMTBoxcarEngine::execute_driven() on the GPU (boxcar_driven_cases.hpp),
// host calls and device input.

#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/device_vector.h>

#include "boxcar_driven_cases.hpp"
#include "test_helpers.hpp"

using namespace boxcar_test;

TEST_CASE("GPU FDMTBoxcar engine: a driven block equals execute()",
          "[gpu][boxcar][driven]") {
    check_driven_equals_execute(test::gpu_exec());
}

TEST_CASE("GPU FDMTBoxcar engine: a driven block on device input",
          "[gpu][boxcar][driven]") {
    const Exec exec  = test::gpu_exec();
    const auto plan  = driven::plan();
    const auto input = waterfalls(plan, 1, 3);
    const SizeType n = plan.get_nsamps();
    const Device dev{algorithms::detail::kGPUBackend, exec.device};
    const auto mode = PeakFindingMode::kContiguousPeakPerWidth;
    auto a          = driven::make_engine(plan, driven::config(mode), exec);
    auto b          = driven::make_engine(plan, driven::config(mode), exec);
    std::vector<RawCandidate> ca;
    std::vector<RawCandidate> cb;
    for (const auto& block : input) {
        const thrust::device_vector<float> d(block.begin(), block.end());
        const DeviceSpan<const float> span(thrust::raw_pointer_cast(d.data()),
                                           d.size(), dev);
        (void)a.engine->execute(span, {});
        append(ca, a.engine->copy_result({}));
        b.driver->device     = span;
        const uint64_t first = b.engine->stream_position();
        const auto view      = b.engine->execute_driven(first, n, {});
        CHECK(view.input_sample_begin == first);
        CHECK(view.input_nsamps == n);
        append(cb, b.engine->copy_result({}));
    }
    append(ca, a.engine->flush());
    append(cb, b.engine->flush());
    REQUIRE_FALSE(ca.empty());
    compare_exact(cb, ca);
}
