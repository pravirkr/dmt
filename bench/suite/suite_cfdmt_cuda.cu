// CohFDMT GPU benchmarks of the published suite (see suite_cfdmt_common.hpp):
// device-resident (input and output on the GPU, timed with events).

#include <cstdint>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>
#include <thrust/device_vector.h>

#include "dmt/algorithms/cfdmt.hpp"

#include "dmt/gpu_compat.cuh"

#include "bench_gpu_utils.cuh"
#include "suite_cfdmt_common.hpp"
#include "suite_memory_gpu.cuh"

namespace dmt::bench_suite::cfdmt {
namespace {

bool over_device_budget(benchmark::State& state,
                        const plans::CohFDMTPlan& plan) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    BENCH_GPU_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    const double usable = 0.9 * static_cast<double>(free_bytes);
    if (engine_bytes(plan) > memory_budget_bytes()) {
        state.SkipWithError(fmt::format(
            "skipped: the engine needs ~{:.1f} GiB, over the {:.1f} GiB budget",
            engine_bytes(plan) / 1.0737e9, memory_budget_bytes() / 1.0737e9));
        return true;
    }
    if (device_bytes(plan) > usable) {
        state.SkipWithError(fmt::format(
            "skipped: needs ~{:.1f} GiB of device memory, {:.1f} GiB free",
            device_bytes(plan) / 1.0737e9, usable / 1.0737e9));
        return true;
    }
    return false;
}

void bench_gpu(benchmark::State& state, const Point& p) {
    GpuPeakMemory mem;
    mem.begin();
    const plans::CohFDMTPlan plan(make_config(p));
    if (over_device_budget(state, plan)) {
        return;
    }
    const algorithms::CohFDMT search(make_config(p), bench_gpu_exec());
    const auto in = make_packed_input(search.get_input_size());
    const thrust::device_vector<uint8_t> d_in(in.begin(), in.end());
    thrust::device_vector<float> d_dmt(search.get_dmt_size());
    const DeviceSpan<const uint8_t> din(thrust::raw_pointer_cast(d_in.data()),
                                        d_in.size());
    const DeviceSpan<float> dout(thrust::raw_pointer_cast(d_dmt.data()),
                                 d_dmt.size());
    search.execute<uint8_t>(din, dout); // history
    BENCH_GPU_TRY(cudaDeviceSynchronize());
    mem.pause();
    gpu_timed_loop(state, [&] { search.execute<uint8_t>(din, dout); });
    set_counters(state, plan, 0);
    mem.report(state);
}

void register_gpu() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        return;
    }
    for (const auto& p : points()) {
        benchmark::RegisterBenchmark(
            name(DMT_GPU_NAME, p),
            [p](benchmark::State& s) { bench_gpu(s, p); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_gpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite::cfdmt
