// GPU half of dmt_bench_suite (CUDA or HIP; backend names "cuda" / "hip");
// see suite_common.hpp for the configuration.
//
// Benchmarks are device-resident (input and output already on the GPU,
// timed with CUDA events: the median of three calls after a warm-up), the
// case a GPU pipeline runs in steady state.
// Host-array calls are part of the API but not benchmarked: moving data to
// the device is the caller's part of the pipeline.

#include <cstdint>
#include <new>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>
#include <thrust/device_vector.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/algorithms/sdmt.hpp"

#include "dmt/gpu_compat.cuh"

#include "bench_gpu_utils.cuh"
#include "suite_common.hpp"
#include "suite_memory_gpu.cuh"

namespace dmt::bench_suite {
namespace {

using algorithms::DDMT;
using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;
using algorithms::FDMT;
using algorithms::FDMTFFT;
using algorithms::SDMT;

template <typename T> DeviceSpan<T> dspan(thrust::device_vector<T>& v) {
    return {thrust::raw_pointer_cast(v.data()), v.size()};
}
template <typename T>
DeviceSpan<const T> dspan_c(const thrust::device_vector<T>& v) {
    return {thrust::raw_pointer_cast(v.data()), v.size()};
}

// Device memory check: the engine's estimate must fit the suite budget
// (DMT_BENCH_MAX_GB, 10 GiB by default), and the engine with the input and
// output arrays must fit 90% of the free device memory.
bool skip_if_over_device_budget(benchmark::State& state,
                                Algo algo,
                                const plans::FDMTPlan& plan,
                                const Point& p) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    BENCH_GPU_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto need     = estimate_bytes(algo, plan, p, bench_gpu_exec());
    const double budget = memory_budget_bytes();
    const double usable = 0.9 * static_cast<double>(free_bytes);
    if (need.engine > budget) {
        if (need.engine >= std::numeric_limits<double>::max() * 0.5) {
            state.SkipWithError(fmt::format(
                "skipped: no configuration fits the {:.1f} GiB budget "
                "(DMT_BENCH_MAX_GB)",
                budget / 1.0737e9));
        } else {
            state.SkipWithError(fmt::format(
                "skipped: the engine needs ~{:.1f} GiB, over the {:.1f} GiB "
                "budget (DMT_BENCH_MAX_GB)",
                need.engine / 1.0737e9, budget / 1.0737e9));
        }
        return true;
    }
    if (need.engine + need.arrays > usable) {
        state.SkipWithError(fmt::format(
            "skipped: needs ~{:.1f} GiB of device memory, {:.1f} GiB free",
            (need.engine + need.arrays) / 1.0737e9, usable / 1.0737e9));
        return true;
    }
    return false;
}

void bench_fdmt_cuda(benchmark::State& state, Point p) {
    GpuPeakMemory mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_device_budget(state, Algo::kFDMT, plan, p)) {
        return;
    }
    FDMT fdmt(kFMin, kFMax, kNchans, p.nsamps, kTsamp, dm_grid(p), true,
              "valid", bench_gpu_exec(), 1, algorithms::kFDMTAutoFuse, true, 0,
              engine_budget());
    thrust::device_vector<float> dmt(plan.get_dmt_size());
    if (p.nbits == 32) {
        const auto host = make_float_input(kNchans * p.nsamps);
        const thrust::device_vector<float> wf(host.begin(), host.end());
        fdmt.execute(dspan_c(wf), dspan(dmt));
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();
        gpu_timed_loop(state, [&] { fdmt.execute(dspan_c(wf), dspan(dmt)); });
    } else {
        const auto host = make_packed_input(packed_bytes(p.nsamps, p.nbits));
        const thrust::device_vector<uint8_t> wf(host.begin(), host.end());
        fdmt.execute(dspan_c(wf), p.nbits, dspan(dmt));
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();
        gpu_timed_loop(state,
                       [&] { fdmt.execute(dspan_c(wf), p.nbits, dspan(dmt)); });
    }
    set_counters(state, plan, p, 0);
    mem.report(state);
}

// FDMT-FFT (fractional delays), device-resident; float or packed input
// (converted to float as it enters the engine).
void bench_fdmt_fft_cuda(benchmark::State& state, Point p) {
    GpuPeakMemory mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_device_budget(state, Algo::kFDMTFFTFrac, plan, p)) {
        return;
    }
    try {
        FDMTFFT fdmt(kFMin, kFMax, kNchans, p.nsamps, kTsamp, dm_grid(p), true,
                     "valid", bench_gpu_exec(), 1, true, {}, engine_budget());
        const auto run = [&](const auto& call) {
            call(); // history fill (and plans, staging)
            BENCH_GPU_TRY(cudaDeviceSynchronize());
            mem.pause();
            gpu_timed_loop(state, call);
        };
        thrust::device_vector<float> dmt(plan.get_dmt_size());
        if (p.nbits == 32) {
            const auto host = make_float_input(kNchans * p.nsamps);
            const thrust::device_vector<float> wf(host.begin(), host.end());
            run([&] { fdmt.execute(dspan_c(wf), dspan(dmt)); });
        } else {
            const auto host =
                make_packed_input(packed_bytes(p.nsamps, p.nbits));
            const thrust::device_vector<uint8_t> wf(host.begin(), host.end());
            run([&] { fdmt.execute(dspan_c(wf), p.nbits, dspan(dmt)); });
        }
    } catch (const std::bad_alloc&) {
        state.SkipWithError("skipped: out of device memory");
        return;
    }
    set_counters(state, plan, p, 0);
    set_segment_counter(state, plan, bench_gpu_exec());
    mem.report(state);
}

// DDMT and SDMT (same interface; SDMT's plan is built in the constructor,
// outside the timed loop).
template <typename Engine, Algo kAlgo>
void bench_ddmt_cuda(benchmark::State& state, Point p) {
    GpuPeakMemory mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_device_budget(state, kAlgo, plan, p)) {
        return;
    }
    const auto dms = dm_grid(p);
    Engine ddmt(kFMin, kFMax, kNchans, kTsamp, dms, bench_gpu_exec(), p.nbits,
                {}, 1, std::nullopt, engine_budget());
    const auto ndms = dms.size();
    if (p.nbits == 32) {
        const auto host = make_float_input(kNchans * p.nsamps);
        const thrust::device_vector<float> wf(host.begin(), host.end());
        thrust::device_vector<float> dmt(ndms * p.nsamps);
        warm_up_stream(ddmt, p.nsamps, [&](SizeType n) {
            ddmt.execute(dspan_c(wf),
                         DeviceSpan<float>(dspan(dmt).data(), ndms * n));
        });
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();
        gpu_timed_loop(state, [&] { ddmt.execute(dspan_c(wf), dspan(dmt)); });
    } else {
        const auto host = make_packed_input(packed_bytes(p.nsamps, p.nbits));
        const thrust::device_vector<uint8_t> wf(host.begin(), host.end());
        thrust::device_vector<int32_t> dmt(ndms * p.nsamps);
        warm_up_stream(ddmt, p.nsamps, [&](SizeType n) {
            ddmt.execute(dspan_c(wf), p.nsamps,
                         DeviceSpan<int32_t>(dspan(dmt).data(), ndms * n));
        });
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();
        gpu_timed_loop(
            state, [&] { ddmt.execute(dspan_c(wf), p.nsamps, dspan(dmt)); });
    }
    set_counters(state, plan, p, 0);
    mem.report(state);
    set_ddmt_rate(state, plan, p);
}

// DDMT-FFT (NUFFT), device-resident; float or packed input.
void bench_ddmt_fft_cuda(benchmark::State& state, Point p) {
    GpuPeakMemory mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_device_budget(state, Algo::kDDMTFFT, plan, p)) {
        return;
    }
    try {
        const auto dms = dm_grid(p);
        DDMTFFT eng(kFMin, kFMax, kNchans, kTsamp, std::span<const float>(dms),
                    bench_gpu_exec(), p.nbits, {}, 1,
                    DDMTFFTOptions{.method           = DDMTFFTMethod::kNUFFT,
                                   .max_memory_bytes = engine_budget()});
        const auto ndms   = dms.size();
        const auto n_warm = ndms * p.nsamps;
        const bool packed = p.nbits != 32;
        const auto fin    = make_float_input(packed ? 0 : kNchans * p.nsamps);
        const auto pin =
            make_packed_input(packed ? packed_bytes(p.nsamps, p.nbits) : 0);
        const thrust::device_vector<float> wf(fin.begin(), fin.end());
        const thrust::device_vector<uint8_t> wp(pin.begin(), pin.end());
        thrust::device_vector<float> dmt(n_warm);
        const auto call = [&](SizeType n) {
            const DeviceSpan<float> out(dspan(dmt).data(), n);
            if (packed) {
                eng.execute(dspan_c(wp), p.nsamps, out);
            } else {
                eng.execute(dspan_c(wf), out);
            }
        };
        // Cold calls fill the history and have fewer outputs.
        warm_up_stream(eng, p.nsamps, [&](SizeType n) { call(ndms * n); });
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();
        gpu_timed_loop(state, [&] { call(n_warm); });
    } catch (const std::bad_alloc&) {
        state.SkipWithError("skipped: out of device memory");
        return;
    }
    set_counters(state, plan, p, 0);
    mem.report(state);
    set_ddmt_rate(state, plan, p);
}

bool gpu_device_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void register_cuda() {
    if (!gpu_device_available()) {
        return;
    }
    const auto add = [](const std::string& name, auto fn, Point p) {
        benchmark::RegisterBenchmark(name,
                                     [fn, p](benchmark::State& s) { fn(s, p); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    };
    // Every engine at every point: the reference point once, then the rest
    // of each sweep.
    for (const auto sweep :
         {Sweep::kRef, Sweep::kNsamps, Sweep::kNdms, Sweep::kNbits}) {
        for (const auto& p : sweep_points(sweep)) {
            add(bench_name(Algo::kFDMT, DMT_GPU_NAME, p), bench_fdmt_cuda, p);
            add(bench_name(Algo::kFDMTFFTFrac, DMT_GPU_NAME, p),
                bench_fdmt_fft_cuda, p);
            add(bench_name(Algo::kDDMT, DMT_GPU_NAME, p),
                bench_ddmt_cuda<DDMT, Algo::kDDMT>, p);
            add(bench_name(Algo::kSDMT, DMT_GPU_NAME, p),
                bench_ddmt_cuda<SDMT, Algo::kSDMT>, p);
            add(bench_name(Algo::kDDMTFFT, DMT_GPU_NAME, p),
                bench_ddmt_fft_cuda, p);
        }
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_cuda();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite
