// GPU half of the GUPPI baseband search matrix suite (run_suite.py --suite
// cfdmt_boxcar; see suite_cfdmt_boxcar_common.hpp): device-resident, timed
// with GPU events after pre-heat and warm-up.

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>
#include <thrust/transform.h>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/algorithms/cfdmt_boxcar.hpp"

#include "lib/cuda/cfdmt_fused_gpu.cuh"
#include "lib/cuda/gpu_compat.cuh"

#include "bench_gpu_utils.cuh"
#include "suite_cfdmt_boxcar_common.hpp"
#include "suite_memory_gpu.cuh"

namespace dmt::bench_suite::cfdmt_boxcar {
namespace {

/// Whether the engine's default path runs the fused coherent kernel: a
/// channel FFT length it is instantiated for.
bool runs_fused(const plans::CohFDMTPlan& plan) {
    const int log2n = cfdmt_gpu::exact_log2(plan.get_mbin());
    return log2n >= cfdmt_gpu::kFusedMinLog2 &&
           log2n <= cfdmt_gpu::kFusedMaxLog2;
}

thrust::device_vector<uint8_t> make_device_packed(SizeType nbytes) {
    thrust::device_vector<uint8_t> v(nbytes);
    thrust::transform(thrust::counting_iterator<SizeType>(0),
                      thrust::counting_iterator<SizeType>(nbytes), v.begin(),
                      [] __device__(SizeType i) -> uint8_t {
                          const uint32_t x =
                              static_cast<uint32_t>(i * 2654435761ULL) ^
                              0x9E3779B9U;
                          const uint32_t h = (x ^ (x >> 16)) * 0x45D9F3BU;
                          return static_cast<uint8_t>((h ^ (h >> 16)) & 0xFFU);
                      });
    return v;
}

thrust::device_vector<ComplexType> make_device_complex(SizeType n) {
    thrust::device_vector<ComplexType> v(n);
    thrust::transform(thrust::counting_iterator<SizeType>(0),
                      thrust::counting_iterator<SizeType>(n), v.begin(),
                      [] __device__(SizeType i) -> ComplexType {
                          thrust::default_random_engine rng(4321);
                          rng.discard(2 * i);
                          thrust::normal_distribution<float> dist;
                          return ComplexType{dist(rng), dist(rng)};
                      });
    return v;
}

void bench_single_gpu(benchmark::State& state, const MatrixPoint& p) {
    GpuPeakMemory mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto cfg        = make_single_config(p, budget);
    const auto exec       = bench_gpu_exec();
    try {
        const auto est = algorithms::CohFDMTBoxcar::estimate_plan(cfg, exec);
        const SizeType engine_bytes = est.memory.budgeted();
        if (skip_over_search_budget(state, engine_bytes, budget)) {
            return;
        }
        const double need_dev = static_cast<double>(engine_bytes) +
                                static_cast<double>(est.plan.get_input_size(0));
        const double usable   = usable_device_bytes();
        if (need_dev > usable) {
            state.SkipWithError(fmt::format(
                "skipped: needs ~{:.2f} GiB device memory, {:.2f} GiB free",
                need_dev / 1.073741824E9, usable / 1.073741824E9));
            return;
        }

        algorithms::CohFDMTBoxcar search(cfg, exec);
        const auto& plan = search.get_plan();
        const auto d_in  = make_device_packed(search.get_input_size());
        const auto din   = dspan_c(d_in);
        const auto warm  = search.execute<uint8_t>(din);
        SizeType cands   = warm.candidates.size();
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();

        gpu_timed_loop(state, [&] {
            const auto res = search.execute<uint8_t>(din);
            cands          = res.candidates.size();
        });

        const double data_s =
            static_cast<double>(plan.get_stride_nsamps()) * plan.get_tbin();
        set_boxcar_counters(state, plan, p.n_p, p.dm_width,
                            search.get_memory_usage().budgeted(), cands, data_s,
                            0, runs_fused(plan));
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void bench_twostage_gpu(benchmark::State& state, const MatrixPoint& p) {
    GpuPeakMemory mem;
    mem.begin();
    const auto exec = bench_gpu_exec();
    try {
        auto stages = make_twostage(state, p, exec);
        if (!stages) {
            return;
        }
        auto& stage2            = stages->search;
        const auto& dc          = stages->dechirp;
        const SizeType k_stage2 = stages->k_stage2;

        const double array_bytes =
            static_cast<double>(dc.get_input_size()) +
            static_cast<double>(dc.get_output_size() * sizeof(ComplexType)) +
            static_cast<double>(stage2.get_input_size());
        const double usable = usable_device_bytes();
        if (array_bytes > usable) {
            state.SkipWithError(fmt::format(
                "skipped: arrays need ~{:.2f} GiB, {:.2f} GiB free",
                array_bytes / 1.073741824E9, usable / 1.073741824E9));
            return;
        }

        const auto d_raw_in = make_device_packed(dc.get_input_size());
        thrust::device_vector<ComplexType> d_dc_out(dc.get_output_size());
        const auto d_s2_in =
            make_device_complex(stage2.get_input_size() / sizeof(ComplexType));
        const auto din_raw = dspan_c(d_raw_in);
        const auto dout_dc = dspan(d_dc_out);
        const auto din_s2  = dspan_c(d_s2_in);

        dc.execute<uint8_t>(din_raw, dout_dc);
        const auto warm = stage2.execute<ComplexType>(din_s2);
        SizeType cands  = warm.candidates.size();
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();

        gpu_timed_loop(state, [&] {
            dc.execute<uint8_t>(din_raw, dout_dc);
            for (SizeType i = 0; i < k_stage2; ++i) {
                const auto res = stage2.execute<ComplexType>(din_s2);
                cands          = res.candidates.size();
            }
        });

        // Measure stage-1 and stage-2 breakdown (median of 3 on warm GPU).
        auto median_ms = [](auto&& fn) {
            cudaEvent_t ev0{};
            cudaEvent_t ev1{};
            BENCH_GPU_TRY(cudaEventCreate(&ev0));
            BENCH_GPU_TRY(cudaEventCreate(&ev1));
            std::array<float, 3> ms{};
            for (float& slot : ms) {
                BENCH_GPU_TRY(cudaEventRecord(ev0));
                fn();
                BENCH_GPU_TRY(cudaEventRecord(ev1));
                BENCH_GPU_TRY(cudaEventSynchronize(ev1));
                BENCH_GPU_TRY(cudaEventElapsedTime(&slot, ev0, ev1));
            }
            BENCH_GPU_TRY(cudaEventDestroy(ev0));
            BENCH_GPU_TRY(cudaEventDestroy(ev1));
            std::sort(ms.begin(), ms.end());
            return static_cast<double>(ms[1]);
        };
        const double stage1_ms =
            median_ms([&] { dc.execute<uint8_t>(din_raw, dout_dc); });
        const double stage2_ms = median_ms([&] {
            for (SizeType i = 0; i < k_stage2; ++i) {
                (void)stage2.execute<ComplexType>(din_s2);
            }
        });

        set_twostage_counters(
            state, *stages, p, stage2.get_memory_usage().budgeted(), cands,
            stage1_ms, stage2_ms, 0, runs_fused(stage2.get_plan()));
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void bench_filterbank_gpu(benchmark::State& state, const FilterbankView& v) {
    GpuPeakMemory mem;
    mem.begin();
    const auto cfg  = make_filterbank_config(v);
    const auto exec = bench_gpu_exec();
    const algorithms::BasebandFilterbank fb(cfg, exec);
    const auto d_in = make_device_packed(fb.get_input_size());
    thrust::device_vector<float> d_out(fb.get_output_size());
    const auto din  = dspan_c(d_in);
    const auto dout = dspan(d_out);
    fb.execute<uint8_t>(din, dout);
    BENCH_GPU_TRY(cudaDeviceSynchronize());
    mem.pause();

    gpu_timed_loop(state, [&] { fb.execute<uint8_t>(din, dout); });

    set_filterbank_counters(state, fb, 0);
    mem.report(state);
}

void bench_dense_ref_gpu(benchmark::State& state, const DenseRefPoint& p) {
    GpuPeakMemory mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto cfg        = make_dense_config(p, budget);
    const auto exec       = bench_gpu_exec();
    try {
        const algorithms::CohFDMT search(cfg, exec);
        const auto d_in = make_device_packed(search.get_input_size());
        thrust::device_vector<float> d_dmt(search.get_dmt_size());
        const auto din  = dspan_c(d_in);
        const auto dout = dspan(d_dmt);
        search.execute<uint8_t>(din, dout);
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();

        gpu_timed_loop(state, [&] { search.execute<uint8_t>(din, dout); });

        set_dense_counters(state, search, 0);
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void register_gpu() {
    if (!bench_gpu_available()) {
        return;
    }
    const auto add = [](const std::string& name, auto fn, const auto& point) {
        benchmark::RegisterBenchmark(
            name, [fn, point](benchmark::State& s) { fn(s, point); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    };
    for (const auto& p : matrix_points({64, 32, 16, 8, 4})) {
        add(single_name(DMT_GPU_NAME, p), bench_single_gpu, p);
    }
    for (const auto& p : matrix_points({16, 8, 4, 2})) {
        add(twostage_name(DMT_GPU_NAME, p), bench_twostage_gpu, p);
    }
    for (const auto& v : filterbank_views()) {
        add(filterbank_name(DMT_GPU_NAME, v), bench_filterbank_gpu, v);
    }
    for (const auto& p : dense_ref_points()) {
        add(dense_ref_name(DMT_GPU_NAME, p), bench_dense_ref_gpu, p);
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_gpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite::cfdmt_boxcar
