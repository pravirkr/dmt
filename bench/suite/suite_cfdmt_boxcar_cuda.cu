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

#include "dmt/cfdmt_fused_gpu.cuh"
#include "dmt/gpu_compat.cuh"

#include "bench_gpu_utils.cuh"
#include "suite_cfdmt_boxcar_common.hpp"
#include "suite_memory_gpu.cuh"

namespace dmt::bench_suite::cfdmt_boxcar {
namespace {

template <typename T> DeviceSpan<T> dspan(thrust::device_vector<T>& v) {
    return {thrust::raw_pointer_cast(v.data()), v.size()};
}

template <typename T>
DeviceSpan<const T> dspan_c(const thrust::device_vector<T>& v) {
    return {thrust::raw_pointer_cast(v.data()), v.size()};
}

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

double usable_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    BENCH_GPU_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    return 0.9 * static_cast<double>(free_bytes);
}

void bench_single_gpu(benchmark::State& state, const MatrixPoint& p) {
    GpuPeakMemory mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto cfg        = make_single_config(p, budget);
    const auto exec       = bench_gpu_exec();
    try {
        const auto est = algorithms::CohFDMTBoxcar::estimate_memory(cfg, exec);
        if (est.budgeted() > budget) {
            state.SkipWithError(
                fmt::format("skipped: needs {:.2f} GiB, over {:.1f} GiB budget",
                            static_cast<double>(est.budgeted()) / 1.073741824E9,
                            static_cast<double>(budget) / 1.073741824E9));
            return;
        }
        const plans::CohFDMTPlan probe(cfg.cfdmt);
        const double need_dev = static_cast<double>(est.budgeted()) +
                                static_cast<double>(probe.get_input_size(0));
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
    const SizeType budget = engine_budget();
    const auto exec       = bench_gpu_exec();
    try {
        const auto dc_auto_cfg = make_dechirp_config(0);
        const auto dc_auto_mem =
            algorithms::BasebandDechirp::estimate_memory(dc_auto_cfg, exec);
        if (dc_auto_mem.total() >= budget) {
            state.SkipWithError("skipped: dechirp stage exceeds memory budget");
            return;
        }
        const SizeType s2_budget = budget - dc_auto_mem.total();
        const auto s2_cfg        = make_stage2_config(p, s2_budget);
        const auto s2_est =
            algorithms::CohFDMTBoxcar::estimate_memory(s2_cfg, exec);
        if (s2_est.budgeted() + dc_auto_mem.total() > budget) {
            state.SkipWithError("skipped: two-stage exceeds memory budget");
            return;
        }

        algorithms::CohFDMTBoxcar stage2(s2_cfg, exec);
        const auto& plan         = stage2.get_plan();
        const SizeType s2_stride = plan.get_stride_nsamps();
        // A temporary: only the engines a pipeline holds count as peak memory.
        const SizeType dc_step =
            algorithms::BasebandDechirp(dc_auto_cfg, exec).get_step_nsamps();
        const SizeType k_stage2 =
            std::max<SizeType>(1, (dc_step + s2_stride - 1) / s2_stride);
        const SizeType dc_out_nsamps = k_stage2 * s2_stride;
        const auto dc_cfg            = make_dechirp_config(dc_out_nsamps);
        const algorithms::BasebandDechirp dc(dc_cfg, exec);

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

        const double data_s =
            static_cast<double>(dc_out_nsamps) * plan.get_tbin();
        const SizeType dc_bytes = dc.get_memory_usage().total();
        const SizeType s2_bytes = stage2.get_memory_usage().budgeted();
        set_boxcar_counters(state, plan, p.n_p, p.dm_width, dc_bytes + s2_bytes,
                            cands, data_s, 0, runs_fused(plan));
        state.counters["stage1_ms"] = stage1_ms;
        state.counters["stage2_ms"] = stage2_ms;
        state.counters["k_stage2"]  = static_cast<double>(k_stage2);
        state.counters["dc_mib"] =
            static_cast<double>(dc_bytes) / (1024.0 * 1024.0);
        state.counters["s2_mib"] =
            static_cast<double>(s2_bytes) / (1024.0 * 1024.0);
        state.counters["dc_nbin"]     = static_cast<double>(dc.get_nbin());
        state.counters["dc_noverlap"] = static_cast<double>(dc.get_noverlap());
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

    const double data_s =
        static_cast<double>(fb.get_block_nsamps()) * fb.get_tbin();
    state.counters["rtf"] = benchmark::Counter(
        data_s, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["data_s"]   = data_s;
    state.counters["nchans"]   = static_cast<double>(fb.get_nchans());
    state.counters["ntime"]    = static_cast<double>(fb.get_output_nsamps());
    state.counters["n_v"]      = static_cast<double>(fb.get_n_v());
    state.counters["tscrunch"] = static_cast<double>(fb.get_tscrunch());
    state.counters["engine_mib"] =
        static_cast<double>(fb.get_memory_usage().total()) / (1024.0 * 1024.0);
    state.counters["output_mib"] =
        static_cast<double>(fb.get_memory_usage().output) / (1024.0 * 1024.0);
    state.counters["nthreads"] = 0;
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
        const auto& plan = search.get_plan();
        const auto d_in  = make_device_packed(search.get_input_size());
        thrust::device_vector<float> d_dmt(search.get_dmt_size());
        const auto din  = dspan_c(d_in);
        const auto dout = dspan(d_dmt);
        search.execute<uint8_t>(din, dout);
        BENCH_GPU_TRY(cudaDeviceSynchronize());
        mem.pause();

        gpu_timed_loop(state, [&] { search.execute<uint8_t>(din, dout); });

        const double data_s =
            static_cast<double>(plan.get_stride_nsamps()) * plan.get_tbin();
        state.counters["rtf"] = benchmark::Counter(
            data_s, benchmark::Counter::kIsIterationInvariantRate);
        state.counters["data_s"] = data_s;
        state.counters["block_s"] =
            static_cast<double>(plan.get_block_nsamps()) * plan.get_tbin();
        state.counters["efficiency"] =
            static_cast<double>(plan.get_stride_nsamps()) /
            static_cast<double>(plan.get_block_nsamps());
        state.counters["nchans"]  = static_cast<double>(plan.get_nchans());
        state.counters["ndm"]     = static_cast<double>(plan.get_ndm());
        state.counters["ndm_coh"] = static_cast<double>(plan.get_ndm_coh());
        state.counters["mbin"]    = static_cast<double>(plan.get_mbin());
        state.counters["engine_mib"] =
            static_cast<double>(search.get_memory_usage().total()) /
            (1024.0 * 1024.0);
        state.counters["nthreads"] = 0;
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void register_gpu() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        return;
    }
    for (const auto& p : single_points(/*gpu=*/true)) {
        benchmark::RegisterBenchmark(
            single_name(DMT_GPU_NAME, p),
            [p](benchmark::State& s) { bench_single_gpu(s, p); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& p : twostage_points(/*gpu=*/true)) {
        benchmark::RegisterBenchmark(
            twostage_name(DMT_GPU_NAME, p),
            [p](benchmark::State& s) { bench_twostage_gpu(s, p); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& v : filterbank_views()) {
        benchmark::RegisterBenchmark(
            filterbank_name(DMT_GPU_NAME, v),
            [v](benchmark::State& s) { bench_filterbank_gpu(s, v); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& p : dense_ref_points()) {
        benchmark::RegisterBenchmark(
            dense_ref_name(DMT_GPU_NAME, p),
            [p](benchmark::State& s) { bench_dense_ref_gpu(s, p); })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_gpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite::cfdmt_boxcar
