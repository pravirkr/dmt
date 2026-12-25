// CPU half of the GUPPI baseband search matrix suite (run_suite.py --suite
// cfdmt_boxcar; see suite_cfdmt_boxcar_common.hpp).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/algorithms/cfdmt_boxcar.hpp"

#include "suite_cfdmt_boxcar_common.hpp"
#include "suite_memory.hpp"

namespace dmt::bench_suite::cfdmt_boxcar {
namespace {

void bench_single_cpu(benchmark::State& state,
                      const MatrixPoint& p,
                      int nthreads) {
    PeakRss mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto cfg        = make_single_config(p, budget);
    const auto exec       = Exec::cpu(nthreads);
    try {
        const auto est = algorithms::CohFDMTBoxcar::estimate_memory(cfg, exec);
        if (est.budgeted() > budget) {
            state.SkipWithError(
                fmt::format("skipped: needs {:.2f} GiB, over {:.1f} GiB budget",
                            static_cast<double>(est.budgeted()) / 1.073741824E9,
                            static_cast<double>(budget) / 1.073741824E9));
            return;
        }
        algorithms::CohFDMTBoxcar search(cfg, exec);
        const auto& plan = search.get_plan();
        const auto in    = make_packed_input(search.get_input_size());
        const auto warm = search.execute<uint8_t>(std::span<const uint8_t>(in));
        SizeType cands  = warm.candidates.size();
        for (auto _ : state) {
            const auto res =
                search.execute<uint8_t>(std::span<const uint8_t>(in));
            cands = res.candidates.size();
            benchmark::DoNotOptimize(res.candidates.data());
        }
        const double data_s =
            static_cast<double>(plan.get_stride_nsamps()) * plan.get_tbin();
        set_boxcar_counters(state, plan, p.n_p, p.dm_width,
                            search.get_memory_usage().total(), cands, data_s,
                            nthreads);
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void bench_twostage_cpu(benchmark::State& state,
                        const MatrixPoint& p,
                        int nthreads) {
    PeakRss mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto exec       = Exec::cpu(nthreads);
    try {
        // Measure stage-1 natural step length via an auto-sized config.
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
        const auto& plan = stage2.get_plan();

        // Size Stage 1 to produce k * s2_stride valid complex samples per call
        // with k >= 1 chosen so Stage 1 outputs at least one full FFT step.
        const SizeType s2_stride = plan.get_stride_nsamps();
        // A temporary: only the engines a pipeline holds count as peak memory.
        const SizeType dc_step =
            algorithms::BasebandDechirp(dc_auto_cfg, exec).get_step_nsamps();
        const SizeType k_stage2 =
            std::max<SizeType>(1, (dc_step + s2_stride - 1) / s2_stride);
        const SizeType dc_out_nsamps = k_stage2 * s2_stride;
        const auto dc_cfg            = make_dechirp_config(dc_out_nsamps);
        const algorithms::BasebandDechirp dc(dc_cfg, exec);

        const auto raw_in = make_packed_input(dc.get_input_size());
        std::vector<ComplexType> dc_out(dc.get_output_size());
        const auto s2_in =
            make_complex_input(stage2.get_input_size() / sizeof(ComplexType));

        // Warm-up both stages.
        dc.execute<uint8_t>(std::span<const uint8_t>(raw_in), dc_out);
        const auto warm =
            stage2.execute<ComplexType>(std::span<const ComplexType>(s2_in));
        SizeType cands = warm.candidates.size();

        double stage1_ms = 0.0;
        double stage2_ms = 0.0;
        for (auto _ : state) {
            const auto t0 = std::chrono::steady_clock::now();
            dc.execute<uint8_t>(std::span<const uint8_t>(raw_in), dc_out);
            const auto t1 = std::chrono::steady_clock::now();
            for (SizeType i = 0; i < k_stage2; ++i) {
                const auto res = stage2.execute<ComplexType>(
                    std::span<const ComplexType>(s2_in));
                cands = res.candidates.size();
                benchmark::DoNotOptimize(res.candidates.data());
            }
            const auto t2 = std::chrono::steady_clock::now();
            stage1_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            stage2_ms =
                std::chrono::duration<double, std::milli>(t2 - t1).count();
            benchmark::DoNotOptimize(dc_out.data());
        }

        const double data_s =
            static_cast<double>(dc_out_nsamps) * plan.get_tbin();
        const SizeType dc_bytes = dc.get_memory_usage().total();
        const SizeType s2_bytes = stage2.get_memory_usage().total();
        set_boxcar_counters(state, plan, p.n_p, p.dm_width, dc_bytes + s2_bytes,
                            cands, data_s, nthreads);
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

void bench_filterbank_cpu(benchmark::State& state,
                          const FilterbankView& v,
                          int nthreads) {
    PeakRss mem;
    mem.begin();
    const auto cfg  = make_filterbank_config(v);
    const auto exec = Exec::cpu(nthreads);
    const algorithms::BasebandFilterbank fb(cfg, exec);
    const auto in = make_packed_input(fb.get_input_size());
    std::vector<float> out(fb.get_output_size());
    fb.execute<uint8_t>(std::span<const uint8_t>(in), out);
    for (auto _ : state) {
        fb.execute<uint8_t>(std::span<const uint8_t>(in), out);
        benchmark::DoNotOptimize(out.data());
    }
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
    state.counters["nthreads"] = static_cast<double>(nthreads);
    mem.report(state);
}

void bench_dense_ref_cpu(benchmark::State& state,
                         const DenseRefPoint& p,
                         int nthreads) {
    PeakRss mem;
    mem.begin();
    const SizeType budget = engine_budget();
    const auto cfg        = make_dense_config(p, budget);
    const auto exec       = Exec::cpu(nthreads);
    try {
        const algorithms::CohFDMT search(cfg, exec);
        const auto& plan = search.get_plan();
        const auto in    = make_packed_input(search.get_input_size());
        std::vector<float> dmt(search.get_dmt_size());
        search.execute<uint8_t>(std::span<const uint8_t>(in), dmt);
        for (auto _ : state) {
            search.execute<uint8_t>(std::span<const uint8_t>(in), dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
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
        state.counters["nthreads"] = static_cast<double>(nthreads);
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void register_cpu() {
    const int t           = cpu_threads();
    const std::string tag = fmt::format("cpu{}", t);
    for (const auto& p : single_points(/*gpu=*/false)) {
        benchmark::RegisterBenchmark(
            single_name(tag, p),
            [p, t](benchmark::State& s) { bench_single_cpu(s, p, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& p : twostage_points(/*gpu=*/false)) {
        benchmark::RegisterBenchmark(
            twostage_name(tag, p),
            [p, t](benchmark::State& s) { bench_twostage_cpu(s, p, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& v : filterbank_views()) {
        benchmark::RegisterBenchmark(
            filterbank_name(tag, v),
            [v, t](benchmark::State& s) { bench_filterbank_cpu(s, v, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    }
    for (const auto& p : dense_ref_points()) {
        benchmark::RegisterBenchmark(
            dense_ref_name(tag, p),
            [p, t](benchmark::State& s) { bench_dense_ref_cpu(s, p, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_cpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite::cfdmt_boxcar
