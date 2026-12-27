// CPU half of the GUPPI baseband search matrix suite (run_suite.py --suite
// cfdmt_boxcar; see suite_cfdmt_boxcar_common.hpp).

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
        if (skip_over_search_budget(state, est.budgeted(), budget)) {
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
    const auto exec = Exec::cpu(nthreads);
    try {
        auto stages = make_twostage(state, p, exec);
        if (!stages) {
            return;
        }
        auto& stage2            = stages->search;
        const auto& dc          = stages->dechirp;
        const SizeType k_stage2 = stages->k_stage2;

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

        set_twostage_counters(state, *stages, p,
                              stage2.get_memory_usage().total(), cands,
                              stage1_ms, stage2_ms, nthreads);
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
    set_filterbank_counters(state, fb, nthreads);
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
        const auto in = make_packed_input(search.get_input_size());
        std::vector<float> dmt(search.get_dmt_size());
        search.execute<uint8_t>(std::span<const uint8_t>(in), dmt);
        for (auto _ : state) {
            search.execute<uint8_t>(std::span<const uint8_t>(in), dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
        set_dense_counters(state, search, nthreads);
        mem.report(state);
    } catch (const std::exception& e) {
        state.SkipWithError(fmt::format("skipped: {}", e.what()));
    }
}

void register_cpu() {
    const int t           = cpu_threads();
    const std::string tag = fmt::format("cpu{}", t);
    const auto add = [t](const std::string& name, auto fn, const auto& point) {
        benchmark::RegisterBenchmark(
            name, [fn, point, t](benchmark::State& s) { fn(s, point, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    };
    for (const auto& p : matrix_points({64, 32, 16})) {
        add(single_name(tag, p), bench_single_cpu, p);
    }
    for (const auto& p : matrix_points({16, 8})) {
        add(twostage_name(tag, p), bench_twostage_cpu, p);
    }
    for (const auto& v : filterbank_views()) {
        add(filterbank_name(tag, v), bench_filterbank_cpu, v);
    }
    for (const auto& p : dense_ref_points()) {
        add(dense_ref_name(tag, p), bench_dense_ref_cpu, p);
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_cpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite::cfdmt_boxcar
