// CPU half of dmt_bench_suite; see suite_common.hpp for the configuration.
//
// Every benchmark times steady-state streaming: the engine is constructed and
// its history filled (one execute() for the FDMT engines, as many as a DDMT
// engine needs to return the whole block) outside the timed region, then one
// execute() of one block into a preallocated output is timed.

#include <new>
#include <span>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/algorithms/sdmt.hpp"

#include "suite_common.hpp"
#include "suite_memory.hpp"

namespace dmt::bench_suite {
namespace {

using algorithms::DDMT;
using algorithms::DDMTFFT;
using algorithms::DDMTFFTMethod;
using algorithms::DDMTFFTOptions;
using algorithms::FDMT;
using algorithms::FDMTFFT;
using algorithms::SDMT;

// Skips (without running) a point whose engine is estimated over the budget.
bool skip_if_over_budget(benchmark::State& state,
                         Algo algo,
                         const plans::FDMTPlan& plan,
                         const Point& p,
                         int nthreads) {
    const auto need     = estimate_bytes(algo, plan, p, Exec::cpu(nthreads));
    const double budget = memory_budget_bytes();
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
    return false;
}

void bench_fdmt(benchmark::State& state, Point p, int nthreads) {
    PeakRss mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_budget(state, Algo::kFDMT, plan, p, nthreads)) {
        return;
    }
    FDMT fdmt(kFMin, kFMax, kNchans, p.nsamps, kTsamp, dm_grid(p), true,
              "valid", Exec::cpu(nthreads), 1, algorithms::kFDMTAutoFuse, true,
              0, engine_budget());
    std::vector<float> dmt(plan.get_dmt_size());
    if (p.nbits == 32) {
        const auto wf = make_float_input(kNchans * p.nsamps);
        fdmt.execute(wf, dmt); // warm-up
        for (auto _ : state) {
            fdmt.execute(wf, dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
    } else {
        const auto wf = make_packed_input(packed_bytes(p.nsamps, p.nbits));
        fdmt.execute(std::span<const uint8_t>(wf), p.nbits, dmt);
        for (auto _ : state) {
            fdmt.execute(std::span<const uint8_t>(wf), p.nbits, dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
    }
    set_counters(state, plan, p, nthreads);
    mem.report(state);
}

void bench_fdmt_fft(benchmark::State& state, Point p, int nthreads) {
    PeakRss mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_budget(state, Algo::kFDMTFFTFrac, plan, p, nthreads)) {
        return;
    }
    try {
        FDMTFFT fdmt(kFMin, kFMax, kNchans, p.nsamps, kTsamp, dm_grid(p), true,
                     "valid", Exec::cpu(nthreads), 1, true, {},
                     engine_budget());
        std::vector<float> dmt(plan.get_dmt_size());
        if (p.nbits == 32) {
            const auto wf = make_float_input(kNchans * p.nsamps);
            fdmt.execute(wf, dmt);
            for (auto _ : state) {
                fdmt.execute(wf, dmt);
                benchmark::DoNotOptimize(dmt.data());
            }
        } else {
            // Packed rows are converted to float as they enter the engine.
            const auto wf = make_packed_input(packed_bytes(p.nsamps, p.nbits));
            fdmt.execute(std::span<const uint8_t>(wf), p.nbits, dmt);
            for (auto _ : state) {
                fdmt.execute(std::span<const uint8_t>(wf), p.nbits, dmt);
                benchmark::DoNotOptimize(dmt.data());
            }
        }
    } catch (const std::bad_alloc&) {
        state.SkipWithError("skipped: out of memory");
        return;
    }
    set_counters(state, plan, p, nthreads);
    set_segment_counter(state, plan, Exec::cpu(nthreads));
    mem.report(state);
}

/// DDMT or SDMT (Engine) on the FDMT plan's DM grid.
template <typename Engine, Algo kAlgo>
void bench_ddmt(benchmark::State& state, Point p, int nthreads) {
    PeakRss mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_budget(state, kAlgo, plan, p, nthreads)) {
        return;
    }
    const auto dms = dm_grid(p);
    Engine ddmt(kFMin, kFMax, kNchans, kTsamp, std::span<const float>(dms),
                Exec::cpu(nthreads), p.nbits, {}, 1, std::nullopt,
                engine_budget());
    const auto ndms = dms.size();
    // Cold calls return fewer samples until the history is full; warm calls
    // return nsamps.
    if (p.nbits == 32) {
        const auto wf = make_float_input(kNchans * p.nsamps);
        std::vector<float> dmt(ndms * p.nsamps);
        warm_up_stream(ddmt, p.nsamps, [&](SizeType n) {
            ddmt.execute(wf, std::span<float>(dmt).first(ndms * n));
        });
        for (auto _ : state) {
            ddmt.execute(wf, dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
    } else {
        const auto wf = make_packed_input(packed_bytes(p.nsamps, p.nbits));
        std::vector<int32_t> dmt(ndms * p.nsamps);
        warm_up_stream(ddmt, p.nsamps, [&](SizeType n) {
            ddmt.execute(wf, p.nsamps, std::span<int32_t>(dmt).first(ndms * n));
        });
        for (auto _ : state) {
            ddmt.execute(wf, p.nsamps, dmt);
            benchmark::DoNotOptimize(dmt.data());
        }
    }
    set_counters(state, plan, p, nthreads);
    mem.report(state);
    set_ddmt_rate(state, plan, p);
}

/// DDMT-FFT (NUFFT) on the FDMT plan's DM grid (uniform, so the NUFFT
/// applies), exact fractional delays.
void bench_ddmt_fft(benchmark::State& state, Point p, int nthreads) {
    PeakRss mem;
    mem.begin();
    const auto plan = make_plan(p);
    if (skip_if_over_budget(state, Algo::kDDMTFFT, plan, p, nthreads)) {
        return;
    }
    try {
        const auto dms = dm_grid(p);
        DDMTFFT eng(kFMin, kFMax, kNchans, kTsamp, std::span<const float>(dms),
                    Exec::cpu(nthreads), p.nbits, {}, 1,
                    DDMTFFTOptions{.method           = DDMTFFTMethod::kNUFFT,
                                   .max_memory_bytes = engine_budget()});
        const auto ndms = dms.size();
        std::vector<float> dmt(ndms * p.nsamps);
        if (p.nbits == 32) {
            const auto wf = make_float_input(kNchans * p.nsamps);
            warm_up_stream(eng, p.nsamps, [&](SizeType n) {
                eng.execute(wf, std::span<float>(dmt).first(ndms * n));
            });
            for (auto _ : state) {
                eng.execute(wf, dmt);
                benchmark::DoNotOptimize(dmt.data());
            }
        } else {
            // Packed rows are unpacked straight into the transform rows.
            const auto wf = make_packed_input(packed_bytes(p.nsamps, p.nbits));
            warm_up_stream(eng, p.nsamps, [&](SizeType n) {
                eng.execute(wf, p.nsamps,
                            std::span<float>(dmt).first(ndms * n));
            });
            for (auto _ : state) {
                eng.execute(wf, p.nsamps, dmt);
                benchmark::DoNotOptimize(dmt.data());
            }
        }
    } catch (const std::bad_alloc&) {
        state.SkipWithError("skipped: out of memory");
        return;
    }
    set_counters(state, plan, p, nthreads);
    mem.report(state);
    set_ddmt_rate(state, plan, p);
}

void register_cpu() {
    const int t           = cpu_threads();
    const std::string cpu = fmt::format("cpu{}", t);
    const auto add        = [t](const std::string& name, auto fn, Point p) {
        benchmark::RegisterBenchmark(
            name, [fn, p, t](benchmark::State& s) { fn(s, p, t); })
            ->UseRealTime()
            ->Unit(benchmark::kMillisecond);
    };
    // Every engine at every point: the reference point once, then the rest
    // of each sweep.
    for (const auto sweep :
         {Sweep::kRef, Sweep::kNsamps, Sweep::kNdms, Sweep::kNbits}) {
        for (const auto& p : sweep_points(sweep)) {
            add(bench_name(Algo::kFDMT, cpu, p), bench_fdmt, p);
            add(bench_name(Algo::kFDMTFFTFrac, cpu, p), bench_fdmt_fft, p);
            add(bench_name(Algo::kDDMT, cpu, p), bench_ddmt<DDMT, Algo::kDDMT>,
                p);
            add(bench_name(Algo::kSDMT, cpu, p), bench_ddmt<SDMT, Algo::kSDMT>,
                p);
            add(bench_name(Algo::kDDMTFFT, cpu, p), bench_ddmt_fft, p);
        }
    }
}

[[maybe_unused]] const bool kRegistered = [] {
    register_cpu();
    return true;
}();

} // namespace
} // namespace dmt::bench_suite
