// CPU half of the boxcar suite (run_suite.py --suite boxcar): streaming
// FDMTBoxcar at the reference point of the selected configuration
// (DMT_BENCH_CONFIG) at subband depths 0..max, float32, 8-bit and 4-bit,
// boxcars to 100 ms at the preset's width spacings. parkes_uwl runs
// only the real-time sweep (BM_fdmt_boxcar_rt, suite_common.hpp): depth 4 at
// 64, 256, 512 and 1024 us on 2.097 s blocks; its 64 us point is the
// reference point.

#include <cmath>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/fdmt_boxcar.hpp"

#include "lib/internal/boxcar.hpp"

#include "suite_common.hpp"
#include "suite_memory.hpp"

namespace dmt::bench_suite {
namespace {

/// A warmed FDMTBoxcar and its noise input, built once per benchmark point
/// (cached_context): construction, input generation and the history fill
/// (several blocks on parkes_uwl) are untimed.
struct CpuContext {
    std::unique_ptr<algorithms::FDMTBoxcar> search;
    std::vector<float> input;
    std::vector<uint8_t> packed_input;
    std::string error;
    /// Peak RSS from construction through warm-up and the timed blocks.
    PeakRss mem;
    CandidateResultView run() {
        return packed_input.empty()
                   ? search->execute(std::span<const float>(input))
                   : search->execute(std::span<const uint8_t>(packed_input));
    }
};

std::shared_ptr<CpuContext> cpu_context(const std::string& key,
                                        plans::FDMTPlan plan,
                                        const BoxcarConfig& config,
                                        int threads) {
    return cached_context<CpuContext>(key, [&] {
        auto ctx = std::make_shared<CpuContext>();
        ctx->mem.begin();
        const bool packed     = config.input_nbits != 32;
        const SizeType nchans = plan.get_nchans();
        const SizeType block  = plan.get_nsamps();
        // FDMTBoxcar holds itself to the suite budget (engine_budget(),
        // 10 GiB by default): a configuration it rejects is reported as
        // skipped.
        const SizeType chunk = bench_chunk();
        try {
            ctx->search = std::make_unique<algorithms::FDMTBoxcar>(
                std::move(plan), config, true, Exec::cpu(threads), 1,
                algorithms::kFDMTAutoFuse, chunk, engine_budget());
        } catch (const std::invalid_argument& e) {
            ctx->error = e.what();
            return ctx;
        }
        if (packed) {
            const SizeType row_bytes = ((block * config.input_nbits) + 7) / 8;
            ctx->packed_input =
                make_cpu_packed_noise(nchans * row_bytes, config.input_nbits);
        } else {
            std::mt19937 random(42);
            std::normal_distribution<float> noise;
            ctx->input.resize(nchans * block);
            for (auto& x : ctx->input) {
                x = noise(random);
            }
        }
        const uint64_t warmup =
            boxcar_warmup_samples(ctx->search->get_search_plans());
        // Every selected DM/width window valid (parkes_uwl: ~8 blocks).
        for (uint64_t filled = 0; filled < warmup; filled += block) {
            (void)ctx->run();
        }
        return ctx;
    });
}

void bench_fdmt_boxcar_stream(
    benchmark::State& state,
    int threads,
    float wtsp,
    SizeType subband_depth,
    SizeType input_nbits         = 32,
    BoxcarScreenMode screen_mode = BoxcarScreenMode::kAuto,
    bool trapezoid               = false,
    float detect_thresh          = 6.0F) {
    const Point point{Sweep::kNdms, kNsampsRef, kDmMaxRef, input_nbits};
    auto plan = make_plan(point, subband_depth);
    // The GPU benchmark's width sets (boxcars up to 100 ms), default threshold
    // 6, per-width peaks. Input preparation and construction are not timed.
    const BoxcarConfig boxcar = make_suite_boxcar_config(
        wtsp, input_nbits, 4096, screen_mode, trapezoid, detect_thresh);
    auto ctx = cpu_context(fmt::format("stream/{}/{}/{}/{}/{}/{}/{}/{}", wtsp,
                                       subband_depth, threads, input_nbits,
                                       screen_mode_name(screen_mode), trapezoid,
                                       detect_thresh, kDmMaxRef),
                           std::move(plan), boxcar, threads);
    if (!ctx->error.empty()) {
        state.SkipWithError(ctx->error);
        return;
    }
    auto& search = *ctx->search;
    CandidateResultView result;
    for (auto _ : state) {
        result = ctx->run();
        benchmark::DoNotOptimize(result.candidates.data());
        benchmark::DoNotOptimize(result.total_detected);
        if (detect_thresh >= 6.0F && result.overflowed()) {
            state.SkipWithError("FDMTBoxcar candidate capacity exhausted");
            break;
        }
    }
    set_stream_counters(state, search, boxcar, point,
                        input_nbits != 32 ? ctx->packed_input.size()
                                          : ctx->input.size() * sizeof(float),
                        result, threads);
    state.counters["root_output_bytes_avoided"] =
        static_cast<double>(search.get_plan().get_dmt_size() * sizeof(float));
    ctx->mem.report(state);
}

/// One real-time sweep point, default memory budget; histories filled
/// outside the timed region.
void bench_rt_cpu(benchmark::State& state,
                  RtPoint p,
                  bool packed,
                  int threads,
                  BoxcarScreenMode screen_mode = BoxcarScreenMode::kAuto,
                  bool trapezoid               = false) {
    auto plan = make_rt_plan(p);
    const auto config =
        make_rt_boxcar_config(p, packed, 4096, screen_mode, trapezoid);
    auto ctx =
        cpu_context(fmt::format("{}/{}/{}", rt_name("cpu", p, packed),
                                screen_mode_name(screen_mode), trapezoid),
                    std::move(plan), config, threads);
    if (!ctx->error.empty()) {
        state.SkipWithError(ctx->error);
        return;
    }
    auto& search = *ctx->search;
    for (auto _ : state) {
        auto r = ctx->run();
        benchmark::DoNotOptimize(r.total_detected);
    }
    set_rt_counters(state, search, config,
                    packed ? ctx->packed_input.size()
                           : ctx->input.size() * sizeof(float));
    state.counters["threads"] = threads;
    ctx->mem.report(state);
}

[[maybe_unused]] const bool kStreamRegistered = [] {
    // parkes_uwl: the real-time sweep's 64 us point is this reference point
    // (depth 4, wtsp 1.5); its blocks take 5-20 s on 8 threads after ~8
    // warm-up blocks, so it is measured once, there.
    if (rt_sweep_enabled()) {
        return false;
    }
    const int threads                           = cpu_threads();
    const std::vector<BoxcarScreenMode> screens = boxcar_screen_modes();
    const std::vector<bool> trapezoids          = boxcar_trapezoid_modes();
    const std::vector<float> thresholds         = boxcar_thresh_modes();
    for (const float wtsp : wtsp_sweep()) {
        const std::vector<SizeType> bit_widths =
            wtsp == kRtWtsp ? std::vector<SizeType>{32, 8, 4}
                            : std::vector<SizeType>{32, 8};
        for (const auto sb : boxcar_depths(wtsp)) {
            const std::string sb_tag = fmt::format("/sb:{}", sb);
            for (const SizeType nbits : bit_widths) {
                const std::string bit_tag =
                    nbits == 32 ? std::string{} : fmt::format("uint{}/", nbits);
                for (const float thresh : thresholds) {
                    for (const bool trap : trapezoids) {
                        for (const auto screen : screens) {
                            benchmark::RegisterBenchmark(
                                fmt::format(
                                    "BM_fdmt_boxcar_stream/{}/{}wtsp:{:g}{}/"
                                    "cpu{}{}",
                                    suite_config().name, bit_tag, wtsp, sb_tag,
                                    threads,
                                    boxcar_mode_suffix(screen, trap, thresh)),
                                [threads, wtsp, sb, nbits, screen, trap,
                                 thresh](benchmark::State& state) {
                                    bench_fdmt_boxcar_stream(
                                        state, threads, wtsp, sb, nbits, screen,
                                        trap, thresh);
                                })
                                ->UseRealTime()
                                ->Unit(benchmark::kMillisecond);
                        }
                    }
                }
            }
        }
    }
    return true;
}();

[[maybe_unused]] const bool kRtRegistered = [] {
    if (!rt_sweep_enabled()) {
        return false;
    }
    const int threads                           = cpu_threads();
    const std::vector<BoxcarScreenMode> screens = boxcar_screen_modes();
    const std::vector<bool> trapezoids          = boxcar_trapezoid_modes();
    for (const auto& p : rt_points()) {
        for (const bool packed : {true, false}) {
            for (const bool trap : trapezoids) {
                for (const auto screen : screens) {
                    benchmark::RegisterBenchmark(
                        fmt::format(
                            "{}{}",
                            rt_name(fmt::format("cpu{}", threads), p, packed),
                            boxcar_mode_suffix(screen, trap)),
                        [p, packed, threads, screen,
                         trap](benchmark::State& s) {
                            bench_rt_cpu(s, p, packed, threads, screen, trap);
                        })
                        ->UseRealTime()
                        ->Unit(benchmark::kMillisecond);
                }
            }
        }
    }
    return true;
}();

} // namespace
} // namespace dmt::bench_suite
