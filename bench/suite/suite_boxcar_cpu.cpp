// CPU half of the boxcar suite (run_suite.py --suite boxcar): streaming
// FDMTBoxcar at the reference point of the selected configuration
// (DMT_BENCH_CONFIG), float32 and packed 8-bit, at the preset's subband
// depth, boxcars to 100 ms at the preset's width spacings. parkes_uwl runs
// only the real-time sweep (BM_fdmt_boxcar_rt, suite_common.hpp): depth 4 at
// 64, 256, 512 and 1024 us on 2.097 s blocks; its 64 us point is the
// reference point.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/algorithms/fdmt_boxcar.hpp"

#include "dmt/boxcar.hpp"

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
        const char* chunk_env = std::getenv("DMT_BENCH_CHUNK"); // NOLINT
        const SizeType chunk =
            chunk_env != nullptr ? static_cast<SizeType>(std::stoull(chunk_env))
                                 : SizeType{0};
        try {
            ctx->search = std::make_unique<algorithms::FDMTBoxcar>(
                std::move(plan), config, true, Exec::cpu(threads), 1,
                algorithms::kFDMTAutoFuse, chunk, engine_budget());
        } catch (const std::invalid_argument& e) {
            ctx->error = e.what();
            return ctx;
        }
        std::mt19937 random(42);
        std::normal_distribution<float> noise;
        if (packed) {
            const SizeType row_bytes = ((block * config.input_nbits) + 7) / 8;
            ctx->packed_input.resize(nchans * row_bytes);
            if (config.input_nbits == 4) {
                for (auto& x : ctx->packed_input) {
                    const auto lo = static_cast<uint8_t>(std::clamp(
                        std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
                    const auto hi = static_cast<uint8_t>(std::clamp(
                        std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
                    x             = static_cast<uint8_t>(lo | (hi << 4U));
                }
            } else {
                for (auto& x : ctx->packed_input) {
                    x = static_cast<uint8_t>(
                        std::clamp(std::round(127.0F + 12.0F * noise(random)),
                                   0.0F, 255.0F));
                }
            }
        } else {
            ctx->input.resize(nchans * block);
            for (auto& x : ctx->input) {
                x = noise(random);
            }
        }
        uint64_t warmup = 1;
        for (const auto& plane : ctx->search->get_search_plans()) {
            for (const auto support : plane.warmup_samples) {
                warmup = std::max(warmup, support + plane.widths.back() - 1);
            }
        }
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
    float detect_thresh          = 6.0F,
    float dm_max                 = kDmMaxRef) {
    const auto& cfg = suite_config();
    const Point point{Sweep::kNdms, cfg.nsamps_ref, dm_max, input_nbits};
    auto plan   = make_plan(point, subband_depth);
    float mean  = 0.0F;
    float sigma = 1.0F;
    if (input_nbits == 8) {
        mean  = 127.0F;
        sigma = 12.0F;
    } else if (input_nbits == 4) {
        mean  = 7.0F;
        sigma = 2.0F;
    }
    // The GPU benchmark's width sets (boxcars up to 100 ms), default threshold
    // 6, per-width peaks. Input preparation and construction are not timed.
    const BoxcarConfig boxcar{.max_boxcar    = max_boxcar_100ms(),
                              .wtsp          = wtsp,
                              .detect_thresh = detect_thresh,
                              .noise_sigma   = sigma,
                              .peak_mode =
                                  PeakFindingMode::kContiguousPeakPerWidth,
                              .max_candidates   = 131072,
                              .max_cands_per_dm = 4096,
                              .skip_cold_prefix = true,
                              .input_nbits      = input_nbits,
                              .input_mean       = mean,
                              .use_trapezoid    = trapezoid,
                              .overflow_policy  = OverflowPolicy::kDropNew,
                              .screen_mode      = screen_mode};
    const auto input_size = cfg.nchans * cfg.nsamps_ref;
    auto ctx = cpu_context(fmt::format("stream/{}/{}/{}/{}/{}/{}/{}/{}", wtsp,
                                       subband_depth, threads, input_nbits,
                                       screen_mode_name(screen_mode), trapezoid,
                                       detect_thresh, dm_max),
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
    set_counters(state, search.get_plan(), point, threads);
    const auto memory = search.get_memory_usage();
    const double block_seconds =
        static_cast<double>(cfg.nsamps_ref) * cfg.tsamp;
    const SizeType input_bytes        = input_nbits != 32
                                            ? ctx->packed_input.size()
                                            : ctx->input.size() * sizeof(float);
    state.counters["realtime_factor"] = benchmark::Counter(
        block_seconds, benchmark::Counter::kIsIterationInvariantRate);
    state.counters["working_bytes"] =
        static_cast<double>(memory.total() + input_bytes);
    state.counters["engine_bytes"] = static_cast<double>(memory.total());
    state.counters["input_nbits"]  = static_cast<double>(input_nbits);
    state.counters["root_output_bytes_avoided"] =
        static_cast<double>(search.get_plan().get_dmt_size() * sizeof(float));
    state.counters["max_boxcar"] = static_cast<double>(boxcar.max_boxcar);
    state.counters["nwidths"] =
        static_cast<double>(search.get_search_plans().front().widths.size());
    state.counters["subband_depth"] = static_cast<double>(subband_depth);
    state.counters["screen_mode"]   = static_cast<double>(screen_mode);
    state.counters["use_trapezoid"] = trapezoid ? 1.0 : 0.0;
    state.counters["chunk_nsamps"] =
        static_cast<double>(search.get_chunk_nsamps());
    state.counters["fuse_levels"] =
        static_cast<double>(search.get_fuse_levels());
    state.counters["search_latency"] =
        static_cast<double>(search.get_search_latency());
    SizeType rows = 0;
    for (const auto& plane : search.get_search_plans()) {
        rows += plane.dm_grid.size();
    }
    state.counters["search_rows"]   = static_cast<double>(rows);
    state.counters["detect_thresh"] = static_cast<double>(detect_thresh);
    state.counters["candidates_per_block"] =
        static_cast<double>(result.emitted_count);
    state.counters["total_detected"] =
        static_cast<double>(result.total_detected);
    ctx->mem.report(state);
    state.SetItemsProcessed(state.iterations() *
                            static_cast<int64_t>(input_size));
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
    const BoxcarConfig config{
        .max_boxcar       = rt_max_boxcar(p),
        .wtsp             = kRtWtsp,
        .detect_thresh    = 6.0F,
        .noise_sigma      = packed ? 12.0F : 1.0F,
        .peak_mode        = PeakFindingMode::kContiguousPeakPerWidth,
        .max_candidates   = 131072,
        .max_cands_per_dm = 4096,
        .skip_cold_prefix = true,
        .input_nbits      = packed ? SizeType{8} : SizeType{32},
        .input_mean       = packed ? 127.0F : 0.0F,
        .use_trapezoid    = trapezoid,
        .overflow_policy  = OverflowPolicy::kDropNew,
        .screen_mode      = screen_mode};
    const SizeType n = kNchans * p.nsamps;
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
    const auto mem    = search.get_memory_usage();
    const auto& rplan = search.get_plan();
    state.counters["realtime_factor"] =
        benchmark::Counter(static_cast<double>(p.nsamps) * p.tsamp,
                           benchmark::Counter::kIsIterationInvariantRate);
    state.counters["working_bytes"] = static_cast<double>(
        mem.total() + n * (packed ? sizeof(uint8_t) : sizeof(float)));
    state.counters["engine_bytes"]  = static_cast<double>(mem.total());
    state.counters["tsamp"]         = p.tsamp;
    state.counters["nsamps"]        = static_cast<double>(p.nsamps);
    state.counters["block_s"]       = static_cast<double>(p.nsamps) * p.tsamp;
    state.counters["ndms"]          = static_cast<double>(rplan.get_dmt_ndms());
    state.counters["dt_max"]        = static_cast<double>(rplan.get_dt_max());
    state.counters["subband_depth"] = static_cast<double>(kRtSubbandDepth);
    state.counters["max_boxcar"]    = static_cast<double>(rt_max_boxcar(p));
    state.counters["nwidths"] =
        static_cast<double>(search.get_search_plans().front().widths.size());
    state.counters["input_nbits"]   = packed ? 8 : 32;
    state.counters["screen_mode"]   = static_cast<double>(screen_mode);
    state.counters["use_trapezoid"] = trapezoid ? 1.0 : 0.0;
    state.counters["threads"]       = threads;
    state.counters["chunk_nsamps"] =
        static_cast<double>(search.get_chunk_nsamps());
    SizeType rows = 0;
    for (const auto& plane : search.get_search_plans()) {
        rows += plane.dm_grid.size();
    }
    state.counters["search_rows"] = static_cast<double>(rows);
    ctx->mem.report(state);
    state.SetItemsProcessed(state.iterations() * static_cast<int64_t>(n));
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
        // Sweep subband depths 0..subband_depth at wtsp=1.5; keep wtsp=1.0 at
        // full band (sb=0) only so the suite stays fast.
        std::vector<SizeType> depths{0};
        if (wtsp == kRtWtsp) {
            for (SizeType d = 1; d <= suite_config().subband_depth; ++d) {
                depths.push_back(d);
            }
        }
        if (const char* env = std::getenv("DMT_BENCH_SB")) { // NOLINT
            const auto sb = static_cast<SizeType>(std::stoul(env));
            if (std::find(depths.begin(), depths.end(), sb) == depths.end()) {
                depths.push_back(sb);
            }
        }
        const std::vector<SizeType> bit_widths =
            wtsp == kRtWtsp ? std::vector<SizeType>{32, 8, 4}
                            : std::vector<SizeType>{32, 8};
        for (const auto sb : depths) {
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
