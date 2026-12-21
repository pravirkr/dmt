// CPU multi-beam FDMTBoxcar study (run_studies.py --only cpu_multibeam*):
// compares inline beam-parallel execution (nbeams > 1) against a single shared
// engine with external BeamState(kHost) swapped sequentially via execute_batch.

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
#include "dmt/common/beam_state.hpp"

#include "dmt/boxcar.hpp"

#include "suite_common.hpp"
#include "suite_memory.hpp"

namespace dmt::bench_suite {
namespace {

SizeType multibeam_nbits() {
    const char* env = std::getenv("DMT_BENCH_MULTIBEAM_NBITS"); // NOLINT
    if (env != nullptr && *env != '\0') {
        return static_cast<SizeType>(std::stoull(env));
    }
    return SizeType{4};
}

BoxcarConfig make_mb_config(SizeType input_nbits) {
    float mean  = 0.0F;
    float sigma = 1.0F;
    if (input_nbits == 8) {
        mean  = 127.0F;
        sigma = 12.0F;
    } else if (input_nbits == 4) {
        mean  = 7.0F;
        sigma = 2.0F;
    }
    return BoxcarConfig{.max_boxcar    = max_boxcar_100ms(),
                        .wtsp          = kRtWtsp,
                        .detect_thresh = 6.0F,
                        .noise_sigma   = sigma,
                        .peak_mode = PeakFindingMode::kContiguousPeakPerWidth,
                        .max_candidates   = 131072,
                        .max_cands_per_dm = 4096,
                        .skip_cold_prefix = true,
                        .input_nbits      = input_nbits,
                        .input_mean       = mean,
                        .use_trapezoid    = false,
                        .overflow_policy  = OverflowPolicy::kDropNew,
                        .screen_mode      = BoxcarScreenMode::kAuto};
}

std::vector<uint8_t> make_cpu_packed_slab(SizeType nbeams,
                                          SizeType nchans,
                                          SizeType block,
                                          SizeType nbits) {
    const SizeType row_bytes = ((block * nbits) + 7) / 8;
    const SizeType per_beam  = nchans * row_bytes;
    std::vector<uint8_t> one_beam(per_beam);
    std::mt19937 random(42);
    std::normal_distribution<float> noise;
    if (nbits == 4) {
        for (auto& x : one_beam) {
            const auto lo = static_cast<uint8_t>(std::clamp(
                std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
            const auto hi = static_cast<uint8_t>(std::clamp(
                std::round(7.0F + 2.0F * noise(random)), 0.0F, 15.0F));
            x             = static_cast<uint8_t>(lo | (hi << 4U));
        }
    } else {
        for (auto& x : one_beam) {
            x = static_cast<uint8_t>(std::clamp(
                std::round(127.0F + 12.0F * noise(random)), 0.0F, 255.0F));
        }
    }
    std::vector<uint8_t> slab(nbeams * per_beam);
    for (SizeType b = 0; b < nbeams; ++b) {
        std::copy(one_beam.begin(), one_beam.end(),
                  slab.begin() + static_cast<std::ptrdiff_t>(b * per_beam));
    }
    return slab;
}

uint64_t cpu_warmup_samples(std::span<const plans::BoxcarPlanePlan> planes) {
    uint64_t warmup = 1;
    for (const auto& plane : planes) {
        for (const auto support : plane.warmup_samples) {
            warmup = std::max(warmup, support + plane.widths.back() - 1);
        }
    }
    return warmup;
}

void bench_multibeam_cpu(benchmark::State& state,
                         bool use_beam_state,
                         SizeType subband_depth,
                         SizeType nbeams,
                         SizeType input_nbits,
                         int threads) {
    context_slot() = {};
    PeakRss mem;
    mem.begin();
    const auto& cfg = suite_config();
    const Point point{Sweep::kNdms, cfg.nsamps_ref, cfg.dm_max_ref,
                      input_nbits};
    auto plan         = make_plan(point, subband_depth);
    const auto config = make_mb_config(input_nbits);

    const SizeType engine_nbeams = use_beam_state ? SizeType{1} : nbeams;
    std::unique_ptr<algorithms::FDMTBoxcar> search;
    try {
        search = std::make_unique<algorithms::FDMTBoxcar>(
            std::move(plan), config, true, Exec::cpu(threads), engine_nbeams,
            algorithms::kFDMTAutoFuse, 0, engine_budget());
    } catch (const std::exception& e) {
        state.SkipWithError(e.what());
        return;
    }

    const SizeType per_beam_bytes =
        cfg.nchans * (((cfg.nsamps_ref * input_nbits) + 7) / 8);
    const SizeType slab_beams =
        use_beam_state ? std::min<SizeType>(nbeams, 8) : nbeams;
    auto slab = make_cpu_packed_slab(slab_beams, cfg.nchans, cfg.nsamps_ref,
                                     input_nbits);

    std::vector<BeamState> states;
    std::vector<BeamState*> ptrs;
    if (use_beam_state) {
        try {
            states = search->create_beam_states(nbeams, BeamStorage::kHost);
        } catch (const std::exception& e) {
            state.SkipWithError(e.what());
            return;
        }
        ptrs.reserve(nbeams);
        for (auto& st : states) {
            ptrs.push_back(&st);
        }
    }

    const auto run_once = [&] {
        if (!use_beam_state) {
            auto r = search->execute(std::span<const uint8_t>(slab));
            benchmark::DoNotOptimize(r.total_detected);
        } else {
            for (SizeType off = 0; off < nbeams; off += slab_beams) {
                const SizeType cnt = std::min(slab_beams, nbeams - off);
                search->execute_batch(
                    std::span<const uint8_t>(slab.data(), cnt * per_beam_bytes),
                    std::span<BeamState* const>(ptrs.data() + off, cnt));
            }
            benchmark::DoNotOptimize(states.back().result()->total_detected);
        }
    };

    const uint64_t warmup = cpu_warmup_samples(search->get_search_plans());
    for (uint64_t filled = 0; filled < warmup; filled += cfg.nsamps_ref) {
        run_once();
    }

    for (auto _ : state) {
        run_once();
    }

    const auto usage = search->get_memory_usage();
    const SizeType state_bytes =
        use_beam_state ? search->beam_state_bytes() : 0;
    const double block_seconds =
        static_cast<double>(cfg.nsamps_ref) * cfg.tsamp;
    set_counters(state, search->get_plan(), point, threads);
    state.counters["nbeams"]           = static_cast<double>(nbeams);
    state.counters["subband_depth"]    = static_cast<double>(subband_depth);
    state.counters["input_nbits"]      = static_cast<double>(input_nbits);
    state.counters["engine_bytes"]     = static_cast<double>(usage.total());
    state.counters["beam_state_bytes"] = static_cast<double>(state_bytes);
    state.counters["total_state_bytes"] =
        static_cast<double>(state_bytes * nbeams);
    state.counters["chunk_nsamps"] =
        static_cast<double>(search->get_chunk_nsamps());
    state.counters["realtime_factor"] =
        benchmark::Counter(block_seconds * static_cast<double>(nbeams),
                           benchmark::Counter::kIsIterationInvariantRate);
    mem.report(state);
    state.SetItemsProcessed(
        state.iterations() *
        static_cast<int64_t>(nbeams * cfg.nchans * cfg.nsamps_ref));
}

[[maybe_unused]] const bool kMultibeamCpuRegistered = [] {
    if (rt_sweep_enabled()) {
        return false;
    }
    const auto cfg       = suite_config().name;
    const int threads    = cpu_threads();
    const SizeType nbits = multibeam_nbits();
    std::vector<SizeType> depths{0};
    if (suite_config().subband_depth != 0) {
        depths.push_back(suite_config().subband_depth);
    }
    for (const auto sb : depths) {
        for (const bool use_state : {false, true}) {
            const std::string_view mode = use_state ? "host_state" : "inline";
            for (const SizeType nbeams :
                 {SizeType{1}, SizeType{8}, SizeType{32}}) {
                benchmark::RegisterBenchmark(
                    fmt::format("BM_multibeam/{}/cpu{}/{}/uint{}/sb:{}/"
                                "nbeams:{}",
                                cfg, threads, mode, nbits, sb, nbeams),
                    [use_state, sb, nbeams, nbits,
                     threads](benchmark::State& s) {
                        bench_multibeam_cpu(s, use_state, sb, nbeams, nbits,
                                            threads);
                    })
                    ->UseRealTime()
                    ->Unit(benchmark::kMillisecond);
            }
        }
    }
    return true;
}();

} // namespace
} // namespace dmt::bench_suite
