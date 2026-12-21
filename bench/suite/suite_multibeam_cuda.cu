// GPU multi-beam FDMTBoxcar study (run_studies.py --only gpu_multibeam*):
// compares inline nbeams, BeamStorage::kDevice, and BeamStorage::kPinnedHost
// on one shared GPU engine (10 GiB budget), sweeping nbeams to show flat O(1)
// VRAM and aggregate real-time beams per GPU.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>
#include <fmt/format.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>

#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/common/beam_state.hpp"

#include "dmt/boxcar.hpp"
#include "dmt/gpu_compat.cuh"

#include "bench_gpu_utils.cuh"
#include "suite/suite_common.hpp"
#include "suite/suite_memory_gpu.cuh"

namespace dmt::bench_suite {
namespace {

using algorithms::FDMTBoxcar;

enum class MbMode : uint8_t {
    kInline,
    kDeviceState,
    kPinnedHostState,
};

std::string_view mb_mode_name(MbMode mode) {
    switch (mode) {
    case MbMode::kInline:
        return "inline";
    case MbMode::kDeviceState:
        return "device";
    case MbMode::kPinnedHostState:
        return "pinned_host";
    }
    return "unknown";
}

SizeType multibeam_nbits_gpu() {
    const char* env = std::getenv("DMT_BENCH_MULTIBEAM_NBITS"); // NOLINT
    if (env != nullptr && *env != '\0') {
        return static_cast<SizeType>(std::stoull(env));
    }
    return SizeType{4};
}

BoxcarConfig make_mb_config_gpu(SizeType input_nbits) {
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
                        .max_cands_per_dm = 0,
                        .skip_cold_prefix = true,
                        .input_nbits      = input_nbits,
                        .input_mean       = mean,
                        .use_trapezoid    = false,
                        .overflow_policy  = OverflowPolicy::kDropNew,
                        .screen_mode      = BoxcarScreenMode::kAuto};
}

thrust::device_vector<uint8_t> make_gpu_packed_slab(SizeType slab_beams,
                                                    SizeType per_beam_bytes,
                                                    SizeType nbits) {
    thrust::device_vector<uint8_t> one_beam(per_beam_bytes);
    if (nbits == 4) {
        thrust::transform(
            thrust::counting_iterator<SizeType>(0),
            thrust::counting_iterator<SizeType>(per_beam_bytes),
            one_beam.begin(), [] __device__(SizeType i) {
                thrust::default_random_engine rng(1234);
                rng.discard(4 * i);
                thrust::normal_distribution<float> dist;
                const auto lo = static_cast<uint8_t>(
                    fminf(fmaxf(rintf(7.0F + 2.0F * dist(rng)), 0.0F), 15.0F));
                const auto hi = static_cast<uint8_t>(
                    fminf(fmaxf(rintf(7.0F + 2.0F * dist(rng)), 0.0F), 15.0F));
                return static_cast<uint8_t>(lo | (hi << 4U));
            });
    } else {
        thrust::transform(
            thrust::counting_iterator<SizeType>(0),
            thrust::counting_iterator<SizeType>(per_beam_bytes),
            one_beam.begin(), [] __device__(SizeType i) {
                thrust::default_random_engine rng(1234);
                rng.discard(2 * i);
                thrust::normal_distribution<float> dist;
                return static_cast<uint8_t>(fminf(
                    fmaxf(rintf(127.0F + 12.0F * dist(rng)), 0.0F), 255.0F));
            });
    }
    thrust::device_vector<uint8_t> slab(slab_beams * per_beam_bytes);
    for (SizeType b = 0; b < slab_beams; ++b) {
        BENCH_GPU_TRY(cudaMemcpy(thrust::raw_pointer_cast(slab.data()) +
                                     b * per_beam_bytes,
                                 thrust::raw_pointer_cast(one_beam.data()),
                                 per_beam_bytes, cudaMemcpyDeviceToDevice));
    }
    return slab;
}

uint64_t gpu_warmup_samples(std::span<const plans::BoxcarPlanePlan> planes) {
    uint64_t warmup = 1;
    for (const auto& plane : planes) {
        for (const auto support : plane.warmup_samples) {
            warmup = std::max(warmup, support + plane.widths.back() - 1);
        }
    }
    return warmup;
}

void bench_multibeam_gpu(benchmark::State& state,
                         MbMode mode,
                         SizeType subband_depth,
                         SizeType nbeams,
                         SizeType input_nbits) {
    context_slot() = {};
    GpuPeakMemory mem;
    mem.begin();

    const Point pt{Sweep::kNdms, kNsampsRef, kDmMaxRef, input_nbits};
    auto plan         = make_plan(pt, subband_depth);
    const auto config = make_mb_config_gpu(input_nbits);

    const SizeType engine_nbeams =
        mode == MbMode::kInline ? nbeams : SizeType{1};
    const auto est = FDMTBoxcar::estimate_memory(
        plan, config, true, bench_gpu_exec(), engine_nbeams,
        algorithms::kFDMTAutoFuse, 0, engine_budget());

    const SizeType per_beam_bytes = packed_bytes(kNsampsRef, input_nbits);
    const SizeType slab_beams =
        mode == MbMode::kInline ? nbeams : std::min<SizeType>(nbeams, 8);
    const SizeType slab_bytes = slab_beams * per_beam_bytes;

    // Guard against exhausting GPU VRAM (kDevice) or host pinned limit
    // (kPinnedHost: cap at 72 GiB so ulimit -l is respected cleanly).
    constexpr SizeType kPinnedCapBytes = SizeType{72} << 30;
    constexpr SizeType kVramHeadroom   = SizeType{2} << 30;
    size_t free_vram                   = 0;
    size_t total_vram                  = 0;
    BENCH_GPU_TRY(cudaMemGetInfo(&free_vram, &total_vram));
    if (mode == MbMode::kDeviceState) {
        const SizeType need = est.usage.total() +
                              est.beam_state_bytes * nbeams + slab_bytes +
                              kVramHeadroom;
        if (need > free_vram) {
            state.SkipWithError(
                fmt::format("skipped: {:.1f} GiB needed exceeds {:.1f} GiB "
                            "free VRAM",
                            static_cast<double>(need) / 1073741824.0,
                            static_cast<double>(free_vram) / 1073741824.0));
            return;
        }
    } else if (mode == MbMode::kPinnedHostState) {
        const SizeType host_need = est.beam_state_bytes * nbeams;
        if (host_need > kPinnedCapBytes) {
            state.SkipWithError(
                fmt::format("skipped: {:.1f} GiB pinned host exceeds 72 GiB "
                            "study cap",
                            static_cast<double>(host_need) / 1073741824.0));
            return;
        }
    }

    std::unique_ptr<FDMTBoxcar> search;
    try {
        search = std::make_unique<FDMTBoxcar>(
            std::move(plan), config, true, bench_gpu_exec(), engine_nbeams,
            algorithms::kFDMTAutoFuse, 0, engine_budget());
    } catch (const std::exception& e) {
        state.SkipWithError(e.what());
        return;
    }

    auto slab = make_gpu_packed_slab(slab_beams, per_beam_bytes, input_nbits);
    cudaStream_t stream{};
    BENCH_GPU_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() {
            if (s != nullptr) {
                cudaStreamDestroy(s);
            }
        }
    } stream_guard{stream};

    std::vector<BeamState> states;
    std::vector<BeamState*> ptrs;
    if (mode != MbMode::kInline) {
        const BeamStorage storage = mode == MbMode::kDeviceState
                                        ? BeamStorage::kDevice
                                        : BeamStorage::kPinnedHost;
        try {
            states = search->create_beam_states(nbeams, storage);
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
        if (mode == MbMode::kInline) {
            (void)search->execute(
                DeviceSpan<const uint8_t>{thrust::raw_pointer_cast(slab.data()),
                                          slab.size()},
                Stream{stream});
        } else {
            const uint8_t* base = thrust::raw_pointer_cast(slab.data());
            for (SizeType off = 0; off < nbeams; off += slab_beams) {
                const SizeType cnt = std::min(slab_beams, nbeams - off);
                search->execute_batch(
                    DeviceSpan<const uint8_t>{base, cnt * per_beam_bytes},
                    std::span<BeamState* const>(ptrs.data() + off, cnt), {},
                    Stream{stream});
            }
        }
        BENCH_GPU_TRY(cudaStreamSynchronize(stream));
    };

    const uint64_t warmup = gpu_warmup_samples(search->get_search_plans());
    for (uint64_t filled = 0; filled < warmup; filled += kNsampsRef) {
        run_once();
    }
    // Warm the card to steady-state clocks (60 s preheat on first GPU point,
    // 2 s warm-up thereafter), matching gpu_timed_loop().
    const double warm_s   = gpu_next_warm_up_seconds();
    const auto warm_start = std::chrono::steady_clock::now();
    do {
        run_once();
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           warm_start)
                 .count() < warm_s);
    mem.pause();

    // Wall-clock synchronized timing captures compute, async H2D/D2H state
    // swaps, and stream synchronization honestly.
    for (auto _ : state) {
        std::array<double, kGpuTimedCalls> secs{};
        for (auto& s : secs) {
            const auto t0 = std::chrono::steady_clock::now();
            run_once();
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              t0)
                    .count();
        }
        std::sort(secs.begin(), secs.end());
        state.SetIterationTime(secs[kGpuTimedCalls / 2]);
    }

    const auto usage = search->get_memory_usage();
    const SizeType state_bytes =
        mode == MbMode::kInline ? SizeType{0} : search->beam_state_bytes();
    const double block_seconds =
        static_cast<double>(kNsampsRef) * static_cast<double>(kTsamp);
    set_counters(state, search->get_plan(), pt, 0);
    state.counters["nbeams"]           = static_cast<double>(nbeams);
    state.counters["subband_depth"]    = static_cast<double>(subband_depth);
    state.counters["input_nbits"]      = static_cast<double>(input_nbits);
    state.counters["engine_bytes"]     = static_cast<double>(usage.total());
    state.counters["beam_state_bytes"] = static_cast<double>(state_bytes);
    state.counters["beam_swap_slots_bytes"] =
        static_cast<double>(est.beam_swap_slots_bytes);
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
        static_cast<int64_t>(nbeams * kNchans * kNsampsRef));
}

[[maybe_unused]] const bool kMultibeamGpuRegistered = [] {
    if (rt_sweep_enabled()) {
        return false;
    }
    const auto cfg       = suite_config().name;
    const SizeType nbits = multibeam_nbits_gpu();
    std::vector<SizeType> depths{0};
    if (suite_config().subband_depth != 0) {
        depths.push_back(suite_config().subband_depth);
    }
    const auto reg = [](std::string name, auto fn) {
        benchmark::RegisterBenchmark(name,
                                     [fn](benchmark::State& s) {
                                         try {
                                             fn(s);
                                         } catch (const std::exception& e) {
                                             s.SkipWithError(e.what());
                                         }
                                     })
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
    };
    for (const auto sb : depths) {
        for (const SizeType nbeams : {SizeType{1}, SizeType{8}, SizeType{32}}) {
            reg(fmt::format("BM_multibeam/{}/{}/inline/uint{}/sb:{}/nbeams:{}",
                            cfg, DMT_GPU_NAME, nbits, sb, nbeams),
                [sb, nbeams, nbits](benchmark::State& s) {
                    bench_multibeam_gpu(s, MbMode::kInline, sb, nbeams, nbits);
                });
        }
        for (const MbMode mode :
             {MbMode::kDeviceState, MbMode::kPinnedHostState}) {
            for (const SizeType nbeams :
                 {SizeType{1}, SizeType{8}, SizeType{32}, SizeType{64},
                  SizeType{128}}) {
                reg(fmt::format("BM_multibeam/{}/{}/{}/uint{}/sb:{}/nbeams:{}",
                                cfg, DMT_GPU_NAME, mb_mode_name(mode), nbits,
                                sb, nbeams),
                    [mode, sb, nbeams, nbits](benchmark::State& s) {
                        bench_multibeam_gpu(s, mode, sb, nbeams, nbits);
                    });
            }
        }
    }
    return true;
}();

} // namespace
} // namespace dmt::bench_suite
