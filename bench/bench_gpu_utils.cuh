#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <benchmark/benchmark.h>
#include <fmt/format.h>

#include "dmt/common/backend.hpp"

#include "dmt/gpu_compat.cuh"

// Shared by the GPU benchmarks (dmt_bench and dmt_bench_suite), built for
// CUDA or HIP.

/// The GPU backend of this build, on device `device`.
inline dmt::Exec bench_gpu_exec(int device = 0) {
#ifdef DMT_ENABLE_HIP
    return dmt::Exec::hip(device);
#else
    return dmt::Exec::cuda(device);
#endif
}

#define BENCH_GPU_TRY(call)                                                    \
    do {                                                                       \
        auto const status = (call);                                            \
        if (cudaSuccess != status) {                                           \
            throw std::runtime_error(fmt::format("{} runtime error: {}",       \
                                                 DMT_GPU_NAME,                 \
                                                 cudaGetErrorString(status))); \
        }                                                                      \
    } while (0)

#define BENCH_GPU_CHECK_NOTHROW(call)                                          \
    do {                                                                       \
        auto const status = (call);                                            \
        if (cudaSuccess != status) {                                           \
            std::fprintf(stderr, "%s runtime error in destructor: %s\n",       \
                         DMT_GPU_NAME, cudaGetErrorString(status));            \
        }                                                                      \
    } while (0)

/**
 * @brief RAII manual timing range for one benchmark iteration, measured with
 * GPU events on `stream`.
 */
class GPUEventTimer {
public:
    explicit GPUEventTimer(benchmark::State& state,
                           cudaStream_t stream = nullptr)
        : m_stream(stream),
          m_state(&state) {
        BENCH_GPU_TRY(cudaEventCreate(&m_start));
        BENCH_GPU_TRY(cudaEventCreate(&m_stop));
        BENCH_GPU_TRY(cudaEventRecord(m_start, m_stream));
    }

    GPUEventTimer()                                = delete;
    GPUEventTimer(const GPUEventTimer&)            = delete;
    GPUEventTimer& operator=(const GPUEventTimer&) = delete;
    GPUEventTimer(GPUEventTimer&&)                 = delete;
    GPUEventTimer& operator=(GPUEventTimer&&)      = delete;

    ~GPUEventTimer() {
        BENCH_GPU_CHECK_NOTHROW(cudaEventRecord(m_stop, m_stream));
        BENCH_GPU_CHECK_NOTHROW(cudaEventSynchronize(m_stop));
        float milliseconds = 0.0F;
        BENCH_GPU_CHECK_NOTHROW(
            cudaEventElapsedTime(&milliseconds, m_start, m_stop));
        m_state->SetIterationTime(milliseconds / 1000.0F);
        BENCH_GPU_CHECK_NOTHROW(cudaEventDestroy(m_start));
        BENCH_GPU_CHECK_NOTHROW(cudaEventDestroy(m_stop));
    }

private:
    cudaEvent_t m_start{};
    cudaEvent_t m_stop{};
    cudaStream_t m_stream;
    benchmark::State* m_state;
};

/// Untimed calls before every GPU timing loop. After a pause (engine
/// construction) the device runs its first calls on higher clocks than it
/// can hold: under sustained load the power limit sets in after about 0.8 s
/// and the clocks need about another second to settle (measured on an RTX
/// 6000 Ada; the first call of the heavy points is 7-15% faster than steady
/// state). Two seconds of calls, at least one, put a point into the state a
/// pipeline runs in.
inline constexpr double kGpuWarmUpSeconds = 2.0;

/// Untimed calls before the first GPU timing loop of the process. A card
/// that was idle is cool and holds higher clocks for its first 40-60 s under
/// load (points measured then came out up to 8% faster than on the warm
/// card). DMT_BENCH_GPU_PREHEAT sets other seconds (0 for a quick developer
/// run of a few points).
inline constexpr double kGpuPreheatSeconds = 60.0;

/// Timed calls per measurement; the median is reported.
inline constexpr int kGpuTimedCalls = 3;

/// Warm-up time of the next timing loop: the pre-heat on the first one of
/// the process, kGpuWarmUpSeconds afterwards.
inline double gpu_next_warm_up_seconds() {
    static bool first = true;
    if (!first) {
        return kGpuWarmUpSeconds;
    }
    first            = false;
    double preheat   = kGpuPreheatSeconds;
    const char* text = std::getenv("DMT_BENCH_GPU_PREHEAT"); // NOLINT
    if (text != nullptr && *text != '\0') {
        preheat = std::strtod(text, nullptr);
    }
    return std::max(preheat, kGpuWarmUpSeconds);
}

/**
 * @brief The timing loop of a GPU benchmark: `call()` runs untimed for
 * gpu_next_warm_up_seconds(), then each benchmark iteration times
 * kGpuTimedCalls calls back to back with GPU events on `stream` and reports
 * their median.
 */
template <typename Call>
void gpu_timed_loop(benchmark::State& state,
                    const Call& call,
                    cudaStream_t stream = nullptr) {
    const double warm_up  = gpu_next_warm_up_seconds();
    const auto warm_start = std::chrono::steady_clock::now();
    do {
        call();
        BENCH_GPU_TRY(cudaDeviceSynchronize());
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           warm_start)
                 .count() < warm_up);
    cudaEvent_t start{};
    cudaEvent_t stop{};
    BENCH_GPU_TRY(cudaEventCreate(&start));
    BENCH_GPU_TRY(cudaEventCreate(&stop));
    for (auto _ : state) {
        std::array<float, kGpuTimedCalls> ms{};
        for (auto& elapsed : ms) {
            BENCH_GPU_TRY(cudaEventRecord(start, stream));
            call();
            BENCH_GPU_TRY(cudaEventRecord(stop, stream));
            BENCH_GPU_TRY(cudaEventSynchronize(stop));
            BENCH_GPU_TRY(cudaEventElapsedTime(&elapsed, start, stop));
        }
        std::sort(ms.begin(), ms.end());
        state.SetIterationTime(static_cast<double>(ms[kGpuTimedCalls / 2]) /
                               1000.0);
    }
    BENCH_GPU_TRY(cudaEventDestroy(start));
    BENCH_GPU_TRY(cudaEventDestroy(stop));
}
