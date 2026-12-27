#pragma once

// Peak device memory of one GPU suite point (see suite_memory.hpp for the
// host side). The CUDA and HIP runtimes keep no allocation high-water mark,
// so a thread samples the device's used memory (cudaMemGetInfo) every
// millisecond while the point builds its engine and input and warms up;
// pause() stops it before the timed loop (the engines allocate nothing in
// steady state, and the sampler must not compete with kernel launches), and
// report() takes one last sample. peak_device_bytes is the highest use above
// the level when the point began (the runtime context and anything still
// held by earlier points are excluded); allocations that live less than a
// millisecond can be missed.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>

#include <benchmark/benchmark.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>
#include <thrust/transform.h>

#include "dmt/common/types.hpp"

#include "lib/cuda/gpu_compat.cuh"

#include "suite_memory.hpp"

namespace dmt::bench_suite {

class DevicePeakSampler {
public:
    DevicePeakSampler()                                    = default;
    DevicePeakSampler(const DevicePeakSampler&)            = delete;
    DevicePeakSampler& operator=(const DevicePeakSampler&) = delete;
    ~DevicePeakSampler() { pause(); }

    void begin() {
        pause();
        cudaGetDevice(&m_device);
        m_base = used();
        m_peak.store(m_base);
        m_run.store(true);
        m_thread = std::thread([this] {
            cudaSetDevice(m_device);
            while (m_run.load(std::memory_order_relaxed)) {
                sample();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
    }

    void pause() {
        if (m_thread.joinable()) {
            m_run.store(false);
            m_thread.join();
            sample();
        }
    }

    [[nodiscard]] int64_t peak_bytes() {
        pause();
        sample();
        return std::max<int64_t>(0, m_peak.load() - m_base);
    }

    void report(benchmark::State& state) {
        state.counters["peak_device_bytes"] = static_cast<double>(peak_bytes());
    }

private:
    [[nodiscard]] static int64_t used() {
        std::size_t free_b  = 0;
        std::size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            return 0;
        }
        return static_cast<int64_t>(total_b - free_b);
    }
    void sample() {
        const int64_t u = used();
        int64_t prev    = m_peak.load();
        while (u > prev && !m_peak.compare_exchange_weak(prev, u)) {
        }
    }

    int m_device{0};
    int64_t m_base{0};
    std::atomic<int64_t> m_peak{0};
    std::atomic<bool> m_run{false};
    std::thread m_thread;
};

/// Host peak RSS and device peak of one GPU point.
struct GpuPeakMemory {
    PeakRss host;
    DevicePeakSampler device;
    void begin() {
        host.begin();
        device.begin();
    }
    void pause() { device.pause(); }
    void report(benchmark::State& state) {
        host.report(state);
        device.report(state);
    }
};

/// Generate `nbytes` of 8-bit (127 + 12x) or LSB-first packed 4-bit (7 + 2x)
/// Gaussian noise directly on the GPU.
inline thrust::device_vector<uint8_t> make_gpu_packed_noise(SizeType nbytes,
                                                            SizeType nbits) {
    thrust::device_vector<uint8_t> v(nbytes);
    if (nbits == 4) {
        thrust::transform(
            thrust::counting_iterator<SizeType>(0),
            thrust::counting_iterator<SizeType>(nbytes), v.begin(),
            [] __device__(SizeType i) {
                thrust::default_random_engine rng(1234);
                rng.discard(4 * i);
                thrust::normal_distribution<float> dist;
                const auto lo = static_cast<uint8_t>(
                    fminf(fmaxf(rintf(7.0F + 2.0F * dist(rng)), 0.0F), 15.0F));
                const auto hi = static_cast<uint8_t>(
                    fminf(fmaxf(rintf(7.0F + 2.0F * dist(rng)), 0.0F), 15.0F));
                return static_cast<uint8_t>(lo | (hi << 4U));
            });
        return v;
    }
    thrust::transform(
        thrust::counting_iterator<SizeType>(0),
        thrust::counting_iterator<SizeType>(nbytes), v.begin(),
        [] __device__(SizeType i) {
            thrust::default_random_engine rng(1234);
            rng.discard(2 * i);
            thrust::normal_distribution<float> dist;
            return static_cast<uint8_t>(
                fminf(fmaxf(rintf(127.0F + 12.0F * dist(rng)), 0.0F), 255.0F));
        });
    return v;
}

} // namespace dmt::bench_suite
