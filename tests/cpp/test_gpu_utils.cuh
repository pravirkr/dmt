#pragma once

// Device-memory helpers of the GPU tests. Include a GPU portability header
// first: test_gpu_compat.cuh (public-API tests) or lib/cuda/gpu_compat.cuh
// (internal tests). Both define the same macros under HIP, so this header
// includes neither.

#include <cstddef>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

namespace dmt::test {

/// The whole vector as a span on the default device.
template <typename T> DeviceSpan<T> dspan(thrust::device_vector<T>& d) {
    return {thrust::raw_pointer_cast(d.data()), d.size()};
}
template <typename T>
DeviceSpan<const T> dcspan(const thrust::device_vector<T>& d) {
    return {thrust::raw_pointer_cast(d.data()), d.size()};
}

template <typename T>
std::vector<T> to_host(const thrust::device_vector<T>& d) {
    std::vector<T> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());
    return h;
}

/// A non-blocking stream (no implicit ordering with the legacy stream).
struct NonBlockingStream {
    cudaStream_t s{nullptr};
    NonBlockingStream() {
        REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) ==
                cudaSuccess);
    }
    ~NonBlockingStream() { CHECK(cudaStreamDestroy(s) == cudaSuccess); }
    NonBlockingStream(const NonBlockingStream&)            = delete;
    NonBlockingStream& operator=(const NonBlockingStream&) = delete;
    NonBlockingStream(NonBlockingStream&&)                 = delete;
    NonBlockingStream& operator=(NonBlockingStream&&)      = delete;
    [[nodiscard]] Stream stream() const { return Stream{s}; }
};

/// Takes device memory until about `target_free` bytes are left, so that a
/// later allocation fails. Only for [oom] tests, alone on the card.
class VramFiller {
public:
    explicit VramFiller(SizeType target_free) {
        for (SizeType chunk = SizeType{1} << 30; chunk >= (SizeType{4} << 20);
             chunk /= 2) {
            for (;;) {
                std::size_t free_b  = 0;
                std::size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                    free_b <= target_free + chunk) {
                    break;
                }
                void* p = nullptr;
                if (cudaMalloc(&p, chunk) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                m_ptrs.push_back(p);
            }
        }
    }
    ~VramFiller() { free_all(); }
    VramFiller(const VramFiller&)            = delete;
    VramFiller& operator=(const VramFiller&) = delete;
    VramFiller(VramFiller&&)                 = delete;
    VramFiller& operator=(VramFiller&&)      = delete;

    void free_all() noexcept {
        for (void* p : m_ptrs) {
            cudaFree(p);
        }
        m_ptrs.clear();
        (void)cudaGetLastError();
    }

private:
    std::vector<void*> m_ptrs;
};

} // namespace dmt::test
