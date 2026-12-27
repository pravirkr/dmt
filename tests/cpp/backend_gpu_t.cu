#include <atomic>
#include <cstdint>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>

#include "dmt/common/backend.hpp"
#include "dmt/dmt.hpp"

#include "test_gpu_compat.cuh"
#include "test_helpers.hpp"

namespace dmt {

namespace {

void check_gpu_call(cudaError_t err) {
    INFO(cudaGetErrorString(err));
    REQUIRE(err == cudaSuccess);
}

__global__ void wait_then_set(const volatile int* go, int* flag) {
    while (*go == 0) {
    }
    *flag = 1;
}

__global__ void copy_flag(const int* flag, int* out) { *out = *flag; }

} // namespace

#if !defined(DMT_ENABLE_HIP)
TEST_CASE("pointer_device finds the device of CUDA memory", "[backend][gpu]") {
    (void)test::gpu_exec(); // skips without a device
    int device = 0;
    check_gpu_call(cudaGetDevice(&device));
    void* dev_ptr = nullptr;
    check_gpu_call(cudaMalloc(&dev_ptr, 64));
    void* managed = nullptr;
    check_gpu_call(cudaMallocManaged(&managed, 64));
    int host = 0;

    CHECK(pointer_device(Backend::kCUDA, dev_ptr) == device);
    CHECK(pointer_device(Backend::kCUDA, static_cast<char*>(dev_ptr) + 8) ==
          device);
    CHECK(pointer_device(Backend::kCUDA, managed) == device);
    CHECK(pointer_device(Backend::kCUDA, &host) == -1);
    CHECK(pointer_device(Backend::kCUDA, nullptr) == -1);
    CHECK(pointer_device(Backend::kCPU, dev_ptr) == -1);
    CHECK(pointer_device(Backend::kHIP, dev_ptr) == -1);
    // A failed lookup leaves no sticky error behind.
    CHECK(cudaGetLastError() == cudaSuccess);

    check_gpu_call(cudaFree(managed));
    check_gpu_call(cudaFree(dev_ptr));
}
#endif

TEST_CASE("GPU backends ignore nthreads", "[backend][gpu]") {
    STATIC_REQUIRE(Exec::cuda(3).nthreads == 1);
    STATIC_REQUIRE(Exec::hip(3).nthreads == 1);
    Exec exec     = test::gpu_exec();
    exec.nthreads = 8;
    const algorithms::FDMT fdmt(1000.0F, 1500.0F, 16, 64, 0.001F, 8, 0, 1, true,
                                "valid", exec);
    CHECK(fdmt.nthreads() == 1);
    const algorithms::FDMTFFT fft(1000.0F, 1500.0F, 16, 64, 0.001F, 8, 0, 1,
                                  true, "valid", exec);
    CHECK(fft.nthreads() == 1);
    const algorithms::DDMT ddmt(1000.0F, 1500.0F, 16, 0.001F, 10.0F, 1.0F, 0.0F,
                                exec);
    CHECK(ddmt.nthreads() == 1);
    const std::vector<float> dms{0.0F, 5.0F, 10.0F};
    const algorithms::DDMTFFT ddmt_fft(1000.0F, 1500.0F, 16, 0.001F, dms, exec);
    CHECK(ddmt_fft.nthreads() == 1);
    const algorithms::FDMTBoxcar boxcar(fdmt.get_plan(), {}, true, exec);
    CHECK(boxcar.nthreads() == 1);
    // Nor does the pinned staging of a large host result (estimate only):
    // two 8 MiB buffers once the output plane reaches 16 MiB.
    const plans::FDMTPlan big(1000.0F, 1500.0F, 64, 131072, 0.001F, 64);
    Exec one        = exec;
    one.nthreads    = 1;
    const auto est8 = algorithms::FDMT::estimate_memory(big, true, exec);
    const auto est1 = algorithms::FDMT::estimate_memory(big, true, one);
    CHECK(est8.host_pinned == SizeType{16} << 20);
    CHECK(est8.host_pinned == est1.host_pinned);
}

TEST_CASE("stream_wait orders a consumer stream after a producer",
          "[backend][gpu]") {
    (void)test::gpu_exec(); // skips without a device
    int device = 0;
    check_gpu_call(cudaGetDevice(&device));
    int* d_flag = nullptr;
    int* d_out  = nullptr;
    check_gpu_call(cudaMalloc(&d_flag, sizeof(int)));
    check_gpu_call(cudaMalloc(&d_out, sizeof(int)));
    check_gpu_call(cudaMemset(d_flag, 0, sizeof(int)));
    check_gpu_call(cudaMemset(d_out, 0, sizeof(int)));
    check_gpu_call(cudaDeviceSynchronize());

    int* h_go = nullptr;
    int* d_go = nullptr;
    check_gpu_call(cudaHostAlloc(&h_go, sizeof(int), cudaHostAllocMapped));
    check_gpu_call(cudaHostGetDevicePointer(&d_go, h_go, 0));
    *h_go = 0;
    struct ReleaseGuard {
        int* ptr;
        void release() noexcept {
            if (ptr != nullptr) {
                std::atomic_ref<int>(*ptr).store(1, std::memory_order_release);
            }
        }
        ~ReleaseGuard() {
            release();
            if (ptr != nullptr) {
                (void)cudaDeviceSynchronize();
                (void)cudaFreeHost(ptr);
            }
        }
    } guard{h_go};

    cudaStream_t producer = nullptr;
    cudaStream_t consumer = nullptr;
    check_gpu_call(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    check_gpu_call(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));

    // Producer waits on the host-mapped flag until the host releases it.
    wait_then_set<<<1, 1, 0, producer>>>(d_go, d_flag);
    check_gpu_call(cudaGetLastError());
    stream_wait(test::gpu_exec().backend, device, Stream{consumer},
                Stream{producer});
    copy_flag<<<1, 1, 0, consumer>>>(d_flag, d_out);
    check_gpu_call(cudaGetLastError());
    // Neither stream can finish before the host opens the gate.
    CHECK(cudaStreamQuery(producer) == cudaErrorNotReady);
    CHECK(cudaStreamQuery(consumer) == cudaErrorNotReady);
    guard.release();
    check_gpu_call(cudaStreamSynchronize(consumer));
    int out = 0;
    check_gpu_call(
        cudaMemcpy(&out, d_out, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(out == 1);

    // Same stream: nothing to do. Wrong backend: refused.
    stream_wait(test::gpu_exec().backend, device, Stream{consumer},
                Stream{consumer});
    CHECK_THROWS_AS(
        stream_wait(Backend::kCPU, device, Stream{consumer}, Stream{producer}),
        std::invalid_argument);

    check_gpu_call(cudaStreamSynchronize(producer));
    check_gpu_call(cudaStreamDestroy(consumer));
    check_gpu_call(cudaStreamDestroy(producer));
    check_gpu_call(cudaFree(d_out));
    check_gpu_call(cudaFree(d_flag));
}

} // namespace dmt
