#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dmt/fourier_gpu.cuh"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"

#include "test_helpers.hpp"

namespace dmt {

namespace {

std::vector<float> download(const fourier_gpu::DevBuf<float>& b, SizeType n) {
    std::vector<float> h(n);
    gpu_utils::check_gpu_call(cudaMemcpy(h.data(), b.data(), n * sizeof(float),
                                         cudaMemcpyDeviceToHost));
    return h;
}

} // namespace

TEST_CASE("DevBuf replays deferred calls as made at once", "[planned][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    const std::vector<float> host{1.0F, 2.0F, 3.0F};
    SECTION("upload, then reserve_zeroed: the zeroed part is zero") {
        fourier_gpu::DevBuf<float> eager;
        eager.upload(host);
        eager.reserve_zeroed(2);
        gpu_utils::PendingList list;
        fourier_gpu::DevBuf<float> deferred;
        {
            const gpu_utils::DeferScope scope(&list);
            deferred.upload(host);
            deferred.reserve_zeroed(2);
            CHECK(deferred.pending());
            CHECK(deferred.capacity() == 3);
        }
        list.materialize();
        const auto a = download(eager, 2);
        const auto b = download(deferred, 2);
        CHECK(a == std::vector<float>(2, 0.0F));
        CHECK(b == a);
    }
    SECTION("reserve_zeroed, then upload: the upload") {
        gpu_utils::PendingList list;
        fourier_gpu::DevBuf<float> deferred;
        {
            const gpu_utils::DeferScope scope(&list);
            deferred.reserve_zeroed(3);
            deferred.upload(host);
        }
        list.materialize();
        CHECK(download(deferred, 3) == host);
    }
}

namespace {

void CUDART_CB sleep_300ms_cb(void* /*user_data*/) {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

} // namespace

TEST_CASE("DevBuf reserve_zeroed orders with non-blocking streams",
          "[planned][gpu]") {
    if (!test::gpu_device_available()) {
        SKIP("no GPU device");
    }
    constexpr SizeType kN = SizeType{1} << 20; // 4 MiB
    fourier_gpu::DevBuf<float> buf;
    buf.reserve(kN);

    cudaStream_t nb_stream = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking) ==
            cudaSuccess);

    REQUIRE(cudaLaunchHostFunc(nullptr, sleep_300ms_cb, nullptr) ==
            cudaSuccess);
    buf.reserve_zeroed(kN);
    REQUIRE(cudaMemsetAsync(buf.data(), 0xFF, kN * sizeof(float), nb_stream) ==
            cudaSuccess);
    REQUIRE(cudaStreamSynchronize(nb_stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(nullptr) == cudaSuccess);
    cudaStreamDestroy(nb_stream);

    std::vector<uint8_t> bytes(kN * sizeof(float), 0);
    REQUIRE(cudaMemcpy(bytes.data(), buf.data(), bytes.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    SizeType bad = 0;
    for (const uint8_t b : bytes) {
        if (b != 0xFFU) {
            ++bad;
        }
    }
    REQUIRE(bad == 0);
}

} // namespace dmt
