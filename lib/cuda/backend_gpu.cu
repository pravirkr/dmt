// Runtime helpers behind dmt/common/backend.hpp that need the GPU runtime
// (CUDA, or HIP through gpu_compat.cuh).

#include <string_view>

#include "dmt/common/backend.hpp"

#include "lib/cuda/gpu_compat.cuh"
#include "lib/cuda/gpu_utils.cuh"
#include "lib/internal/engines.hpp"

namespace dmt {

namespace {

void check_gpu_backend(Backend backend, std::string_view what) {
    if (backend != algorithms::detail::kGPUBackend) {
        algorithms::detail::throw_unavailable(what, backend);
    }
}

} // namespace

int pointer_device(Backend backend, const void* ptr) {
    if (backend != algorithms::detail::kGPUBackend || ptr == nullptr) {
        return -1;
    }
#if defined(DMT_ENABLE_HIP)
    // The CUDA array interface is the only user, and it is CUDA only.
    return -1;
#else
    cudaPointerAttributes attrs{};
    if (cudaPointerGetAttributes(&attrs, ptr) != cudaSuccess) {
        (void)cudaGetLastError(); // not a sticky error: clear it
        return -1;
    }
    if (attrs.type != cudaMemoryTypeDevice &&
        attrs.type != cudaMemoryTypeManaged) {
        return -1;
    }
    return attrs.device;
#endif
}

void stream_wait(Backend backend,
                 int device,
                 Stream consumer,
                 Stream producer) {
    check_gpu_backend(backend, "stream_wait");
    if (consumer.native == producer.native) {
        return;
    }
    const gpu_utils::ScopedDevice guard(device);
    cudaEvent_t event = nullptr;
    gpu_utils::check_gpu_call(
        cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
        "stream_wait: failed to create an event");
    const auto record =
        cudaEventRecord(event, static_cast<cudaStream_t>(producer.native));
    const auto wait =
        record == cudaSuccess
            ? cudaStreamWaitEvent(static_cast<cudaStream_t>(consumer.native),
                                  event, 0)
            : record;
    // Destroying a pending event is fine: the wait already captured it.
    (void)cudaEventDestroy(event);
    gpu_utils::check_gpu_call(
        record, "stream_wait: failed to record on the producer stream");
    gpu_utils::check_gpu_call(
        wait, "stream_wait: failed to wait on the consumer stream");
}

namespace backend_detail {

void* record_stream_event(Backend backend, int device, Stream stream) noexcept {
    if (backend != algorithms::detail::kGPUBackend) {
        return nullptr;
    }
    const gpu_utils::ScopedDevice guard(device,
                                        gpu_utils::ScopedDevice::kNoThrow);
    cudaEvent_t event = nullptr;
    if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (cudaEventRecord(event, static_cast<cudaStream_t>(stream.native)) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaEventDestroy(event);
        return nullptr;
    }
    return static_cast<void*>(event);
}

bool event_ready(Backend backend, int device, void* event) noexcept {
    if (backend != algorithms::detail::kGPUBackend || event == nullptr) {
        return true;
    }
    const gpu_utils::ScopedDevice guard(device,
                                        gpu_utils::ScopedDevice::kNoThrow);
    const auto err = cudaEventQuery(static_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) {
        return true;
    }
    if (err == cudaErrorNotReady) {
        return false;
    }
    (void)cudaGetLastError();
    return true;
}

void destroy_stream_event(Backend backend,
                          int device,
                          void* event,
                          bool wait) noexcept {
    if (backend != algorithms::detail::kGPUBackend || event == nullptr) {
        return;
    }
    const gpu_utils::ScopedDevice guard(device,
                                        gpu_utils::ScopedDevice::kNoThrow);
    auto* ev = static_cast<cudaEvent_t>(event);
    if (wait) {
        if (cudaEventSynchronize(ev) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    if (cudaEventDestroy(ev) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

void stream_synchronize(Backend backend, int device, Stream stream) noexcept {
    if (backend != algorithms::detail::kGPUBackend) {
        return;
    }
    const gpu_utils::ScopedDevice guard(device,
                                        gpu_utils::ScopedDevice::kNoThrow);
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream.native)) !=
        cudaSuccess) {
        (void)cudaGetLastError();
    }
}

} // namespace backend_detail

} // namespace dmt
