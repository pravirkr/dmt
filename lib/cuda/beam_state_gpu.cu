#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#include "dmt/beam_state_internal.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"

namespace dmt::algorithms::detail {

void* beam_alloc_pinned(SizeType bytes, int device_id) {
    if (device_id >= 0) {
        const gpu_utils::ScopedDevice dev(device_id);
        void* ptr = nullptr;
        gpu_utils::check_gpu_call(
            cudaHostAlloc(&ptr, bytes > 0 ? bytes : SizeType{1},
                          cudaHostAllocDefault),
            "BeamState (" DMT_GPU_NAME "): allocate pinned host state");
        return ptr;
    }
    void* ptr = nullptr;
    gpu_utils::check_gpu_call(
        cudaHostAlloc(&ptr, bytes > 0 ? bytes : SizeType{1},
                      cudaHostAllocDefault),
        "BeamState (" DMT_GPU_NAME "): allocate pinned host state");
    return ptr;
}

void beam_free_pinned(void* ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFreeHost(ptr);
    }
}

void* beam_alloc_device(SizeType bytes, int device_id) {
    const gpu_utils::ScopedDevice dev(device_id);
    const SizeType alloc_bytes = bytes > 0 ? bytes : SizeType{1};
    const auto before          = gpu_utils::device_memory_info();
    gpu_utils::check_free_memory("BeamState (" DMT_GPU_NAME "): device state",
                                 alloc_bytes, before, gpu_utils::kAdviceBudget);
    void* ptr = nullptr;
    gpu_utils::check_gpu_call(cudaMalloc(&ptr, alloc_bytes),
                              "BeamState (" DMT_GPU_NAME
                              "): allocate device state");
    return ptr;
}

void beam_free_device(void* ptr, int device_id) noexcept {
    if (ptr != nullptr) {
        const gpu_utils::ScopedDevice dev(device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        (void)cudaFree(ptr);
    }
}

void beam_zero_device(void* ptr, SizeType bytes, int device_id) {
    if (ptr == nullptr || bytes == 0) {
        return;
    }
    const gpu_utils::ScopedDevice dev(device_id);
    gpu_utils::check_gpu_call(cudaMemset(ptr, 0, bytes),
                              "BeamState (" DMT_GPU_NAME
                              "): zero device state");
}

void beam_copy_h2d_sync(void* dst,
                        const void* src,
                        SizeType bytes,
                        int device_id) {
    if (bytes == 0) {
        return;
    }
    const gpu_utils::ScopedDevice dev(device_id);
    gpu_utils::check_gpu_call(
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice),
        "BeamState (" DMT_GPU_NAME "): upload state");
}

void beam_copy_d2h_sync(void* dst,
                        const void* src,
                        SizeType bytes,
                        int device_id) {
    if (bytes == 0) {
        return;
    }
    const gpu_utils::ScopedDevice dev(device_id);
    gpu_utils::check_gpu_call(
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost),
        "BeamState (" DMT_GPU_NAME "): download state");
}

void beam_copy_d2d_sync(void* dst,
                        const void* src,
                        SizeType bytes,
                        int device_id) {
    if (bytes == 0) {
        return;
    }
    const gpu_utils::ScopedDevice dev(device_id);
    gpu_utils::check_gpu_call(
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice),
        "BeamState (" DMT_GPU_NAME "): copy device state");
}

struct GpuBeamSwapper::Impl {
    int device_id{0};
    SizeType payload_bytes{0};
    bool initialized{false};
    bool pinned_initialized{false};

    std::array<void*, 2> dev_slot{nullptr, nullptr};
    std::array<void*, 2> pin_slot{nullptr, nullptr};
    cudaStream_t copy_stream{nullptr};
    std::array<cudaEvent_t, 2> h2d_done{nullptr, nullptr};
    std::array<cudaEvent_t, 2> compute_done{nullptr, nullptr};
    std::array<cudaEvent_t, 2> d2h_done{nullptr, nullptr};

    Impl(int dev, SizeType bytes) noexcept
        : device_id(dev),
          payload_bytes(bytes) {}

    ~Impl() noexcept {
        const gpu_utils::ScopedDevice dev(device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        if (copy_stream != nullptr) {
            (void)cudaStreamSynchronize(copy_stream);
            (void)cudaStreamDestroy(copy_stream);
        }
        for (int s = 0; s < 2; ++s) {
            if (h2d_done[s] != nullptr) {
                (void)cudaEventDestroy(h2d_done[s]);
            }
            if (compute_done[s] != nullptr) {
                (void)cudaEventDestroy(compute_done[s]);
            }
            if (d2h_done[s] != nullptr) {
                (void)cudaEventDestroy(d2h_done[s]);
            }
            if (dev_slot[s] != nullptr) {
                (void)cudaFree(dev_slot[s]);
            }
            if (pin_slot[s] != nullptr) {
                (void)cudaFreeHost(pin_slot[s]);
            }
        }
    }

    void ensure_device_slots() {
        if (initialized || payload_bytes == 0) {
            return;
        }
        const gpu_utils::ScopedDevice dev(device_id);
        SizeType need = 0;
        for (int s = 0; s < 2; ++s) {
            if (dev_slot[s] == nullptr) {
                need += payload_bytes;
            }
        }
        if (need > 0) {
            const auto before = gpu_utils::device_memory_info();
            gpu_utils::check_free_memory(
                "BeamState (" DMT_GPU_NAME "): 2-slot async swap buffers", need,
                before, gpu_utils::kAdviceBudget);
        }
        if (copy_stream == nullptr) {
            gpu_utils::check_gpu_call(
                cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking),
                "BeamState (" DMT_GPU_NAME "): create copy stream");
        }
        for (int s = 0; s < 2; ++s) {
            if (dev_slot[s] == nullptr) {
                gpu_utils::check_gpu_call(
                    cudaMalloc(&dev_slot[s], payload_bytes),
                    "BeamState (" DMT_GPU_NAME "): allocate swap slot");
            }
            if (h2d_done[s] == nullptr) {
                gpu_utils::check_gpu_call(
                    cudaEventCreateWithFlags(&h2d_done[s],
                                             cudaEventDisableTiming),
                    "BeamState (" DMT_GPU_NAME "): create h2d event");
            }
            if (compute_done[s] == nullptr) {
                gpu_utils::check_gpu_call(
                    cudaEventCreateWithFlags(&compute_done[s],
                                             cudaEventDisableTiming),
                    "BeamState (" DMT_GPU_NAME "): create compute event");
            }
            if (d2h_done[s] == nullptr) {
                gpu_utils::check_gpu_call(
                    cudaEventCreateWithFlags(&d2h_done[s],
                                             cudaEventDisableTiming),
                    "BeamState (" DMT_GPU_NAME "): create d2h event");
            }
        }
        initialized = true;
    }

    void ensure_pinned_bounce() {
        if (pinned_initialized || payload_bytes == 0) {
            return;
        }
        const gpu_utils::ScopedDevice dev(device_id);
        for (int s = 0; s < 2; ++s) {
            if (pin_slot[s] == nullptr) {
                gpu_utils::check_gpu_call(cudaHostAlloc(&pin_slot[s],
                                                        payload_bytes,
                                                        cudaHostAllocDefault),
                                          "BeamState (" DMT_GPU_NAME
                                          "): allocate pinned bounce slot");
            }
        }
        pinned_initialized = true;
    }
};

GpuBeamSwapper::GpuBeamSwapper(int device_id, SizeType payload_bytes) noexcept
    : m_impl(std::make_unique<Impl>(device_id, payload_bytes)) {}

GpuBeamSwapper::~GpuBeamSwapper() noexcept = default;

SizeType GpuBeamSwapper::device_bytes() const noexcept {
    return (m_impl && m_impl->initialized) ? (2 * m_impl->payload_bytes) : 0;
}

SizeType GpuBeamSwapper::pinned_bytes() const noexcept {
    return (m_impl && m_impl->pinned_initialized) ? (2 * m_impl->payload_bytes)
                                                  : 0;
}

void GpuBeamSwapper::run_batch(std::span<BeamState* const> states,
                               Stream compute_stream,
                               const ImportFn& import_fn,
                               const ExecFn& exec_fn,
                               const ExportFn& export_fn) {
    if (states.empty()) {
        return;
    }
    const gpu_utils::ScopedDevice dev(m_impl->device_id);
    const auto comp_s   = static_cast<cudaStream_t>(compute_stream.native);
    const SizeType n    = states.size();
    const SizeType pbyt = m_impl->payload_bytes;

    // Identify which batch indices need host<->device swapping.
    std::vector<SizeType> host_order;
    bool need_bounce = false;
    for (SizeType i = 0; i < n; ++i) {
        const auto* st = BeamStateAccess::get(*states[i]);
        if (st->storage != BeamStorage::kDevice && pbyt > 0) {
            host_order.push_back(i);
            if (st->storage == BeamStorage::kHost) {
                need_bounce = true;
            }
        }
    }

    if (host_order.empty()) {
        // Fast path: all kDevice (or zero-byte payload). No copy_stream needed.
        for (SizeType i = 0; i < n; ++i) {
            auto* st = BeamStateAccess::get(*states[i]);
            import_fn(st->data_ptr(), *st, compute_stream);
            exec_fn(i, compute_stream);
            export_fn(st->data_ptr(), *st, compute_stream);
        }
        return;
    }

    m_impl->ensure_device_slots();
    if (need_bounce) {
        m_impl->ensure_pinned_bounce();
    }

    const auto copy_s = m_impl->copy_stream;
    std::array<bool, 2> slot_d2h_pending{false, false};
    std::array<BeamStateImpl*, 2> slot_bounce_dst{nullptr, nullptr};

    const auto finish_slot_d2h = [&](int slot) {
        if (!slot_d2h_pending[slot]) {
            return;
        }
        if (slot_bounce_dst[slot] != nullptr) {
            gpu_utils::check_gpu_call(
                cudaEventSynchronize(m_impl->d2h_done[slot]),
                "BeamState (" DMT_GPU_NAME "): sync bounce d2h");
            std::memcpy(slot_bounce_dst[slot]->host_data.data(),
                        m_impl->pin_slot[slot], pbyt);
            slot_bounce_dst[slot] = nullptr;
        } else {
            gpu_utils::check_gpu_call(
                cudaStreamWaitEvent(copy_s, m_impl->d2h_done[slot], 0),
                "BeamState (" DMT_GPU_NAME "): wait d2h event");
        }
        slot_d2h_pending[slot] = false;
    };

    const auto queue_h2d = [&](SizeType batch_idx, int slot) {
        finish_slot_d2h(slot);
        const auto* st      = BeamStateAccess::get(*states[batch_idx]);
        const void* src_pin = nullptr;
        if (st->storage == BeamStorage::kPinnedHost) {
            src_pin = st->pinned_ptr;
        } else {
            std::memcpy(m_impl->pin_slot[slot], st->host_data.data(), pbyt);
            src_pin = m_impl->pin_slot[slot];
        }
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(m_impl->dev_slot[slot], src_pin, pbyt,
                            cudaMemcpyHostToDevice, copy_s),
            "BeamState (" DMT_GPU_NAME "): async H2D state");
        gpu_utils::check_gpu_call(
            cudaEventRecord(m_impl->h2d_done[slot], copy_s),
            "BeamState (" DMT_GPU_NAME "): record h2d_done");
    };

    SizeType h_cursor = 0; // index into host_order
    try {
        // Prefetch the very first host state into slot 0.
        queue_h2d(host_order[0], 0);

        for (SizeType i = 0; i < n; ++i) {
            auto* st = BeamStateAccess::get(*states[i]);
            if (st->storage == BeamStorage::kDevice || pbyt == 0) {
                import_fn(st->data_ptr(), *st, compute_stream);
                exec_fn(i, compute_stream);
                export_fn(st->data_ptr(), *st, compute_stream);
                continue;
            }

            const int slot      = static_cast<int>(h_cursor & 1U);
            const int next_slot = slot ^ 1;
            const bool has_next = (h_cursor + 1) < host_order.size();

            // Wait for this slot's H2D before compute touches dev_slot[slot].
            gpu_utils::check_gpu_call(
                cudaStreamWaitEvent(comp_s, m_impl->h2d_done[slot], 0),
                "BeamState (" DMT_GPU_NAME "): wait h2d_done");

            // Overlap: kick off H2D for next host state into next_slot while
            // compute runs on slot.
            if (has_next) {
                queue_h2d(host_order[h_cursor + 1], next_slot);
            }

            import_fn(m_impl->dev_slot[slot], *st, compute_stream);
            exec_fn(i, compute_stream);
            // Export & D2H only queued after exec_fn succeeds.
            export_fn(m_impl->dev_slot[slot], *st, compute_stream);

            gpu_utils::check_gpu_call(
                cudaEventRecord(m_impl->compute_done[slot], comp_s),
                "BeamState (" DMT_GPU_NAME "): record compute_done");
            gpu_utils::check_gpu_call(
                cudaStreamWaitEvent(copy_s, m_impl->compute_done[slot], 0),
                "BeamState (" DMT_GPU_NAME "): wait compute_done");

            void* dst_pin = nullptr;
            if (st->storage == BeamStorage::kPinnedHost) {
                dst_pin               = st->pinned_ptr;
                slot_bounce_dst[slot] = nullptr;
            } else {
                dst_pin               = m_impl->pin_slot[slot];
                slot_bounce_dst[slot] = st;
            }
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(dst_pin, m_impl->dev_slot[slot], pbyt,
                                cudaMemcpyDeviceToHost, copy_s),
                "BeamState (" DMT_GPU_NAME "): async D2H state");
            gpu_utils::check_gpu_call(
                cudaEventRecord(m_impl->d2h_done[slot], copy_s),
                "BeamState (" DMT_GPU_NAME "): record d2h_done");
            slot_d2h_pending[slot] = true;
            ++h_cursor;
        }

        // Complete all pending D2H writes before returning to caller.
        for (int s = 0; s < 2; ++s) {
            if (slot_d2h_pending[s]) {
                gpu_utils::check_gpu_call(
                    cudaEventSynchronize(m_impl->d2h_done[s]),
                    "BeamState (" DMT_GPU_NAME "): sync final d2h");
                if (slot_bounce_dst[s] != nullptr) {
                    std::memcpy(slot_bounce_dst[s]->host_data.data(),
                                m_impl->pin_slot[s], pbyt);
                    slot_bounce_dst[s] = nullptr;
                }
                slot_d2h_pending[s] = false;
            }
        }
    } catch (...) {
        // Ensure neither stream touches caller/swap buffers after rethrow, and
        // flush any already-scheduled kHost bounce copy so completed beams keep
        // their exported payload consistent with their updated metadata.
        (void)cudaStreamSynchronize(comp_s);
        const cudaError_t copy_rc = cudaStreamSynchronize(copy_s);
        if (copy_rc == cudaSuccess) {
            for (int s = 0; s < 2; ++s) {
                if (slot_d2h_pending[s] && slot_bounce_dst[s] != nullptr) {
                    std::memcpy(slot_bounce_dst[s]->host_data.data(),
                                m_impl->pin_slot[s], pbyt);
                    slot_bounce_dst[s] = nullptr;
                }
            }
        }
        throw;
    }
}

} // namespace dmt::algorithms::detail
