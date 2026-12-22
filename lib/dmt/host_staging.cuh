#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/engines.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_utils.cuh"

/**
 * @file host_staging.cuh
 * @brief Host-memory staging for the GPU engines' host-memory entry points:
 * page-locked buffers and a chunked pipeline between pageable host memory and
 * the device. GPU backends do all host-side work on the calling thread.
 */

namespace dmt::gpu_host {

/**
 * @brief RAII page-locked ("pinned") host buffer.
 * @details
 * cudaHostAlloc'd memory transfers 2-3x faster than regular heap memory and
 * is required for cudaMemcpyAsync to actually run asynchronously with
 * respect to the host -- see dedisp's TDDPlan (cu::HostMemory) for the same
 * rationale. reserve() never shrinks, so repeated calls reuse one
 * allocation.
 */
template <typename T> class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() { release(); }
    PinnedBuffer(const PinnedBuffer&)            = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&&)                 = delete;
    PinnedBuffer& operator=(PinnedBuffer&&)      = delete;

    void reserve(SizeType n) {
        if (n <= m_capacity) {
            return;
        }
        release();
        gpu_utils::check_allocation(
            cudaHostAlloc(reinterpret_cast<void**>(&m_ptr),
                          std::max<SizeType>(n, 1) * sizeof(T),
                          cudaHostAllocDefault),
            n * sizeof(T), "pinned host allocation");
        m_capacity = n;
    }
    [[nodiscard]] T* data() noexcept { return m_ptr; }
    [[nodiscard]] const T* data() const noexcept { return m_ptr; }
    [[nodiscard]] SizeType capacity() const noexcept { return m_capacity; }

private:
    void release() noexcept {
        if (m_ptr != nullptr) {
            cudaFreeHost(m_ptr);
            m_ptr      = nullptr;
            m_capacity = 0;
        }
    }
    T* m_ptr            = nullptr;
    SizeType m_capacity = 0;
};

/**
 * @brief Host-memory transfers of a GPU engine on one stream.
 * @details
 * Host to device: a plain pageable cudaMemcpyAsync. The driver stages it
 * efficiently, and host-side staging threads measured no faster.
 *
 * Device to host: large results (at least pinned_min_bytes()) are cut into
 * kChunkBytes chunks and drained on the calling thread through two
 * page-locked buffers: while one chunk is on the bus, the other is copied
 * out with memcpy, so PCIe and the pageable memcpy overlap. The pinned
 * footprint is fixed (two chunks, taken on first use) whatever the result
 * size. Smaller results use one pageable copy.
 */
class ChunkedStager {
public:
    static constexpr SizeType kChunkBytes =
        algorithms::detail::kHostStagingChunkBytes;

    /// One contiguous piece of a transfer.
    struct Segment {
        void* dst;
        const void* src;
        SizeType bytes;
    };

    explicit ChunkedStager(int device_id = 0) noexcept
        : m_device_id(device_id) {}
    ~ChunkedStager() {
        bool has_gpu_res = (m_stream != nullptr);
        for (int b = 0; b < kBuffers; ++b) {
            has_gpu_res = has_gpu_res || (m_done[b] != nullptr);
        }
        if (has_gpu_res) {
            const gpu_utils::ScopedDevice dev(
                m_device_id, gpu_utils::ScopedDevice::kNoThrow);
            for (int b = 0; b < kBuffers; ++b) {
                if (m_done[b] != nullptr) {
                    cudaEventDestroy(m_done[b]);
                }
            }
            if (m_stream != nullptr) {
                cudaStreamDestroy(m_stream);
            }
        }
    }
    ChunkedStager(const ChunkedStager&)            = delete;
    ChunkedStager& operator=(const ChunkedStager&) = delete;
    ChunkedStager(ChunkedStager&&)                 = delete;
    ChunkedStager& operator=(ChunkedStager&&)      = delete;

    /// Pinned host bytes currently allocated by this stager (0 until a large
    /// to_host() triggers pin_buffers()).
    [[nodiscard]] SizeType pinned_bytes() const noexcept {
        SizeType total = 0;
        for (int b = 0; b < kBuffers; ++b) {
            total += m_pin[b].capacity();
        }
        return total;
    }

    /// Minimum D2H transfer size (bytes) that uses the pinned pipeline.
    [[nodiscard]] SizeType pinned_min_bytes() const noexcept {
        return SizeType{kBuffers} * kChunkBytes;
    }

    /// The stream the copies run on (created on first use); device work
    /// between a to_device() and a to_host() should be issued on it.
    [[nodiscard]] cudaStream_t stream() {
        init();
        return m_stream;
    }

    /// Enqueues pageable @p src -> device @p dst on stream().
    void to_device(void* dst, const void* src, SizeType bytes) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        init();
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, m_stream),
            "host staging: H2D copy failed");
    }

    /// Copies every segment (src on the device, dst in pageable host
    /// memory) after the work already on stream(); returns when the host
    /// buffers hold the data. A worker issues each chunk's device copy one
    /// chunk ahead of draining it.
    void to_host(std::span<const Segment> segs) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        init();
        SizeType total = 0;
        for (const auto& sg : segs) {
            total += sg.bytes;
        }
        if (total < pinned_min_bytes()) {
            try {
                for (const auto& sg : segs) {
                    gpu_utils::check_gpu_call(
                        cudaMemcpyAsync(sg.dst, sg.src, sg.bytes,
                                        cudaMemcpyDeviceToHost, m_stream),
                        "host staging: D2H copy failed");
                }
                gpu_utils::check_gpu_call(cudaStreamSynchronize(m_stream));
            } catch (...) {
                (void)cudaStreamSynchronize(m_stream);
                throw;
            }
            return;
        }
        pin_buffers();
        auto issue = [&](int b, const Segment& c) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(m_pin[b].data(), c.src, c.bytes,
                                cudaMemcpyDeviceToHost, m_stream),
                "host staging: D2H copy failed");
            gpu_utils::check_gpu_call(cudaEventRecord(m_done[b], m_stream));
        };
        auto drain = [&](int b, const Segment& c) {
            gpu_utils::check_gpu_call(cudaEventSynchronize(m_done[b]));
            std::memcpy(c.dst, m_pin[b].data(), c.bytes);
        };
        run(segs, drain, issue);
    }

private:
    /// Cuts the segments into chunks and walks them in order, alternating
    /// between the two pinned buffers: ahead(buffer, chunk) for the next
    /// chunk, then body(buffer, chunk) for the current one. On an error the
    /// stream is synchronized before rethrowing, so no copy is left in
    /// flight into a buffer.
    template <typename Body, typename Ahead>
    void
    run(std::span<const Segment> segs, const Body& body, const Ahead& ahead) {
        std::vector<Segment> chunks;
        for (const auto& sg : segs) {
            for (SizeType off = 0; off < sg.bytes; off += kChunkBytes) {
                chunks.push_back({static_cast<uint8_t*>(sg.dst) + off,
                                  static_cast<const uint8_t*>(sg.src) + off,
                                  std::min(kChunkBytes, sg.bytes - off)});
            }
        }
        const SizeType n = chunks.size();
        try {
            if (n > 0) {
                ahead(0, chunks[0]);
            }
            for (SizeType k = 0; k < n; ++k) {
                if (k + 1 < n) {
                    ahead(static_cast<int>((k + 1) % 2), chunks[k + 1]);
                }
                body(static_cast<int>(k % 2), chunks[k]);
            }
        } catch (...) {
            (void)cudaStreamSynchronize(m_stream);
            throw;
        }
    }

    void init() {
        if (m_stream != nullptr) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        // A blocking stream: legacy default-stream work (synchronous
        // cudaMemcpy of host snapshots, say) stays ordered with it.
        gpu_utils::check_gpu_call(cudaStreamCreate(&m_stream),
                                  "host staging: stream creation failed");
    }

    void pin_buffers() {
        if (m_done[kBuffers - 1] != nullptr) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        for (int b = 0; b < kBuffers; ++b) {
            if (m_done[b] != nullptr) {
                continue;
            }
            m_pin[b].reserve(kChunkBytes);
            gpu_utils::check_gpu_call(
                cudaEventCreateWithFlags(&m_done[b], cudaEventDisableTiming),
                "host staging: event creation failed");
            // Recorded once, so the first waits return immediately.
            gpu_utils::check_gpu_call(cudaEventRecord(m_done[b], m_stream));
        }
    }

    static constexpr int kBuffers = 2;

    int m_device_id{0};
    cudaStream_t m_stream{nullptr};
    PinnedBuffer<uint8_t> m_pin[kBuffers];
    cudaEvent_t m_done[kBuffers]{};
};

/// Lazily and transactionally allocates device copies of per-group host input
/// buffers and an optional output buffer, rolling back newly allocated buffers
/// on OOM so partial allocations never leak or skew host-staging accounting.
template <typename RawVec, typename OutBuf, typename GroupBytesFn>
inline void allocate_staged_buffers(RawVec& raw,
                                    const GroupBytesFn& group_bytes,
                                    OutBuf* out_buf,
                                    SizeType out_elems,
                                    std::string_view what,
                                    std::string_view advice) {
    SizeType need = 0;
    for (SizeType g = 0; g < raw.size(); ++g) {
        if (raw[g].capacity() == 0) {
            need += group_bytes(g);
        }
    }
    if (out_buf != nullptr && out_buf->capacity() == 0) {
        using OutElem = std::remove_pointer_t<decltype(out_buf->data())>;
        need += out_elems * sizeof(OutElem);
    }
    if (need == 0) {
        return;
    }
    const auto before = gpu_utils::device_memory_info();
    gpu_utils::check_free_memory(what, need, before, advice);
    std::vector<SizeType> newly_alloc;
    newly_alloc.reserve(raw.size());
    bool alloc_out = false;
    try {
        for (SizeType g = 0; g < raw.size(); ++g) {
            if (raw[g].capacity() == 0) {
                raw[g].reserve(group_bytes(g));
                newly_alloc.push_back(g);
            }
        }
        if (out_buf != nullptr && out_buf->capacity() == 0) {
            out_buf->reserve(out_elems);
            alloc_out = true;
        }
    } catch (const std::exception& e) {
        if (alloc_out) {
            out_buf->release();
        }
        for (const SizeType g : newly_alloc) {
            raw[g].release();
        }
        throw gpu_utils::allocation_failure(what, need, before, e, advice);
    }
}

} // namespace dmt::gpu_host
