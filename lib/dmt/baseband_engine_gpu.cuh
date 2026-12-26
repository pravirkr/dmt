#pragma once

// The half that the GPU BasebandDechirp and BasebandFilterbank engines share:
// (deferred) allocation, host staging, the two execute() entry points, the
// subband descriptors and the memory report. An engine adds its buffers,
// plans and kernels.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/types.hpp"

#include "dmt/engines.hpp"
#include "dmt/fourier_gpu.cuh"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"

namespace dmt::algorithms::detail {

/// Where one subband's elements live in the input (utils::BasebandStrides).
struct SubbandDesc {
    const uint8_t* data;
    uint64_t base; // subband offset (elements)
    uint64_t pol;  // element strides
    uint64_t ri;
    uint64_t time;
};

/// @tparam EngineT The backend-neutral engine interface.
/// @tparam GeomT Its geometry (a utils::BasebandGroups).
/// @tparam UsageT Its memory_usage() type.
/// @tparam HostT, DevT Output element on the host and on the device.
template <typename EngineT,
          typename GeomT,
          typename UsageT,
          typename HostT,
          typename DevT>
class BasebandGpuEngine : public EngineT {
public:
    void allocate() override {
        if (m_allocated) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto planned = memory_usage();
        const auto before  = gpu_utils::device_memory_info();
        const auto what    = fmt::format("{} (" DMT_GPU_NAME ")", m_name);
        const auto advice =
            fmt::format("free device memory before constructing {}", m_name);
        gpu_utils::check_free_memory(what, planned.total(), before, advice);
        try {
            m_deferred.materialize();
            create_resources();
        } catch (const std::logic_error&) {
            throw;
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure(what, planned.total(), before,
                                                e, advice);
        }
        m_allocated = true;
        if (memory_usage().workspace != planned.workspace) {
            throw std::logic_error(fmt::format(
                "{}: allocated memory differs from the plan", what));
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<HostT> out) override {
        validate_groups(m_geom, groups);
        validate_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);
        gpu_host::allocate_staged_buffers(
            m_raw, [&](SizeType g) { return m_geom.input_bytes[g]; }, &m_out,
            m_geom.output_size,
            fmt::format("{} (" DMT_GPU_NAME ") host staging", m_name),
            "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
            "shorter block_nsamps");
        cudaStream_t stream = m_host.stream();
        gpu_utils::ScopedDeviceWork work(m_fence, stream);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (SizeType g = 0; g < groups.size(); ++g) {
            // m_raw[g] holds exactly input_bytes[g], the validated group size.
            m_host.to_device(m_raw[g].data(), groups[g].data(),
                             groups[g].size());
            d_groups.emplace_back(m_raw[g].data(), groups[g].size());
        }

        run(d_groups, m_out.data(), stream);
        work.mark();

        const gpu_host::ChunkedStager::Segment seg{out.data(), m_out.data(),
                                                   output_bytes()};
        m_host.to_host(std::span(&seg, 1)); // synchronises the stream
    }

    void execute(std::span<const DeviceSpan<const uint8_t>> groups,
                 DeviceSpan<HostT> out,
                 Stream stream) override {
        validate_groups(m_geom, groups);
        validate_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto d_groups  = device_groups(groups);
        const cudaStream_t s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        run(d_groups, reinterpret_cast<DevT*>(out.data()), s);
        work.mark();
    }

    [[nodiscard]] UsageT memory_usage() const noexcept override {
        SizeType staging = m_out.bytes();
        for (const auto& r : m_raw) {
            staging += r.bytes();
        }
        SizeType host_staging = 0;
        if (staging == 0) { // not allocated yet: what a host call will add
            host_staging = output_bytes();
            for (const SizeType b : m_geom.input_bytes) {
                host_staging += b;
            }
        }
        return {.workspace = workspace_bytes() + m_desc.bytes() + staging,
                .output    = output_bytes(),
                .pinned = m_host.pinned_bytes() + m_desc_stage.pinned_bytes(),
                .host_pinned  = host_staging_pinned_bytes(output_bytes()),
                .host_staging = host_staging};
    }

protected:
    BasebandGpuEngine(std::string_view name, const GeomT& geom, int device_id)
        : m_geom(geom),
          m_device_id(device_id),
          m_name(name),
          m_desc_stage(device_id),
          m_host(device_id) {}

    /// Sizes the buffers and, unless @p defer, allocates everything. Called
    /// by the engine's constructor.
    void construct(bool defer) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        {
            const gpu_utils::DeferScope scope(defer ? &m_deferred : nullptr);
            initialise();
            m_desc_h.resize(m_geom.config.nsub);
            m_desc.reserve(m_geom.config.nsub);
            m_raw.resize(m_geom.groups.size());
        }
        if (!defer) {
            create_resources();
            m_allocated = true;
        }
    }

    /// Waits for the device work that uses the engine's buffers. Called by
    /// the engine's destructor, whose members go before this class's.
    void wait_idle() noexcept {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_fence.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
    }

    [[nodiscard]] Backend backend() const noexcept override {
        return kGPUBackend;
    }

    /// Chooses the path and reserves the engine's own device buffers.
    virtual void initialise() = 0;
    /// Creates what needs allocated buffers: FFT plans, table uploads.
    virtual void create_resources() = 0;
    /// Bytes of the engine's own device buffers.
    [[nodiscard]] virtual SizeType workspace_bytes() const noexcept = 0;
    virtual void run(std::span<const cuda::std::span<const uint8_t>> d_groups,
                     DevT* d_out,
                     cudaStream_t stream)                           = 0;

    /// The block's descriptors, in ascending frequency, to m_desc.
    void
    upload_descriptors(std::span<const cuda::std::span<const uint8_t>> d_groups,
                       cudaStream_t stream,
                       std::string_view msg) {
        const SizeType nsub = m_geom.config.nsub;
        const bool desc     = m_geom.config.format.descending;
        for (SizeType s = 0; s < nsub; ++s) {
            const SizeType m = desc ? (nsub - 1 - s) : s;
            const SizeType g = m_geom.sub_group[m];
            const auto& st   = m_geom.strides[g];
            m_desc_h[s]      = {.data = d_groups[g].data(),
                                .base = (m - m_geom.group_offset[g]) * st.freq,
                                .pol  = st.pol,
                                .ri   = st.ri,
                                .time = st.time};
        }
        m_desc_stage.upload(m_desc.data(), m_desc_h.data(), nsub, stream, msg);
    }

    const GeomT& m_geom;
    int m_device_id;
    // Pending device buffers of a deferred construction (declared before
    // them: a pending buffer leaves the list when it is destroyed).
    gpu_utils::PendingList m_deferred;
    fourier_gpu::DevBuf<SubbandDesc> m_desc;

private:
    [[nodiscard]] SizeType output_bytes() const noexcept {
        return m_geom.output_size * sizeof(HostT);
    }

    std::string_view m_name;
    std::vector<SubbandDesc> m_desc_h;
    gpu_utils::PinnedStage<SubbandDesc> m_desc_stage;

    // Device copies for host-memory execute() calls, allocated by the first.
    std::vector<fourier_gpu::DevBuf<uint8_t>> m_raw;
    fourier_gpu::DevBuf<DevT> m_out;
    gpu_host::ChunkedStager m_host;
    gpu_utils::DeviceWorkFence m_fence;
    bool m_allocated{false};
};

} // namespace dmt::algorithms::detail
