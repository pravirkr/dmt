#include "dmt/algorithms/baseband_dechirp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/baseband_dechirp_common.hpp"
#include "dmt/baseband_decode.cuh"
#include "dmt/baseband_layout.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft_cuda.cuh"
#include "dmt/fourier_gpu.cuh"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"

namespace dmt::algorithms {

namespace {

using fourier_gpu::DevBuf;
using fourier_gpu::kBlock;

// Fixed GPU scratch target (64 MiB): bounds working memory regardless of
// subband count or block length, independent of free device memory.
constexpr SizeType kScratchBytes = SizeType{64} << 20;
// Precomputed float2 chirp table caps: cache all subbands permanently up to
// 32 MiB; otherwise tile subbands up to 16 MiB when nfft > 1.
constexpr SizeType kChirpCacheMaxBytes = SizeType{32} << 20;
constexpr SizeType kChirpTileMaxBytes  = SizeType{16} << 20;

template <typename T> cuda::std::span<T> to_cuda(DeviceSpan<T> span) {
    return {span.data(), span.size()};
}

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

__device__ __forceinline__ double strict_ddiv(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

struct SubbandDesc {
    const uint8_t* data;
    uint64_t base; // subband offset (elements)
    uint64_t pol;  // element strides
    uint64_t ri;
    uint64_t time;
};

struct SubbandChirp {
    double fc;
    double coeff;
    double r_s;
};

// Build float2 chirp table for ns subbands [sub_begin, sub_begin + ns) x nbin.
__global__ void __launch_bounds__(kBlock)
    dechirp_build_chirp_kernel(const SubbandChirp* __restrict__ chirps,
                               uint64_t sub_begin,
                               uint64_t ns,
                               uint64_t nbin,
                               uint64_t half,
                               double bw_bin,
                               double inv_bw_sub,
                               float inv_nbin,
                               float2* __restrict__ chirp_tbl) {
    const auto nbin_d = static_cast<double>(nbin);
    for (uint64_t ls = blockIdx.y; ls < ns; ls += gridDim.y) {
        const SubbandChirp c = chirps[sub_begin + ls];
        float2* dst          = chirp_tbl + (ls * nbin);
        for (uint64_t b =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             b < nbin; b += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const double kk  = b < half ? static_cast<double>(b)
                                        : static_cast<double>(b) - nbin_d;
            const double fp  = kk * bw_bin;
            const double phi = strict_ddiv(c.coeff * fp * fp, c.fc + fp) -
                               (fp * inv_bw_sub * c.r_s);
            const auto turn  = static_cast<float>(phi - rint(phi));
            float sn         = 0.0F;
            float cs         = 0.0F;
            sincospif(2.0F * turn, &sn, &cs);
            dst[b] = {cs * inv_nbin, sn * inv_nbin};
        }
    }
}

// Flattened (s, j) unpack: 2D grid (i tiles, batch block lb) eliminates
// per-element divisions and saturates cuFFT with up to 64 MiB batches.
__global__ void __launch_bounds__(kBlock)
    dechirp_unpack_flat_kernel(const SubbandDesc* __restrict__ desc,
                               utils::BasebandDecodeParams dec,
                               float im_sign,
                               uint64_t sub_begin,
                               uint64_t b0,
                               uint64_t nb,
                               uint64_t nfft,
                               uint64_t step,
                               uint64_t block_nsamps,
                               uint64_t nbin,
                               float2* __restrict__ scratch) {
    for (uint64_t lb = blockIdx.y; lb < nb; lb += gridDim.y) {
        const uint64_t b_idx    = b0 + lb;
        const uint64_t ls       = b_idx / nfft;
        const uint64_t j        = b_idx - (ls * nfft);
        const bool last         = (j + 1 == nfft);
        const uint64_t in_start = last ? (block_nsamps - nbin) : (j * step);
        const SubbandDesc d     = desc[sub_begin + ls];
        float2* dst0            = scratch + (lb * 2 * nbin);
        float2* dst1            = dst0 + nbin;
        for (uint64_t i =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             i < nbin; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const uint64_t e0 = d.base + ((in_start + i) * d.time);
            float a0          = 0.0F;
            float b0v         = 0.0F;
            float a1          = 0.0F;
            float b1v         = 0.0F;
            utils::decode_baseband_sample(d.data, e0, d.pol, d.ri, dec, a0, b0v,
                                          a1, b1v);
            dst0[i] = {a0, im_sign * b0v};
            dst1[i] = {a1, im_sign * b1v};
        }
    }
}

// Multiply flattened batch blocks by cached/tiled float2 chirp table.
__global__ void __launch_bounds__(kBlock)
    dechirp_mul_flat_kernel(const float2* __restrict__ chirp_tbl,
                            uint64_t chirp_sub_base,
                            uint64_t b0,
                            uint64_t nb,
                            uint64_t nfft,
                            uint64_t nbin,
                            float2* __restrict__ scratch) {
    for (uint64_t lb = blockIdx.y; lb < nb; lb += gridDim.y) {
        const uint64_t ls = (b0 + lb) / nfft;
        const float2* __restrict__ hrow =
            chirp_tbl + ((chirp_sub_base + ls) * nbin);
        float2* row0 = scratch + (lb * 2 * nbin);
        float2* row1 = row0 + nbin;
        for (uint64_t b =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             b < nbin; b += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const float2 h  = __ldg(hrow + b);
            const float2 x0 = row0[b];
            const float2 x1 = row1[b];
            row0[b]         = fourier_gpu::cmul(x0, h);
            row1[b]         = fourier_gpu::cmul(x1, h);
        }
    }
}

// Direct 2D chirp multiply (used when the full table > 32 MiB and either
// nfft == 1 or a single subband's chirp row > 16 MiB).
__global__ void __launch_bounds__(kBlock)
    dechirp_chirp_2d_kernel(const SubbandChirp* __restrict__ chirps,
                            uint64_t sub_begin,
                            uint64_t b0,
                            uint64_t nb,
                            uint64_t nfft,
                            uint64_t nbin,
                            uint64_t half,
                            double bw_bin,
                            double inv_bw_sub,
                            float inv_nbin,
                            float2* __restrict__ scratch) {
    const auto nbin_d = static_cast<double>(nbin);
    for (uint64_t lb = blockIdx.y; lb < nb; lb += gridDim.y) {
        const uint64_t ls    = (b0 + lb) / nfft;
        const SubbandChirp c = chirps[sub_begin + ls];
        float2* row0         = scratch + (lb * 2 * nbin);
        float2* row1         = row0 + nbin;
        for (uint64_t b =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             b < nbin; b += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const double kk  = b < half ? static_cast<double>(b)
                                        : static_cast<double>(b) - nbin_d;
            const double fp  = kk * bw_bin;
            const double phi = strict_ddiv(c.coeff * fp * fp, c.fc + fp) -
                               (fp * inv_bw_sub * c.r_s);
            const auto turn  = static_cast<float>(phi - rint(phi));
            float sn         = 0.0F;
            float cs         = 0.0F;
            sincospif(2.0F * turn, &sn, &cs);
            const float2 h  = {cs * inv_nbin, sn * inv_nbin};
            const float2 x0 = row0[b];
            const float2 x1 = row1[b];
            row0[b]         = fourier_gpu::cmul(x0, h);
            row1[b]         = fourier_gpu::cmul(x1, h);
        }
    }
}

// Pack valid [keep_offset, keep_offset + keep) of flattened batch blocks into
// ascending-frequency FTPRI output using 16-byte coalesced float4 stores when
// output is 16-byte aligned, or two 8-byte float2 stores for 8-byte-aligned
// complex64 device slices.
__global__ void __launch_bounds__(kBlock)
    dechirp_pack_flat_kernel(const float2* __restrict__ scratch,
                             uint64_t sub_begin,
                             uint64_t b0,
                             uint64_t nb,
                             uint64_t nfft,
                             uint64_t nbin,
                             uint64_t noverlap,
                             uint64_t step,
                             uint64_t output_nsamps,
                             float2* __restrict__ out) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(out) & 15U) == 0U;
    for (uint64_t lb = blockIdx.y; lb < nb; lb += gridDim.y) {
        const uint64_t b_idx       = b0 + lb;
        const uint64_t ls          = b_idx / nfft;
        const uint64_t j           = b_idx - (ls * nfft);
        const uint64_t out_start   = j * step;
        const bool last            = (j + 1 == nfft);
        const uint64_t keep        = last ? (output_nsamps - out_start) : step;
        const uint64_t keep_offset = last ? (nbin - noverlap - keep) : noverlap;
        const uint64_t s           = sub_begin + ls;
        const float2* row0         = scratch + (lb * 2 * nbin) + keep_offset;
        const float2* row1         = row0 + nbin;
        const uint64_t off         = (s * output_nsamps) + out_start;
        if (aligned16) {
            float4* dst = reinterpret_cast<float4*>(out) + off;
            for (uint64_t t = (static_cast<uint64_t>(blockIdx.x) * blockDim.x) +
                              threadIdx.x;
                 t < keep; t += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
                const float2 y0 = row0[t];
                const float2 y1 = row1[t];
                dst[t]          = {y0.x, y0.y, y1.x, y1.y};
            }
        } else {
            float2* dst2 = out + (off * 2);
            for (uint64_t t = (static_cast<uint64_t>(blockIdx.x) * blockDim.x) +
                              threadIdx.x;
                 t < keep; t += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
                dst2[2 * t]       = row0[t];
                dst2[(2 * t) + 1] = row1[t];
            }
        }
    }
}

class BasebandDechirpCudaEngine final : public detail::BasebandDechirpEngine {
public:
    BasebandDechirpCudaEngine(const detail::BasebandDechirpGeometry& geom,
                              const detail::BasebandDechirpEngineConfig& cfg)
        : m_geom(geom),
          m_device_id(cfg.exec.device),
          m_desc_stage(cfg.exec.device),
          m_host(cfg.exec.device),
          m_allocated(!cfg.defer_allocation) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        {
            const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                                   : nullptr);
            initialise();
        }
        if (!cfg.defer_allocation) {
            if (m_chirp_all) {
                upload_chirp_table();
            }
            create_fft_plans();
        }
    }

    ~BasebandDechirpCudaEngine() override {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_fence.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
    }
    BasebandDechirpCudaEngine(const BasebandDechirpCudaEngine&) = delete;
    BasebandDechirpCudaEngine&
    operator=(const BasebandDechirpCudaEngine&)                       = delete;
    BasebandDechirpCudaEngine(BasebandDechirpCudaEngine&&)            = delete;
    BasebandDechirpCudaEngine& operator=(BasebandDechirpCudaEngine&&) = delete;

    void allocate() override {
        if (m_allocated) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto planned = memory_usage();
        const auto before  = gpu_utils::device_memory_info();
        constexpr std::string_view kAdvice =
            "free device memory before constructing BasebandDechirp";
        gpu_utils::check_free_memory("BasebandDechirp (" DMT_GPU_NAME ")",
                                     planned.total(), before, kAdvice);
        try {
            m_deferred.materialize();
            if (m_chirp_all) {
                upload_chirp_table();
            }
            create_fft_plans();
        } catch (const std::logic_error&) {
            throw;
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure(
                "BasebandDechirp (" DMT_GPU_NAME ")", planned.total(), before,
                e, kAdvice);
        }
        m_allocated    = true;
        const auto got = memory_usage();
        if (got.workspace != planned.workspace) {
            throw std::logic_error("BasebandDechirp (" DMT_GPU_NAME
                                   "): allocated memory differs from the plan");
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<ComplexType> out) override {
        detail::validate_dechirp_groups(m_geom, groups);
        detail::validate_dechirp_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);
        allocate_host_staging();
        cudaStream_t stream = m_host.stream();
        gpu_utils::ScopedDeviceWork work(m_fence, stream);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (SizeType g = 0; g < groups.size(); ++g) {
            // m_raw[g] holds exactly input_bytes[g], the validated group size.
            m_host.to_device(m_raw[g].data(), groups[g].data(),
                             m_geom.input_bytes[g]);
            d_groups.emplace_back(m_raw[g].data(), m_geom.input_bytes[g]);
        }

        run(d_groups, m_out.data(), stream);
        work.mark();

        const gpu_host::ChunkedStager::Segment seg{
            out.data(), m_out.data(), m_geom.output_size * sizeof(ComplexType)};
        m_host.to_host(std::span(&seg, 1)); // synchronises the stream
    }

    void execute(std::span<const DeviceSpan<const uint8_t>> groups,
                 DeviceSpan<ComplexType> out,
                 Stream stream) override {
        detail::validate_dechirp_groups(m_geom, groups);
        detail::validate_dechirp_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (const auto& g : groups) {
            d_groups.push_back(to_cuda(g));
        }

        const cudaStream_t s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        run(d_groups, reinterpret_cast<ComplexTypeGPU*>(to_cuda(out).data()),
            s);
        work.mark();
    }

    [[nodiscard]] BasebandDechirpMemoryUsage
    memory_usage() const noexcept override {
        const SizeType workspace = m_scratch.bytes() + m_fft_work.bytes() +
                                   m_chirp_tbl.bytes() + m_chirps.bytes() +
                                   m_desc.bytes();
        SizeType staging         = m_out.bytes();
        for (const auto& r : m_raw) {
            staging += r.bytes();
        }
        const SizeType output_bytes = m_geom.output_size * sizeof(ComplexType);
        return {.workspace = workspace + staging,
                .output    = output_bytes,
                .pinned = m_host.pinned_bytes() + m_desc_stage.pinned_bytes(),
                .host_pinned  = detail::host_staging_pinned_bytes(output_bytes),
                .host_staging = staging == 0 ? host_staging_bytes() : 0};
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return detail::kGPUBackend;
    }

private:
    const detail::BasebandDechirpGeometry& m_geom;
    int m_device_id;
    // Pending device buffers of a deferred construction (declared before
    // them: a pending buffer leaves the list when it is destroyed).
    gpu_utils::PendingList m_deferred;

    SizeType m_batch_blocks{1};
    SizeType m_tile_subs{1};
    bool m_chirp_all{false};
    bool m_use_chirp_tbl{false};
    float m_im_sign{1.0F};
    std::vector<SizeType> m_fft_batches;

    DevBuf<ComplexTypeGPU> m_scratch;
    DevBuf<uint8_t> m_fft_work;
    DevBuf<float2> m_chirp_tbl; // cached all (<=32 MiB) or tile (<=16 MiB)
    DevBuf<SubbandChirp> m_chirps;
    DevBuf<SubbandDesc> m_desc;
    std::vector<SubbandDesc> m_desc_h;
    gpu_utils::PinnedStage<SubbandDesc> m_desc_stage;
    std::vector<std::pair<SizeType, std::unique_ptr<utils::CUFFTManager>>>
        m_ffts;

    // Lazy device copies for host-memory execute() calls (never allocated by
    // device-only callers).
    std::vector<DevBuf<uint8_t>> m_raw;
    DevBuf<ComplexTypeGPU> m_out;
    gpu_host::ChunkedStager m_host;
    gpu_utils::DeviceWorkFence m_fence;
    bool m_allocated{false};

    [[nodiscard]] SizeType host_staging_bytes() const noexcept {
        SizeType raw = 0;
        for (const SizeType b : m_geom.input_bytes) {
            raw += b;
        }
        return raw + (m_geom.output_size * sizeof(ComplexType));
    }

    void allocate_host_staging() {
        SizeType need = 0;
        for (SizeType g = 0; g < m_raw.size(); ++g) {
            if (m_raw[g].capacity() == 0) {
                need += m_geom.input_bytes[g];
            }
        }
        if (m_out.capacity() == 0) {
            need += m_geom.output_size * sizeof(ComplexType);
        }
        if (need == 0) {
            return;
        }
        const auto before = gpu_utils::device_memory_info();
        constexpr std::string_view kAdvice =
            "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
            "shorter block_nsamps";
        gpu_utils::check_free_memory("BasebandDechirp (" DMT_GPU_NAME
                                     ") host staging",
                                     need, before, kAdvice);
        std::vector<SizeType> newly_alloc;
        newly_alloc.reserve(m_raw.size());
        bool alloc_out = false;
        try {
            for (SizeType g = 0; g < m_raw.size(); ++g) {
                if (m_raw[g].capacity() == 0) {
                    m_raw[g].reserve(m_geom.input_bytes[g]);
                    newly_alloc.push_back(g);
                }
            }
            if (m_out.capacity() == 0) {
                m_out.reserve(m_geom.output_size);
                alloc_out = true;
            }
        } catch (const std::exception& e) {
            if (alloc_out) {
                m_out.release();
            }
            for (const SizeType g : newly_alloc) {
                m_raw[g].release();
            }
            throw gpu_utils::allocation_failure("BasebandDechirp (" DMT_GPU_NAME
                                                ") host staging",
                                                need, before, e, kAdvice);
        }
    }

    void initialise() {
        m_im_sign = m_geom.config.format.lower_sideband ? -1.0F : 1.0F;
        const SizeType nsub = m_geom.config.nsub;
        const SizeType nbin = m_geom.nbin;
        const SizeType nfft = m_geom.nfft;

        const SizeType block_bytes  = 2 * nbin * sizeof(ComplexTypeGPU);
        const SizeType total_blocks = nsub * nfft;
        m_batch_blocks =
            std::clamp<SizeType>(kScratchBytes / block_bytes, 1, total_blocks);
        m_scratch.reserve(m_batch_blocks * 2 * nbin);

        const SizeType chirp_sub_bytes = nbin * sizeof(float2);
        const SizeType all_chirp_bytes = nsub * chirp_sub_bytes;
        if (all_chirp_bytes <= kChirpCacheMaxBytes) {
            m_chirp_all     = true;
            m_use_chirp_tbl = true;
            m_tile_subs     = nsub;
            m_chirp_tbl.reserve(nsub * nbin);
        } else if (nfft > 1 && chirp_sub_bytes <= kChirpTileMaxBytes) {
            m_chirp_all     = false;
            m_use_chirp_tbl = true;
            m_tile_subs     = std::clamp<SizeType>(
                kChirpTileMaxBytes / chirp_sub_bytes, 1, nsub);
            m_chirp_tbl.reserve(m_tile_subs * nbin);
        } else {
            m_chirp_all     = false;
            m_use_chirp_tbl = false;
            m_tile_subs     = nsub;
        }

        // Collect all distinct cuFFT batch counts across tiles; every plan
        // shares the single external workspace m_fft_work.
        auto add_batch = [&](SizeType nb) {
            if (nb == 0) {
                return;
            }
            if (std::ranges::find(m_fft_batches, nb) == m_fft_batches.end()) {
                m_fft_batches.push_back(nb);
            }
        };
        for (SizeType s0 = 0; s0 < nsub; s0 += m_tile_subs) {
            const SizeType ns     = std::min(m_tile_subs, nsub - s0);
            const SizeType tile_b = ns * nfft;
            if (tile_b >= m_batch_blocks) {
                add_batch(m_batch_blocks);
            }
            add_batch(tile_b % m_batch_blocks);
        }
        SizeType max_ws = 0;
        for (const SizeType nb : m_fft_batches) {
            max_ws =
                std::max(max_ws, utils::CUFFTManager::query_workspace_bytes(
                                     utils::FFTKind::kC2CForward, nbin, 2 * nb,
                                     m_device_id));
        }
        if (max_ws > 0) {
            m_fft_work.reserve(max_ws);
        }

        if (!m_chirp_all) {
            std::vector<SubbandChirp> chirps_h(nsub);
            for (SizeType s = 0; s < nsub; ++s) {
                chirps_h[s] = {m_geom.f_sub[s], m_geom.chirp_coeff[s],
                               m_geom.r_sub[s]};
            }
            m_chirps.upload(chirps_h);
        }

        m_desc.reserve(nsub);
        m_desc_h.resize(nsub);
        m_raw.resize(m_geom.groups.size());
    }

    // Strict host FP64 chirp table (immune to device -ffast-math at |phi|~1e7).
    void upload_chirp_table() {
        const SizeType nsub     = m_geom.config.nsub;
        const SizeType nbin     = m_geom.nbin;
        const SizeType half     = (nbin + 1) / 2;
        const double nbin_d     = static_cast<double>(nbin);
        const double bw_sub     = static_cast<double>(m_geom.config.bw_sub);
        const double bw_bin     = bw_sub / nbin_d;
        const double inv_bw_sub = 1.0 / bw_sub;
        const double inv_nbin   = 1.0 / nbin_d;
        std::vector<float2> tbl(nsub * nbin);
        for (SizeType s = 0; s < nsub; ++s) {
            const double fc    = m_geom.f_sub[s];
            const double coeff = m_geom.chirp_coeff[s];
            const double r_s   = m_geom.r_sub[s];
            float2* row        = tbl.data() + (s * nbin);
            for (SizeType b = 0; b < nbin; ++b) {
                const double kk = b < half ? static_cast<double>(b)
                                           : static_cast<double>(b) - nbin_d;
                const double fp = kk * bw_bin;
                const double phi =
                    (coeff * fp * fp / (fc + fp)) - (fp * inv_bw_sub * r_s);
                const double ang =
                    2.0 * std::numbers::pi * (phi - std::rint(phi));
                row[b] = {static_cast<float>(std::cos(ang) * inv_nbin),
                          static_cast<float>(std::sin(ang) * inv_nbin)};
            }
        }
        m_chirp_tbl.upload(tbl);
    }

    void create_fft_plans() {
        if (!m_ffts.empty()) {
            return;
        }
        void* ws_ptr        = m_fft_work.data();
        const SizeType ws   = m_fft_work.bytes();
        const SizeType nbin = m_geom.nbin;
        m_ffts.reserve(m_fft_batches.size());
        for (const SizeType nb : m_fft_batches) {
            auto plan = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CForward, nbin, 2 * nb, m_device_id,
                /*external_workspace=*/true);
            if (plan->workspace_bytes() > 0) {
                plan->set_work_area(ws_ptr, ws);
            }
            m_ffts.emplace_back(nb, std::move(plan));
        }
    }

    [[nodiscard]] const utils::CUFFTManager& fft_for(SizeType nb) const {
        for (const auto& [b, plan] : m_ffts) {
            if (b == nb) {
                return *plan;
            }
        }
        throw std::logic_error("BasebandDechirp: missing cuFFT batch plan");
    }

    void
    upload_descriptors(std::span<const cuda::std::span<const uint8_t>> d_groups,
                       cudaStream_t stream) {
        const SizeType nsub = m_geom.config.nsub;
        const bool desc     = m_geom.config.format.descending;
        for (SizeType s = 0; s < nsub; ++s) {
            const SizeType m = desc ? (nsub - 1 - s) : s;
            const SizeType g = m_geom.sub_group[m];
            const auto& st   = m_geom.strides[g];
            m_desc_h[s]      = {d_groups[g].data(),
                                (m - m_geom.group_offset[g]) * st.freq, st.pol,
                                st.ri, st.time};
        }
        m_desc_stage.upload(m_desc.data(), m_desc_h.data(), nsub, stream,
                            "BasebandDechirp: subband descriptors H2D");
    }

    void run(std::span<const cuda::std::span<const uint8_t>> d_groups,
             ComplexTypeGPU* d_out,
             cudaStream_t stream) {
        upload_descriptors(d_groups, stream);

        const SizeType nsub          = m_geom.config.nsub;
        const SizeType nbin          = m_geom.nbin;
        const SizeType half          = (nbin + 1) / 2;
        const SizeType noverlap      = m_geom.noverlap;
        const SizeType step          = m_geom.step;
        const SizeType block_nsamps  = m_geom.block_nsamps;
        const SizeType output_nsamps = m_geom.output_nsamps;
        const SizeType nfft          = m_geom.nfft;
        const auto dec      = utils::make_decode_params(m_geom.config.format);
        const double bw_sub = static_cast<double>(m_geom.config.bw_sub);
        const double bw_bin = bw_sub / static_cast<double>(nbin);
        const double inv_bw_sub = 1.0 / bw_sub;
        const float inv_nbin    = 1.0F / static_cast<float>(nbin);

        auto* scratch_f2        = reinterpret_cast<float2*>(m_scratch.data());
        auto* out_f2            = reinterpret_cast<float2*>(d_out);
        const unsigned blocks_b = std::min<unsigned>(
            fourier_gpu::blocks_for(static_cast<int64_t>(nbin), kBlock),
            65535U);
        const SizeType max_keep = std::min(step, output_nsamps);
        const unsigned blocks_k = std::min<unsigned>(
            fourier_gpu::blocks_for(static_cast<int64_t>(max_keep), kBlock),
            65535U);

        for (SizeType s0 = 0; s0 < nsub; s0 += m_tile_subs) {
            const SizeType ns = std::min(m_tile_subs, nsub - s0);
            if (m_use_chirp_tbl && !m_chirp_all) {
                const dim3 cgrid(blocks_b,
                                 fourier_gpu::grid_y(static_cast<int64_t>(ns)));
                dechirp_build_chirp_kernel<<<cgrid, kBlock, 0, stream>>>(
                    m_chirps.data(), s0, ns, nbin, half, bw_bin, inv_bw_sub,
                    inv_nbin, m_chirp_tbl.data());
                gpu_utils::check_last_gpu_error("BasebandDechirp chirp table");
            }

            const SizeType tile_blocks = ns * nfft;
            for (SizeType b0 = 0; b0 < tile_blocks; b0 += m_batch_blocks) {
                const SizeType nb = std::min(m_batch_blocks, tile_blocks - b0);
                const auto& fft   = fft_for(nb);
                const cuda::std::span<ComplexTypeGPU> span(m_scratch.data(),
                                                           nb * 2 * nbin);
                const dim3 bgrid(blocks_b,
                                 fourier_gpu::grid_y(static_cast<int64_t>(nb)));

                dechirp_unpack_flat_kernel<<<bgrid, kBlock, 0, stream>>>(
                    m_desc.data(), dec, m_im_sign, s0, b0, nb, nfft, step,
                    block_nsamps, nbin, scratch_f2);
                gpu_utils::check_last_gpu_error("BasebandDechirp unpack");

                fft.execute_c2c(span, /*inverse=*/false, stream);

                if (m_use_chirp_tbl) {
                    const SizeType chirp_base = m_chirp_all ? s0 : SizeType{0};
                    dechirp_mul_flat_kernel<<<bgrid, kBlock, 0, stream>>>(
                        m_chirp_tbl.data(), chirp_base, b0, nb, nfft, nbin,
                        scratch_f2);
                } else {
                    // Direct 2D chirp fallback (full table > 32 MiB and either
                    // nfft == 1 or a single chirp row > 16 MiB).
                    dechirp_chirp_2d_kernel<<<bgrid, kBlock, 0, stream>>>(
                        m_chirps.data(), s0, b0, nb, nfft, nbin, half, bw_bin,
                        inv_bw_sub, inv_nbin, scratch_f2);
                }
                gpu_utils::check_last_gpu_error("BasebandDechirp chirp");

                fft.execute_c2c(span, /*inverse=*/true, stream);

                const dim3 kgrid(blocks_k,
                                 fourier_gpu::grid_y(static_cast<int64_t>(nb)));
                dechirp_pack_flat_kernel<<<kgrid, kBlock, 0, stream>>>(
                    scratch_f2, s0, b0, nb, nfft, nbin, noverlap, step,
                    output_nsamps, out_f2);
                gpu_utils::check_last_gpu_error("BasebandDechirp pack");
            }
        }
    }
};

} // namespace

namespace detail {

std::unique_ptr<BasebandDechirpEngine>
make_baseband_dechirp_gpu(const BasebandDechirpGeometry& geom,
                          const BasebandDechirpEngineConfig& cfg) {
    return std::make_unique<BasebandDechirpCudaEngine>(geom, cfg);
}

} // namespace detail

} // namespace dmt::algorithms
