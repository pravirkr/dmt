#include "dmt/algorithms/baseband_dechirp.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/baseband_dechirp_common.hpp"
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

template <typename T> cuda::std::span<T> to_cuda(DeviceSpan<T> span) {
    return {span.data(), span.size()};
}

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

unsigned grid_for(uint64_t n) {
    return static_cast<unsigned>(
        std::clamp<uint64_t>((n + kBlock - 1) / kBlock, 1, uint64_t{1} << 20));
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

__device__ __forceinline__ float decode(const uint8_t* data,
                                        uint64_t e,
                                        unsigned nbits,
                                        bool is_signed,
                                        const float* lut) {
    if (nbits == 32) {
        return __ldg(reinterpret_cast<const float*>(data) + e);
    }
    if (nbits == 8) {
        const uint8_t b = data[e];
        return is_signed ? static_cast<float>(static_cast<int8_t>(b))
                         : static_cast<float>(b) - 128.0F;
    }
    const unsigned per = 8U / nbits;
    return lut[(static_cast<unsigned>(data[e / per]) * 4U) +
               static_cast<unsigned>(e % per)];
}

// Unpack ns subbands x nbin samples (both pols, undoing descending and
// lower_sideband) into contiguous scratch (ls, pol, nbin).
__global__ void __launch_bounds__(kBlock)
    dechirp_unpack_kernel(const SubbandDesc* __restrict__ desc,
                          const float* __restrict__ lut,
                          unsigned nbits,
                          bool is_signed,
                          float im_sign,
                          uint64_t sub_begin,
                          uint64_t ns,
                          uint64_t in_start,
                          uint64_t nbin,
                          float2* __restrict__ scratch) {
    const uint64_t total  = ns * nbin;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t elem =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         elem < total; elem += stride) {
        const uint64_t ls     = elem / nbin;
        const uint64_t i      = elem - (ls * nbin);
        const SubbandDesc d   = desc[sub_begin + ls];
        const uint64_t sample = in_start + i;
        const uint64_t e0     = d.base + (sample * d.time);
        float a0              = 0.0F;
        float b0              = 0.0F;
        float a1              = 0.0F;
        float b1              = 0.0F;
        if (nbits == 8 && d.ri == 1 && d.pol == 2) {
            const uint8_t* p = d.data + e0;
            if (is_signed) {
                a0 = static_cast<float>(static_cast<int8_t>(p[0]));
                b0 = static_cast<float>(static_cast<int8_t>(p[1]));
                a1 = static_cast<float>(static_cast<int8_t>(p[2]));
                b1 = static_cast<float>(static_cast<int8_t>(p[3]));
            } else {
                a0 = static_cast<float>(p[0]) - 128.0F;
                b0 = static_cast<float>(p[1]) - 128.0F;
                a1 = static_cast<float>(p[2]) - 128.0F;
                b1 = static_cast<float>(p[3]) - 128.0F;
            }
        } else {
            const uint64_t e1 = e0 + d.pol;
            a0                = decode(d.data, e0, nbits, is_signed, lut);
            b0 = decode(d.data, e0 + d.ri, nbits, is_signed, lut);
            a1 = decode(d.data, e1, nbits, is_signed, lut);
            b1 = decode(d.data, e1 + d.ri, nbits, is_signed, lut);
        }
        float2* dst   = scratch + (ls * 2 * nbin);
        dst[i]        = {a0, im_sign * b0};
        dst[nbin + i] = {a1, im_sign * b1};
    }
}

// In-place phase-only dispersion chirp + 1/nbin IFFT scaling across both pols.
__global__ void __launch_bounds__(kBlock)
    dechirp_chirp_kernel(const SubbandChirp* __restrict__ chirps,
                         uint64_t sub_begin,
                         uint64_t ns,
                         uint64_t nbin,
                         uint64_t half,
                         double bw_bin,
                         double inv_bw_sub,
                         float inv_nbin,
                         float2* __restrict__ scratch) {
    const uint64_t total  = ns * nbin;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const auto nbin_d     = static_cast<double>(nbin);
    for (uint64_t elem =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         elem < total; elem += stride) {
        const uint64_t ls    = elem / nbin;
        const uint64_t b     = elem - (ls * nbin);
        const SubbandChirp c = chirps[sub_begin + ls];
        const double kk =
            b < half ? static_cast<double>(b) : static_cast<double>(b) - nbin_d;
        const double fp = kk * bw_bin;
        const double phi =
            (c.coeff * fp * fp / (c.fc + fp)) - (fp * inv_bw_sub * c.r_s);
        const auto turn = static_cast<float>(phi - rint(phi));
        float sn        = 0.0F;
        float cs        = 0.0F;
        sincospif(2.0F * turn, &sn, &cs);
        const float hr = cs * inv_nbin;
        const float hi = sn * inv_nbin;

        float2* row0    = scratch + (ls * 2 * nbin);
        float2* row1    = row0 + nbin;
        const float2 x0 = row0[b];
        const float2 x1 = row1[b];
        row0[b] = {(x0.x * hr) - (x0.y * hi), (x0.x * hi) + (x0.y * hr)};
        row1[b] = {(x1.x * hr) - (x1.y * hi), (x1.x * hi) + (x1.y * hr)};
    }
}

// Pack valid [keep_offset, keep_offset + keep) of scratch (ls, pol, nbin) into
// ascending-frequency FTPRI output (s, out_start + t, pol).
__global__ void __launch_bounds__(kBlock)
    dechirp_pack_kernel(const float2* __restrict__ scratch,
                        uint64_t sub_begin,
                        uint64_t ns,
                        uint64_t nbin,
                        uint64_t keep_offset,
                        uint64_t keep,
                        uint64_t out_start,
                        uint64_t output_nsamps,
                        float2* __restrict__ out) {
    const uint64_t total  = ns * keep;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t elem =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         elem < total; elem += stride) {
        const uint64_t ls  = elem / keep;
        const uint64_t t   = elem - (ls * keep);
        const uint64_t s   = sub_begin + ls;
        const float2* row0 = scratch + (ls * 2 * nbin);
        const float2* row1 = row0 + nbin;
        float2* dst        = out + (((s * output_nsamps) + out_start + t) * 2);
        dst[0]             = row0[keep_offset + t];
        dst[1]             = row1[keep_offset + t];
    }
}

class BasebandDechirpCudaEngine final : public detail::BasebandDechirpEngine {
public:
    BasebandDechirpCudaEngine(const detail::BasebandDechirpGeometry& geom,
                              const detail::BasebandDechirpEngineConfig& cfg)
        : m_geom(geom),
          m_device_id(cfg.exec.device),
          m_host(cfg.exec.device),
          m_allocated(!cfg.defer_allocation) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                               : nullptr);
        initialise();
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
        gpu_utils::check_free_memory("BasebandDechirp (" DMT_GPU_NAME ")",
                                     planned.total(), before,
                                     gpu_utils::kAdviceBlocks);
        m_deferred.materialize();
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
        m_fence.order(stream);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (SizeType g = 0; g < groups.size(); ++g) {
            // m_raw[g] holds exactly input_bytes[g], the validated group size.
            m_host.to_device(m_raw[g].data(), groups[g].data(),
                             m_geom.input_bytes[g]);
            d_groups.emplace_back(m_raw[g].data(), m_geom.input_bytes[g]);
        }

        run(d_groups, m_out.data(), stream);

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
        SizeType workspace = m_scratch.bytes() + m_chirps.bytes() +
                             m_lut.bytes() + m_desc.bytes() +
                             m_fft_fwd_full->workspace_bytes() +
                             m_fft_inv_full->workspace_bytes();
        if (m_fft_fwd_rem) {
            workspace += m_fft_fwd_rem->workspace_bytes() +
                         m_fft_inv_rem->workspace_bytes();
        }
        SizeType staging = m_out.bytes();
        for (const auto& r : m_raw) {
            staging += r.bytes();
        }
        const SizeType output_bytes = m_geom.output_size * sizeof(ComplexType);
        return {.workspace    = workspace + staging,
                .output       = output_bytes,
                .pinned       = m_host.pinned_bytes(),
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

    SizeType m_batch_sub{1};
    SizeType m_rem_sub{0};
    float m_im_sign{1.0F};

    DevBuf<ComplexTypeGPU> m_scratch;
    DevBuf<SubbandChirp> m_chirps;
    DevBuf<float> m_lut;
    DevBuf<SubbandDesc> m_desc;
    std::vector<SubbandDesc> m_desc_h;
    std::unique_ptr<utils::CUFFTManager> m_fft_fwd_full;
    std::unique_ptr<utils::CUFFTManager> m_fft_inv_full;
    std::unique_ptr<utils::CUFFTManager> m_fft_fwd_rem;
    std::unique_ptr<utils::CUFFTManager> m_fft_inv_rem;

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
        for (SizeType g = 0; g < m_raw.size(); ++g) {
            if (m_raw[g].capacity() == 0) {
                m_raw[g].reserve(m_geom.input_bytes[g]);
            }
        }
        if (m_out.capacity() == 0) {
            m_out.reserve(m_geom.output_size);
        }
    }

    void initialise() {
        m_im_sign = m_geom.config.format.lower_sideband ? -1.0F : 1.0F;
        const SizeType nsub = m_geom.config.nsub;
        const SizeType nbin = m_geom.nbin;

        const SizeType sub_bytes = 2 * nbin * sizeof(ComplexTypeGPU);
        m_batch_sub = std::clamp<SizeType>(kScratchBytes / sub_bytes, 1, nsub);
        m_rem_sub   = nsub % m_batch_sub;

        m_scratch.reserve(m_batch_sub * 2 * nbin);

        std::vector<SubbandChirp> chirps_h(nsub);
        for (SizeType s = 0; s < nsub; ++s) {
            chirps_h[s] = {m_geom.f_sub[s], m_geom.chirp_coeff[s],
                           m_geom.r_sub[s]};
        }
        m_chirps.upload(chirps_h);

        const auto& fmt = m_geom.config.format;
        if (fmt.nbits != 8 && fmt.nbits != 32) {
            const auto tbl = utils::make_decode_table(fmt);
            std::vector<float> lut_flat(256 * 4);
            for (SizeType i = 0; i < 256; ++i) {
                for (SizeType j = 0; j < 4; ++j) {
                    lut_flat[(i * 4) + j] = tbl.value[i][j];
                }
            }
            m_lut.upload(lut_flat);
        }

        m_desc.reserve(nsub);
        m_desc_h.resize(nsub);
        m_raw.resize(m_geom.groups.size());

        m_fft_fwd_full = std::make_unique<utils::CUFFTManager>(
            utils::FFTKind::kC2CForward, nbin, 2 * m_batch_sub, m_device_id);
        m_fft_inv_full = std::make_unique<utils::CUFFTManager>(
            utils::FFTKind::kC2CBackward, nbin, 2 * m_batch_sub, m_device_id);
        if (m_rem_sub != 0) {
            m_fft_fwd_rem = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CForward, nbin, 2 * m_rem_sub, m_device_id);
            m_fft_inv_rem = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CBackward, nbin, 2 * m_rem_sub, m_device_id);
        }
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
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(m_desc.data(), m_desc_h.data(),
                            nsub * sizeof(SubbandDesc), cudaMemcpyHostToDevice,
                            stream),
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
        const auto nbits = static_cast<unsigned>(m_geom.config.format.nbits);
        const bool is_signed    = m_geom.config.format.is_signed;
        const double bw_sub     = static_cast<double>(m_geom.config.bw_sub);
        const double bw_bin     = bw_sub / static_cast<double>(nbin);
        const double inv_bw_sub = 1.0 / bw_sub;
        const float inv_nbin    = 1.0F / static_cast<float>(nbin);

        auto* scratch_f2 = reinterpret_cast<float2*>(m_scratch.data());
        auto* out_f2     = reinterpret_cast<float2*>(d_out);

        for (SizeType s0 = 0; s0 < nsub; s0 += m_batch_sub) {
            const SizeType ns = std::min(m_batch_sub, nsub - s0);
            const auto& fft_fwd =
                (ns == m_batch_sub) ? *m_fft_fwd_full : *m_fft_fwd_rem;
            const auto& fft_inv =
                (ns == m_batch_sub) ? *m_fft_inv_full : *m_fft_inv_rem;
            const cuda::std::span<ComplexTypeGPU> span(m_scratch.data(),
                                                       ns * 2 * nbin);

            for (SizeType j = 0; j < nfft; ++j) {
                const SizeType out_start = j * step;
                const bool last          = (j + 1 == nfft);
                const SizeType keep = last ? (output_nsamps - out_start) : step;
                const SizeType in_start =
                    last ? (block_nsamps - nbin) : out_start;
                const SizeType keep_offset =
                    last ? (nbin - noverlap - keep) : noverlap;

                dechirp_unpack_kernel<<<grid_for(ns * nbin), kBlock, 0,
                                        stream>>>(
                    m_desc.data(), m_lut.data(), nbits, is_signed, m_im_sign,
                    s0, ns, in_start, nbin, scratch_f2);
                gpu_utils::check_last_gpu_error("BasebandDechirp unpack");

                fft_fwd.execute(span, stream);

                dechirp_chirp_kernel<<<grid_for(ns * nbin), kBlock, 0,
                                       stream>>>(m_chirps.data(), s0, ns, nbin,
                                                 half, bw_bin, inv_bw_sub,
                                                 inv_nbin, scratch_f2);
                gpu_utils::check_last_gpu_error("BasebandDechirp chirp");

                fft_inv.execute(span, stream);

                dechirp_pack_kernel<<<grid_for(ns * keep), kBlock, 0, stream>>>(
                    scratch_f2, s0, ns, nbin, keep_offset, keep, out_start,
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
