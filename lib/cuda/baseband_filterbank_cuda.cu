#include "dmt/algorithms/baseband_filterbank.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/baseband_filterbank_common.hpp"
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

// Fixed GPU scratch target (64 MiB): bounded memory regardless of block
// length, independent of free device memory.
constexpr SizeType kScratchBytes = SizeType{64} << 20;

// Below this cell count with >= 64 frames per cell, switch to one block per
// output cell so long time-scrunch reductions still saturate the GPU.
constexpr uint64_t kWideCellThreshold  = 4096;
constexpr uint64_t kWideFrameThreshold = 64;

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

// Fused unpack + complex windowing (Hann + half-bin shift for even n_v) +
// sideband conjugation into contiguous scratch rows (frame_idx, pol, n_v).
__global__ void __launch_bounds__(kBlock)
    unpack_hann_kernel(const SubbandDesc* __restrict__ desc,
                       const float2* __restrict__ win,
                       const float* __restrict__ lut,
                       unsigned nbits,
                       bool is_signed,
                       float im_sign,
                       uint64_t sub_begin,
                       uint64_t t_begin,
                       uint64_t k_begin,
                       uint64_t ns,
                       uint64_t nt,
                       uint64_t nf,
                       uint64_t tscrunch,
                       uint64_t n_v,
                       uint64_t hop,
                       float2* __restrict__ scratch) {
    const uint64_t total_elems = ns * nt * nf * n_v;
    const uint64_t stride      = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t elem =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         elem < total_elems; elem += stride) {
        const uint64_t idx = elem / n_v;
        const uint64_t i   = elem - (idx * n_v);
        const uint64_t lk  = idx % nf;
        const uint64_t tmp = idx / nf;
        const uint64_t lt  = tmp % nt;
        const uint64_t ls  = tmp / nt;

        const uint64_t s      = sub_begin + ls;
        const uint64_t f      = ((t_begin + lt) * tscrunch) + k_begin + lk;
        const uint64_t sample = (f * hop) + i;

        const SubbandDesc d = desc[s];
        const uint64_t e0   = d.base + (sample * d.time);
        float a0            = 0.0F;
        float b0            = 0.0F;
        float a1            = 0.0F;
        float b1            = 0.0F;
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

        const float2 w = win[i];
        b0 *= im_sign;
        b1 *= im_sign;
        float2* dst  = scratch + (idx * 2 * n_v);
        dst[i]       = {(w.x * a0) - (w.y * b0), (w.x * b0) + (w.y * a0)};
        dst[n_v + i] = {(w.x * a1) - (w.y * b1), (w.x * b1) + (w.y * a1)};
    }
}

// One thread per output cell (ls, lt, u): fftshift, detect intensity, sum nf
// frames in double precision, scale by 1/tscrunch, and write time-major output.
__global__ void __launch_bounds__(kBlock)
    detect_scrunch_kernel(const float2* __restrict__ scratch,
                          uint64_t sub_begin,
                          uint64_t t_begin,
                          uint64_t ns,
                          uint64_t nt,
                          uint64_t nf,
                          uint64_t n_v,
                          uint64_t nchans,
                          uint64_t plane,
                          double inv_tscrunch,
                          bool per_pol,
                          bool accumulate,
                          float* __restrict__ out) {
    const uint64_t total_cells = ns * nt * n_v;
    const uint64_t half        = n_v / 2;
    const uint64_t shift       = n_v - half;
    const uint64_t stride      = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t cell =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         cell < total_cells; cell += stride) {
        const uint64_t u   = cell % n_v;
        const uint64_t tmp = cell / n_v;
        const uint64_t lt  = tmp % nt;
        const uint64_t ls  = tmp / nt;

        const uint64_t k        = (u < half) ? (u + shift) : (u - half);
        const uint64_t base_idx = ((ls * nt) + lt) * nf;

        double acc0 = 0.0;
        double acc1 = 0.0;
        for (uint64_t lk = 0; lk < nf; ++lk) {
            const float2* frame = scratch + ((base_idx + lk) * 2 * n_v);
            const float2 x0     = frame[k];
            const float2 x1     = frame[n_v + k];
            acc0 += static_cast<double>((x0.x * x0.x) + (x0.y * x0.y));
            acc1 += static_cast<double>((x1.x * x1.x) + (x1.y * x1.y));
        }

        const uint64_t s   = sub_begin + ls;
        const uint64_t t   = t_begin + lt;
        const uint64_t pos = (t * nchans) + (s * n_v) + u;
        if (per_pol) {
            const float v0   = static_cast<float>(acc0 * inv_tscrunch);
            const float v1   = static_cast<float>(acc1 * inv_tscrunch);
            out[pos]         = accumulate ? (out[pos] + v0) : v0;
            out[plane + pos] = accumulate ? (out[plane + pos] + v1) : v1;
        } else {
            const float v = static_cast<float>((acc0 + acc1) * inv_tscrunch);
            out[pos]      = accumulate ? (out[pos] + v) : v;
        }
    }
}

// One thread block per output cell (ls, lt, u) for few-cell / huge-nf chunks.
__global__ void __launch_bounds__(kBlock)
    detect_scrunch_wide_kernel(const float2* __restrict__ scratch,
                               uint64_t sub_begin,
                               uint64_t t_begin,
                               uint64_t nt,
                               uint64_t nf,
                               uint64_t n_v,
                               uint64_t nchans,
                               uint64_t plane,
                               double inv_tscrunch,
                               bool per_pol,
                               bool accumulate,
                               float* __restrict__ out) {
    __shared__ double red0[kBlock];
    __shared__ double red1[kBlock];

    const uint64_t cell     = blockIdx.x;
    const uint64_t u        = cell % n_v;
    const uint64_t tmp      = cell / n_v;
    const uint64_t lt       = tmp % nt;
    const uint64_t ls       = tmp / nt;
    const uint64_t half     = n_v / 2;
    const uint64_t shift    = n_v - half;
    const uint64_t k        = (u < half) ? (u + shift) : (u - half);
    const uint64_t base_idx = ((ls * nt) + lt) * nf;

    double acc0 = 0.0;
    double acc1 = 0.0;
    for (uint64_t lk = threadIdx.x; lk < nf; lk += blockDim.x) {
        const float2* frame = scratch + ((base_idx + lk) * 2 * n_v);
        const float2 x0     = frame[k];
        const float2 x1     = frame[n_v + k];
        acc0 += static_cast<double>((x0.x * x0.x) + (x0.y * x0.y));
        acc1 += static_cast<double>((x1.x * x1.x) + (x1.y * x1.y));
    }
    red0[threadIdx.x] = acc0;
    red1[threadIdx.x] = acc1;
    __syncthreads();

    for (unsigned h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) {
            red0[threadIdx.x] += red0[threadIdx.x + h];
            red1[threadIdx.x] += red1[threadIdx.x + h];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint64_t s   = sub_begin + ls;
        const uint64_t t   = t_begin + lt;
        const uint64_t pos = (t * nchans) + (s * n_v) + u;
        if (per_pol) {
            const float v0   = static_cast<float>(red0[0] * inv_tscrunch);
            const float v1   = static_cast<float>(red1[0] * inv_tscrunch);
            out[pos]         = accumulate ? (out[pos] + v0) : v0;
            out[plane + pos] = accumulate ? (out[plane + pos] + v1) : v1;
        } else {
            const float v =
                static_cast<float>((red0[0] + red1[0]) * inv_tscrunch);
            out[pos] = accumulate ? (out[pos] + v) : v;
        }
    }
}

enum class ChunkRegime : uint8_t {
    kSubband = 0, // frames_used <= max_frames: chunk over subbands
    kRow     = 1, // tscrunch <= max_frames < frames_used: chunk over out rows
    kFrame   = 2, // max_frames < tscrunch: chunk over frames within a row
};

class BasebandFilterbankCudaEngine final
    : public detail::BasebandFilterbankEngine {
public:
    BasebandFilterbankCudaEngine(
        const detail::BasebandFilterbankGeometry& geom,
        const detail::BasebandFilterbankEngineConfig& cfg)
        : m_geom(geom),
          m_device_id(cfg.exec.device),
          m_host(cfg.exec.device),
          m_allocated(!cfg.defer_allocation) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                               : nullptr);
        initialise();
    }

    ~BasebandFilterbankCudaEngine() override {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_fence.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
    }
    BasebandFilterbankCudaEngine(const BasebandFilterbankCudaEngine&) = delete;
    BasebandFilterbankCudaEngine&
    operator=(const BasebandFilterbankCudaEngine&)               = delete;
    BasebandFilterbankCudaEngine(BasebandFilterbankCudaEngine&&) = delete;
    BasebandFilterbankCudaEngine&
    operator=(BasebandFilterbankCudaEngine&&) = delete;

    void allocate() override {
        if (m_allocated) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto planned = memory_usage();
        const auto before  = gpu_utils::device_memory_info();
        gpu_utils::check_free_memory("BasebandFilterbank (" DMT_GPU_NAME ")",
                                     planned.total(), before,
                                     gpu_utils::kAdviceBlocks);
        m_deferred.materialize();
        m_allocated    = true;
        const auto got = memory_usage();
        if (got.workspace != planned.workspace) {
            throw std::logic_error("BasebandFilterbank (" DMT_GPU_NAME
                                   "): allocated memory differs from the plan");
        }
    }

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<float> out) override {
        detail::validate_filterbank_groups(m_geom, groups);
        detail::validate_filterbank_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);
        allocate_host_staging();
        cudaStream_t stream = m_host.stream();
        m_fence.order(stream);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (SizeType g = 0; g < groups.size(); ++g) {
            m_host.to_device(m_raw[g].data(), groups[g].data(),
                             groups[g].size());
            d_groups.emplace_back(m_raw[g].data(), groups[g].size());
        }

        run(d_groups, m_out.data(), stream);

        const gpu_host::ChunkedStager::Segment seg{
            out.data(), m_out.data(), m_geom.output_size * sizeof(float)};
        m_host.to_host(std::span(&seg, 1)); // synchronises the stream
    }

    void execute(std::span<const DeviceSpan<const uint8_t>> groups,
                 DeviceSpan<float> out,
                 Stream stream) override {
        detail::validate_filterbank_groups(m_geom, groups);
        detail::validate_filterbank_output(m_geom, out.size());
        const gpu_utils::ScopedDevice dev(m_device_id);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (const auto& g : groups) {
            d_groups.push_back(to_cuda(g));
        }

        const cudaStream_t s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        run(d_groups, to_cuda(out).data(), s);
        work.mark();
    }

    [[nodiscard]] BasebandFilterbankMemoryUsage
    memory_usage() const noexcept override {
        SizeType workspace = m_scratch.bytes() + m_window.bytes() +
                             m_lut.bytes() + m_desc.bytes();
        if (m_fft_full) {
            workspace += m_fft_full->workspace_bytes();
        }
        if (m_fft_rem) {
            workspace += m_fft_rem->workspace_bytes();
        }
        SizeType staging = m_out.bytes();
        for (const auto& r : m_raw) {
            staging += r.bytes();
        }
        const SizeType output_bytes = m_geom.output_size * sizeof(float);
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
    const detail::BasebandFilterbankGeometry& m_geom;
    int m_device_id;
    // Pending device buffers of a deferred construction (declared before
    // them: a pending buffer leaves the list when it is destroyed).
    gpu_utils::PendingList m_deferred;

    ChunkRegime m_regime{ChunkRegime::kSubband};
    SizeType m_chunk{1};
    SizeType m_rem{0};
    std::unique_ptr<utils::CUFFTManager> m_fft_full;
    std::unique_ptr<utils::CUFFTManager> m_fft_rem;

    DevBuf<ComplexTypeGPU> m_scratch;
    DevBuf<float2> m_window;
    DevBuf<float> m_lut;
    std::vector<SubbandDesc> m_desc_h;
    DevBuf<SubbandDesc> m_desc;

    DevBuf<float> m_out;                // host entry point only
    std::vector<DevBuf<uint8_t>> m_raw; // host entry point only
    gpu_host::ChunkedStager m_host;
    gpu_utils::DeviceWorkFence m_fence;
    bool m_allocated{false};

    void initialise() {
        const auto nsub        = m_geom.config.nsub;
        const auto n_v         = m_geom.n_v;
        const auto nout        = m_geom.nout;
        const auto tscrunch    = m_geom.tscrunch;
        const auto frames_used = nout * tscrunch;
        const auto frame_bytes = SizeType{2} * n_v * sizeof(ComplexTypeGPU);
        const auto max_frames =
            std::max<SizeType>(1, kScratchBytes / frame_bytes);

        SizeType full_frames = 0;
        SizeType rem_frames  = 0;
        if (frames_used <= max_frames) {
            m_regime = ChunkRegime::kSubband;
            m_chunk  = std::clamp<SizeType>(max_frames / frames_used, 1, nsub);
            m_rem    = nsub % m_chunk;
            full_frames = m_chunk * frames_used;
            rem_frames  = m_rem * frames_used;
        } else if (tscrunch <= max_frames) {
            m_regime    = ChunkRegime::kRow;
            m_chunk     = std::clamp<SizeType>(max_frames / tscrunch, 1, nout);
            m_rem       = nout % m_chunk;
            full_frames = m_chunk * tscrunch;
            rem_frames  = m_rem * tscrunch;
        } else {
            m_regime    = ChunkRegime::kFrame;
            m_chunk     = std::min<SizeType>(max_frames, tscrunch);
            m_rem       = tscrunch % m_chunk;
            full_frames = m_chunk;
            rem_frames  = m_rem;
        }

        m_scratch.reserve(full_frames * 2 * n_v);
        if (n_v > 1) {
            m_fft_full = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CForward, n_v, full_frames * 2, m_device_id);
            if (rem_frames > 0) {
                m_fft_rem = std::make_unique<utils::CUFFTManager>(
                    utils::FFTKind::kC2CForward, n_v, rem_frames * 2,
                    m_device_id);
            }
        }

        const auto win_h = detail::make_channel_window(n_v);
        std::vector<float2> win_gpu(n_v);
        for (SizeType i = 0; i < n_v; ++i) {
            win_gpu[i] = {win_h[i].real(), win_h[i].imag()};
        }
        m_window.upload(win_gpu);

        const auto& fmt = m_geom.config.format;
        if (fmt.nbits != 8 && fmt.nbits != 32) {
            const auto table = utils::make_decode_table(fmt);
            std::vector<float> lut(256 * 4);
            for (SizeType b = 0; b < 256; ++b) {
                for (SizeType k = 0; k < 4; ++k) {
                    lut[(b * 4) + k] = table.value[b][k];
                }
            }
            m_lut.upload(lut);
        }

        m_desc_h.resize(nsub);
        m_desc.reserve(nsub);
        m_raw.resize(m_geom.groups.size());
    }

    [[nodiscard]] SizeType host_staging_bytes() const noexcept {
        SizeType bytes = m_geom.output_size * sizeof(float);
        for (const SizeType b : m_geom.input_bytes) {
            bytes += b;
        }
        return bytes;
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

    void prepare_descriptors(
        std::span<const cuda::std::span<const uint8_t>> d_groups,
        cudaStream_t stream) {
        const auto nsub = m_geom.config.nsub;
        const bool desc = m_geom.config.format.descending;
        SizeType isub   = 0;
        for (SizeType g = 0; g < d_groups.size(); ++g) {
            const auto& st = m_geom.strides[g];
            for (SizeType s = 0; s < m_geom.groups[g]; ++s, ++isub) {
                const SizeType k = desc ? (nsub - 1 - isub) : isub;
                m_desc_h[k]      = {.data = d_groups[g].data(),
                                    .base = s * st.freq,
                                    .pol  = st.pol,
                                    .ri   = st.ri,
                                    .time = st.time};
            }
        }
        // Pageable copy is staged by the runtime before cudaMemcpyAsync
        // returns.
        gpu_utils::check_gpu_call(
            cudaMemcpyAsync(m_desc.data(), m_desc_h.data(),
                            nsub * sizeof(SubbandDesc), cudaMemcpyHostToDevice,
                            stream),
            "BasebandFilterbank: descriptor upload failed");
    }

    void run_chunk(SizeType sub_begin,
                   SizeType t_begin,
                   SizeType k_begin,
                   SizeType ns,
                   SizeType nt,
                   SizeType nf,
                   bool accumulate,
                   const utils::CUFFTManager* fft,
                   float* d_out,
                   cudaStream_t stream) {
        const auto& fmt           = m_geom.config.format;
        const auto n_v            = m_geom.n_v;
        const auto nchans         = m_geom.nchans;
        const auto plane          = m_geom.nout * nchans;
        const double inv_tscrunch = 1.0 / static_cast<double>(m_geom.tscrunch);
        const uint64_t total_frames = ns * nt * nf;
        const uint64_t total_elems  = total_frames * n_v;

        unpack_hann_kernel<<<grid_for(total_elems), kBlock, 0, stream>>>(
            m_desc.data(), m_window.data(), m_lut.data(),
            static_cast<unsigned>(fmt.nbits), fmt.is_signed,
            fmt.lower_sideband ? -1.0F : 1.0F, sub_begin, t_begin, k_begin, ns,
            nt, nf, m_geom.tscrunch, n_v, m_geom.hop,
            reinterpret_cast<float2*>(m_scratch.data()));
        gpu_utils::check_last_gpu_error(
            "BasebandFilterbank: unpack_hann kernel");

        if (fft != nullptr) {
            const cuda::std::span<ComplexTypeGPU> span(m_scratch.data(),
                                                       total_frames * 2 * n_v);
            fft->execute(span, stream);
        }

        const uint64_t total_cells = ns * nt * n_v;
        if (total_cells < kWideCellThreshold && nf >= kWideFrameThreshold) {
            detect_scrunch_wide_kernel<<<static_cast<unsigned>(total_cells),
                                         kBlock, 0, stream>>>(
                reinterpret_cast<const float2*>(m_scratch.data()), sub_begin,
                t_begin, nt, nf, n_v, nchans, plane, inv_tscrunch,
                m_geom.config.per_pol, accumulate, d_out);
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: detect_scrunch_wide kernel");
        } else {
            detect_scrunch_kernel<<<grid_for(total_cells), kBlock, 0, stream>>>(
                reinterpret_cast<const float2*>(m_scratch.data()), sub_begin,
                t_begin, ns, nt, nf, n_v, nchans, plane, inv_tscrunch,
                m_geom.config.per_pol, accumulate, d_out);
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: detect_scrunch kernel");
        }
    }

    void run(std::span<const cuda::std::span<const uint8_t>> d_groups,
             float* d_out,
             cudaStream_t stream) {
        prepare_descriptors(d_groups, stream);
        const auto nsub     = m_geom.config.nsub;
        const auto nout     = m_geom.nout;
        const auto tscrunch = m_geom.tscrunch;

        if (m_regime == ChunkRegime::kSubband) {
            for (SizeType s0 = 0; s0 < nsub; s0 += m_chunk) {
                const SizeType ns = std::min(m_chunk, nsub - s0);
                const auto* fft =
                    (ns == m_chunk) ? m_fft_full.get() : m_fft_rem.get();
                run_chunk(s0, 0, 0, ns, nout, tscrunch, false, fft, d_out,
                          stream);
            }
            return;
        }
        if (m_regime == ChunkRegime::kRow) {
            for (SizeType s = 0; s < nsub; ++s) {
                for (SizeType t0 = 0; t0 < nout; t0 += m_chunk) {
                    const SizeType nt = std::min(m_chunk, nout - t0);
                    const auto* fft =
                        (nt == m_chunk) ? m_fft_full.get() : m_fft_rem.get();
                    run_chunk(s, t0, 0, 1, nt, tscrunch, false, fft, d_out,
                              stream);
                }
            }
            return;
        }
        for (SizeType s = 0; s < nsub; ++s) {
            for (SizeType t = 0; t < nout; ++t) {
                for (SizeType k0 = 0; k0 < tscrunch; k0 += m_chunk) {
                    const SizeType nf = std::min(m_chunk, tscrunch - k0);
                    const auto* fft =
                        (nf == m_chunk) ? m_fft_full.get() : m_fft_rem.get();
                    run_chunk(s, t, k0, 1, 1, nf, k0 > 0, fft, d_out, stream);
                }
            }
        }
    }
};

} // namespace

namespace detail {

std::unique_ptr<BasebandFilterbankEngine>
make_baseband_filterbank_gpu(const BasebandFilterbankGeometry& geom,
                             const BasebandFilterbankEngineConfig& cfg) {
    return std::make_unique<BasebandFilterbankCudaEngine>(geom, cfg);
}

} // namespace detail

} // namespace dmt::algorithms
