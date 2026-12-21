#include "dmt/algorithms/cfdmt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/common/types.hpp"

#include "dmt/baseband_layout.hpp"
#include "dmt/cfdmt_common.hpp"
#include "dmt/cfdmt_fused_gpu.cuh"
#include "dmt/engines.hpp"
#include "dmt/fft_cuda.cuh"
#include "dmt/fourier_gpu.cuh"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"
#include "dmt/unpacker_cuda.cuh"

// GPU engine: the CPU engine's pipeline (lib/cpu/cfdmt_cpu.cpp) as kernels.
// Per block:
//   front end, per chunk of subbands: (upload) -> unpack -> batched forward
//   cuFFT -> channel powers; then the channel noise statistics;
//   per coarse trial: coherent stage -> fine FDMT -> crop of the valid
//   output window.
// The coherent stage (gather x chirp with exact fixed-point phases identical
// to the CPU, inverse channel FFT, detect, normalise, trim, delay-aligned
// write) is one fused kernel (cfdmt_fused_gpu.cuh) for power-of-two channel
// FFTs up to 4096, else gather -> batched inverse cuFFT -> detect through a
// work buffer.
//
// Host-memory calls upload chunk by chunk on a copy stream while the front
// end of the chunks already on the device runs, and return the result
// through gpu_host::ChunkedStager.

namespace dmt::algorithms {

namespace {

using fourier_gpu::DevBuf;
using fourier_gpu::kBlock;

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

// Front-end chunk target: ~1/4 of queried device L2 cache (clamped [8, 32] MiB;
// 24 MiB on 96 MiB L2 RTX 6000 Ada / L40S, falling back to 24 MiB if unknown).
SizeType front_end_chunk_bytes(int device_id) noexcept {
    constexpr SizeType kFallback = SizeType{24} << 20;
    constexpr SizeType kMin      = SizeType{8} << 20;
    constexpr SizeType kMax      = SizeType{32} << 20;
    const SizeType l2            = gpu_utils::l2_cache_bytes(device_id);
    if (l2 == 0) {
        return kFallback;
    }
    return std::clamp<SizeType>(l2 / 4, kMin, kMax);
}
// Default cuFFT-path work buffer (a fixed size: memory depends on the
// arguments only, never on the device's free memory).
constexpr SizeType kWorkBytes = SizeType{1} << 30;

// Power partials per (subband, FFT block, channel) cell: |X0|^2, |X1|^2,
// X0 conj(X1) (re, im), each weighted by the channel response squared.
constexpr unsigned kPowerSlots = 4;

// Per cell in [cell0, cell0 + gridDim.x): the filtered powers and cross
// power of the polarisations (see the CPU engine's front_end()).
__global__ void channel_power_kernel(const float2* __restrict__ spec,
                                     const float* __restrict__ taper,
                                     uint64_t cell0,
                                     uint64_t n_p,
                                     uint64_t nbin,
                                     uint64_t mbin,
                                     float* __restrict__ power) {
    __shared__ float red[kPowerSlots][kBlock / 32];
    const uint64_t cell    = cell0 + blockIdx.x; // (s * nfft + j) * n_p + ichan
    const uint64_t ichan   = cell % n_p;
    const uint64_t task    = cell / n_p;
    const float2* row0     = spec + (task * 2 * nbin);
    const float2* row1     = row0 + nbin;
    const uint64_t off     = ((ichan * mbin) + (nbin / 2)) % nbin;
    float acc[kPowerSlots] = {};
    for (uint64_t b = threadIdx.x; b < mbin; b += blockDim.x) {
        uint64_t idx   = off + b;
        idx            = idx >= nbin ? idx - nbin : idx;
        const float w2 = taper[b] * taper[b];
        const float2 x = row0[idx];
        const float2 y = row1[idx];
        acc[0] += w2 * ((x.x * x.x) + (x.y * x.y));
        acc[1] += w2 * ((y.x * y.x) + (y.y * y.y));
        acc[2] += w2 * ((x.x * y.x) + (x.y * y.y));
        acc[3] += w2 * ((x.y * y.x) - (x.x * y.y));
    }
    // Warp butterfly, then one barrier for the warps' partials.
    const unsigned lane = threadIdx.x % 32U;
    const float v       = fourier_gpu::warp_sum_slots(acc);
    if (lane % (32U / kPowerSlots) == 0) {
        red[lane / (32U / kPowerSlots)][threadIdx.x / 32U] = v;
    }
    __syncthreads();
    if (threadIdx.x < kPowerSlots) {
        float t = 0.0F;
        for (unsigned w = 0; w < blockDim.x / 32U; ++w) {
            t += red[threadIdx.x][w];
        }
        power[(cell * kPowerSlots) + threadIdx.x] = t;
    }
}

// Per channel (one warp each): the weights of cfdmt::channel_norm from the
// block-averaged powers, whether it is live, and its mean power per
// polarisation.
__global__ void channel_stats_kernel(const float* __restrict__ power,
                                     const uint8_t* __restrict__ keep,
                                     const double* __restrict__ nblocks,
                                     uint64_t nchans,
                                     uint64_t n_p,
                                     uint64_t nfft,
                                     float4* __restrict__ weights,
                                     uint8_t* __restrict__ live,
                                     float* __restrict__ chpow) {
    const uint64_t total_warps =
        (static_cast<uint64_t>(gridDim.x) * blockDim.x) / 32U;
    const uint64_t warp0 =
        ((static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x) / 32U;
    const unsigned lane = threadIdx.x % 32U;
    const auto* pw      = reinterpret_cast<const float4*>(power);
    for (uint64_t c = warp0; c < nchans; c += total_warps) {
        const uint64_t isub   = c / n_p;
        const uint64_t ichan  = c % n_p;
        double m[kPowerSlots] = {};
        for (uint64_t j = lane; j < nfft; j += 32U) {
            const float4 p = pw[(((isub * nfft) + j) * n_p) + ichan];
            m[0] += static_cast<double>(p.x);
            m[1] += static_cast<double>(p.y);
            m[2] += static_cast<double>(p.z);
            m[3] += static_cast<double>(p.w);
        }
        const double nb = nblocks[isub]; // nfft for a whole block
        for (auto& v : m) {
            for (unsigned o = 16; o > 0; o /= 2) {
                v += gpu_compat::shfl_xor(v, o);
            }
            v = nb > 0.0 ? v / nb : 0.0;
        }
        if (lane == 0) {
            const auto cn =
                cfdmt::channel_norm(m[0], m[1], m[2], m[3], keep[c] != 0);
            weights[c]         = {cn.w0, cn.w1, cn.off, 0.0F};
            live[c]            = cn.live ? 1 : 0;
            chpow[2 * c]       = static_cast<float>(m[0]);
            chpow[(2 * c) + 1] = static_cast<float>(m[1]);
        }
    }
}

// Zero baseband DC bin 0 of every FFT block in subbands [sub_begin, sub_begin
// + nsub_chunk) for both polarisations.
__global__ void remove_dc_kernel(float2* __restrict__ spec,
                                 uint64_t sub_begin,
                                 uint64_t nsub_chunk,
                                 uint64_t nfft,
                                 uint64_t nbin) {
    const uint64_t total = nsub_chunk * nfft;
    for (uint64_t task =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         task < total; task += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t isub = sub_begin + (task / nfft);
        const uint64_t j    = task % nfft;
        float2* row0        = spec + (((isub * nfft) + j) * 2 * nbin);
        row0[0]             = {0.0F, 0.0F};
        row0[nbin]          = {0.0F, 0.0F};
    }
}

// Zero the notched bins: thread block (x, y) clears interval x of
// [ilo, ...) in FFT blocks y, y + gridDim.y, ... of its subband (both pols).
__global__ void notch_kernel(const cfdmt::NotchInterval* __restrict__ notch,
                             uint64_t ilo,
                             uint64_t nfft,
                             uint64_t nbin,
                             float2* __restrict__ spec) {
    const cfdmt::NotchInterval iv = notch[ilo + blockIdx.x];
    for (uint64_t j = blockIdx.y; j < nfft; j += gridDim.y) {
        float2* row0 = spec + (((iv.isub * nfft) + j) * 2 * nbin);
        for (uint64_t b = iv.lo + threadIdx.x; b < iv.hi; b += blockDim.x) {
            row0[b]        = {0.0F, 0.0F};
            row0[nbin + b] = {0.0F, 0.0F};
        }
    }
}

// Channel c's window of channel samples [m_lo, m_hi) and first FFT block.
struct Window {
    int64_t m_lo;
    int64_t m_hi;
    int64_t j_first;
};

__device__ __forceinline__ Window channel_window(
    int64_t a, int64_t nf, int64_t msamp, int64_t shift, int64_t lc) {
    Window w{};
    const int64_t lo = a - shift;
    const int64_t hi = a + nf - shift;
    w.m_lo           = lo > 0 ? lo : 0;
    w.m_hi           = hi < msamp ? hi : msamp;
    w.j_first        = w.m_lo / lc;
    return w;
}

// cuFFT path. Thread per (channel of the chunk, bin): the trial's chirp
// (chirp_kernel) applied to the channel's bins of every FFT block of its
// window (both pols).
__global__ void gather_chirp_kernel(const float2* __restrict__ spec,
                                    const float2* __restrict__ chirp,
                                    const int64_t* __restrict__ shifts,
                                    uint64_t c0,
                                    uint64_t nchans,
                                    uint64_t n_p,
                                    uint64_t nfft,
                                    uint64_t nbin,
                                    uint64_t mbin,
                                    uint64_t nwin,
                                    int64_t a,
                                    int64_t nf,
                                    int64_t msamp,
                                    int64_t lc,
                                    float2* __restrict__ work) {
    const uint64_t b =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const uint64_t cc = blockIdx.y; // channel within the chunk
    const uint64_t c  = c0 + cc;
    if (b >= mbin) {
        return;
    }
    float2* dst = work + (cc * nwin * 2 * mbin) + b;
    if (c >= nchans) {
        for (uint64_t r = 0; r < nwin * 2; ++r) {
            dst[r * mbin] = {0.0F, 0.0F};
        }
        return;
    }
    const auto w         = channel_window(a, nf, msamp, shifts[c], lc);
    const float2 h       = chirp[(c * mbin) + b];
    const uint64_t isub  = c / n_p;
    const uint64_t ichan = c % n_p;
    uint64_t idx         = (ichan * mbin) + (nbin / 2) + b;
    idx                  = idx % nbin;
    for (uint64_t q = 0; q < nwin; ++q) {
        const int64_t j = w.j_first + static_cast<int64_t>(q);
        float2 y0       = {0.0F, 0.0F};
        float2 y1       = {0.0F, 0.0F};
        if (w.m_lo < w.m_hi && j < static_cast<int64_t>(nfft)) {
            const float2* row =
                spec + (((isub * nfft) + static_cast<uint64_t>(j)) * 2 * nbin);
            y0 = fourier_gpu::cmul(row[idx], h);
            y1 = fourier_gpu::cmul(row[nbin + idx], h);
        }
        dst[(2 * q) * mbin]       = y0;
        dst[((2 * q) + 1) * mbin] = y1;
    }
}

// cuFFT path. Thread per (window sample u, channel of the chunk): detected
// (and normalised) intensity at aligned time a + u.
__global__ void detect_kernel(const float2* __restrict__ work,
                              const int64_t* __restrict__ shifts,
                              const float4* __restrict__ weights,
                              const uint8_t* __restrict__ live,
                              bool norm,
                              uint64_t c0,
                              uint64_t nchans,
                              uint64_t mbin,
                              uint64_t nwin,
                              uint64_t novc,
                              int64_t a,
                              int64_t nf,
                              int64_t msamp,
                              int64_t lc,
                              float* __restrict__ waterfall) {
    const uint64_t u =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const uint64_t cc = blockIdx.y;
    const uint64_t c  = c0 + cc;
    if (u >= static_cast<uint64_t>(nf) || c >= nchans) {
        return;
    }
    const auto w    = channel_window(a, nf, msamp, shifts[c], lc);
    const int64_t m = a + static_cast<int64_t>(u) - shifts[c];
    float v         = 0.0F;
    if (m >= w.m_lo && m < w.m_hi && live[c] != 0) {
        const int64_t j = m / lc;
        const auto q    = static_cast<uint64_t>(j - w.j_first);
        const auto i    = static_cast<uint64_t>(m - (j * lc)) + novc;
        const float2* y = work + (((cc * nwin) + q) * 2 * mbin) + i;
        const float2 y0 = y[0];
        const float2 y1 = y[mbin];
        if (norm) {
            const float4 wt = weights[c];
            const float p0  = (y0.x * y0.x) + (y0.y * y0.y);
            const float p1  = (y1.x * y1.x) + (y1.y * y1.y);
            v               = ((p0 * wt.x) + (p1 * wt.y)) - wt.z;
        } else {
            v = (y0.x * y0.x) + (y0.y * y0.y) + (y1.x * y1.x) + (y1.y * y1.y);
        }
    }
    waterfall[(c * static_cast<uint64_t>(nf)) + u] = v;
}

// out row r of trial k = FDMT output row r from its reference offset.
__global__ void crop_kernel(const float* __restrict__ fdmt_out,
                            const uint64_t* __restrict__ offsets,
                            uint64_t nfine,
                            uint64_t nf,
                            uint64_t nout,
                            float* __restrict__ out) {
    const uint64_t total = nfine * nout;
    for (uint64_t idx =
             (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         idx < total; idx += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint64_t r = idx / nout;
        const uint64_t t = idx % nout;
        out[idx]         = fdmt_out[(r * nf) + offsets[r] + t];
    }
}

using FusedKernel = void (*)(cfdmt_gpu::FusedArgs);

template <int L> FusedKernel fused_kernel_for(int log2n) {
    if constexpr (L > cfdmt_gpu::kFusedMaxLog2) {
        static_cast<void>(log2n);
        return nullptr;
    } else {
        return log2n == L ? &cfdmt_gpu::fused_coherent_kernel<L>
                          : fused_kernel_for<L + 1>(log2n);
    }
}

// log2(n) if n is a power of two, else -1.
int exact_log2(SizeType n) {
    if (n == 0 || (n & (n - 1)) != 0) {
        return -1;
    }
    int l = 0;
    while ((SizeType{1} << l) < n) {
        ++l;
    }
    return l;
}

class CohFDMTCudaEngine final : public detail::CohFDMTEngine {
public:
    CohFDMTCudaEngine(const plans::CohFDMTPlan& plan,
                      const detail::CohFDMTEngineConfig& cfg)
        : m_plan(plan),
          m_device_id(cfg.exec.device),
          m_kill(cfg.kill_mask),
          m_host(cfg.exec.device),
          m_keep_stage(cfg.exec.device),
          m_notch_stage(cfg.exec.device),
          m_nblocks_stage(cfg.exec.device) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        {
            // Deferred: every device buffer, table upload and cuFFT work
            // area, and the fine FDMT, wait for allocate().
            const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                                   : nullptr);
            m_unpacker.emplace(plan.get_format(), plan.get_subband_groups(),
                               plan.get_nbin(), plan.get_nfft(),
                               plan.get_noverlap(), m_device_id);
            if (cfg.defer_allocation) {
                m_fdmt_planned =
                    FDMT::estimate_memory(fdmt_plan(), true, fdmt_exec()).usage;
            } else {
                m_fdmt.emplace(fdmt_plan(), true, fdmt_exec());
            }
            initialise(cfg);
        }
    }

    void allocate() override {
        if (m_fdmt) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto planned = memory_usage();
        const auto before  = gpu_utils::device_memory_info();
        gpu_utils::check_free_memory("CohFDMT (" DMT_GPU_NAME ")",
                                     planned.total(), before,
                                     gpu_utils::kAdviceBlocks);
        try {
            m_deferred.materialize();
            upload_chirp_phases();
            create_fft_plans();
            m_fdmt.emplace(fdmt_plan(), true, fdmt_exec());
        } catch (const std::logic_error&) {
            throw; // a plan check, not an allocation
        } catch (const std::exception& e) {
            // A failing fine FDMT contributes its cause, not its message.
            throw gpu_utils::allocation_failure("CohFDMT (" DMT_GPU_NAME ")",
                                                planned.total(), before, e,
                                                gpu_utils::kAdviceBlocks);
        }
        const auto got = memory_usage();
        if (got.spectrum != planned.spectrum ||
            got.waterfall != planned.waterfall || got.fdmt != planned.fdmt ||
            got.workspace != planned.workspace) {
            throw std::logic_error("CohFDMT (" DMT_GPU_NAME
                                   "): allocated memory differs from the plan");
        }
        configure_fused_launch();
        create_streams();
    }

    ~CohFDMTCudaEngine() override {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_fence.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
        if (m_copy_stream != nullptr) {
            (void)cudaStreamSynchronize(m_copy_stream);
        }
        for (auto* e : m_chunk_ready) {
            if (e != nullptr) {
                (void)cudaEventDestroy(e);
            }
        }
        if (m_copy_stream != nullptr) {
            (void)cudaStreamDestroy(m_copy_stream);
        }
    }
    CohFDMTCudaEngine(const CohFDMTCudaEngine&)            = delete;
    CohFDMTCudaEngine& operator=(const CohFDMTCudaEngine&) = delete;
    CohFDMTCudaEngine(CohFDMTCudaEngine&&)                 = delete;
    CohFDMTCudaEngine& operator=(CohFDMTCudaEngine&&)      = delete;

    void execute(std::span<const std::span<const uint8_t>> groups,
                 std::span<float> dmt,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid) override {
        check_output(dmt.size());
        validate_host_groups(groups);
        auto pm = prepare_mask(mask);
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto d_groups = stage_host_groups(groups);
        allocate_host_output();
        cudaStream_t stream = m_host.stream();
        gpu_utils::ScopedDeviceWork work(m_fence, stream);
        upload_mask(std::move(pm), stream);
        upload_valid(valid, stream);
        run(d_groups, groups, m_out.data(), stream);
        m_has_stats = true;
        work.mark();
        const gpu_host::ChunkedStager::Segment seg{
            dmt.data(), m_out.data(), m_plan.get_dmt_size() * sizeof(float)};
        m_host.to_host(std::span(&seg, 1)); // synchronises the stream
    }

    void prepare(std::span<const std::span<const uint8_t>> groups,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid) override {
        validate_host_groups(groups);
        auto pm = prepare_mask(mask);
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto d_groups = stage_host_groups(groups);
        cudaStream_t stream = m_host.stream();
        gpu_utils::ScopedDeviceWork work(m_fence, stream);
        upload_mask(std::move(pm), stream);
        upload_valid(valid, stream);
        m_prepared = false;
        front_end(d_groups, groups, stream);
        m_has_stats = true;
        work.mark();
        m_prepared = true;
    }

    void prepare(std::span<const DeviceSpan<const uint8_t>> groups,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid,
                 Stream stream) override {
        validate_device_groups(groups);
        auto pm = prepare_mask(mask);
        const gpu_utils::ScopedDevice dev(m_device_id);
        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (const auto& g : groups) {
            d_groups.push_back(to_cuda(g));
        }
        const cudaStream_t s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        upload_mask(std::move(pm), s);
        upload_valid(valid, s);
        m_prepared = false;
        front_end(d_groups, {}, s);
        m_has_stats = true;
        work.mark();
        m_prepared = true;
    }

    [[nodiscard]] DeviceSpan<const float> trial_device(SizeType k,
                                                       Stream stream) override {
        if (!m_prepared) {
            throw std::logic_error("CohFDMT: trial_device() before prepare()");
        }
        if (k >= m_plan.get_ndm_coh()) {
            throw std::out_of_range(
                fmt::format("CohFDMT: coarse trial {} out of range [0, {})", k,
                            m_plan.get_ndm_coh()));
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const cudaStream_t s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        trial_run(k, s);
        work.mark();
        return {m_fdmt_out.data(), fdmt_plan().get_dmt_size(),
                Device{.backend = detail::kGPUBackend, .id = m_device_id}};
    }

    [[nodiscard]] const SizeType* search_row_offsets() const noexcept override {
        return m_search_off.bytes() == 0 ? nullptr : m_search_off.data();
    }
    [[nodiscard]] const uint64_t* search_row_lags() const noexcept override {
        return m_search_lag.bytes() == 0 ? nullptr : m_search_lag.data();
    }

    // Validate group count and per-group byte sizes against the plan before
    // mutating any engine state or staging device buffers.
    void validate_host_groups(
        std::span<const std::span<const uint8_t>> groups) const {
        const auto& sizes = m_plan.get_subband_groups();
        if (groups.size() != sizes.size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: expected {} input group(s), got {}",
                            sizes.size(), groups.size()));
        }
        for (SizeType g = 0; g < groups.size(); ++g) {
            if (groups[g].size() != m_plan.get_input_size(g)) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: input group {} has {} bytes, expected {}", g,
                    groups[g].size(), m_plan.get_input_size(g)));
            }
        }
    }

    void validate_device_groups(
        std::span<const DeviceSpan<const uint8_t>> groups) const {
        const auto& sizes = m_plan.get_subband_groups();
        if (groups.size() != sizes.size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: expected {} input group(s), got {}",
                            sizes.size(), groups.size()));
        }
        for (SizeType g = 0; g < groups.size(); ++g) {
            if (groups[g].size() != m_plan.get_input_size(g)) {
                throw std::invalid_argument(fmt::format(
                    "CohFDMT: input group {} has {} bytes, expected {}", g,
                    groups[g].size(), m_plan.get_input_size(g)));
            }
        }
    }

    // Host groups' bytes in the engine's device copies (allocated by the
    // first host call); callers validate_host_groups() first.
    std::vector<cuda::std::span<const uint8_t>>
    stage_host_groups(std::span<const std::span<const uint8_t>> groups) {
        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        allocate_host_staging();
        for (SizeType g = 0; g < groups.size(); ++g) {
            d_groups.emplace_back(m_raw[g].data(), groups[g].size());
        }
        return d_groups;
    }

    void execute(std::span<const DeviceSpan<const uint8_t>> groups,
                 DeviceSpan<float> dmt,
                 const CohFDMTMask& mask,
                 std::span<const SizeType> valid,
                 Stream stream) override {
        check_output(dmt.size());
        validate_device_groups(groups);
        auto pm = prepare_mask(mask);
        const gpu_utils::ScopedDevice dev(m_device_id);
        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (const auto& g : groups) {
            d_groups.push_back(to_cuda(g));
        }
        const cudaStream_t s = to_cuda(stream);
        // Calls on different streams share the engine's buffers.
        gpu_utils::ScopedDeviceWork work(m_fence, s);
        upload_mask(std::move(pm), s);
        upload_valid(valid, s);
        run(d_groups, {}, to_cuda(dmt).data(), s);
        m_has_stats = true;
        work.mark();
    }

    [[nodiscard]] plans::CohFDMTMemoryUsage
    memory_usage() const noexcept override {
        const auto fdmt_mem =
            m_fdmt ? m_fdmt->get_memory_usage() : m_fdmt_planned;
        SizeType workspace =
            m_work.bytes() + m_fft_work.bytes() + m_chirp.bytes() +
            m_twiddle.bytes() + m_base.bytes() + m_inc.bytes() +
            m_ramp.bytes() + m_power.bytes() + m_shifts.bytes() +
            m_offsets.bytes() + m_search_off.bytes() + m_search_lag.bytes() +
            m_weights.bytes() + m_keep.bytes() + m_live.bytes() +
            m_chpow.bytes() + m_notch.bytes() + m_taper.bytes() +
            m_unpacker->memory_bytes();
        // Host entry point: device copies of the input and the result,
        // once the first host call has allocated them.
        SizeType input = m_out.bytes();
        for (const auto& r : m_raw) {
            input += r.bytes();
        }
        workspace += m_nblocks.bytes();

        // Stepwise (CohFDMTBoxcar): trials stay on the device, no result.
        const SizeType output_bytes =
            m_stepwise ? 0 : m_plan.get_dmt_size() * sizeof(float);
        return {.spectrum  = m_spec.capacity() * sizeof(ComplexTypeGPU),
                .waterfall = m_waterfall.capacity() * sizeof(float),
                .fdmt =
                    fdmt_mem.total() + (m_fdmt_out.capacity() * sizeof(float)),
                .workspace = workspace + input,
                .output    = output_bytes,
                .pinned = m_host.pinned_bytes() + m_keep_stage.pinned_bytes() +
                          m_notch_stage.pinned_bytes() +
                          m_nblocks_stage.pinned_bytes(),
                .host_pinned  = detail::host_staging_pinned_bytes(output_bytes),
                .host_staging = input == 0 ? host_staging_bytes() : 0};
    }

    void block_live(std::span<uint8_t> live, Stream stream) override {
        const auto nchans = m_plan.get_nchans();
        if (live.size() != nchans) {
            throw std::invalid_argument(
                fmt::format("CohFDMT: block_live() takes {} entries, got {}",
                            nchans, live.size()));
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const cudaStream_t s = to_cuda(stream);
        m_fence.order(s);
        gpu_utils::check_gpu_call(cudaMemcpyAsync(live.data(), live_flags(),
                                                  nchans,
                                                  cudaMemcpyDeviceToHost, s),
                                  "CohFDMT: live channel download failed");
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                  "CohFDMT: live channel sync failed");
    }

    [[nodiscard]] CohFDMTBlockStats block_stats() override {
        if (!m_has_stats) {
            return cfdmt::empty_block_stats(m_plan);
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        // Host calls return synchronised; device calls marked the fence.
        m_fence.wait();
        const auto nchans = m_plan.get_nchans();
        const auto nsub   = m_plan.get_nsub();
        const bool norm   = m_plan.get_config().normalize;
        std::vector<uint8_t> live(nchans);
        std::vector<float> chpow(norm ? nchans * 2 : 0);
        std::vector<double> raw(nsub * 8);
        const auto get = [](void* dst, const void* src, SizeType bytes) {
            gpu_utils::check_gpu_call(
                cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost),
                "CohFDMT: statistics download failed");
        };
        get(live.data(), norm ? m_live.data() : m_keep.data(), nchans);
        if (norm) {
            get(chpow.data(), m_chpow.data(), chpow.size() * sizeof(float));
        }
        // Default stream: the fence has drained the engine's streams.
        get(raw.data(), m_unpacker->stats(nullptr),
            raw.size() * sizeof(double));
        std::vector<utils::BasebandRawStats> sub(nsub);
        for (SizeType i = 0; i < nsub; ++i) {
            const double* r = raw.data() + (i * 8);
            for (SizeType p = 0; p < 2; ++p) {
                sub[i].clips[p]  = static_cast<uint64_t>(r[p]);
                sub[i].sum_re[p] = r[2 + p];
                sub[i].sum_im[p] = r[4 + p];
                sub[i].power[p]  = r[6 + p];
            }
        }
        return cfdmt::make_block_stats(m_plan, sub, chpow, live, m_valid_h);
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return detail::kGPUBackend;
    }

private:
    struct Chunk {
        SizeType sub_begin;
        SizeType sub_end;
        SizeType fwd_idx;
    };

    const plans::CohFDMTPlan& m_plan; // owned by the CohFDMT facade
    int m_device_id;
    // Pending device buffers of a deferred construction (declared before
    // them: a pending buffer leaves the list when it is destroyed).
    gpu_utils::PendingList m_deferred;
    std::optional<utils::BasebandUnpackerCUDA> m_unpacker;
    std::optional<algorithms::FDMT> m_fdmt; // built by allocate() if deferred
    FDMTMemoryUsage m_fdmt_planned{};       // its estimate until then

    // The fine FDMT's plan, shared by all coarse trials.
    [[nodiscard]] const plans::FDMTPlan& fdmt_plan() const noexcept {
        return m_plan.get_fdmt_plan();
    }

    [[nodiscard]] Exec fdmt_exec() const noexcept {
        return Exec{.backend  = detail::kGPUBackend,
                    .nthreads = 1,
                    .device   = m_device_id};
    }

    std::vector<Chunk> m_chunks;
    std::vector<SizeType> m_fwd_batches; // unique subband counts for m_fwd
    std::vector<std::unique_ptr<utils::CUFFTManager>> m_fwd; // per chunk size
    bool m_f_outer{false}; // subbands are contiguous bytes in host baseband

    // Coherent stage.
    cfdmt_gpu::FusedArgs m_fused_args{};
    FusedKernel m_fused{nullptr};
    uint64_t m_fused_ctas{0};
    uint64_t m_fused_smem{0};
    int m_log2n{0}; ///< log2(mbin) of the fused kernel
    std::unique_ptr<utils::CUFFTManager> m_inv;     // cuFFT path (full chunk)
    std::unique_ptr<utils::CUFFTManager> m_inv_rem; // cuFFT path (tail chunk)
    SizeType m_nwin{};
    SizeType m_chunk{};
    SizeType m_inv_rem_chunk{0};
    DevBuf<uint8_t> m_fft_work; // shared external workspace for m_fwd & m_inv

    DevBuf<ComplexTypeGPU> m_spec;    // (sub, ifft, pol, nbin)
    DevBuf<ComplexTypeGPU> m_work;    // cuFFT path: (chan, block, pol, mbin)
    DevBuf<ComplexTypeGPU> m_chirp;   // (nchans, mbin) of the current trial
    DevBuf<ComplexTypeGPU> m_twiddle; // fused path: (mbin / 2)
    DevBuf<float> m_power;            // (sub, ifft, chan, kPowerSlots)
    DevBuf<float4> m_weights;         // (nchans): cfdmt::channel_norm
    DevBuf<uint8_t> m_keep;           // (nchans): the call's masks ANDed
    DevBuf<uint8_t> m_live;           // (nchans): kept and not dead (normalize)
    DevBuf<float> m_chpow;            // (nchans, 2): mean power per pol
    DevBuf<cfdmt::NotchInterval> m_notch; // the call's notch intervals
    DevBuf<float> m_taper;
    DevBuf<uint64_t> m_base;
    DevBuf<uint64_t> m_inc;
    DevBuf<uint64_t> m_ramp;  // (ndm_coh, nchans)
    DevBuf<int64_t> m_shifts; // (ndm_coh, nchans)
    DevBuf<uint64_t> m_offsets;
    DevBuf<SizeType> m_search_off; // stepwise: search_row_offsets()
    DevBuf<uint64_t> m_search_lag; // stepwise: zeros
    bool m_prepared{false};        // a block's front end ran (trial_device)
    bool m_has_stats{false};       // at least one block completed front_end()
    bool m_stepwise{false}; // CohFDMTEngineConfig::stepwise: no dense result
    DevBuf<float> m_waterfall;
    DevBuf<float> m_fdmt_out;
    DevBuf<float> m_out;                // host entry point only
    std::vector<DevBuf<uint8_t>> m_raw; // host entry point only
    // Per subband (ascending): raw samples that are data (empty: all) and
    // the FFT blocks' worth of data the channel powers average over.
    std::vector<SizeType> m_valid_h;
    std::vector<double> m_nblocks_h;
    DevBuf<double> m_nblocks;
    std::vector<uint8_t> m_kill; // constructor mask (empty: keep all)
    // This call's masks on the host (their uploads read them before the
    // calls return) and each front-end chunk's notch intervals.
    std::vector<uint8_t> m_keep_h;
    std::vector<cfdmt::NotchInterval> m_notch_h;
    std::vector<std::pair<SizeType, SizeType>> m_chunk_notch;

    gpu_host::ChunkedStager m_host; // compute stream + result download
    gpu_utils::PinnedStage<uint8_t> m_keep_stage;
    gpu_utils::PinnedStage<cfdmt::NotchInterval> m_notch_stage;
    gpu_utils::PinnedStage<double> m_nblocks_stage;
    cudaStream_t m_copy_stream{nullptr};
    std::vector<cudaEvent_t> m_chunk_ready;
    gpu_utils::DeviceWorkFence m_fence;

    void check_output(SizeType size) const {
        if (size < m_plan.get_dmt_size()) {
            throw std::invalid_argument(
                fmt::format("CohFDMT (" DMT_GPU_NAME
                            "): dmt buffer too small. Expected at least {} "
                            "(get_dmt_size()), got {}",
                            m_plan.get_dmt_size(), size));
        }
    }

    [[nodiscard]] SizeType lc() const noexcept {
        return m_plan.get_mbin() -
               (2 * (m_plan.get_noverlap() / m_plan.get_n_p()));
    }

    void initialise(const detail::CohFDMTEngineConfig& cfg) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto nchans = m_plan.get_nchans();
        const auto nsub   = m_plan.get_nsub();
        const auto nfft   = m_plan.get_nfft();
        const auto nbin   = m_plan.get_nbin();
        const auto mbin   = m_plan.get_mbin();
        const auto n_p    = m_plan.get_n_p();
        m_nwin            = ((m_plan.get_fdmt_nsamps() + lc() - 1) / lc()) + 1;

        // Front-end chunks of equal size (plus a remainder).
        const SizeType sub_bytes =
            SizeType{2} * nfft * nbin * sizeof(ComplexTypeGPU);
        const SizeType per = std::clamp<SizeType>(
            front_end_chunk_bytes(m_device_id) / sub_bytes, 1, nsub);
        SizeType max_fft_ws = 0;
        for (SizeType s0 = 0; s0 < nsub; s0 += per) {
            const SizeType n = std::min(per, nsub - s0);
            if (m_fwd_batches.empty() || m_fwd_batches.back() != n) {
                m_fwd_batches.push_back(n);
                max_fft_ws = std::max(
                    max_fft_ws, utils::CUFFTManager::query_workspace_bytes(
                                    utils::FFTKind::kC2CForward, nbin,
                                    n * nfft * 2, m_device_id));
            }
            m_chunks.push_back({s0, s0 + n, m_fwd_batches.size() - 1});
        }
        m_f_outer = utils::parse_baseband_order(m_plan.get_format().order)[0] ==
                    utils::BasebandAxis::kFreq;

        m_spec.reserve(m_unpacker->output_size());
        if (m_plan.get_config().normalize) {
            m_power.reserve(nsub * nfft * n_p * kPowerSlots);
            m_weights.reserve(nchans);
            m_live.reserve(nchans);
            m_chpow.reserve(nchans * 2);
        }
        m_keep.reserve(nchans);
        m_notch.reserve(kCohFDMTMaxNotchIntervals);
        m_waterfall.reserve(nchans * m_plan.get_fdmt_nsamps());
        // The fine FDMT keeps its own levels: only its root output here.
        m_fdmt_out.reserve(fdmt_plan().get_dmt_size());
        m_chirp.reserve(nchans * mbin);

        m_base.reserve(nchans * mbin);
        m_inc.reserve(nchans * mbin);
        m_ramp.reserve(m_plan.get_ndm_coh() * nchans);
        if (!cfg.defer_allocation) {
            upload_chirp_phases();
        }
        const auto& taper = m_plan.get_channel_taper();
        std::vector<float> scaled(mbin);
        for (SizeType b = 0; b < mbin; ++b) {
            scaled[b] = taper[b] / static_cast<float>(nbin);
        }
        m_taper.upload(scaled);
        std::vector<int64_t> shifts;
        shifts.reserve(m_plan.get_ndm_coh() * nchans);
        for (SizeType k = 0; k < m_plan.get_ndm_coh(); ++k) {
            const auto s = m_plan.get_channel_shifts(k);
            shifts.insert(shifts.end(), s.begin(), s.end());
        }
        m_shifts.upload(shifts);
        const auto& offs = m_plan.get_row_offsets();
        m_offsets.upload(std::vector<uint64_t>(offs.begin(), offs.end()));
        m_stepwise = cfg.stepwise;
        if (cfg.stepwise) {
            const auto nf = m_plan.get_fdmt_nsamps();
            std::vector<SizeType> off(offs.size());
            for (SizeType r = 0; r < offs.size(); ++r) {
                off[r] = (r * nf) + offs[r];
            }
            m_search_off.upload(off);
            m_search_lag.upload(std::vector<uint64_t>(offs.size(), 0));
        }
        m_keep_h = cfdmt::combine_masks(nchans, m_kill, {});
        m_keep.upload(m_keep_h);
        m_chunk_notch.assign(m_chunks.size(), {0, 0});

        const bool fused = choose_fused(cfg.coherent_path);
        if (!fused) {
            max_fft_ws = std::max(max_fft_ws, init_cufft_path(cfg.work_bytes));
        }
        if (max_fft_ws > 0) {
            m_fft_work.reserve(max_fft_ws);
        }

        // Host entry point: device copies of the input and the result,
        // allocated by the first host call (allocate_host_staging()).
        m_raw.resize(m_plan.get_subband_groups().size());
        if (m_plan.get_config().normalize) {
            m_nblocks_h.assign(nsub, static_cast<double>(nfft));
            m_nblocks.upload(m_nblocks_h);
        }
        if (!cfg.defer_allocation) {
            create_fft_plans();
            configure_fused_launch();
            create_streams();
        }
    }

    void upload_chirp_phases() {
        const auto ph = cfdmt::make_chirp_phases(m_plan);
        m_base.upload(ph.base);
        m_inc.upload(ph.inc);
        m_ramp.upload(ph.ramp);
    }

    // Create cuFFT plans and bind them to the single shared external workspace
    // m_fft_work (skipped during estimate_memory() / deferred planning).
    void create_fft_plans() {
        if (!m_fwd.empty()) {
            return;
        }
        const auto nfft   = m_plan.get_nfft();
        const auto nbin   = m_plan.get_nbin();
        const auto mbin   = m_plan.get_mbin();
        void* ws_ptr      = m_fft_work.data();
        const SizeType ws = m_fft_work.bytes();
        m_fwd.reserve(m_fwd_batches.size());
        for (const SizeType n : m_fwd_batches) {
            auto p = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CForward, nbin, n * nfft * 2, m_device_id,
                /*external_workspace=*/true);
            if (p->workspace_bytes() > 0) {
                p->set_work_area(ws_ptr, ws);
            }
            m_fwd.push_back(std::move(p));
        }
        if (m_fused == nullptr) {
            m_inv = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CBackward, mbin, m_chunk * m_nwin * 2,
                m_device_id, /*external_workspace=*/true);
            if (m_inv->workspace_bytes() > 0) {
                m_inv->set_work_area(ws_ptr, ws);
            }
            if (m_inv_rem_chunk != 0) {
                m_inv_rem = std::make_unique<utils::CUFFTManager>(
                    utils::FFTKind::kC2CBackward, mbin,
                    m_inv_rem_chunk * m_nwin * 2, m_device_id,
                    /*external_workspace=*/true);
                if (m_inv_rem->workspace_bytes() > 0) {
                    m_inv_rem->set_work_area(ws_ptr, ws);
                }
            }
        }
    }

    // The host-call copy stream and its events (none in an estimate).
    void create_streams() {
        gpu_utils::check_gpu_call(
            cudaStreamCreateWithFlags(&m_copy_stream, cudaStreamNonBlocking),
            "CohFDMT: copy stream creation failed");
        m_chunk_ready.assign(m_chunks.size(), nullptr);
        for (auto& e : m_chunk_ready) {
            gpu_utils::check_gpu_call(
                cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
                "CohFDMT: event creation failed");
        }
    }

    // Selects and configures the fused coherent kernel; false: cuFFT path.
    bool choose_fused(detail::CohFDMTCoherentPath path) {
        using detail::CohFDMTCoherentPath;
        const auto mbin  = m_plan.get_mbin();
        const int log2n  = exact_log2(mbin);
        const bool shape = log2n >= cfdmt_gpu::kFusedMinLog2 &&
                           log2n <= cfdmt_gpu::kFusedMaxLog2;
        // Feasibility, not tuning: the kernel's shared memory must fit the
        // device's per-block limit (4096 and 8192 bins both need 64 KiB).
        // A read-only query: the opt-in itself waits for allocation.
        const auto limit =
            shape ? gpu_utils::dynamic_smem_limit(
                        fused_kernel_for<cfdmt_gpu::kFusedMinLog2>(log2n),
                        m_device_id, "CohFDMT: device attribute query failed")
                  : std::size_t{0};
        const bool fits = shape && cfdmt_gpu::fused_smem_bytes(log2n) <= limit;
        if (path == CohFDMTCoherentPath::kCuFFT ||
            (path == CohFDMTCoherentPath::kAuto && !fits)) {
            return false;
        }
        if (!fits) {
            throw std::invalid_argument(fmt::format(
                "CohFDMT (" DMT_GPU_NAME "): the fused coherent kernel needs a "
                "power-of-two channel FFT of 16-8192 bins fitting in the "
                "device's shared memory ({} bytes per block); mbin={}",
                limit, mbin));
        }
        m_fused      = fused_kernel_for<cfdmt_gpu::kFusedMinLog2>(log2n);
        m_fused_smem = cfdmt_gpu::fused_smem_bytes(log2n);
        m_log2n      = log2n;

        std::vector<ComplexTypeGPU> tw(mbin / 2);
        for (SizeType k = 0; k < mbin / 2; ++k) {
            const double ang = 2.0 * std::numbers::pi * static_cast<double>(k) /
                               static_cast<double>(mbin);
            tw[k]            = {static_cast<float>(std::cos(ang)),
                                static_cast<float>(std::sin(ang))};
        }
        m_twiddle.upload(tw);
        return true;
    }

    // The fused kernel's shared-memory opt-in, then its launch shape from the
    // occupancy it then has. Kernel attributes are process state, so this
    // runs when the engine allocates, never in an estimate.
    void configure_fused_launch() {
        if (m_fused == nullptr) {
            return;
        }
        gpu_utils::raise_dynamic_smem(
            m_fused, m_fused_smem,
            "CohFDMT: fused kernel shared-memory opt-in failed");
        // FFT blocks per thread block: aim for several waves of thread
        // blocks over the device, in whole rounds.
        int nsm      = 0;
        int resident = 0;
        gpu_utils::check_gpu_call(
            cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount,
                                   m_device_id),
            "CohFDMT: device attribute query failed");
        gpu_utils::check_gpu_call(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &resident, m_fused,
                                      cfdmt_gpu::fused_threads(m_log2n),
                                      static_cast<SizeType>(m_fused_smem)),
                                  "CohFDMT: occupancy query failed");
        const auto round =
            static_cast<uint64_t>(cfdmt_gpu::fused_round_blocks(m_log2n));
        const uint64_t target =
            4 * static_cast<uint64_t>(std::max(1, nsm * resident));
        const uint64_t tasks = m_plan.get_nchans() * m_nwin;
        uint64_t per         = (tasks + target - 1) / target;
        per = std::clamp<uint64_t>(((per + round - 1) / round) * round, round,
                                   ((m_nwin + round - 1) / round) * round);
        m_fused_args.blocks_per_cta = per;
        m_fused_args.ngroups        = (m_nwin + per - 1) / per;
        m_fused_ctas = m_plan.get_nchans() * m_fused_args.ngroups;
    }

    SizeType init_cufft_path(SizeType work_bytes) {
        const auto nchans       = m_plan.get_nchans();
        const auto mbin         = m_plan.get_mbin();
        const SizeType per_chan = m_nwin * 2 * mbin * sizeof(ComplexTypeGPU);
        if (work_bytes == 0) {
            work_bytes = kWorkBytes;
        }
        // Channels per chunk: bounded by grid.y (<= kMaxGridY) and work
        // budget, balanced across chunks to avoid tiny wasted remainders.
        const SizeType max_ch = std::clamp<SizeType>(
            work_bytes / per_chan, 1,
            std::min<SizeType>(nchans, fourier_gpu::kMaxGridY));
        const SizeType nchunks = (nchans + max_ch - 1) / max_ch;
        m_chunk                = (nchans + nchunks - 1) / nchunks;
        m_inv_rem_chunk        = nchans % m_chunk;
        m_work.reserve(m_chunk * m_nwin * 2 * mbin);
        SizeType ws = utils::CUFFTManager::query_workspace_bytes(
            utils::FFTKind::kC2CBackward, mbin, m_chunk * m_nwin * 2,
            m_device_id);
        if (m_inv_rem_chunk != 0) {
            ws = std::max(ws, utils::CUFFTManager::query_workspace_bytes(
                                  utils::FFTKind::kC2CBackward, mbin,
                                  m_inv_rem_chunk * m_nwin * 2, m_device_id));
        }
        return ws;
    }

    // Bytes of subbands [s0, s1) of group g when its subbands are
    // contiguous (frequency is the outermost axis).
    [[nodiscard]] std::pair<SizeType, SizeType> group_bytes(SizeType s0,
                                                            SizeType s1) const {
        const auto per_sub = utils::baseband_block_bytes(
            m_plan.get_format(), m_plan.get_block_nsamps(), 1);
        return {s0 * per_sub, (s1 - s0) * per_sub};
    }

    // Host bytes each front-end chunk needs that earlier chunks did not
    // upload (groups[g] -> m_raw[g]); seg_chunk[i] is segment i's chunk.
    void upload_plan(std::span<const std::span<const uint8_t>> h_groups,
                     std::vector<gpu_host::ChunkedStager::Segment>& segs,
                     std::vector<SizeType>& seg_chunk) const {
        const auto& sizes     = m_plan.get_subband_groups();
        const auto nsub       = m_plan.get_nsub();
        const bool descending = m_plan.get_format().descending;
        // Per group, the subbands (in the input's order, group-local)
        // already uploaded: [lo, hi). Chunks run up in frequency, which is
        // down the input when it is descending, so a group fills from either
        // end.
        std::vector<std::pair<SizeType, SizeType>> done(sizes.size(), {0, 0});
        const auto push = [&](SizeType g, SizeType lo, SizeType hi,
                              SizeType ic) {
            if (lo >= hi) {
                return;
            }
            const auto [off, bytes] = group_bytes(lo, hi);
            segs.push_back(
                {m_raw[g].data() + off, h_groups[g].data() + off, bytes});
            seg_chunk.push_back(ic);
        };
        for (SizeType ic = 0; ic < m_chunks.size(); ++ic) {
            const auto& ch = m_chunks[ic];
            // The chunk's subbands in the input's order.
            const SizeType mlo = descending ? nsub - ch.sub_end : ch.sub_begin;
            const SizeType mhi = descending ? nsub - ch.sub_begin : ch.sub_end;
            SizeType g0        = 0;
            for (SizeType g = 0; g < sizes.size(); g0 += sizes[g], ++g) {
                const SizeType lo = std::max(mlo, g0) - g0;
                const SizeType hi = std::min(mhi, g0 + sizes[g]) - g0;
                auto& [dlo, dhi]  = done[g];
                if (std::max(mlo, g0) >= std::min(mhi, g0 + sizes[g]) ||
                    (dlo == 0 && dhi == sizes[g])) {
                    continue;
                }
                if (!m_f_outer) {
                    // The whole group with its first chunk.
                    segs.push_back({m_raw[g].data(), h_groups[g].data(),
                                    h_groups[g].size()});
                    seg_chunk.push_back(ic);
                    done[g] = {0, sizes[g]};
                    continue;
                }
                if (dlo == dhi) {
                    push(g, lo, hi, ic);
                    done[g] = {lo, hi};
                    continue;
                }
                push(g, lo, std::min(hi, dlo), ic); // below what is there
                push(g, std::max(lo, dhi), hi, ic); // above it
                done[g] = {std::min(lo, dlo), std::max(hi, dhi)};
            }
        }
    }

    // Live channels of this block: the statistics' flags with normalize,
    // else the masks.
    [[nodiscard]] const uint8_t* live_flags() const noexcept {
        return m_plan.get_config().normalize ? m_live.data() : m_keep.data();
    }

    // The call's valid samples per subband (execute_tail(); empty: the
    // whole block) for the unpack, and the FFT blocks' worth of data the
    // channel powers average over, to the device on @p stream when it
    // differs from the last upload (pageable: staged before it returns).
    void upload_valid(std::span<const SizeType> valid, cudaStream_t stream) {
        m_valid_h.assign(valid.begin(), valid.end());
        if (!m_plan.get_config().normalize) {
            return;
        }
        const auto nsub = m_plan.get_nsub();
        const auto nfft = m_plan.get_nfft();
        const auto nbin = m_plan.get_nbin();
        std::vector<double> nb(nsub, static_cast<double>(nfft));
        for (SizeType s = 0; s < valid.size(); ++s) {
            nb[s] = cfdmt::valid_fft_blocks(
                valid[s], nfft, nbin - (2 * m_plan.get_noverlap()), nbin);
        }
        if (nb == m_nblocks_h) {
            return;
        }
        m_nblocks_h = std::move(nb);
        m_nblocks_stage.upload(m_nblocks.data(), m_nblocks_h.data(),
                               m_nblocks_h.size(), stream,
                               "CohFDMT: valid-sample upload failed");
    }

    // Device bytes of a host call's input and result copies (stepwise: the
    // input only, as prepare() stages no result).
    [[nodiscard]] SizeType host_staging_bytes() const {
        SizeType bytes = m_stepwise ? 0 : m_plan.get_dmt_size() * sizeof(float);
        for (SizeType g = 0; g < m_raw.size(); ++g) {
            bytes += m_plan.get_input_size(g);
        }
        return bytes;
    }

    // The first host call allocates the device copies of its input and
    // (execute()) result, outside max_memory_bytes; device calls never
    // need them. Transactional: rolls back on OOM so partial buffers never
    // leak or corrupt host_staging accounting.
    void allocate_host_staging() {
        SizeType need = 0;
        for (SizeType g = 0; g < m_raw.size(); ++g) {
            if (m_raw[g].capacity() == 0) {
                need += m_plan.get_input_size(g);
            }
        }
        if (!m_stepwise && m_out.capacity() == 0) {
            need += m_plan.get_dmt_size() * sizeof(float);
        }
        if (need == 0) {
            return;
        }
        const auto before = gpu_utils::device_memory_info();
        gpu_utils::check_free_memory(
            "CohFDMT (" DMT_GPU_NAME ") host staging", need, before,
            "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
            "shorter block");
        std::vector<SizeType> newly_alloc;
        bool alloc_out = false;
        try {
            for (SizeType g = 0; g < m_raw.size(); ++g) {
                if (m_raw[g].capacity() == 0) {
                    m_raw[g].reserve(m_plan.get_input_size(g));
                    newly_alloc.push_back(g);
                }
            }
            if (!m_stepwise && m_out.capacity() == 0) {
                m_out.reserve(m_plan.get_dmt_size());
                alloc_out = true;
            }
        } catch (const std::exception& e) {
            if (alloc_out) {
                m_out.release();
            }
            for (const SizeType g : newly_alloc) {
                m_raw[g].release();
            }
            throw gpu_utils::allocation_failure(
                "CohFDMT (" DMT_GPU_NAME ") host staging", need, before, e,
                "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
                "shorter block");
        }
    }
    void allocate_host_output() {
        if (m_out.capacity() == 0) {
            const SizeType need = m_plan.get_dmt_size() * sizeof(float);
            const auto before   = gpu_utils::device_memory_info();
            gpu_utils::check_free_memory(
                "CohFDMT (" DMT_GPU_NAME ") host output", need, before,
                "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
                "shorter block");
            m_out.reserve(m_plan.get_dmt_size());
        }
    }

    struct PreparedMask {
        std::vector<uint8_t> keep;
        std::vector<cfdmt::NotchInterval> notch;
    };

    PreparedMask prepare_mask(const CohFDMTMask& mask) const {
        auto keep =
            cfdmt::combine_masks(m_plan.get_nchans(), m_kill, mask.channel);
        auto notch = cfdmt::make_notch_intervals(m_plan, mask.notch);
        cfdmt::apply_notch_bw_frac(m_plan, notch, keep);
        return {std::move(keep), std::move(notch)};
    }

    // The call's channel masks ANDed, and its notch intervals per front-end
    // chunk, to the device on @p stream, each only when it differs from the
    // last upload (an unmasked call copies nothing; pageable copies are
    // staged before they return). Validation has already run in prepare_mask().
    void upload_mask(PreparedMask pm, cudaStream_t stream) {
        if (pm.keep != m_keep_h) {
            m_keep_h = std::move(pm.keep);
            m_keep_stage.upload(m_keep.data(), m_keep_h.data(), m_keep_h.size(),
                                stream, "CohFDMT: mask upload failed");
        }
        if (pm.notch == m_notch_h) {
            return;
        }
        m_notch_h = std::move(pm.notch);
        if (!m_notch_h.empty()) {
            m_notch_stage.upload(m_notch.data(), m_notch_h.data(),
                                 m_notch_h.size(), stream,
                                 "CohFDMT: notch upload failed");
        }
        m_chunk_notch.assign(m_chunks.size(), {0, 0});
        for (SizeType ic = 0; ic < m_chunks.size(); ++ic) {
            const auto by_sub = [](const cfdmt::NotchInterval& iv, SizeType s) {
                return iv.isub < s;
            };
            const auto lo = std::lower_bound(m_notch_h.begin(), m_notch_h.end(),
                                             m_chunks[ic].sub_begin, by_sub);
            const auto hi = std::lower_bound(m_notch_h.begin(), m_notch_h.end(),
                                             m_chunks[ic].sub_end, by_sub);
            m_chunk_notch[ic] = {static_cast<SizeType>(lo - m_notch_h.begin()),
                                 static_cast<SizeType>(hi - m_notch_h.begin())};
        }
    }

    // Unpack -> forward FFT -> notch -> channel powers of chunk ic.
    void front_chunk(SizeType ic, cudaStream_t stream) {
        const auto n_p  = m_plan.get_n_p();
        const auto nfft = m_plan.get_nfft();
        const auto nbin = m_plan.get_nbin();
        const auto& ch  = m_chunks[ic];
        const cuda::std::span<ComplexTypeGPU> spec(m_spec.data(),
                                                   m_unpacker->output_size());
        m_unpacker->unpack(spec, ch.sub_begin, ch.sub_end, stream);
        const auto rows = SizeType{2} * nfft * nbin;
        m_fwd[ch.fwd_idx]->execute(
            spec.subspan(ch.sub_begin * rows,
                         (ch.sub_end - ch.sub_begin) * rows),
            stream);
        if (m_plan.get_config().remove_dc) {
            const auto ntasks = (ch.sub_end - ch.sub_begin) * nfft;
            remove_dc_kernel<<<grid_for(ntasks), kBlock, 0, stream>>>(
                reinterpret_cast<float2*>(m_spec.data()), ch.sub_begin,
                ch.sub_end - ch.sub_begin, nfft, nbin);
        }
        const auto [ilo, ihi] = m_chunk_notch[ic];
        if (ihi > ilo) {
            const dim3 grid(static_cast<unsigned>(ihi - ilo),
                            static_cast<unsigned>(std::min<SizeType>(
                                nfft, fourier_gpu::kMaxGridY)));
            notch_kernel<<<grid, kBlock, 0, stream>>>(
                m_notch.data(), ilo, nfft, nbin,
                reinterpret_cast<float2*>(m_spec.data()));
        }
        if (m_plan.get_config().normalize) {
            const auto ncells = (ch.sub_end - ch.sub_begin) * nfft * n_p;
            channel_power_kernel<<<static_cast<unsigned>(ncells), kBlock, 0,
                                   stream>>>(
                reinterpret_cast<const float2*>(m_spec.data()), m_taper.data(),
                ch.sub_begin * nfft * n_p, n_p, nbin, m_plan.get_mbin(),
                m_power.data());
        }
    }

    // Front end chunk by chunk, then the channel statistics. On a host
    // call, the upload runs on the copy stream and each chunk's front end
    // is enqueued as soon as its bytes are, so it overlaps the upload of
    // the chunks after it.
    void front_end(std::span<const cuda::std::span<const uint8_t>> d_groups,
                   std::span<const std::span<const uint8_t>> h_groups,
                   cudaStream_t stream) {
        m_unpacker->prepare(d_groups, stream, m_valid_h);
        if (h_groups.empty()) {
            for (SizeType ic = 0; ic < m_chunks.size(); ++ic) {
                front_chunk(ic, stream);
            }
        } else {
            std::vector<gpu_host::ChunkedStager::Segment> segs;
            std::vector<SizeType> seg_chunk;
            upload_plan(h_groups, segs, seg_chunk);
            // The copies reuse m_raw: order them after earlier device work.
            m_fence.order(m_copy_stream);
            SizeType next           = 0; // next chunk to enqueue
            const auto enqueue_upto = [&](SizeType last) {
                for (; next <= last; ++next) {
                    gpu_utils::check_gpu_call(
                        cudaEventRecord(m_chunk_ready[next], m_copy_stream),
                        "CohFDMT: event record failed");
                    gpu_utils::check_gpu_call(
                        cudaStreamWaitEvent(stream, m_chunk_ready[next], 0),
                        "CohFDMT: stream wait failed");
                    front_chunk(next, stream);
                }
            };
            // Pageable copies: the driver stages them as fast as host-side
            // staging threads into pinned buffers here (see
            // gpu_host::ChunkedStager), and each call returns once its
            // bytes are staged, so the front end of the chunks before it
            // runs meanwhile.
            for (SizeType i = 0; i < segs.size(); ++i) {
                gpu_utils::check_gpu_call(
                    cudaMemcpyAsync(segs[i].dst, segs[i].src, segs[i].bytes,
                                    cudaMemcpyHostToDevice, m_copy_stream),
                    "CohFDMT: input upload failed");
                if (i + 1 == segs.size() || seg_chunk[i + 1] != seg_chunk[i]) {
                    enqueue_upto(seg_chunk[i]);
                }
            }
            if (m_chunks.size() > next) {
                enqueue_upto(m_chunks.size() - 1);
            }
        }
        if (m_plan.get_config().normalize) {
            channel_stats_kernel<<<grid_for(m_plan.get_nchans() * 32U), kBlock,
                                   0, stream>>>(
                m_power.data(), m_keep.data(), m_nblocks.data(),
                m_plan.get_nchans(), m_plan.get_n_p(), m_plan.get_nfft(),
                m_weights.data(), m_live.data(), m_chpow.data());
        }
        gpu_utils::check_last_gpu_error("CohFDMT: front end");
    }

    void coherent_fused(SizeType k, cudaStream_t stream) {
        auto args      = m_fused_args;
        args.spec      = reinterpret_cast<const float2*>(m_spec.data());
        args.chirp     = reinterpret_cast<const float2*>(m_chirp.data());
        args.twiddle   = reinterpret_cast<const float2*>(m_twiddle.data());
        args.shifts    = m_shifts.data() + (k * m_plan.get_nchans());
        args.weights   = m_weights.data();
        args.live      = live_flags();
        args.waterfall = m_waterfall.data();
        args.nchans    = m_plan.get_nchans();
        args.n_p       = m_plan.get_n_p();
        args.nfft      = m_plan.get_nfft();
        args.nbin      = m_plan.get_nbin();
        args.novc      = m_plan.get_noverlap() / m_plan.get_n_p();
        args.lc        = static_cast<int64_t>(lc());
        args.a         = m_plan.get_fdmt_window_start();
        args.nf        = static_cast<int64_t>(m_plan.get_fdmt_nsamps());
        args.msamp     = static_cast<int64_t>(m_plan.get_msamp());
        args.norm      = m_plan.get_config().normalize;
        m_fused<<<static_cast<unsigned>(m_fused_ctas),
                  static_cast<unsigned>(cfdmt_gpu::fused_threads(m_log2n)),
                  m_fused_smem, stream>>>(args);
    }

    void coherent_cufft(SizeType k, cudaStream_t stream) {
        const auto nchans = m_plan.get_nchans();
        const auto nfft   = m_plan.get_nfft();
        const auto nbin   = m_plan.get_nbin();
        const auto mbin   = m_plan.get_mbin();
        const auto n_p    = m_plan.get_n_p();
        const auto novc   = m_plan.get_noverlap() / n_p;
        const auto l      = static_cast<int64_t>(lc());
        const auto nf     = static_cast<int64_t>(m_plan.get_fdmt_nsamps());
        const auto msamp  = static_cast<int64_t>(m_plan.get_msamp());
        const auto a    = static_cast<int64_t>(m_plan.get_fdmt_window_start());
        const bool norm = m_plan.get_config().normalize;
        const int64_t* shifts = m_shifts.data() + (k * nchans);
        auto* work            = reinterpret_cast<float2*>(m_work.data());
        const cuda::std::span<ComplexTypeGPU> work_span(
            m_work.data(), m_chunk * m_nwin * 2 * mbin);
        for (SizeType c0 = 0; c0 < nchans; c0 += m_chunk) {
            const SizeType nc = std::min(m_chunk, nchans - c0);
            const dim3 g_gather(
                static_cast<unsigned>((mbin + kBlock - 1) / kBlock),
                static_cast<unsigned>(nc));
            gather_chirp_kernel<<<g_gather, kBlock, 0, stream>>>(
                reinterpret_cast<const float2*>(m_spec.data()),
                reinterpret_cast<const float2*>(m_chirp.data()), shifts, c0,
                nchans, n_p, nfft, nbin, mbin, m_nwin, a, nf, msamp, l, work);
            const auto& inv_plan = (nc == m_chunk) ? *m_inv : *m_inv_rem;
            inv_plan.execute(work_span.subspan(0, nc * m_nwin * 2 * mbin),
                             stream);
            const dim3 g_detect(
                static_cast<unsigned>((static_cast<uint64_t>(nf) + kBlock - 1) /
                                      kBlock),
                static_cast<unsigned>(nc));
            detect_kernel<<<g_detect, kBlock, 0, stream>>>(
                work, shifts, m_weights.data(), live_flags(), norm, c0, nchans,
                mbin, m_nwin, novc, a, nf, msamp, l, m_waterfall.data());
        }
    }

    // Coarse trial k of the prepared block: chirp, coherent stage and the
    // fine FDMT into m_fdmt_out.
    void trial_run(SizeType k, cudaStream_t stream) {
        const auto nchans = m_plan.get_nchans();
        const auto mbin   = m_plan.get_mbin();
        const auto nf     = m_plan.get_fdmt_nsamps();
        const dim3 chirp_grid(
            std::min<unsigned>(
                fourier_gpu::blocks_for(static_cast<int64_t>(mbin), kBlock),
                65535U),
            fourier_gpu::grid_y(static_cast<int64_t>(nchans)));
        cfdmt_gpu::chirp_kernel<<<chirp_grid, kBlock, 0, stream>>>(
            m_base.data(), m_inc.data(), m_ramp.data(), m_taper.data(),
            static_cast<uint64_t>(k), nchans, mbin,
            reinterpret_cast<float2*>(m_chirp.data()));
        if (m_fused != nullptr) {
            coherent_fused(k, stream);
        } else {
            coherent_cufft(k, stream);
        }
        gpu_utils::check_last_gpu_error("CohFDMT: coherent stage");
        // No reset_history(): the FDMT window's lead-in keeps its history
        // out of every cropped output (see CohFDMTPlan).
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): allocated
        m_fdmt->execute(
            DeviceSpan<const float>(m_waterfall.data(), nchans * nf),
            DeviceSpan<float>(m_fdmt_out.data(), fdmt_plan().get_dmt_size()),
            Stream{stream});
    }

    void run(std::span<const cuda::std::span<const uint8_t>> d_groups,
             std::span<const std::span<const uint8_t>> h_groups,
             float* out,
             cudaStream_t stream) {
        const auto nf    = m_plan.get_fdmt_nsamps();
        const auto nfine = m_plan.get_ndm_fine();
        const auto nout  = m_plan.get_output_nsamps();

        m_prepared = false;
        front_end(d_groups, h_groups, stream);
        m_prepared = true;
        for (SizeType k = 0; k < m_plan.get_ndm_coh(); ++k) {
            trial_run(k, stream);
            crop_kernel<<<grid_for(nfine * nout), kBlock, 0, stream>>>(
                m_fdmt_out.data(), m_offsets.data(), nfine, nf, nout,
                out + (k * nfine * nout));
            gpu_utils::check_last_gpu_error("CohFDMT: crop");
        }
        if (!h_groups.empty()) {
            // The copy stream's uploads are done once the front end is.
            m_fence.mark(stream);
        }
    }
}; // End CohFDMTCudaEngine definition

} // namespace

std::unique_ptr<detail::CohFDMTEngine>
detail::make_cfdmt_gpu(const plans::CohFDMTPlan& plan,
                       const detail::CohFDMTEngineConfig& cfg) {
    return std::make_unique<CohFDMTCudaEngine>(plan, cfg);
}

} // namespace dmt::algorithms
