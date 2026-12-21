#include "dmt/algorithms/baseband_filterbank.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include "dmt/common/types.hpp"

#include "dmt/baseband_decode.cuh"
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
// 32-bin tile so long time-scrunch reductions stay coalesced and saturate GPUs.
constexpr uint64_t kWideCellThreshold  = 4096;
constexpr uint64_t kWideFrameThreshold = 64;

constexpr int kFusedFbMinLog2 = 1;  // n_v = 2
constexpr int kFusedFbMaxLog2 = 12; // n_v = 4096

int exact_log2(SizeType n) noexcept {
    if (n == 0 || (n & (n - 1)) != 0) {
        return -1;
    }
    int l = 0;
    while ((SizeType{1} << l) < n) {
        ++l;
    }
    return l;
}

template <int Log2N>
__device__ __forceinline__ constexpr uint32_t fb_slot(uint32_t p) noexcept {
    if constexpr (Log2N <= 4) {
        return p;
    } else if constexpr (Log2N <= 7) {
        return p ^ (5U * ((p >> 4U) & 3U));
    } else if constexpr (Log2N == 8) {
        return p ^ (5U * ((p >> 4U) & 3U)) ^ (p >> 7U);
    } else {
        return p ^ (5U * ((p >> 4U) & 3U)) ^ (p >> (Log2N - 4));
    }
}

__device__ __forceinline__ float2 cadd(float2 a, float2 b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ __forceinline__ float2 csub(float2 a, float2 b) {
    return {a.x - b.x, a.y - b.y};
}
__device__ __forceinline__ void bfly2(float2& a, float2& b, float2 w) {
    const float2 s = cadd(a, b);
    b              = fourier_gpu::cmul(csub(a, b), w);
    a              = s;
}

template <typename T> cuda::std::span<T> to_cuda(DeviceSpan<T> span) {
    return {span.data(), span.size()};
}

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

struct SubbandDesc {
    const uint8_t* data;
    uint64_t base; // subband offset (elements)
    uint64_t pol;  // element strides
    uint64_t ri;
    uint64_t time;
};

__device__ __forceinline__ void
decode_sample(const SubbandDesc& d,
              uint64_t sample,
              const utils::BasebandDecodeParams& dec,
              float& a0,
              float& b0,
              float& a1,
              float& b1) {
    utils::decode_baseband_sample(d.data, d.base + (sample * d.time), d.pol,
                                  d.ri, dec, a0, b0, a1, b1);
}

// Direct n_v == 1 path (zero scratch, zero cuFFT): one CTA per (t, s) cell
// when tscrunch >= 32 (coalesced loads across tscrunch), or 1 thread per cell
// when tscrunch < 32.
__global__ void __launch_bounds__(128)
    nv1_detect_scrunch_wide_kernel(const SubbandDesc* __restrict__ desc,
                                   utils::BasebandDecodeParams dec,
                                   uint64_t nsub,
                                   uint64_t nout,
                                   uint64_t tscrunch,
                                   uint64_t plane,
                                   double inv_tscrunch,
                                   bool per_pol,
                                   float* __restrict__ out) {
    __shared__ double red0[128];
    __shared__ double red1[128];
    for (uint64_t s = blockIdx.y; s < nsub; s += gridDim.y) {
        const SubbandDesc d = desc[s];
        for (uint64_t t = blockIdx.x; t < nout; t += gridDim.x) {
            const uint64_t base = t * tscrunch;
            double acc0         = 0.0;
            double acc1         = 0.0;
            for (uint64_t lk = threadIdx.x; lk < tscrunch; lk += 128U) {
                float a0 = 0.0F;
                float b0 = 0.0F;
                float a1 = 0.0F;
                float b1 = 0.0F;
                decode_sample(d, base + lk, dec, a0, b0, a1, b1);
                acc0 += static_cast<double>((a0 * a0) + (b0 * b0));
                acc1 += static_cast<double>((a1 * a1) + (b1 * b1));
            }
            red0[threadIdx.x] = acc0;
            red1[threadIdx.x] = acc1;
            __syncthreads();
            for (unsigned h = 64U; h > 0U; h >>= 1U) {
                if (threadIdx.x < h) {
                    red0[threadIdx.x] += red0[threadIdx.x + h];
                    red1[threadIdx.x] += red1[threadIdx.x + h];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0U) {
                const uint64_t pos = (t * nsub) + s;
                if (per_pol) {
                    out[pos] = static_cast<float>(red0[0] * inv_tscrunch);
                    out[plane + pos] =
                        static_cast<float>(red1[0] * inv_tscrunch);
                } else {
                    out[pos] =
                        static_cast<float>((red0[0] + red1[0]) * inv_tscrunch);
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(kBlock)
    nv1_detect_scrunch_thin_kernel(const SubbandDesc* __restrict__ desc,
                                   utils::BasebandDecodeParams dec,
                                   uint64_t nsub,
                                   uint64_t nout,
                                   uint64_t tscrunch,
                                   uint64_t plane,
                                   double inv_tscrunch,
                                   bool per_pol,
                                   float* __restrict__ out) {
    for (uint64_t s = blockIdx.y; s < nsub; s += gridDim.y) {
        const SubbandDesc d = desc[s];
        for (uint64_t t =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             t < nout; t += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const uint64_t base = t * tscrunch;
            double acc0         = 0.0;
            double acc1         = 0.0;
            for (uint64_t lk = 0; lk < tscrunch; ++lk) {
                float a0 = 0.0F;
                float b0 = 0.0F;
                float a1 = 0.0F;
                float b1 = 0.0F;
                decode_sample(d, base + lk, dec, a0, b0, a1, b1);
                acc0 += static_cast<double>((a0 * a0) + (b0 * b0));
                acc1 += static_cast<double>((a1 * a1) + (b1 * b1));
            }
            const uint64_t pos = (t * nsub) + s;
            if (per_pol) {
                out[pos]         = static_cast<float>(acc0 * inv_tscrunch);
                out[plane + pos] = static_cast<float>(acc1 * inv_tscrunch);
            } else {
                out[pos] = static_cast<float>((acc0 + acc1) * inv_tscrunch);
            }
        }
    }
}

// Fused SMEM-only pow2 filterbank for n_v = 2..4096 (zero scratch, zero cuFFT):
// padless GF(2) forward radix-4 (+ optional radix-2) DIF FFT + double-precision
// register scrunch accumulation across tscrunch frames. Dual-pol for n_v <=
// 1024
// (<= 16 KiB SMEM); single-pol for n_v = 2048/4096 (16/32 KiB static SMEM,
// fitting all NVIDIA and AMD HIP LDS without dynamic opt-in).
template <int Log2N, bool FastS8>
__global__ void __launch_bounds__(Log2N >= 10 ? 512 : 256)
    fused_fb_pow2_kernel(const SubbandDesc* __restrict__ desc,
                         const float2* __restrict__ win,
                         const float2* __restrict__ twiddle,
                         utils::BasebandDecodeParams dec,
                         float im_sign,
                         uint64_t nsub,
                         uint64_t nout,
                         uint64_t tscrunch,
                         uint64_t hop,
                         uint64_t nchans,
                         uint64_t plane,
                         double inv_tscrunch,
                         bool per_pol,
                         float* __restrict__ out) {
    constexpr int kThreads    = (Log2N >= 10) ? 512 : 256;
    constexpr uint32_t kN     = 1U << Log2N;
    constexpr bool kSinglePol = (Log2N >= 11);
    constexpr uint32_t kF     = (kN < 256U) ? (256U >> Log2N) : 1U;
    constexpr uint32_t kSlots = kF * kN;
    constexpr uint32_t kBins  = (kN > static_cast<uint32_t>(kThreads))
                                    ? (kN / static_cast<uint32_t>(kThreads))
                                    : 1U;
    __shared__ float2 s0[kSlots];
    __shared__ float2 s1[kSinglePol ? 1 : kSlots];
    __shared__ double red[kF > 1 ? 256 : 1];

    const uint32_t tid = threadIdx.x;

    for (uint64_t s = blockIdx.y; s < nsub; s += gridDim.y) {
        const SubbandDesc d = desc[s];
        for (uint64_t t = blockIdx.x; t < nout; t += gridDim.x) {
            double r0[kBins] = {};
            double r1[kBins] = {};

            if constexpr (kSinglePol) {
                static_assert(kF == 1);
                for (uint64_t lk = 0; lk < tscrunch; ++lk) {
                    const uint64_t f_base = ((t * tscrunch) + lk) * hop;
#pragma unroll 1
                    for (int pol = 0; pol < 2; ++pol) {
                        for (uint32_t i = tid; i < kN; i += kThreads) {
                            float a0 = 0.0F;
                            float b0 = 0.0F;
                            float a1 = 0.0F;
                            float b1 = 0.0F;
                            if constexpr (FastS8) {
                                utils::decode_baseband_sample_t<
                                    utils::BasebandDec::kS8>(
                                    d.data, d.base + ((f_base + i) * d.time),
                                    d.pol, d.ri, dec, a0, b0, a1, b1);
                            } else {
                                decode_sample(d, f_base + i, dec, a0, b0, a1,
                                              b1);
                            }
                            const float a  = (pol == 0) ? a0 : a1;
                            const float b  = ((pol == 0) ? b0 : b1) * im_sign;
                            const float2 w = __ldg(win + i);
                            s0[fb_slot<Log2N>(i)] = {(w.x * a) - (w.y * b),
                                                     (w.x * b) + (w.y * a)};
                        }
                        __syncthreads();

                        constexpr uint32_t kQuart = kN >> 2U;
#pragma unroll 1
                        for (int sh = Log2N - 2; sh >= 0; sh -= 2) {
                            const uint32_t half = 1U << sh;
                            const uint32_t tshift =
                                static_cast<uint32_t>((Log2N - 2) - sh);
                            for (uint32_t w = tid; w < kQuart; w += kThreads) {
                                const uint32_t grp = w >> sh;
                                const uint32_t jj  = w & (half - 1U);
                                const uint32_t i0  = (grp << (sh + 2)) + jj;
                                const uint32_t i1  = i0 + half;
                                const uint32_t i2  = i0 + (half << 1U);
                                const uint32_t i3  = i2 + half;
                                const uint32_t k1  = jj << tshift;
                                const float2 w1    = __ldg(twiddle + k1);
                                const float2 w2    = {w1.y, -w1.x};
                                const float2 w3   = __ldg(twiddle + (k1 << 1U));
                                const uint32_t a0 = fb_slot<Log2N>(i0);
                                const uint32_t a1 = fb_slot<Log2N>(i1);
                                const uint32_t a2 = fb_slot<Log2N>(i2);
                                const uint32_t a3 = fb_slot<Log2N>(i3);
                                float2 x0         = s0[a0];
                                float2 x1         = s0[a1];
                                float2 x2         = s0[a2];
                                float2 x3         = s0[a3];
                                bfly2(x0, x2, w1);
                                bfly2(x1, x3, w2);
                                bfly2(x0, x1, w3);
                                bfly2(x2, x3, w3);
                                s0[a0] = x0;
                                s0[a1] = x1;
                                s0[a2] = x2;
                                s0[a3] = x3;
                            }
                            __syncthreads();
                        }
                        if constexpr ((Log2N % 2) == 1) {
                            constexpr uint32_t kHalf = kN >> 1U;
                            for (uint32_t w = tid; w < kHalf; w += kThreads) {
                                const uint32_t i0 = w << 1U;
                                const uint32_t a0 = fb_slot<Log2N>(i0);
                                const uint32_t a1 = fb_slot<Log2N>(i0 + 1U);
                                const float2 va   = s0[a0];
                                const float2 vb   = s0[a1];
                                s0[a0]            = cadd(va, vb);
                                s0[a1]            = csub(va, vb);
                            }
                            __syncthreads();
                        }

#pragma unroll
                        for (uint32_t bi = 0; bi < kBins; ++bi) {
                            const uint32_t u  = tid + (bi * kThreads);
                            const uint32_t sl = fb_slot<Log2N>(
                                (__brev(u) >> (32U - Log2N)) ^ 1U);
                            const float2 y = s0[sl];
                            const double p =
                                static_cast<double>((y.x * y.x) + (y.y * y.y));
                            if (pol == 0) {
                                r0[bi] += p;
                            } else {
                                r1[bi] += p;
                            }
                        }
                        __syncthreads();
                    }
                }
            } else {
                for (uint64_t lk0 = 0; lk0 < tscrunch; lk0 += kF) {
                    const uint32_t nf_step = static_cast<uint32_t>(
                        (tscrunch - lk0) < kF ? (tscrunch - lk0) : kF);

                    for (uint32_t idx = tid; idx < nf_step * kN;
                         idx += kThreads) {
                        const uint32_t lf = idx >> Log2N;
                        const uint32_t i  = idx & (kN - 1U);
                        const uint64_t f  = (t * tscrunch) + lk0 + lf;
                        float a0          = 0.0F;
                        float b0          = 0.0F;
                        float a1          = 0.0F;
                        float b1          = 0.0F;
                        if constexpr (FastS8) {
                            utils::decode_baseband_sample_t<
                                utils::BasebandDec::kS8>(
                                d.data, d.base + (((f * hop) + i) * d.time),
                                d.pol, d.ri, dec, a0, b0, a1, b1);
                        } else {
                            decode_sample(d, (f * hop) + i, dec, a0, b0, a1,
                                          b1);
                        }
                        const float2 w = __ldg(win + i);
                        b0 *= im_sign;
                        b1 *= im_sign;
                        const uint32_t sl = (lf << Log2N) + fb_slot<Log2N>(i);
                        s0[sl]            = {(w.x * a0) - (w.y * b0),
                                             (w.x * b0) + (w.y * a0)};
                        s1[sl]            = {(w.x * a1) - (w.y * b1),
                                             (w.x * b1) + (w.y * a1)};
                    }
                    __syncthreads();

                    if constexpr (Log2N >= 2) {
                        constexpr uint32_t kQuart = kN >> 2U;
#pragma unroll 1
                        for (int sh = Log2N - 2; sh >= 0; sh -= 2) {
                            const uint32_t half = 1U << sh;
                            const uint32_t tshift =
                                static_cast<uint32_t>((Log2N - 2) - sh);
                            for (uint32_t w = tid; w < nf_step * kQuart;
                                 w += kThreads) {
                                const uint32_t lf  = w >> (Log2N - 2);
                                const uint32_t r   = w & (kQuart - 1U);
                                const uint32_t grp = r >> sh;
                                const uint32_t jj  = r & (half - 1U);
                                const uint32_t i0  = (grp << (sh + 2)) + jj;
                                const uint32_t i1  = i0 + half;
                                const uint32_t i2  = i0 + (half << 1U);
                                const uint32_t i3  = i2 + half;
                                const uint32_t k1  = jj << tshift;
                                const float2 w1    = __ldg(twiddle + k1);
                                const float2 w2    = {w1.y,
                                                      -w1.x}; // -i * w1 (fwd)
                                const float2 w3   = __ldg(twiddle + (k1 << 1U));
                                const uint32_t a0 = fb_slot<Log2N>(i0);
                                const uint32_t a1 = fb_slot<Log2N>(i1);
                                const uint32_t a2 = fb_slot<Log2N>(i2);
                                const uint32_t a3 = fb_slot<Log2N>(i3);
                                const uint32_t bo = lf << Log2N;

                                float2* x = s0 + bo;
                                float2 x0 = x[a0];
                                float2 x1 = x[a1];
                                float2 x2 = x[a2];
                                float2 x3 = x[a3];
                                bfly2(x0, x2, w1);
                                bfly2(x1, x3, w2);
                                bfly2(x0, x1, w3);
                                bfly2(x2, x3, w3);
                                x[a0] = x0;
                                x[a1] = x1;
                                x[a2] = x2;
                                x[a3] = x3;

                                x  = s1 + bo;
                                x0 = x[a0];
                                x1 = x[a1];
                                x2 = x[a2];
                                x3 = x[a3];
                                bfly2(x0, x2, w1);
                                bfly2(x1, x3, w2);
                                bfly2(x0, x1, w3);
                                bfly2(x2, x3, w3);
                                x[a0] = x0;
                                x[a1] = x1;
                                x[a2] = x2;
                                x[a3] = x3;
                            }
                            __syncthreads();
                        }
                    }
                    if constexpr ((Log2N % 2) == 1) {
                        constexpr uint32_t kHalf = kN >> 1U;
                        for (uint32_t w = tid; w < nf_step * kHalf;
                             w += kThreads) {
                            const uint32_t lf = w >> (Log2N - 1);
                            const uint32_t i0 = (w & (kHalf - 1U)) << 1U;
                            const uint32_t a0 = fb_slot<Log2N>(i0);
                            const uint32_t a1 = fb_slot<Log2N>(i0 + 1U);
                            const uint32_t bo = lf << Log2N;
                            float2* x0        = s0 + bo;
                            const float2 va0  = x0[a0];
                            const float2 vb0  = x0[a1];
                            x0[a0]            = cadd(va0, vb0);
                            x0[a1]            = csub(va0, vb0);
                            float2* x1        = s1 + bo;
                            const float2 va1  = x1[a0];
                            const float2 vb1  = x1[a1];
                            x1[a0]            = cadd(va1, vb1);
                            x1[a1]            = csub(va1, vb1);
                        }
                        __syncthreads();
                    }

                    if constexpr (kF == 1) {
#pragma unroll
                        for (uint32_t bi = 0; bi < kBins; ++bi) {
                            const uint32_t u  = tid + (bi * kThreads);
                            const uint32_t sl = fb_slot<Log2N>(
                                (__brev(u) >> (32U - Log2N)) ^ 1U);
                            const float2 y0 = s0[sl];
                            const float2 y1 = s1[sl];
                            r0[bi] += static_cast<double>((y0.x * y0.x) +
                                                          (y0.y * y0.y));
                            r1[bi] += static_cast<double>((y1.x * y1.x) +
                                                          (y1.y * y1.y));
                        }
                    } else {
                        const uint32_t lf = tid >> Log2N;
                        if (lf < nf_step) {
                            const uint32_t u = tid & (kN - 1U);
                            const uint32_t sl =
                                (lf << Log2N) +
                                fb_slot<Log2N>((__brev(u) >> (32U - Log2N)) ^
                                               1U);
                            const float2 y0 = s0[sl];
                            const float2 y1 = s1[sl];
                            r0[0] += static_cast<double>((y0.x * y0.x) +
                                                         (y0.y * y0.y));
                            r1[0] += static_cast<double>((y1.x * y1.x) +
                                                         (y1.y * y1.y));
                        }
                    }
                    __syncthreads();
                }
            }

            if constexpr (kF == 1) {
#pragma unroll
                for (uint32_t bi = 0; bi < kBins; ++bi) {
                    const uint32_t u   = tid + (bi * kThreads);
                    const uint64_t pos = (t * nchans) + (s * kN) + u;
                    if (per_pol) {
                        out[pos] = static_cast<float>(r0[bi] * inv_tscrunch);
                        out[plane + pos] =
                            static_cast<float>(r1[bi] * inv_tscrunch);
                    } else {
                        out[pos] = static_cast<float>((r0[bi] + r1[bi]) *
                                                      inv_tscrunch);
                    }
                }
            } else {
                red[tid] = r0[0];
                __syncthreads();
                double sum0 = 0.0;
                if (tid < kN) {
                    for (uint32_t lf = 0; lf < kF; ++lf) {
                        sum0 += red[(lf << Log2N) + tid];
                    }
                }
                __syncthreads();
                red[tid] = r1[0];
                __syncthreads();
                if (tid < kN) {
                    double sum1 = 0.0;
                    for (uint32_t lf = 0; lf < kF; ++lf) {
                        sum1 += red[(lf << Log2N) + tid];
                    }
                    const uint64_t pos = (t * nchans) + (s * kN) + tid;
                    if (per_pol) {
                        out[pos] = static_cast<float>(sum0 * inv_tscrunch);
                        out[plane + pos] =
                            static_cast<float>(sum1 * inv_tscrunch);
                    } else {
                        out[pos] =
                            static_cast<float>((sum0 + sum1) * inv_tscrunch);
                    }
                }
                __syncthreads();
            }
        }
    }
}

using FusedFbKernel = void (*)(const SubbandDesc*,
                               const float2*,
                               const float2*,
                               utils::BasebandDecodeParams,
                               float,
                               uint64_t,
                               uint64_t,
                               uint64_t,
                               uint64_t,
                               uint64_t,
                               uint64_t,
                               double,
                               bool,
                               float*);

template <int L, bool FastS8> FusedFbKernel fused_fb_kernel_for(int log2n) {
    if constexpr (L > kFusedFbMaxLog2) {
        static_cast<void>(log2n);
        return nullptr;
    } else {
        return log2n == L ? &fused_fb_pow2_kernel<L, FastS8>
                          : fused_fb_kernel_for<L + 1, FastS8>(log2n);
    }
}

// Fused unpack + complex windowing (Hann + half-bin shift for even n_v) +
// sideband conjugation into contiguous scratch rows (frame_idx, pol, n_v).
// 2D grid (i tiles, frame idx) eliminates per-element 64-bit divisions.
__global__ void __launch_bounds__(kBlock)
    unpack_hann_kernel(const SubbandDesc* __restrict__ desc,
                       const float2* __restrict__ win,
                       utils::BasebandDecodeParams dec,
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
    const uint64_t total_frames = ns * nt * nf;
    for (uint64_t idx = blockIdx.y; idx < total_frames; idx += gridDim.y) {
        const uint64_t lk     = idx % nf;
        const uint64_t tmp    = idx / nf;
        const uint64_t lt     = tmp % nt;
        const uint64_t ls     = tmp / nt;
        const uint64_t s      = sub_begin + ls;
        const uint64_t f      = ((t_begin + lt) * tscrunch) + k_begin + lk;
        const uint64_t f_base = f * hop;
        const SubbandDesc d   = desc[s];
        float2* dst           = scratch + (idx * 2 * n_v);
        for (uint64_t i =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             i < n_v; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            float a0 = 0.0F;
            float b0 = 0.0F;
            float a1 = 0.0F;
            float b1 = 0.0F;
            decode_sample(d, f_base + i, dec, a0, b0, a1, b1);
            const float2 w = __ldg(win + i);
            b0 *= im_sign;
            b1 *= im_sign;
            dst[i]       = {(w.x * a0) - (w.y * b0), (w.x * b0) + (w.y * a0)};
            dst[n_v + i] = {(w.x * a1) - (w.y * b1), (w.x * b1) + (w.y * a1)};
        }
    }
}

// 2D grid (u tiles, (ls, lt) rows): division-free, coalesced fftshift + detect
// + double-precision scrunch into time-major output.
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
                          double* __restrict__ frame_acc,
                          bool reset_acc,
                          bool finalize,
                          float* __restrict__ out) {
    const uint64_t half  = n_v / 2;
    const uint64_t shift = n_v - half;
    const uint64_t nrows = ns * nt;
    for (uint64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const uint64_t lt       = row % nt;
        const uint64_t ls       = row / nt;
        const uint64_t s        = sub_begin + ls;
        const uint64_t t        = t_begin + lt;
        const uint64_t base_idx = row * nf;
        const uint64_t pos_base = (t * nchans) + (s * n_v);
        for (uint64_t u =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             u < n_v; u += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const uint64_t k = (u < half) ? (u + shift) : (u - half);
            double acc0      = 0.0;
            double acc1      = 0.0;
            for (uint64_t lk = 0; lk < nf; ++lk) {
                const float2* frame = scratch + ((base_idx + lk) * 2 * n_v);
                const float2 x0     = frame[k];
                const float2 x1     = frame[n_v + k];
                acc0 += static_cast<double>((x0.x * x0.x) + (x0.y * x0.y));
                acc1 += static_cast<double>((x1.x * x1.x) + (x1.y * x1.y));
            }
            if (frame_acc != nullptr) {
                if (!reset_acc) {
                    acc0 += frame_acc[u];
                    acc1 += frame_acc[n_v + u];
                }
                if (!finalize) {
                    frame_acc[u]       = acc0;
                    frame_acc[n_v + u] = acc1;
                    continue;
                }
            }
            const uint64_t pos = pos_base + u;
            if (per_pol) {
                out[pos]         = static_cast<float>(acc0 * inv_tscrunch);
                out[plane + pos] = static_cast<float>(acc1 * inv_tscrunch);
            } else {
                out[pos] = static_cast<float>((acc0 + acc1) * inv_tscrunch);
            }
        }
    }
}

// Coalesced 2D tile reduction for few-cell / huge-nf chunks: each CTA of
// 256 threads (8 warps x 32 consecutive frequency bins) reads frame[k] with
// full 32-lane coalescing and reduces across the 8 warps in shared memory.
__global__ void __launch_bounds__(kBlock)
    detect_scrunch_wide_kernel(const float2* __restrict__ scratch,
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
                               double* __restrict__ frame_acc,
                               bool reset_acc,
                               bool finalize,
                               float* __restrict__ out) {
    constexpr unsigned kWarps = kBlock / 32U;
    __shared__ double red0[kWarps][32];
    __shared__ double red1[kWarps][32];

    const unsigned lane  = threadIdx.x & 31U;
    const unsigned warp  = threadIdx.x >> 5U;
    const uint64_t half  = n_v / 2;
    const uint64_t shift = n_v - half;
    const uint64_t nrows = ns * nt;

    for (uint64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const uint64_t lt       = row % nt;
        const uint64_t ls       = row / nt;
        const uint64_t s        = sub_begin + ls;
        const uint64_t t        = t_begin + lt;
        const uint64_t base_idx = row * nf;
        const uint64_t pos_base = (t * nchans) + (s * n_v);
        const uint64_t u  = (static_cast<uint64_t>(blockIdx.x) * 32U) + lane;
        const bool active = u < n_v;
        const uint64_t k =
            active ? ((u < half) ? (u + shift) : (u - half)) : 0U;

        double acc0 = 0.0;
        double acc1 = 0.0;
        if (active) {
            for (uint64_t lk = warp; lk < nf; lk += kWarps) {
                const float2* frame = scratch + ((base_idx + lk) * 2 * n_v);
                const float2 x0     = frame[k];
                const float2 x1     = frame[n_v + k];
                acc0 += static_cast<double>((x0.x * x0.x) + (x0.y * x0.y));
                acc1 += static_cast<double>((x1.x * x1.x) + (x1.y * x1.y));
            }
        }
        red0[warp][lane] = acc0;
        red1[warp][lane] = acc1;
        __syncthreads();

        if (warp == 0U && active) {
            double s0 = red0[0][lane];
            double s1 = red1[0][lane];
#pragma unroll
            for (unsigned w = 1U; w < kWarps; ++w) {
                s0 += red0[w][lane];
                s1 += red1[w][lane];
            }
            bool write_out = true;
            if (frame_acc != nullptr) {
                if (!reset_acc) {
                    s0 += frame_acc[u];
                    s1 += frame_acc[n_v + u];
                }
                if (!finalize) {
                    frame_acc[u]       = s0;
                    frame_acc[n_v + u] = s1;
                    write_out          = false;
                }
            }
            if (write_out) {
                const uint64_t pos = pos_base + u;
                if (per_pol) {
                    out[pos]         = static_cast<float>(s0 * inv_tscrunch);
                    out[plane + pos] = static_cast<float>(s1 * inv_tscrunch);
                } else {
                    out[pos] = static_cast<float>((s0 + s1) * inv_tscrunch);
                }
            }
        }
        __syncthreads();
    }
}

enum class ExecMode : uint8_t {
    kDirectNv1 = 0, // n_v == 1: zero scratch, direct detect + scrunch
    kFusedPow2 = 1, // pow2 n_v in [2, 1024]: zero scratch SMEM FFT + scrunch
    kCuFFT     = 2, // general / large n_v: 64 MiB chunked cuFFT
};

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
            create_fft_plans();
        }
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
        constexpr std::string_view kAdvice =
            "free device memory before constructing BasebandFilterbank";
        gpu_utils::check_free_memory("BasebandFilterbank (" DMT_GPU_NAME ")",
                                     planned.total(), before, kAdvice);
        try {
            m_deferred.materialize();
            create_fft_plans();
        } catch (const std::logic_error&) {
            throw;
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure(
                "BasebandFilterbank (" DMT_GPU_NAME ")", planned.total(),
                before, e, kAdvice);
        }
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
        gpu_utils::ScopedDeviceWork work(m_fence, stream);

        std::vector<cuda::std::span<const uint8_t>> d_groups;
        d_groups.reserve(groups.size());
        for (SizeType g = 0; g < groups.size(); ++g) {
            m_host.to_device(m_raw[g].data(), groups[g].data(),
                             groups[g].size());
            d_groups.emplace_back(m_raw[g].data(), groups[g].size());
        }

        run(d_groups, m_out.data(), stream);
        work.mark();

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
        const SizeType workspace = m_scratch.bytes() + m_fft_work.bytes() +
                                   m_frame_acc.bytes() + m_window.bytes() +
                                   m_twiddle.bytes() + m_desc.bytes();
        SizeType staging         = m_out.bytes();
        for (const auto& r : m_raw) {
            staging += r.bytes();
        }
        const SizeType output_bytes = m_geom.output_size * sizeof(float);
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
    const detail::BasebandFilterbankGeometry& m_geom;
    int m_device_id;
    // Pending device buffers of a deferred construction (declared before
    // them: a pending buffer leaves the list when it is destroyed).
    gpu_utils::PendingList m_deferred;

    ExecMode m_mode{ExecMode::kCuFFT};
    int m_fused_log2n{0};
    FusedFbKernel m_fused_kernel{nullptr};
    ChunkRegime m_regime{ChunkRegime::kSubband};
    SizeType m_chunk{1};
    SizeType m_rem{0};
    SizeType m_full_frames{0};
    SizeType m_rem_frames{0};
    std::unique_ptr<utils::CUFFTManager> m_fft_full;
    std::unique_ptr<utils::CUFFTManager> m_fft_rem;

    DevBuf<ComplexTypeGPU> m_scratch;
    DevBuf<uint8_t> m_fft_work;
    DevBuf<double> m_frame_acc; // kFrame regime: reusable (2, n_v) FP64 sums
    DevBuf<float2> m_window;
    DevBuf<float2> m_twiddle; // kFusedPow2: (n_v / 2) exp(-2 pi i k / n_v)
    std::vector<SubbandDesc> m_desc_h;
    DevBuf<SubbandDesc> m_desc;
    gpu_utils::PinnedStage<SubbandDesc> m_desc_stage;

    DevBuf<float> m_out;                // host entry point only
    std::vector<DevBuf<uint8_t>> m_raw; // host entry point only
    gpu_host::ChunkedStager m_host;
    gpu_utils::DeviceWorkFence m_fence;
    bool m_allocated{false};

    void initialise() {
        const auto nsub     = m_geom.config.nsub;
        const auto n_v      = m_geom.n_v;
        const auto nout     = m_geom.nout;
        const auto tscrunch = m_geom.tscrunch;

        const int log2n = exact_log2(n_v);
        if (n_v == 1) {
            m_mode = ExecMode::kDirectNv1;
        } else if (log2n >= kFusedFbMinLog2 && log2n <= kFusedFbMaxLog2 &&
                   (nsub * nout >= 64 || tscrunch < 256)) {
            m_mode        = ExecMode::kFusedPow2;
            m_fused_log2n = log2n;
            bool fast_s8  = true;
            for (const auto& st : m_geom.strides) {
                if (utils::classify_baseband_dec(m_geom.config.format, st) !=
                    utils::BasebandDec::kS8) {
                    fast_s8 = false;
                    break;
                }
            }
            m_fused_kernel =
                fast_s8 ? fused_fb_kernel_for<kFusedFbMinLog2, true>(log2n)
                        : fused_fb_kernel_for<kFusedFbMinLog2, false>(log2n);
            std::vector<float2> tw(n_v / 2);
            for (SizeType k = 0; k < n_v / 2; ++k) {
                const double ang = -2.0 * std::numbers::pi *
                                   static_cast<double>(k) /
                                   static_cast<double>(n_v);
                tw[k]            = {static_cast<float>(std::cos(ang)),
                                    static_cast<float>(std::sin(ang))};
            }
            m_twiddle.upload(tw);
        } else {
            m_mode                 = ExecMode::kCuFFT;
            const auto frames_used = nout * tscrunch;
            const auto frame_bytes = SizeType{2} * n_v * sizeof(ComplexTypeGPU);
            const auto max_frames =
                std::max<SizeType>(1, kScratchBytes / frame_bytes);

            SizeType full_frames = 0;
            SizeType rem_frames  = 0;
            if (frames_used <= max_frames) {
                m_regime = ChunkRegime::kSubband;
                m_chunk =
                    std::clamp<SizeType>(max_frames / frames_used, 1, nsub);
                m_rem       = nsub % m_chunk;
                full_frames = m_chunk * frames_used;
                rem_frames  = m_rem * frames_used;
            } else if (tscrunch <= max_frames) {
                m_regime = ChunkRegime::kRow;
                m_chunk  = std::clamp<SizeType>(max_frames / tscrunch, 1, nout);
                m_rem    = nout % m_chunk;
                full_frames = m_chunk * tscrunch;
                rem_frames  = m_rem * tscrunch;
            } else {
                m_regime    = ChunkRegime::kFrame;
                m_chunk     = std::min<SizeType>(max_frames, tscrunch);
                m_rem       = tscrunch % m_chunk;
                full_frames = m_chunk;
                rem_frames  = m_rem;
            }

            m_full_frames = full_frames;
            m_rem_frames  = rem_frames;
            m_scratch.reserve(full_frames * 2 * n_v);
            if (m_regime == ChunkRegime::kFrame) {
                m_frame_acc.reserve(2 * n_v);
            }
            SizeType max_ws = utils::CUFFTManager::query_workspace_bytes(
                utils::FFTKind::kC2CForward, n_v, full_frames * 2, m_device_id);
            if (rem_frames > 0) {
                max_ws =
                    std::max(max_ws, utils::CUFFTManager::query_workspace_bytes(
                                         utils::FFTKind::kC2CForward, n_v,
                                         rem_frames * 2, m_device_id));
            }
            if (max_ws > 0) {
                m_fft_work.reserve(max_ws);
            }
        }

        if (m_mode != ExecMode::kDirectNv1) {
            const auto win_h = detail::make_channel_window(n_v);
            std::vector<float2> win_gpu(n_v);
            for (SizeType i = 0; i < n_v; ++i) {
                win_gpu[i] = {win_h[i].real(), win_h[i].imag()};
            }
            m_window.upload(win_gpu);
        }

        m_desc_h.resize(nsub);
        m_desc.reserve(nsub);
        m_raw.resize(m_geom.groups.size());
    }

    void create_fft_plans() {
        if (m_mode != ExecMode::kCuFFT || m_fft_full) {
            return;
        }
        void* ws_ptr      = m_fft_work.data();
        const SizeType ws = m_fft_work.bytes();
        m_fft_full        = std::make_unique<utils::CUFFTManager>(
            utils::FFTKind::kC2CForward, m_geom.n_v, m_full_frames * 2,
            m_device_id, /*external_workspace=*/true);
        if (m_fft_full->workspace_bytes() > 0) {
            m_fft_full->set_work_area(ws_ptr, ws);
        }
        if (m_rem_frames > 0) {
            m_fft_rem = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2CForward, m_geom.n_v, m_rem_frames * 2,
                m_device_id, /*external_workspace=*/true);
            if (m_fft_rem->workspace_bytes() > 0) {
                m_fft_rem->set_work_area(ws_ptr, ws);
            }
        }
    }

    [[nodiscard]] SizeType host_staging_bytes() const noexcept {
        SizeType bytes = m_geom.output_size * sizeof(float);
        for (const SizeType b : m_geom.input_bytes) {
            bytes += b;
        }
        return bytes;
    }

    void allocate_host_staging() {
        SizeType need = 0;
        for (SizeType g = 0; g < m_raw.size(); ++g) {
            if (m_raw[g].capacity() == 0) {
                need += m_geom.input_bytes[g];
            }
        }
        if (m_out.capacity() == 0) {
            need += m_geom.output_size * sizeof(float);
        }
        if (need == 0) {
            return;
        }
        const auto before = gpu_utils::device_memory_info();
        constexpr std::string_view kAdvice =
            "pass device arrays (DeviceSpan / CuPy / PyTorch) or use a "
            "shorter block_nsamps";
        gpu_utils::check_free_memory("BasebandFilterbank (" DMT_GPU_NAME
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
            throw gpu_utils::allocation_failure(
                "BasebandFilterbank (" DMT_GPU_NAME ") host staging", need,
                before, e, kAdvice);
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
        m_desc_stage.upload(m_desc.data(), m_desc_h.data(), nsub, stream,
                            "BasebandFilterbank: descriptor upload failed");
    }

    void run_chunk(SizeType sub_begin,
                   SizeType t_begin,
                   SizeType k_begin,
                   SizeType ns,
                   SizeType nt,
                   SizeType nf,
                   double* frame_acc,
                   bool reset_acc,
                   bool finalize,
                   const utils::CUFFTManager* fft,
                   float* d_out,
                   cudaStream_t stream) {
        const auto& fmt           = m_geom.config.format;
        const auto n_v            = m_geom.n_v;
        const auto nchans         = m_geom.nchans;
        const auto plane          = m_geom.nout * nchans;
        const double inv_tscrunch = 1.0 / static_cast<double>(m_geom.tscrunch);
        const uint64_t total_frames = ns * nt * nf;

        const dim3 unpack_grid(
            std::min<unsigned>(
                fourier_gpu::blocks_for(static_cast<int64_t>(n_v), kBlock),
                65535U),
            fourier_gpu::grid_y(static_cast<int64_t>(total_frames)));
        unpack_hann_kernel<<<unpack_grid, kBlock, 0, stream>>>(
            m_desc.data(), m_window.data(), utils::make_decode_params(fmt),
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
        const uint64_t nrows       = ns * nt;
        if (total_cells < kWideCellThreshold && nf >= kWideFrameThreshold) {
            const dim3 wide_grid(
                static_cast<unsigned>((n_v + 31U) / 32U),
                fourier_gpu::grid_y(static_cast<int64_t>(nrows)));
            detect_scrunch_wide_kernel<<<wide_grid, kBlock, 0, stream>>>(
                reinterpret_cast<const float2*>(m_scratch.data()), sub_begin,
                t_begin, ns, nt, nf, n_v, nchans, plane, inv_tscrunch,
                m_geom.config.per_pol, frame_acc, reset_acc, finalize, d_out);
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: detect_scrunch_wide kernel");
        } else {
            const dim3 det_grid(
                std::min<unsigned>(
                    fourier_gpu::blocks_for(static_cast<int64_t>(n_v), kBlock),
                    65535U),
                fourier_gpu::grid_y(static_cast<int64_t>(nrows)));
            detect_scrunch_kernel<<<det_grid, kBlock, 0, stream>>>(
                reinterpret_cast<const float2*>(m_scratch.data()), sub_begin,
                t_begin, ns, nt, nf, n_v, nchans, plane, inv_tscrunch,
                m_geom.config.per_pol, frame_acc, reset_acc, finalize, d_out);
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: detect_scrunch kernel");
        }
    }

    void run(std::span<const cuda::std::span<const uint8_t>> d_groups,
             float* d_out,
             cudaStream_t stream) {
        prepare_descriptors(d_groups, stream);
        const auto& fmt           = m_geom.config.format;
        const auto nsub           = m_geom.config.nsub;
        const auto nout           = m_geom.nout;
        const auto tscrunch       = m_geom.tscrunch;
        const auto nchans         = m_geom.nchans;
        const auto plane          = nout * nchans;
        const double inv_tscrunch = 1.0 / static_cast<double>(tscrunch);

        const auto dec = utils::make_decode_params(fmt);
        if (m_mode == ExecMode::kDirectNv1) {
            if (tscrunch >= 32) {
                const dim3 grid(
                    static_cast<unsigned>(std::min<SizeType>(nout, 65535)),
                    fourier_gpu::grid_y(static_cast<int64_t>(nsub)));
                nv1_detect_scrunch_wide_kernel<<<grid, 128, 0, stream>>>(
                    m_desc.data(), dec, nsub, nout, tscrunch, plane,
                    inv_tscrunch, m_geom.config.per_pol, d_out);
            } else {
                const dim3 grid(
                    std::min<unsigned>(fourier_gpu::blocks_for(
                                           static_cast<int64_t>(nout), kBlock),
                                       65535U),
                    fourier_gpu::grid_y(static_cast<int64_t>(nsub)));
                nv1_detect_scrunch_thin_kernel<<<grid, kBlock, 0, stream>>>(
                    m_desc.data(), dec, nsub, nout, tscrunch, plane,
                    inv_tscrunch, m_geom.config.per_pol, d_out);
            }
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: nv1 detect_scrunch kernel");
            return;
        }
        if (m_mode == ExecMode::kFusedPow2) {
            const unsigned threads = (m_fused_log2n >= 10) ? 512U : 256U;
            const dim3 grid(
                static_cast<unsigned>(std::min<SizeType>(nout, 65535)),
                fourier_gpu::grid_y(static_cast<int64_t>(nsub)));
            m_fused_kernel<<<grid, threads, 0, stream>>>(
                m_desc.data(), m_window.data(), m_twiddle.data(), dec,
                fmt.lower_sideband ? -1.0F : 1.0F, nsub, nout, tscrunch,
                m_geom.hop, nchans, plane, inv_tscrunch, m_geom.config.per_pol,
                d_out);
            gpu_utils::check_last_gpu_error(
                "BasebandFilterbank: fused pow2 kernel");
            return;
        }

        if (m_regime == ChunkRegime::kSubband) {
            for (SizeType s0 = 0; s0 < nsub; s0 += m_chunk) {
                const SizeType ns = std::min(m_chunk, nsub - s0);
                const auto* fft =
                    (ns == m_chunk) ? m_fft_full.get() : m_fft_rem.get();
                run_chunk(s0, 0, 0, ns, nout, tscrunch, nullptr, true, true,
                          fft, d_out, stream);
            }
            return;
        }
        if (m_regime == ChunkRegime::kRow) {
            for (SizeType s = 0; s < nsub; ++s) {
                for (SizeType t0 = 0; t0 < nout; t0 += m_chunk) {
                    const SizeType nt = std::min(m_chunk, nout - t0);
                    const auto* fft =
                        (nt == m_chunk) ? m_fft_full.get() : m_fft_rem.get();
                    run_chunk(s, t0, 0, 1, nt, tscrunch, nullptr, true, true,
                              fft, d_out, stream);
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
                    run_chunk(s, t, k0, 1, 1, nf, m_frame_acc.data(), k0 == 0,
                              k0 + nf == tscrunch, fft, d_out, stream);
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
