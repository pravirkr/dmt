#pragma once

// Fused coherent stage of the CohFDMT GPU engine: for one coarse trial, each
// thread block takes one channel and a run of its FFT blocks and, per FFT
// block, gathers both polarisations' bins times the trial's chirp, inverse
// transforms them in shared memory, detects, normalises, trims the overlap
// and writes the delay-aligned waterfall row: one read of the spectrum and
// one write of the waterfall per trial (the cuFFT path takes three passes
// through a work buffer). Same maths and layout as the CPU engine's
// coherent_trial() (lib/cpu/cfdmt_cpu.cpp).
//
// The inverse FFT is an in-place radix-4 (+ one radix-2 stage for odd
// log2 N) decimation-in-frequency transform: natural-order input,
// bit-reversed output, twiddles exp(+2 pi i k / N) from a double-accurate
// table (the unnormalised backward transform of cuFFT/FFTW). Shared memory
// only, no warp-size assumptions (HIP-portable).

#include <cstdint>

#include "dmt/cfdmt_common.hpp"
#include "dmt/fourier_gpu.cuh"
#include "dmt/gpu_compat.cuh"

namespace dmt::cfdmt_gpu {

/// Threads per block of the fused kernel (512 for 64 KiB single-CTA-per-SM
/// lengths 4096/8192 to double warp latency hiding at zero extra SMEM).
__host__ __device__ constexpr int fused_threads(int log2n) noexcept {
    return log2n >= 12 ? 512 : 256;
}
/// FFT lengths the fused kernel is instantiated for.
inline constexpr int kFusedMinLog2 = 4;  // 16
inline constexpr int kFusedMaxLog2 = 13; // 8192
/// Points per polarisation held in shared memory per round (short
/// transforms process several FFT blocks at once).
inline constexpr int kFusedRoundPoints = 1024;

/// Single-polarisation SMEM pass for 8192-point transforms (64 KiB, fitting
/// both NVIDIA and AMD HIP LDS); 4096-point padless dual-pol also fits 64 KiB
/// while amortising chirp/twiddle loads and writing row[] once.
__host__ __device__ constexpr bool fused_single_pol(int log2n) noexcept {
    return log2n >= 13;
}

/// Padless GF(2)-linear bank swizzle for float2 shared-memory slots:
/// bijection on [0, 2^Log2N) (upper-triangular in bit positions, 0 pad bytes)
/// that eliminates 64-bit LDS/STS bank conflicts across all radix-4 stages,
/// odd radix-2 tails, and 32-aligned bit-reversed read-out.
template <int Log2N>
__host__ __device__ __forceinline__ constexpr uint32_t
fused_slot(uint32_t p) noexcept {
    if constexpr (Log2N <= 7) {
        return p ^ (5U * ((p >> 4U) & 3U));
    } else if constexpr (Log2N == 8) {
        return p ^ (5U * ((p >> 4U) & 3U)) ^ (p >> 7U);
    } else {
        return p ^ (5U * ((p >> 4U) & 3U)) ^ (p >> (Log2N - 4));
    }
}

/// FFT blocks a thread block holds at once for length 2^log2n.
__host__ __device__ constexpr int fused_round_blocks(int log2n) {
    return (1 << log2n) >= kFusedRoundPoints ? 1 : kFusedRoundPoints >> log2n;
}

/// Dynamic shared memory (bytes) of the fused kernel for length 2^log2n.
__host__ __device__ constexpr uint64_t fused_smem_bytes(int log2n) {
    const uint64_t n    = uint64_t{1} << log2n;
    const uint64_t pols = fused_single_pol(log2n) ? uint64_t{1} : uint64_t{2};
    return pols * static_cast<uint64_t>(fused_round_blocks(log2n)) * n *
           sizeof(float2);
}

struct FusedArgs {
    const float2* spec;    // (sub, ifft, pol, nbin) forward spectrum
    const float2* chirp;   // (nchans, mbin): taper / nbin x exp(i phase)
    const float2* twiddle; // (mbin / 2): exp(+2 pi i k / mbin)
    const int64_t* shifts; // (nchans) delay of this trial (tsamp)
    const float4* weights; // (nchans): w0, w1, off (cfdmt::channel_norm)
    const uint8_t* live;   // (nchans): 0 = the channel's row is zero
    float* waterfall;      // (nchans, nf)
    uint64_t nchans;
    uint64_t n_p;
    uint64_t nfft;
    uint64_t nbin;
    uint64_t novc;           // overlap per side (channel samples)
    int64_t lc;              // kept channel samples per FFT block
    int64_t a;               // FDMT window start (aligned samples)
    int64_t nf;              // FDMT window length
    int64_t msamp;           // channel samples of the block
    uint64_t blocks_per_cta; // FFT blocks per thread block (multiple of the
                             // round size)
    uint64_t ngroups;        // thread blocks per channel
    bool norm;
};

namespace detail {

__device__ __forceinline__ int64_t imin(int64_t a, int64_t b) {
    return a < b ? a : b;
}
__device__ __forceinline__ float2 cadd(float2 a, float2 b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ __forceinline__ float2 csub(float2 a, float2 b) {
    return {a.x - b.x, a.y - b.y};
}

// In-place radix-2 DIF butterfly: (a, b) -> (a + b, (a - b) w).
__device__ __forceinline__ void bfly2(float2& a, float2& b, float2 w) {
    const float2 s = cadd(a, b);
    b              = fourier_gpu::cmul(csub(a, b), w);
    a              = s;
}

} // namespace detail

/**
 * Coherent stage of one coarse trial, fused. Grid: nchans * ngroups thread
 * blocks of kFusedThreads; thread block (c, g) handles FFT blocks
 * [g * blocks_per_cta, (g + 1) * blocks_per_cta) of channel c's window and
 * (g == 0) zero-fills the window samples outside the block.
 */
template <int Log2N>
__global__ void __launch_bounds__(fused_threads(Log2N))
    fused_coherent_kernel(const FusedArgs p) {
    constexpr int kThreads    = fused_threads(Log2N);
    constexpr uint32_t kN     = 1U << Log2N;
    constexpr uint32_t kB     = fused_round_blocks(Log2N);
    constexpr uint32_t kQuart = kN >> 2U;
    constexpr bool kSinglePol = fused_single_pol(Log2N);
    extern __shared__ float2 smem[];

    const uint64_t c   = blockIdx.x / p.ngroups;
    const uint64_t g   = blockIdx.x % p.ngroups;
    const int64_t s    = p.shifts[c];
    const int64_t lo   = p.a - s; // channel sample at aligned window start
    const int64_t m_lo = lo > 0 ? lo : 0;
    // A dead channel's window is empty: its row is all zero.
    const int64_t m_hi = p.live[c] == 0          ? m_lo
                         : (lo + p.nf) < p.msamp ? (lo + p.nf)
                                                 : p.msamp;
    float* row         = p.waterfall + (c * static_cast<uint64_t>(p.nf));

    if (g == 0) {
        // Window samples outside the block are zero.
        const int64_t head = m_lo < m_hi ? m_lo - lo : p.nf;
        const int64_t tail = m_lo < m_hi ? m_hi - lo : p.nf;
        for (int64_t u = threadIdx.x; u < head; u += kThreads) {
            row[u] = 0.0F;
        }
        for (int64_t u = tail + threadIdx.x; u < p.nf; u += kThreads) {
            row[u] = 0.0F;
        }
    }
    if (m_lo >= m_hi) {
        return;
    }
    const int64_t j_first = m_lo / p.lc;
    const int64_t nblk    = ((m_hi - 1) / p.lc) - j_first + 1;
    const auto q_begin    = static_cast<int64_t>(g * p.blocks_per_cta);
    const int64_t q_end =
        detail::imin(nblk, q_begin + static_cast<int64_t>(p.blocks_per_cta));
    if (q_begin >= q_end) {
        return;
    }

    const uint64_t isub  = c / p.n_p;
    const uint64_t ichan = c % p.n_p;
    const uint64_t off   = ((ichan * kN) + (p.nbin / 2)) % p.nbin;
    const float2* chirp  = p.chirp + (c * kN);
    const float4 wt = p.norm ? p.weights[c] : float4{0.0F, 0.0F, 0.0F, 0.0F};
    const auto lc   = static_cast<uint32_t>(p.lc);
    const auto novc = static_cast<uint32_t>(p.novc);
    const uint32_t i_start = novc & ~31U;
    const uint32_t i_end   = novc + lc;

    if constexpr (kSinglePol) {
        static_assert(kB == 1);
        for (int64_t q0 = q_begin; q0 < q_end; ++q0) {
            const auto j    = static_cast<uint64_t>(j_first + q0);
            const float2* x = p.spec + (((isub * p.nfft) + j) * 2 * p.nbin);
            const int64_t m_base = (j_first + q0) * p.lc;

#pragma unroll 1
            for (int pol = 0; pol < 2; ++pol) {
                const float2* xp = x + (static_cast<uint64_t>(pol) * p.nbin);
                for (uint32_t b = threadIdx.x; b < kN; b += kThreads) {
                    uint64_t bin   = off + b;
                    bin            = bin >= p.nbin ? bin - p.nbin : bin;
                    const float2 h = __ldg(chirp + b);
                    smem[fused_slot<Log2N>(b)] =
                        fourier_gpu::cmul(__ldg(xp + bin), h);
                }
                __syncthreads();

#pragma unroll 1
                for (int sh = Log2N - 2; sh >= 0; sh -= 2) {
                    const uint32_t half = 1U << sh;
                    const uint32_t tshift =
                        static_cast<uint32_t>((Log2N - 2) - sh);
                    for (uint32_t w = threadIdx.x; w < kQuart; w += kThreads) {
                        const uint32_t grp = w >> sh;
                        const uint32_t jj  = w & (half - 1U);
                        const uint32_t i0  = (grp << (sh + 2)) + jj;
                        const uint32_t i1  = i0 + half;
                        const uint32_t i2  = i0 + (half << 1U);
                        const uint32_t i3  = i2 + half;
                        const uint32_t k1  = jj << tshift;
                        const float2 w1    = __ldg(p.twiddle + k1);
                        const float2 w2    = {-w1.y, w1.x};
                        const float2 w3    = __ldg(p.twiddle + (k1 << 1U));
                        const uint32_t a0  = fused_slot<Log2N>(i0);
                        const uint32_t a1  = fused_slot<Log2N>(i1);
                        const uint32_t a2  = fused_slot<Log2N>(i2);
                        const uint32_t a3  = fused_slot<Log2N>(i3);
                        float2 x0          = smem[a0];
                        float2 x1          = smem[a1];
                        float2 x2          = smem[a2];
                        float2 x3          = smem[a3];
                        detail::bfly2(x0, x2, w1);
                        detail::bfly2(x1, x3, w2);
                        detail::bfly2(x0, x1, w3);
                        detail::bfly2(x2, x3, w3);
                        smem[a0] = x0;
                        smem[a1] = x1;
                        smem[a2] = x2;
                        smem[a3] = x3;
                    }
                    __syncthreads();
                }
                if constexpr ((Log2N % 2) == 1) {
                    constexpr uint32_t kHalf = kN >> 1U;
                    for (uint32_t w = threadIdx.x; w < kHalf; w += kThreads) {
                        const uint32_t i0 = w << 1U;
                        const uint32_t a0 = fused_slot<Log2N>(i0);
                        const uint32_t a1 = fused_slot<Log2N>(i0 + 1U);
                        const float2 va   = smem[a0];
                        const float2 vb   = smem[a1];
                        smem[a0]          = detail::cadd(va, vb);
                        smem[a1]          = detail::csub(va, vb);
                    }
                    __syncthreads();
                }

                for (uint32_t i = i_start + threadIdx.x; i < i_end;
                     i += kThreads) {
                    if (i < novc) {
                        continue;
                    }
                    const int64_t m = m_base + static_cast<int64_t>(i - novc);
                    if (m < m_lo || m >= m_hi) {
                        continue;
                    }
                    const uint32_t slot = fused_slot<Log2N>(
                        __brev(i) >> (32U - static_cast<uint32_t>(Log2N)));
                    const float2 y        = smem[slot];
                    const float pw        = (y.x * y.x) + (y.y * y.y);
                    const int64_t out_idx = m - lo;
                    if (pol == 0) {
                        row[out_idx] = p.norm ? (pw * wt.x) : pw;
                    } else {
                        const float prev = row[out_idx];
                        row[out_idx] = p.norm ? ((prev + (pw * wt.y)) - wt.z)
                                              : (prev + pw);
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    float2* s0 = smem;             // pol 0: kB blocks of kN slots
    float2* s1 = smem + (kB * kN); // pol 1

    for (int64_t q0 = q_begin; q0 < q_end; q0 += kB) {
        const auto nb = static_cast<uint32_t>(
            detail::imin(kB, q_end - q0)); // blocks this round

        // Gather x chirp (bins of channel ichan; fftshift folded in).
        for (uint32_t idx = threadIdx.x; idx < nb * kN; idx += kThreads) {
            const uint32_t qb   = idx >> Log2N;
            const uint32_t b    = idx & (kN - 1U);
            const auto j        = static_cast<uint64_t>(j_first + q0 + qb);
            const float2* x     = p.spec + (((isub * p.nfft) + j) * 2 * p.nbin);
            uint64_t bin        = off + b;
            bin                 = bin >= p.nbin ? bin - p.nbin : bin;
            const float2 h      = __ldg(chirp + b);
            const uint32_t slot = (qb * kN) + fused_slot<Log2N>(b);
            s0[slot]            = fourier_gpu::cmul(__ldg(x + bin), h);
            s1[slot]            = fourier_gpu::cmul(__ldg(x + p.nbin + bin), h);
        }
        __syncthreads();

        // Radix-4 stages: radix-2 spans h and h / 2 fused (zero divisions).
#pragma unroll 1
        for (int sh = Log2N - 2; sh >= 0; sh -= 2) {
            const uint32_t half   = 1U << sh;
            const uint32_t tshift = static_cast<uint32_t>((Log2N - 2) - sh);
            for (uint32_t w = threadIdx.x; w < nb * kQuart; w += kThreads) {
                const uint32_t qb  = w >> (Log2N - 2);
                const uint32_t r   = w & (kQuart - 1U);
                const uint32_t grp = r >> sh;
                const uint32_t jj  = r & (half - 1U);
                const uint32_t i0  = (grp << (sh + 2)) + jj;
                const uint32_t i1  = i0 + half;
                const uint32_t i2  = i0 + (half << 1U);
                const uint32_t i3  = i2 + half;
                const uint32_t k1  = jj << tshift;
                const float2 w1    = __ldg(p.twiddle + k1);
                const float2 w2    = {-w1.y, w1.x};
                const float2 w3    = __ldg(p.twiddle + (k1 << 1U));
                const uint32_t a0  = fused_slot<Log2N>(i0);
                const uint32_t a1  = fused_slot<Log2N>(i1);
                const uint32_t a2  = fused_slot<Log2N>(i2);
                const uint32_t a3  = fused_slot<Log2N>(i3);
                const uint32_t bo  = qb * kN;

                float2* x = s0 + bo;
                float2 x0 = x[a0];
                float2 x1 = x[a1];
                float2 x2 = x[a2];
                float2 x3 = x[a3];
                detail::bfly2(x0, x2, w1);
                detail::bfly2(x1, x3, w2);
                detail::bfly2(x0, x1, w3);
                detail::bfly2(x2, x3, w3);
                x[a0] = x0;
                x[a1] = x1;
                x[a2] = x2;
                x[a3] = x3;

                x  = s1 + bo;
                x0 = x[a0];
                x1 = x[a1];
                x2 = x[a2];
                x3 = x[a3];
                detail::bfly2(x0, x2, w1);
                detail::bfly2(x1, x3, w2);
                detail::bfly2(x0, x1, w3);
                detail::bfly2(x2, x3, w3);
                x[a0] = x0;
                x[a1] = x1;
                x[a2] = x2;
                x[a3] = x3;
            }
            __syncthreads();
        }
        if constexpr ((Log2N % 2) == 1) {
            // Final radix-2 stage (span 1, unit twiddle).
            constexpr uint32_t kHalf = kN >> 1U;
            for (uint32_t w = threadIdx.x; w < nb * kHalf; w += kThreads) {
                const uint32_t qb = w >> (Log2N - 1);
                const uint32_t i0 = (w & (kHalf - 1U)) << 1U;
                const uint32_t a0 = fused_slot<Log2N>(i0);
                const uint32_t a1 = fused_slot<Log2N>(i0 + 1U);
                const uint32_t bo = qb * kN;
                float2* x0        = s0 + bo;
                const float2 va0  = x0[a0];
                const float2 vb0  = x0[a1];
                x0[a0]            = detail::cadd(va0, vb0);
                x0[a1]            = detail::csub(va0, vb0);
                float2* x1        = s1 + bo;
                const float2 va1  = x1[a0];
                const float2 vb1  = x1[a1];
                x1[a0]            = detail::cadd(va1, vb1);
                x1[a1]            = detail::csub(va1, vb1);
            }
            __syncthreads();
        }

        // Detect the kept samples [novc, novc + lc) of each block inside
        // the window; output sample i sits at slot bitrev(i) (32-aligned).
        if constexpr (kB == 1) {
            const int64_t m_base = (j_first + q0) * p.lc;
            for (uint32_t i = i_start + threadIdx.x; i < i_end; i += kThreads) {
                if (i < novc) {
                    continue;
                }
                const int64_t m = m_base + static_cast<int64_t>(i - novc);
                if (m < m_lo || m >= m_hi) {
                    continue;
                }
                const uint32_t slot = fused_slot<Log2N>(
                    __brev(i) >> (32U - static_cast<uint32_t>(Log2N)));
                const float2 y0 = s0[slot];
                const float2 y1 = s1[slot];
                const float p0  = (y0.x * y0.x) + (y0.y * y0.y);
                const float p1  = (y1.x * y1.x) + (y1.y * y1.y);
                row[m - lo] =
                    p.norm ? (((p0 * wt.x) + (p1 * wt.y)) - wt.z) : (p0 + p1);
            }
        } else {
            for (uint32_t idx = threadIdx.x; idx < nb * kN; idx += kThreads) {
                const uint32_t qb = idx >> Log2N;
                const uint32_t i  = idx & (kN - 1U);
                if (i < novc || i >= i_end) {
                    continue;
                }
                const int64_t m = ((j_first + q0 + qb) * p.lc) +
                                  static_cast<int64_t>(i - novc);
                if (m < m_lo || m >= m_hi) {
                    continue;
                }
                const uint32_t slot =
                    (qb * kN) +
                    fused_slot<Log2N>(__brev(i) >>
                                      (32U - static_cast<uint32_t>(Log2N)));
                const float2 y0 = s0[slot];
                const float2 y1 = s1[slot];
                const float p0  = (y0.x * y0.x) + (y0.y * y0.y);
                const float p1  = (y1.x * y1.x) + (y1.y * y1.y);
                row[m - lo] =
                    p.norm ? (((p0 * wt.x) + (p1 * wt.y)) - wt.z) : (p0 + p1);
            }
        }
        __syncthreads();
    }
}

namespace {

/// chirp[c, b] = taper[b] * exp(i 2 pi frac(base[c, b] + k inc[c, b] +
/// (b - mbin / 2) ramp[k, c])): the trial's exact fixed-point phases
/// (lib/dmt/cfdmt_common.hpp). 2D grid (b tiles, channels) avoids 64-bit
/// divisions and loads ramp_k[c] uniformly per channel.
__global__ void chirp_kernel(const uint64_t* __restrict__ base,
                             const uint64_t* __restrict__ inc,
                             const uint64_t* __restrict__ ramp,
                             const float* __restrict__ taper,
                             uint64_t k,
                             uint64_t nchans,
                             uint64_t mbin,
                             float2* __restrict__ chirp) {
    const uint64_t* ramp_k = ramp + (k * nchans);
    for (uint64_t c = blockIdx.y; c < nchans; c += gridDim.y) {
        const uint64_t ramp_c = ramp_k[c];
        const uint64_t row    = c * mbin;
        for (uint64_t b =
                 (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
             b < mbin; b += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
            const uint64_t idx = row + b;
            const uint64_t ph =
                cfdmt::chirp_turns(base[idx], inc[idx], ramp_c, k, b, mbin);
            const float2 e =
                fourier_gpu::phasor(static_cast<unsigned long long>(ph), 1ULL);
            const float w = taper[b];
            chirp[idx]    = {w * e.x, w * e.y};
        }
    }
}

} // namespace

} // namespace dmt::cfdmt_gpu
