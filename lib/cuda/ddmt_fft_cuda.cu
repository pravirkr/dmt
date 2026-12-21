#include "dmt/algorithms/ddmt_fft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/ddmt_fft_common.hpp"
#include "dmt/engines.hpp"
#include "dmt/fft_cuda.cuh"
#include "dmt/fourier_gpu.cuh"
#include "dmt/fourier_history.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"
#include "dmt/logging.hpp"
#include "dmt/nufft.hpp"

// DDMT-FFT on CUDA/HIP. Same streaming model, delay model, segmentation and
// NUFFT parameters as the CPU engine (ddmt_fft_common.hpp, nufft.hpp),
// including the piecewise-uniform split of the DM grid: one NUFFT per
// uniform run, brute force for the other trials. Per segment and beam:
//
//   1. kernel_fill_rows: combined (history ++ block) samples of every active
//      channel for the segment; cuFFT R2C          -> spec [nact][n_bins]
//   2a. brute force (trials outside the NUFFT runs), register blocked: a
//       thread holds kBJ bins (stride 32) x kBD trials, the spectra of a
//       channel chunk are staged in shared memory, and each (trial, channel)
//       phasor is set up once per thread (exact 0.64 fixed-point phase,
//       fourier_gpu.cuh) and rotated along its bins by a shared step:
//       ~8 FMAs per term, one sincos per kBJ terms
//   2b. NUFFT, per run: one block per bin spreads the channels onto its fine
//       grid in shared memory (fixed-point positions, the CPU's kernel
//       polynomials, channels interleaved across the band so a warp's
//       atomics rarely collide), a batched cuFFT C2C, then a tiled
//       (coalesced) deconvolution into the run's DM rows
//   3. cuFFT C2R of the DM rows (Hermitian edges zeroed), trimmed into the
//      output
//
// A uniform run whose fine grid would not fit shared memory is transformed
// as a few equal sub-runs (still NUFFT; method_used() reports the grid's
// runs, as on the CPU). The transform length follows the CPU engine's rule
// (memory depends on the arguments only). Host-memory calls stage
// through device buffers and block; device-memory calls run asynchronously
// on the given stream, ordered after the engine's previous work.

namespace dmt::algorithms {

namespace {

using fourier_gpu::blocks_for;
using fourier_gpu::cfma;
using fourier_gpu::cmul;
using fourier_gpu::DevBuf;
using fourier_gpu::fixed_turn;
using fourier_gpu::grid_y;
using fourier_gpu::kBlock;
using fourier_gpu::phase_fixed;
using fourier_gpu::phasor;
using fourier_gpu::phasor_fast;

// Brute force: bins per thread (stride 32), trials per thread, warps per
// block, channels per shared-memory chunk.
constexpr int kBJ          = 8;
constexpr int kBD          = 4;
constexpr int kBWarps      = 16;
constexpr int kBChan       = 16;
constexpr int kBBins       = 32 * kBJ;      // bins per block
constexpr int kBTrials     = kBWarps * kBD; // trials per block
constexpr int kBThreads    = 32 * kBWarps;
constexpr int kSpreadThr   = 1024;
constexpr int kStagePerThr = 2;
constexpr int kStageChans  = kSpreadThr * kStagePerThr; // 2048 ch (16 KiB SMEM)
constexpr int kStatsThr    = 256;
constexpr int kBinZero     = 0x7FFFFFFF;
constexpr int kBinNaN      = 0x7FFFFFFE;
constexpr int kBinPosInf   = 0x7FFFFFFD;
constexpr int kBinNegInf   = 0x7FFFFFFC;
// Largest NUFFT sub-run: its fine grid (~2.2 x trials complex floats) must
// also fit the spread kernel's dynamic shared memory on the device (runs are
// split further where it does not, e.g. on 64 KiB GPUs).
constexpr SizeType kMaxSubRun = 4096;
constexpr SizeType kMaxWidth  = 8;  // NUFFT kernel width bound (nufft_cpu)
constexpr int kTile           = 32; // transpose / deconvolution tile
constexpr int kTileRows       = 8;
// The CPU engine's channel-spectra cap (ddmt_fft_cpu.cpp): same segments.
constexpr SizeType kMaxSpectraBytes = SizeType{1} << 29;

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

template <int NB>
__device__ __forceinline__ float read_ddmt_sample(const void* __restrict__ src,
                                                  int64_t row,
                                                  int64_t row_len,
                                                  int64_t s) {
    if constexpr (NB == 32) {
        return static_cast<const float*>(src)[(row * row_len) + s];
    } else {
        const auto* r = static_cast<const uint8_t*>(src) + (row * row_len);
        return static_cast<float>(bit_pack_utils::read_packed_sample<NB>(
            r, static_cast<SizeType>(s)));
    }
}

// Strip of active channels [a0, a0 + nact_strip) for beam `beam`: combined
// positions [p0, p0 + n_fft) where combined = circular hist[0, hist_len) ++
// block[0, n_new). Supports float32 (NB=32) and packed 1/2/4/8/16-bit directly.
template <int NB, typename HistT>
__global__ void kernel_fill_rows(const HistT* __restrict__ hist,
                                 const void* __restrict__ block,
                                 int64_t row_len,
                                 const unsigned* __restrict__ active,
                                 float* __restrict__ rows,
                                 int64_t beam,
                                 int64_t nchans,
                                 int64_t a0,
                                 int64_t nact_strip,
                                 int64_t ctx,
                                 int64_t hist_head,
                                 int64_t hist_len,
                                 int64_t n_new,
                                 int64_t p0,
                                 int64_t n_fft) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= n_fft) {
        return;
    }
    for (int64_t a = blockIdx.y; a < nact_strip; a += gridDim.y) {
        const auto c = (beam * nchans) + active[a0 + a];
        const auto p = p0 + t;
        float v      = 0.0F;
        if (p < hist_len) {
            int64_t hi = p + hist_head;
            if (hi >= ctx) {
                hi -= ctx;
            }
            v = static_cast<float>(hist[(c * ctx) + hi]);
        } else if (p - hist_len < n_new) {
            v = read_ddmt_sample<NB>(block, c, row_len, p - hist_len);
        }
        rows[(a * n_fft) + t] = v;
    }
}

// Shared-memory 32x32 tiled transpose of one R2C strip:
// in[cnt_a][n_bins] -> out_t[n_bins][nact] at columns [a0, a0 + cnt_a).
__global__ void kernel_transpose_spec_strip(const float2* __restrict__ in,
                                            float2* __restrict__ out_t,
                                            int64_t a0,
                                            int64_t cnt_a,
                                            int64_t nact,
                                            int64_t n_bins) {
    __shared__ float2 tile[kTile][kTile + 1];
    const auto k0       = static_cast<int64_t>(blockIdx.x) * kTile;
    const auto na_tiles = static_cast<int64_t>((cnt_a + kTile - 1) / kTile);
    for (int64_t ab = blockIdx.y; ab < na_tiles; ab += gridDim.y) {
        const auto ar0 = ab * kTile;
        __syncthreads();
        for (int r = static_cast<int>(threadIdx.y); r < kTile; r += kTileRows) {
            const auto a = ar0 + r;
            const auto k = k0 + static_cast<int64_t>(threadIdx.x);
            if (a < cnt_a && k < n_bins) {
                tile[r][threadIdx.x] = in[(a * n_bins) + k];
            }
        }
        __syncthreads();
        for (int r = static_cast<int>(threadIdx.y); r < kTile; r += kTileRows) {
            const auto k = k0 + r;
            const auto a = ar0 + static_cast<int64_t>(threadIdx.x);
            if (k < n_bins && a < cnt_a) {
                out_t[(k * nact) + a0 + a] = tile[threadIdx.x][r];
            }
        }
    }
}

// Fused half-length C2C(N/2) real-FFT unpack + 32x32 mirror-pair transpose +
// deterministic per-32-channel-tile FP64 L1/DC partial reduction.
// Eliminates cuFFT's R2C postprocess_kernel, m_r2c_spec_d, and full-spectrum
// kernel_bin_stats read (leaving only a <0.1 ms reduction over n_a_tiles).
__global__ void kernel_unpack_transpose_stats(const float2* __restrict__ z_in,
                                              float2* __restrict__ out_t,
                                              double* __restrict__ part_l1,
                                              double2* __restrict__ part_dc,
                                              int64_t a0,
                                              int64_t cnt_a,
                                              int64_t nact,
                                              int64_t half_m,
                                              int64_t n_a_tiles,
                                              unsigned long long s1) {
    __shared__ float2 tile_lo[kTile][kTile + 1];
    __shared__ float2 tile_hi[kTile][kTile + 1];
    const int64_t n_pairs = (half_m / 2) + 1;
    const auto k0         = static_cast<int64_t>(blockIdx.x) * kTile;
    const auto k_in       = k0 + static_cast<int64_t>(threadIdx.x);
    const bool valid_in   = k_in < n_pairs;
    const int64_t km_in   = valid_in ? (half_m - k_in) : int64_t{0};
    const float2 wk =
        valid_in ? phasor(s1, static_cast<unsigned>(k_in)) : float2{1.0F, 0.0F};
    const auto na_tiles = static_cast<int64_t>((cnt_a + kTile - 1) / kTile);
    for (int64_t ab = blockIdx.y; ab < na_tiles; ab += gridDim.y) {
        const auto ar0 = ab * kTile;
        __syncthreads();
        for (int r = static_cast<int>(threadIdx.y); r < kTile; r += kTileRows) {
            const auto a = ar0 + r;
            if (a < cnt_a && valid_in) {
                const float2* z = z_in + (a * half_m);
                const float2 av = z[k_in];
                const float2 bz = z[k_in == 0 ? 0 : km_in];
                const float2 e{0.5F * (av.x + bz.x), 0.5F * (av.y - bz.y)};
                const float2 d{0.5F * (av.x - bz.x), 0.5F * (av.y + bz.y)};
                const float2 t          = cmul(float2{d.y, -d.x}, wk);
                tile_lo[r][threadIdx.x] = {e.x + t.x, e.y + t.y};
                tile_hi[r][threadIdx.x] = {e.x - t.x, t.y - e.y};
            }
        }
        __syncthreads();
        const auto a_local = ar0 + static_cast<int64_t>(threadIdx.x);
        const bool valid_a = a_local < cnt_a;
        const auto g_tile  = (a0 / kTile) + ab;
        for (int r = static_cast<int>(threadIdx.y); r < kTile; r += kTileRows) {
            const auto k = k0 + r;
            if (k >= n_pairs) {
                continue;
            }
            const int64_t km = half_m - k;
            const float2 v =
                valid_a ? tile_lo[threadIdx.x][r] : float2{0.0F, 0.0F};
            if (valid_a) {
                out_t[(k * nact) + a0 + a_local] = v;
            }
            if (part_l1 != nullptr) {
                if (k == 0) {
                    double dr = static_cast<double>(v.x);
                    double di = static_cast<double>(v.y);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        dr += gpu_compat::shfl_down(dr, o);
                        di += gpu_compat::shfl_down(di, o);
                    }
                    if (threadIdx.x == 0) {
                        part_dc[g_tile] = {dr, di};
                    }
                } else {
                    double l1 = fabs(static_cast<double>(v.x)) +
                                fabs(static_cast<double>(v.y));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        l1 += gpu_compat::shfl_down(l1, o);
                    }
                    if (threadIdx.x == 0) {
                        part_l1[(k * n_a_tiles) + g_tile] = l1;
                    }
                }
            }
            if (k == 0 || k < km) {
                const float2 vm =
                    valid_a ? tile_hi[threadIdx.x][r] : float2{0.0F, 0.0F};
                if (valid_a) {
                    out_t[(km * nact) + a0 + a_local] = vm;
                }
                if (part_l1 != nullptr) {
                    double l1m = fabs(static_cast<double>(vm.x)) +
                                 fabs(static_cast<double>(vm.y));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        l1m += gpu_compat::shfl_down(l1m, o);
                    }
                    if (threadIdx.x == 0) {
                        part_l1[(km * n_a_tiles) + g_tile] = l1m;
                    }
                }
            }
        }
    }
}

// Deterministic reduction of per-32-ch-tile FP64 L1/DC partials ->
// bin_exp/dc_sum.
__global__ void kernel_bin_stats_reduce(const double* __restrict__ part_l1,
                                        const double2* __restrict__ part_dc,
                                        int* __restrict__ bin_exp,
                                        double2* __restrict__ dc_sum,
                                        int64_t n_a_tiles,
                                        int64_t n_bins) {
    __shared__ double s_a[kStatsThr];
    __shared__ double s_b[kStatsThr];
    const auto k  = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (k >= n_bins) {
        return;
    }
    if (k == 0) {
        double rx = 0.0;
        double ry = 0.0;
        for (int64_t t = tid; t < n_a_tiles; t += kStatsThr) {
            const double2 v = part_dc[t];
            rx += v.x;
            ry += v.y;
        }
        s_a[tid] = rx;
        s_b[tid] = ry;
        __syncthreads();
        for (int o = kStatsThr / 2; o > 0; o >>= 1) {
            if (tid < o) {
                s_a[tid] += s_a[tid + o];
                s_b[tid] += s_b[tid + o];
            }
            __syncthreads();
        }
        if (tid == 0) {
            dc_sum[0]  = {s_a[0], s_b[0]};
            bin_exp[0] = 0;
        }
        return;
    }
    const double* __restrict__ row = part_l1 + (k * n_a_tiles);
    double part                    = 0.0;
    for (int64_t t = tid; t < n_a_tiles; t += kStatsThr) {
        part += row[t];
    }
    s_a[tid] = part;
    __syncthreads();
    for (int o = kStatsThr / 2; o > 0; o >>= 1) {
        if (tid < o) {
            s_a[tid] += s_a[tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double total = s_a[0];
        if (!isfinite(total)) {
            bin_exp[k] = isnan(total) ? kBinNaN
                                      : (total < 0.0 ? kBinNegInf : kBinPosInf);
        } else if (!(total > 0.0)) {
            bin_exp[k] = kBinZero;
        } else {
            int exp2 = 0;
            frexp(total, &exp2);
            bin_exp[k] = 42 - exp2;
        }
    }
}

// One-time per-segment bin statistics over coalesced spec_t[n_bins][nact]:
//   - k == 0: exact FP64 complex sum -> dc_sum[0]
//   - k > 0:  exact FP64 L1 norm -> power-of-two exponent e_k = 42 - exp2
//             (or kBinZero / kBinNaN / kBinPosInf / kBinNegInf) -> bin_exp[k]
__global__ void kernel_bin_stats(const float2* __restrict__ spec_t,
                                 int* __restrict__ bin_exp,
                                 double2* __restrict__ dc_sum,
                                 int nact,
                                 int64_t n_bins) {
    __shared__ double s_a[kStatsThr];
    __shared__ double s_b[kStatsThr];
    const auto k  = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (k >= n_bins) {
        return;
    }
    const float2* __restrict__ row = spec_t + (k * nact);
    if (k == 0) {
        double rx = 0.0;
        double ry = 0.0;
        for (int a = tid; a < nact; a += kStatsThr) {
            const float2 xv = row[a];
            rx += static_cast<double>(xv.x);
            ry += static_cast<double>(xv.y);
        }
        s_a[tid] = rx;
        s_b[tid] = ry;
        __syncthreads();
        for (int o = kStatsThr / 2; o > 0; o >>= 1) {
            if (tid < o) {
                s_a[tid] += s_a[tid + o];
                s_b[tid] += s_b[tid + o];
            }
            __syncthreads();
        }
        if (tid == 0) {
            dc_sum[0]  = {s_a[0], s_b[0]};
            bin_exp[0] = 0;
        }
        return;
    }
    double part = 0.0;
    for (int a = tid; a < nact; a += kStatsThr) {
        const float2 xv = row[a];
        part +=
            fabs(static_cast<double>(xv.x)) + fabs(static_cast<double>(xv.y));
    }
    s_a[tid] = part;
    __syncthreads();
    for (int o = kStatsThr / 2; o > 0; o >>= 1) {
        if (tid < o) {
            s_a[tid] += s_a[tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double total = s_a[0];
        if (!isfinite(total)) {
            bin_exp[k] = isnan(total) ? kBinNaN
                                      : (total < 0.0 ? kBinNegInf : kBinPosInf);
        } else if (!(total > 0.0)) {
            bin_exp[k] = kBinZero;
        } else {
            int exp2 = 0;
            frexp(total, &exp2);
            bin_exp[k] = 42 - exp2;
        }
    }
}

// Brute force over trials [tr_base, tr_base + ntrials) reading coalesced
// spec_t[n_bins][slab_nact] (slab starting at active channel a_off of
// total_nact) and writing local out[0..ntrials-1][n_bins].
__global__ void __launch_bounds__(kBThreads)
    kernel_brute(const float2* __restrict__ spec_t,
                 const unsigned long long* __restrict__ sfx,
                 float2* __restrict__ out,
                 int slab_nact,
                 int total_nact,
                 int a_off,
                 int tr_base,
                 int ntrials,
                 int64_t n_bins,
                 float inv_n,
                 int tile0) {
    __shared__ float2 xs[kBChan][kBBins];
    __shared__ unsigned long long ss[kBTrials][kBChan];
    __shared__ float2 st[kBTrials][kBChan];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const auto k0  = (static_cast<int64_t>(blockIdx.y) + tile0) * kBBins;
    const int tr0  = static_cast<int>(blockIdx.x) * kBTrials;
    const auto kl  = static_cast<unsigned long long>(k0 + lane);
    float2 acc[kBD][kBJ];
#pragma unroll
    for (int d = 0; d < kBD; ++d) {
#pragma unroll
        for (int j = 0; j < kBJ; ++j) {
            acc[d][j] = {0.0F, 0.0F};
        }
    }
    for (int a0 = 0; a0 < slab_nact; a0 += kBChan) {
        const int na = min(kBChan, slab_nact - a0);
        __syncthreads();
        // Coalesced along c (16 consecutive float2 = 128B per half-warp).
        for (int i = tid; i < kBChan * kBBins; i += kBThreads) {
            const int b  = i / kBChan;
            const int c  = i % kBChan;
            const auto k = k0 + b;
            xs[c][b] = (c < na && k < n_bins) ? spec_t[(k * slab_nact) + a0 + c]
                                              : float2{0.0F, 0.0F};
        }
        for (int i = tid; i < kBTrials * kBChan; i += kBThreads) {
            const int t  = i / kBChan;
            const int c  = i % kBChan;
            const int tr = tr0 + t;
            const auto sv =
                (tr < ntrials && c < na)
                    ? sfx[(static_cast<int64_t>(tr_base + tr) * total_nact) +
                          a_off + a0 + c]
                    : 0ULL;
            ss[t][c] = sv;
            st[t][c] = phasor_fast(sv, 32ULL); // step to bin + 32
        }
        __syncthreads();
        for (int c = 0; c < na; ++c) {
            float2 x[kBJ];
#pragma unroll
            for (int j = 0; j < kBJ; ++j) {
                x[j] = xs[c][lane + (32 * j)];
            }
#pragma unroll
            for (int d = 0; d < kBD; ++d) {
                const int t    = (warp * kBD) + d;
                float2 p       = phasor_fast(ss[t][c], kl);
                const float2 w = st[t][c];
#pragma unroll
                for (int j = 0; j < kBJ; ++j) {
                    acc[d][j] = cfma(acc[d][j], x[j], p);
                    if (j + 1 < kBJ) {
                        p = cmul(p, w);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int d = 0; d < kBD; ++d) {
        const int tr = tr0 + (warp * kBD) + d;
        if (tr >= ntrials) {
            continue;
        }
        float2* o = out + (static_cast<int64_t>(tr) * n_bins);
#pragma unroll
        for (int j = 0; j < kBJ; ++j) {
            const auto k = k0 + lane + (32 * j);
            if (k < n_bins) {
                o[k] = {acc[d][j].x * inv_n, acc[d][j].y * inv_n};
            }
        }
    }
}

// Indexed trim for brute-force batches: writes (or accumulates when
// `accumulate` is true) local row r into dst[row_idx[r] * dst_len + o0 + t].
__global__ void kernel_trim_indexed(const float* __restrict__ time,
                                    const unsigned* __restrict__ row_idx,
                                    float* __restrict__ dst,
                                    int64_t nrows,
                                    int64_t n_fft,
                                    int64_t dst_len,
                                    int64_t o0,
                                    int64_t cnt,
                                    int64_t skip,
                                    bool accumulate = false) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= cnt) {
        return;
    }
    for (int64_t r = blockIdx.y; r < nrows; r += gridDim.y) {
        const auto s    = skip + t;
        const auto row  = static_cast<int64_t>(row_idx[r]);
        const float val = s < n_fft ? time[(r * n_fft) + s] : 0.0F;
        float& cell     = dst[(row * dst_len) + o0 + t];
        cell            = accumulate ? (cell + val) : val;
    }
}

// 1-pass coalesced zero-FP64/zero-F2I64 NUFFT spreading over bin slab
// [k_base, k_base + kb): block kl handles global bin k = k_base + kl.
// Loads 2048-channel slabs with 100% coalescing into SMEM, then reads back
// with a bank-conflict-free 64-channel-strided bijection across lanes so
// adjacent threads spread across ~2048 channels (eliminating intra-warp atomic
// collisions) while keeping REG<=48, STACK:0, and 1024 threads/block occupancy.
template <int W, bool UseU64>
__global__ void __launch_bounds__(kSpreadThr, 1)
    kernel_nufft_spread(const float2* __restrict__ spec_t,
                        const int* __restrict__ bin_exp,
                        const double2* __restrict__ dc_sum,
                        const unsigned long long* __restrict__ xr,
                        const unsigned long long* __restrict__ sr,
                        const float* __restrict__ coef,
                        float2* __restrict__ grids,
                        int nact,
                        int64_t k_base,
                        int nf,
                        int tile_cells,
                        int64_t pair_np,
                        int64_t half_m) {
    constexpr int kNp      = W + 3; // polynomial coefficients per cell
    constexpr int kLoBit   = 14;
    constexpr float kLoF   = 16384.0F;
    constexpr float kInvLo = 1.0F / 16384.0F;
    extern __shared__ unsigned long long s_dyn[];
    __shared__ float s_coef[W * kNp];
    const auto kl   = static_cast<int64_t>(blockIdx.x);
    const int64_t k = (pair_np > 0 && kl >= pair_np)
                          ? (half_m - (k_base + kl - pair_np))
                          : (k_base + kl);
    const int tid   = static_cast<int>(threadIdx.x);
    const int nthr  = static_cast<int>(blockDim.x);
    for (int j = tid; j < W * kNp; j += nthr) {
        s_coef[j] = coef[j];
    }
    __syncthreads();
    float2* dst = grids + (kl * nf);

    if (k == 0) {
        const double2 dc = dc_sum[0];
        for (int j = tid; j < nf; j += nthr) {
            dst[j] = {0.0F, 0.0F};
        }
        __syncthreads();
        if (tid < W) {
            const float u  = (W % 2 == 0) ? -1.0F : 0.0F;
            const float* c = s_coef + (tid * kNp);
            float v        = c[kNp - 1];
#pragma unroll
            for (int q = kNp - 2; q >= 0; --q) {
                v = fmaf(v, u, c[q]);
            }
            int cc        = -(W / 2) + tid;
            cc            = cc < 0 ? cc + nf : (cc >= nf ? cc - nf : cc);
            const auto vd = static_cast<double>(v);
            dst[cc]       = {static_cast<float>(dc.x * vd),
                             static_cast<float>(dc.y * vd)};
        }
        return;
    }

    const int e_k = bin_exp[k];
    if (e_k >= kBinNegInf) {
        const float fill =
            (e_k == kBinZero)
                ? 0.0F
                : (e_k == kBinNaN ? nanf("")
                                  : (e_k == kBinPosInf ? INFINITY : -INFINITY));
        for (int j = tid; j < nf; j += nthr) {
            dst[j] = {fill, fill};
        }
        return;
    }

    const int e1                      = e_k >> 1;
    const int e2                      = e_k - e1;
    const float s1                    = ldexpf(1.0F, e1);
    const float s2                    = ldexpf(1.0F, e2);
    const float inv_s1                = ldexpf(1.0F, -e1);
    const float inv_s2                = ldexpf(1.0F, -e2);
    const auto ku                     = static_cast<unsigned long long>(k);
    const float2* __restrict__ spec_k = spec_t + (k * nact);

    for (int t0 = 0; t0 < nf; t0 += tile_cells) {
        const int tlen = min(tile_cells, nf - t0);
        if (t0 > 0) {
            __syncthreads();
        }
        for (int j = tid; j < 2 * tlen; j += nthr) {
            s_dyn[j] = 0ULL;
        }
        __syncthreads();
        auto* s_rx64 = s_dyn;
        auto* s_ry64 = s_dyn + tlen;
        auto* s_lox  = reinterpret_cast<unsigned int*>(s_dyn);
        auto* s_hix  = reinterpret_cast<int*>(s_lox + tlen);
        auto* s_loy  = reinterpret_cast<unsigned int*>(s_hix + tlen);
        auto* s_hiy  = reinterpret_cast<int*>(s_loy + tlen);
        auto* s_spec = reinterpret_cast<float2*>(s_dyn + (2 * tlen));

        if constexpr (UseU64) {
            for (int a = tid; a < nact; a += nthr) {
                const unsigned long long x = xr[a] * ku;
                const auto cell            = static_cast<int>(
                    __umul64hi(x, static_cast<unsigned long long>(nf)));
                const unsigned long long lo =
                    x * static_cast<unsigned long long>(nf);
                const float fr =
                    static_cast<float>(lo >> 40U) * 5.9604644775390625e-08F;
                int lc    = 0;
                float off = 0.0F;
                if constexpr (W % 2 == 0) {
                    const int inc = fr > 0.0F ? 1 : 0;
                    lc            = cell - (W / 2) + inc;
                    off           = static_cast<float>(inc) - fr;
                } else {
                    const int inc = fr > 0.5F ? 1 : 0;
                    lc            = cell - (W / 2) + inc;
                    off           = static_cast<float>(inc) - fr + 0.5F;
                }
                const float u   = (2.0F * off) - 1.0F;
                const float2 ph = phasor(sr[a], ku);
                const float2 xv = spec_k[a];
                const float ax  = fmaf(xv.x, ph.x, -xv.y * ph.y);
                const float ay  = fmaf(xv.x, ph.y, xv.y * ph.x);
                const float sx  = (ax * s1) * s2;
                const float sy  = (ay * s1) * s2;
#pragma unroll 1
                for (int i = 0; i < W; ++i) {
                    int cc = lc + i;
                    cc     = cc < 0 ? cc + nf : (cc >= nf ? cc - nf : cc);
                    if (cc < t0 || cc >= t0 + tlen) {
                        continue;
                    }
                    const float* c = s_coef + (i * kNp);
                    float v        = c[kNp - 1];
#pragma unroll
                    for (int q = kNp - 2; q >= 0; --q) {
                        v = fmaf(v, u, c[q]);
                    }
                    const int slot = cc - t0;
                    atomicAdd(&s_rx64[slot],
                              static_cast<unsigned long long>(
                                  static_cast<int64_t>(llrintf(sx * v))));
                    atomicAdd(&s_ry64[slot],
                              static_cast<unsigned long long>(
                                  static_cast<int64_t>(llrintf(sy * v))));
                }
            }
        } else {
            const int lane = tid & 31;
            const int warp = tid >> 5;
            for (int base = 0; base < nact; base += kStageChans) {
                const int nst = min(kStageChans, nact - base);
                if (base > 0) {
                    __syncthreads();
                }
                for (int j = tid; j < nst; j += nthr) {
                    s_spec[j] = spec_k[base + j];
                }
                __syncthreads();

                for (int p = 0; p < kStagePerThr; ++p) {
                    const int l = (lane << 6) | (((warp * 2) + p) ^ lane);
                    if (l >= nst) {
                        continue;
                    }
                    const int a                = base + l;
                    const unsigned long long x = xr[a] * ku;
                    const auto cell            = static_cast<int>(
                        __umul64hi(x, static_cast<unsigned long long>(nf)));
                    const unsigned long long lo =
                        x * static_cast<unsigned long long>(nf);
                    const float fr =
                        static_cast<float>(lo >> 40U) * 5.9604644775390625e-08F;
                    int lc    = 0;
                    float off = 0.0F;
                    if constexpr (W % 2 == 0) {
                        const int inc = fr > 0.0F ? 1 : 0;
                        lc            = cell - (W / 2) + inc;
                        off           = static_cast<float>(inc) - fr;
                    } else {
                        const int inc = fr > 0.5F ? 1 : 0;
                        lc            = cell - (W / 2) + inc;
                        off           = static_cast<float>(inc) - fr + 0.5F;
                    }
                    const float u   = (2.0F * off) - 1.0F;
                    const float2 ph = phasor(sr[a], ku);
                    const float2 xv = s_spec[l];
                    const float ax  = fmaf(xv.x, ph.x, -xv.y * ph.y);
                    const float ay  = fmaf(xv.x, ph.y, xv.y * ph.x);
                    const float sx  = (ax * s1) * s2;
                    const float sy  = (ay * s1) * s2;
#pragma unroll 1
                    for (int i = 0; i < W; ++i) {
                        int cc = lc + i;
                        cc     = cc < 0 ? cc + nf : (cc >= nf ? cc - nf : cc);
                        if (cc < t0 || cc >= t0 + tlen) {
                            continue;
                        }
                        const float* c = s_coef + (i * kNp);
                        float v        = c[kNp - 1];
#pragma unroll
                        for (int q = kNp - 2; q >= 0; --q) {
                            v = fmaf(v, u, c[q]);
                        }
                        const float zx = sx * v;
                        const float qx = floorf(zx * kInvLo);
                        const int hix  = __float2int_rn(qx);
                        const auto lox = static_cast<unsigned int>(
                            __float2int_rn(fmaf(-kLoF, qx, zx)));
                        const float zy = sy * v;
                        const float qy = floorf(zy * kInvLo);
                        const int hiy  = __float2int_rn(qy);
                        const auto loy = static_cast<unsigned int>(
                            __float2int_rn(fmaf(-kLoF, qy, zy)));
                        const int slot = cc - t0;
                        atomicAdd(&s_lox[slot], lox);
                        atomicAdd(&s_hix[slot], hix);
                        atomicAdd(&s_loy[slot], loy);
                        atomicAdd(&s_hiy[slot], hiy);
                    }
                }
            }
        }
        __syncthreads();
        for (int j = tid; j < tlen; j += nthr) {
            int64_t vx = 0;
            int64_t vy = 0;
            if constexpr (UseU64) {
                vx = static_cast<int64_t>(s_rx64[j]);
                vy = static_cast<int64_t>(s_ry64[j]);
            } else {
                vx = (static_cast<int64_t>(s_hix[j]) << kLoBit) +
                     static_cast<int64_t>(s_lox[j]);
                vy = (static_cast<int64_t>(s_hiy[j]) << kLoBit) +
                     static_cast<int64_t>(s_loy[j]);
            }
            dst[t0 + j] = {(static_cast<float>(vx) * inv_s1) * inv_s2,
                           (static_cast<float>(vy) * inv_s1) * inv_s2};
        }
    }
}

// Y[d][k_base + kl] = G_{kl}((d - half) mod nf) / Psi(d - half) / N over bin
// slab [k_base, k_base + kb), through a shared-memory tile so reads and writes
// are coalesced.
__global__ void kernel_nufft_deconv(const float2* __restrict__ grids,
                                    const float* __restrict__ inv_psi,
                                    float2* __restrict__ out,
                                    int count,
                                    int64_t k_base,
                                    int64_t kb,
                                    int64_t n_bins,
                                    int nf,
                                    int half,
                                    float inv_n) {
    __shared__ float2 tile[kTile][kTile + 1];
    const auto kl0 = static_cast<int64_t>(blockIdx.x) * kTile;
    const int nd   = (count + kTile - 1) / kTile;
    for (int db = static_cast<int>(blockIdx.y); db < nd;
         db += static_cast<int>(gridDim.y)) {
        const int d0 = db * kTile;
        __syncthreads();
        for (auto ky = static_cast<int>(threadIdx.y); ky < kTile;
             ky += kTileRows) {
            const auto kl = kl0 + ky;
            const int d   = d0 + static_cast<int>(threadIdx.x);
            if (kl < kb && d < count) {
                int m                 = d - half;
                m                     = m < 0 ? m + nf : m;
                tile[ky][threadIdx.x] = grids[(kl * nf) + m];
            }
        }
        __syncthreads();
        for (auto dy = static_cast<int>(threadIdx.y); dy < kTile;
             dy += kTileRows) {
            const int d   = d0 + dy;
            const auto kl = kl0 + static_cast<int64_t>(threadIdx.x);
            if (kl < kb && d < count) {
                const float s  = inv_psi[d] * inv_n;
                const float2 v = tile[threadIdx.x][dy];
                out[(static_cast<int64_t>(d) * n_bins) + k_base + kl] = {
                    v.x * s, v.y * s};
            }
        }
    }
}

// Fused NUFFT deconvolution + mirror-pair (k, M-k) transpose + unnormalized
// factor-2 C2R preprocess directly into out_z[count][half_m], enabling
// in-place C2CBackward(N/2) without cuFFT preprocess_kernel or hermitian_edges.
__global__ void kernel_nufft_deconv_c2r(const float2* __restrict__ grids,
                                        const float* __restrict__ inv_psi,
                                        float2* __restrict__ out_z,
                                        int count,
                                        int64_t kp0,
                                        int64_t np,
                                        int64_t half_m,
                                        int nf,
                                        int half,
                                        float inv_n,
                                        unsigned long long s1) {
    __shared__ float2 tile_lo[kTile][kTile + 1];
    __shared__ float2 tile_hi[kTile][kTile + 1];
    const auto pl0      = static_cast<int64_t>(blockIdx.x) * kTile;
    const auto pl_out   = pl0 + static_cast<int64_t>(threadIdx.x);
    const bool valid_p  = pl_out < np;
    const int64_t k_out = kp0 + pl_out;
    const int64_t km    = half_m - k_out;
    const float2 wk =
        valid_p ? phasor(s1, static_cast<unsigned>(k_out)) : float2{1.0F, 0.0F};
    const int nd = (count + kTile - 1) / kTile;
    for (int db = static_cast<int>(blockIdx.y); db < nd;
         db += static_cast<int>(gridDim.y)) {
        const int d0 = db * kTile;
        __syncthreads();
        for (auto ky = static_cast<int>(threadIdx.y); ky < kTile;
             ky += kTileRows) {
            const auto pl = pl0 + ky;
            const int d   = d0 + static_cast<int>(threadIdx.x);
            if (pl < np && d < count) {
                int m              = d - half;
                m                  = m < 0 ? m + nf : m;
                const int64_t k_in = kp0 + pl;
                const int64_t hi_slot =
                    (k_in == (half_m - k_in)) ? pl : (np + pl);
                tile_lo[ky][threadIdx.x] = grids[(pl * nf) + m];
                tile_hi[ky][threadIdx.x] = grids[(hi_slot * nf) + m];
            }
        }
        __syncthreads();
        for (auto dy = static_cast<int>(threadIdx.y); dy < kTile;
             dy += kTileRows) {
            const int d = d0 + dy;
            if (valid_p && d < count) {
                const float s    = inv_psi[d] * inv_n;
                const float2 vlo = tile_lo[threadIdx.x][dy];
                const float2 vhi = tile_hi[threadIdx.x][dy];
                float2 xk{vlo.x * s, vlo.y * s};
                float2 xm{vhi.x * s, vhi.y * s};
                if (k_out == 0) {
                    xk.y = 0.0F;
                    xm.y = 0.0F;
                }
                const float2 E{xk.x + xm.x, xk.y - xm.y};
                const float2 D{xk.x - xm.x, xk.y + xm.y};
                const float2 O = cmul(float2{wk.x, -wk.y}, D);
                float2* row    = out_z + (static_cast<int64_t>(d) * half_m);
                row[k_out]     = {E.x - O.y, E.y + O.x};
                if (k_out > 0 && k_out < km) {
                    row[km] = {E.x + O.y, O.x - E.y};
                }
            }
        }
    }
}

// In-place circular-ring history update: writes `count = min(n_new, ctx)`
// newest samples from `block[src_off .. src_off + count)` into circular slots
// `(write_start + i) % ctx` of `hist`. Supports float32 (NB=32) and packed
// 1/2/4/8/16-bit directly. Killed channels write zero.
template <int NB, typename HistT>
__global__ void kernel_update_history_ring(const void* __restrict__ block,
                                           int64_t row_len,
                                           const uint8_t* __restrict__ kill,
                                           HistT* __restrict__ hist,
                                           int64_t rows,
                                           int64_t nchans,
                                           int64_t ctx,
                                           int64_t write_start,
                                           int64_t src_off,
                                           int64_t count) {
    const auto i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    int64_t dst = write_start + i;
    if (dst >= ctx) {
        dst -= ctx;
    }
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const bool killed = kill != nullptr && kill[r % nchans] == 0;
        hist[(r * ctx) + dst] =
            killed ? HistT{0}
                   : static_cast<HistT>(
                         read_ddmt_sample<NB>(block, r, row_len, src_off + i));
    }
}

// One NUFFT (sub-)run on the device.
struct GpuRun {
    ddmt_fft::UniformRun run;
    const nufft::Type1Plan* plan{nullptr};
    DevBuf<float> inv_psi;
    DevBuf<float> coef; // [w][w + 3] kernel monomials
};

// Per transform length: strip-mined FFT plans (sharing one engine-wide cuFFT
// work area) and the length-dependent phase tables.
struct GpuGeometry {
    bool initialized{false};
    SizeType n_fft{};
    SizeType n_bins{};
    SizeType ch_slab{};
    SizeType strip_elems{utils::kTargetFFTStripElems};
    utils::BatchedCUFFT r2c;      // padded-strip R2C (odd N fallback)
    utils::BatchedCUFFT half;     // even N: in-place C2CForward(N/2)
    utils::BatchedCUFFT half_inv; // even N NUFFT: in-place C2CBackward(N/2)
    utils::BatchedCUFFT c2r; // padded-strip C2R (odd N / brute / tiny b_nu)
    unsigned long long s1{}; // phase_fixed(1, N)
    // One strip-mined batched C2C over the n_bins fine grids per distinct nf.
    std::map<SizeType, utils::BatchedCUFFT> nu;
    std::vector<DevBuf<unsigned long long>> xr; // per run: [nact]
    std::vector<DevBuf<unsigned long long>> sr; // per run: [nact]
    DevBuf<unsigned long long> brute;           // [brute trial][nact]
    SizeType max_fft_work{};

    void bind_work(void* ptr, SizeType bytes) const {
        if (bytes == 0 || ptr == nullptr) {
            return;
        }
        r2c.set_work_area(ptr, bytes);
        half.set_work_area(ptr, bytes);
        half_inv.set_work_area(ptr, bytes);
        c2r.set_work_area(ptr, bytes);
        for (const auto& [nf, p] : nu) {
            p.set_work_area(ptr, bytes);
        }
    }
    [[nodiscard]] SizeType table_bytes() const noexcept {
        SizeType b = brute.bytes();
        for (SizeType i = 0; i < xr.size(); ++i) {
            b += xr[i].bytes() + sr[i].bytes();
        }
        return b;
    }
};

class DDMTFFTCudaEngine final : public detail::DDMTFFTEngine {
public:
    DDMTFFTCudaEngine(const plans::DDMTPlan& plan,
                      const detail::DDMTFFTEngineConfig& cfg)
        : m_plan(plan),
          m_device_id(cfg.exec.device),
          m_nbeams(cfg.nbeams),
          m_opts(cfg.options),
          m_model(plan, cfg.options.guard, cfg.options.method),
          m_nchans(plan.get_nchans()),
          m_ndm(m_model.dm.size()),
          m_nact(m_model.active.size()),
          m_ctx(m_model.context()),
          m_host(cfg.exec.device) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_hist_hash = detail::ddmt_fft_history_hash(
            m_plan, m_nbeams, m_model.guard, m_model.offset, m_model.max_delay,
            m_ctx);
        // Estimate-only: every buffer is sized, none allocated.
        const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                               : nullptr);
        setup_methods();
        m_seg_n                   = segment_cap(cfg.max_segment);
        const SizeType hist_elems = m_nbeams * m_nchans * m_ctx;
        const SizeType hist_elem_sz =
            m_plan.get_nbits() <= 8
                ? sizeof(uint8_t)
                : (m_plan.get_nbits() == 16 ? sizeof(uint16_t) : sizeof(float));
        const SizeType base_bytes =
            (hist_elems * hist_elem_sz) +
            (m_model.active.size() * sizeof(unsigned)) +
            (m_plan.get_container().kill_mask.empty() ? 0 : m_nchans) +
            memory_usage().plan;
        if (m_opts.max_memory_bytes > 0 &&
            base_bytes > m_opts.max_memory_bytes) {
            throw MemoryBudgetError(
                fmt::format("DDMTFFT (" DMT_GPU_NAME
                            "): base plan + history needs {:.2f} GiB, over "
                            "max_memory_bytes ({:.2f} GiB)",
                            static_cast<double>(base_bytes) / 1073741824.0,
                            static_cast<double>(m_opts.max_memory_bytes) /
                                1073741824.0),
                base_bytes, m_opts.max_memory_bytes);
        }
        if (!cfg.defer_allocation) {
            const auto before = gpu_utils::device_memory_info();
            gpu_utils::check_free_memory("DDMTFFT (" DMT_GPU_NAME ")",
                                         base_bytes, before,
                                         gpu_utils::kAdviceBudget);
        }
        if (m_plan.get_nbits() <= 8) {
            m_hist_u8.reserve_zeroed(hist_elems);
        } else if (m_plan.get_nbits() == 16) {
            m_hist_u16.reserve_zeroed(hist_elems);
        } else {
            m_hist.reserve_zeroed(hist_elems);
        }
        m_hist_head = 0;
        m_hist_len  = m_model.guard;
        std::vector<unsigned> act(m_model.active.begin(), m_model.active.end());
        m_active_d.upload(act);
        if (!m_plan.get_container().kill_mask.empty()) {
            m_kill_d.upload(std::span<const uint8_t>(
                m_plan.get_container().kill_mask.data(), m_nchans));
        }
        logging::debug("DDMTFFT gpu: {} ({} NUFFT run(s) on the device, {} "
                       "brute trials) ndm={} active chans={} max_tau={:.2f} "
                       "guard={} segment={}",
                       method_used(), m_runs.size(), m_brute_rows.size(), m_ndm,
                       m_nact, m_model.max_tau, m_model.guard, m_seg_n);
    }

    ~DDMTFFTCudaEngine() override {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_device_work.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
    }
    DDMTFFTCudaEngine(const DDMTFFTCudaEngine&)            = delete;
    DDMTFFTCudaEngine& operator=(const DDMTFFTCudaEngine&) = delete;
    DDMTFFTCudaEngine(DDMTFFTCudaEngine&&)                 = delete;
    DDMTFFTCudaEngine& operator=(DDMTFFTCudaEngine&&)      = delete;

    [[nodiscard]] SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept override {
        const auto total = m_hist_len + input_nsamps;
        return total > m_ctx ? total - m_ctx : 0;
    }
    // The zeroing of the look-behind happens on the next call's stream.
    void reset_history() noexcept override {
        m_hist_head = 0;
        m_hist_len  = m_model.guard;
        m_hist_zero = true;
    }
    [[nodiscard]] SizeType history_state_size() const noexcept override {
        return m_ctx == 0 ? 0
                          : detail::kFourierHistHeaderFloats +
                                (m_nbeams * m_nchans * m_ctx);
    }
    [[nodiscard]] SizeType max_delay() const noexcept override {
        return m_model.max_delay;
    }
    [[nodiscard]] std::string_view method_used() const noexcept override {
        return detail::ddmt_fft_method_used(m_nruns_model, m_brute_rows.size());
    }
    [[nodiscard]] std::string selected_path() const override {
        if (m_last_ch_slab > 0 && m_last_ch_slab < m_nact) {
            return fmt::format("{} (seg_cap={}, ch_slab={})", method_used(),
                               m_seg_n, m_last_ch_slab);
        }
        return fmt::format("{} (seg_cap={})", method_used(), m_seg_n);
    }
    [[nodiscard]] const std::vector<double>&
    dm_grid_final() const noexcept override {
        return m_model.dm;
    }

    [[nodiscard]] DDMTFFTMemoryUsage memory_usage() const noexcept override {
        SizeType plan =
            m_active_d.bytes() + m_brute_rows_d.bytes() + m_kill_d.bytes();
        for (const auto& r : m_runs) {
            plan += r->inv_psi.bytes() + r->coef.bytes();
        }
        SizeType transform = m_rows_d.bytes() + m_r2c_spec_d.bytes() +
                             m_spec_d.bytes() + m_out_spec_d.bytes() +
                             m_grids_d.bytes() + m_bin_exp_d.bytes() +
                             m_dc_sum_d.bytes() + m_stat_l1_d.bytes() +
                             m_stat_dc_d.bytes() + m_cufft_work.bytes();
        for (const auto& [n, g] : m_geos) {
            transform += g.table_bytes();
        }
        return {.plan = plan,
                .history =
                    m_hist.bytes() + m_hist_u8.bytes() + m_hist_u16.bytes(),
                .transform = transform,
                .workspace = 0,
                .staging   = m_in_d.bytes() + m_packed_d.bytes() +
                             m_unpacked_d.bytes() + m_out_d.bytes(),
                .pinned    = m_host.pinned_bytes()};
    }

    [[nodiscard]] DDMTFFTMemoryEstimate estimate(SizeType nsamps) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const gpu_utils::DeferScope defer(&m_deferred);
        // A cold stream (reset_history()) of calls of nsamps samples, until
        // and including its first warm call: later calls repeat that one.
        // Its calls are at history lengths guard + i * nsamps (capped at
        // the context); those that output nothing prepare the same
        // transforms, so one stands for all: at most three distinct calls.
        const SizeType guard = m_model.guard;
        if (nsamps == 0) {
            prepare_call(guard, 0);
        } else {
            const SizeType silent = (m_ctx - guard) / nsamps;
            if (silent > 0) {
                prepare_call(guard, nsamps); // the calls with no output
            }
            const SizeType first = guard + (silent * nsamps); // first output
            prepare_call(first, nsamps);
            if (first < m_ctx) {
                prepare_call(m_ctx, nsamps); // the first warm call
            }
        }
        // Staging of the warm calls (one beam at a time).
        const auto rows = m_nchans;
        const auto out  = m_ndm * nsamps * sizeof(float);
        DDMTFFTMemoryEstimate e{};
        e.usage            = memory_usage();
        e.max_memory_bytes = m_opts.max_memory_bytes;
        e.selected_path    = selected_path();
        e.host_pinned      = detail::host_staging_pinned_bytes(out);
        if (m_plan.get_nbits() == 32) {
            e.host_staging = (rows * nsamps * sizeof(float)) + out;
        } else {
            const auto unpacked = rows * nsamps * sizeof(float);
            const auto cm_beam  = m_nchans * bit_pack_utils::packed_row_bytes(
                                                 nsamps, m_plan.get_nbits());
            const auto tm_beam  = nsamps * bit_pack_utils::packed_row_bytes(
                                               m_nchans, m_plan.get_nbits());
            // Channel-major packed is unpacked on the fly inside fill/history;
            // time-major packed stages one beam's unpacked float block.
            e.host_staging       = cm_beam + out;
            e.time_major_staging = tm_beam + unpacked + out;
            e.device_staging     = 0;
        }
        return e;
    }

    // ---- history ----

    void save_history(std::span<float> out) const override {
        check_size(out.size(), history_state_size(), "save_history");
        if (out.empty()) {
            return;
        }
        detail::write_fourier_history_header(
            out.first(detail::kFourierHistHeaderFloats),
            detail::kDDMTFFTHistMagic, m_hist_hash, m_hist_len);
        auto payload = out.subspan(detail::kFourierHistHeaderFloats);
        if (m_hist_zero) {
            std::ranges::fill(payload, 0.0F);
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        if (m_hist_u8.bytes() > 0) {
            std::vector<uint8_t> tmp(payload.size());
            gpu_utils::check_gpu_call(cudaMemcpy(tmp.data(), m_hist_u8.data(),
                                                 tmp.size(),
                                                 cudaMemcpyDeviceToHost),
                                      "DDMTFFT::save_history");
            for (SizeType i = 0; i < tmp.size(); ++i) {
                payload[i] = static_cast<float>(tmp[i]);
            }
        } else if (m_hist_u16.bytes() > 0) {
            std::vector<uint16_t> tmp(payload.size());
            gpu_utils::check_gpu_call(cudaMemcpy(tmp.data(), m_hist_u16.data(),
                                                 tmp.size() * sizeof(uint16_t),
                                                 cudaMemcpyDeviceToHost),
                                      "DDMTFFT::save_history");
            for (SizeType i = 0; i < tmp.size(); ++i) {
                payload[i] = static_cast<float>(tmp[i]);
            }
        } else {
            gpu_utils::check_gpu_call(cudaMemcpy(payload.data(), hist(),
                                                 payload.size_bytes(),
                                                 cudaMemcpyDeviceToHost),
                                      "DDMTFFT::save_history");
        }
        const auto& kill     = m_plan.get_container().kill_mask;
        const SizeType nrows = m_nbeams * m_nchans;
        for (SizeType r = 0; r < nrows; ++r) {
            float* rp = payload.data() + (r * m_ctx);
            if (!kill.empty() && kill[r % m_nchans] == 0) {
                std::fill_n(rp, m_ctx, 0.0F);
            } else {
                if (m_hist_head != 0) {
                    std::rotate(rp, rp + m_hist_head, rp + m_ctx);
                }
                if (m_hist_len < m_ctx) {
                    std::fill(rp + m_hist_len, rp + m_ctx, 0.0F);
                }
            }
        }
    }
    void load_history(std::span<const float> in) override {
        check_size(in.size(), history_state_size(), "load_history");
        if (in.empty()) {
            m_hist_head = 0;
            m_hist_len  = 0;
            m_hist_zero = false;
            return;
        }
        const auto loaded_len =
            static_cast<SizeType>(detail::check_fourier_history_header(
                in.first(detail::kFourierHistHeaderFloats),
                detail::kDDMTFFTHistMagic, m_hist_hash, m_ctx, true,
                "DDMTFFT"));
        if (loaded_len < m_model.guard) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::load_history: history length {} is less than guard "
                "{}",
                loaded_len, m_model.guard));
        }
        const auto payload = in.subspan(detail::kFourierHistHeaderFloats);
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        if (m_hist_u8.bytes() > 0) {
            std::vector<uint8_t> tmp(payload.size());
            for (SizeType i = 0; i < payload.size(); ++i) {
                tmp[i] = static_cast<uint8_t>(payload[i]);
            }
            gpu_utils::check_gpu_call(cudaMemcpy(m_hist_u8.data(), tmp.data(),
                                                 tmp.size(),
                                                 cudaMemcpyHostToDevice),
                                      "DDMTFFT::load_history");
        } else if (m_hist_u16.bytes() > 0) {
            std::vector<uint16_t> tmp(payload.size());
            for (SizeType i = 0; i < payload.size(); ++i) {
                tmp[i] = static_cast<uint16_t>(payload[i]);
            }
            gpu_utils::check_gpu_call(cudaMemcpy(m_hist_u16.data(), tmp.data(),
                                                 tmp.size() * sizeof(uint16_t),
                                                 cudaMemcpyHostToDevice),
                                      "DDMTFFT::load_history");
        } else {
            gpu_utils::check_gpu_call(cudaMemcpy(hist(), payload.data(),
                                                 payload.size_bytes(),
                                                 cudaMemcpyHostToDevice),
                                      "DDMTFFT::load_history");
        }
        m_hist_head = 0;
        m_hist_len  = loaded_len;
        m_hist_zero = false;
    }
    // Device analogues run on the given stream after the engine's previous
    // work; later calls are ordered after them.
    void save_history(DeviceSpan<float> out, Stream stream) const override {
        check_size(out.size(), history_state_size(), "save_history");
        if (out.empty()) {
            return;
        }
        std::array<float, detail::kFourierHistHeaderFloats> hdr{};
        detail::write_fourier_history_header(hdr, detail::kDDMTFFTHistMagic,
                                             m_hist_hash, m_hist_len);
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto st = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, st);
        gpu_utils::check_gpu_call(cudaMemcpyAsync(out.data(), hdr.data(),
                                                  sizeof(hdr),
                                                  cudaMemcpyHostToDevice, st),
                                  "DDMTFFT::save_history (device header)");
        const SizeType payload = out.size() - detail::kFourierHistHeaderFloats;
        if (payload > 0) {
            if (m_hist_zero) {
                gpu_utils::check_gpu_call(
                    cudaMemsetAsync(out.data() +
                                        detail::kFourierHistHeaderFloats,
                                    0, payload * sizeof(float), st),
                    "DDMTFFT::save_history (device zero)");
            } else {
                const auto nrows = static_cast<int64_t>(m_nbeams * m_nchans);
                const dim3 grid(blocks_for(static_cast<int64_t>(m_ctx)),
                                grid_y(nrows));
                const uint8_t* kp =
                    m_kill_d.capacity() > 0 ? m_kill_d.data() : nullptr;
                float* dst_p = out.data() + detail::kFourierHistHeaderFloats;
                if (m_hist_u8.bytes() > 0) {
                    fourier_gpu::kernel_unwrap_history<uint8_t>
                        <<<grid, kBlock, 0, st>>>(
                            m_hist_u8.data(), kp, dst_p, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(m_hist_head),
                            static_cast<int64_t>(m_hist_len));
                } else if (m_hist_u16.bytes() > 0) {
                    fourier_gpu::kernel_unwrap_history<uint16_t>
                        <<<grid, kBlock, 0, st>>>(
                            m_hist_u16.data(), kp, dst_p, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(m_hist_head),
                            static_cast<int64_t>(m_hist_len));
                } else {
                    fourier_gpu::kernel_unwrap_history<float>
                        <<<grid, kBlock, 0, st>>>(
                            hist(), kp, dst_p, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(m_hist_head),
                            static_cast<int64_t>(m_hist_len));
                }
            }
        }
        work.mark();
    }
    void load_history(DeviceSpan<const float> in, Stream stream) override {
        check_size(in.size(), history_state_size(), "load_history");
        if (in.empty()) {
            m_hist_head = 0;
            m_hist_len  = 0;
            m_hist_zero = false;
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto st = to_cuda(stream);
        std::array<float, detail::kFourierHistHeaderFloats> hdr{};
        gpu_utils::check_gpu_call(cudaMemcpyAsync(hdr.data(), in.data(),
                                                  sizeof(hdr),
                                                  cudaMemcpyDeviceToHost, st),
                                  "DDMTFFT::load_history (device header)");
        gpu_utils::check_gpu_call(cudaStreamSynchronize(st),
                                  "DDMTFFT::load_history sync");
        const auto loaded_len =
            static_cast<SizeType>(detail::check_fourier_history_header(
                hdr, detail::kDDMTFFTHistMagic, m_hist_hash, m_ctx, true,
                "DDMTFFT"));
        if (loaded_len < m_model.guard) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::load_history: history length {} is less than guard "
                "{}",
                loaded_len, m_model.guard));
        }
        const SizeType payload = in.size() - detail::kFourierHistHeaderFloats;
        gpu_utils::ScopedDeviceWork work(m_device_work, st);
        if (payload > 0) {
            const float* src_p = in.data() + detail::kFourierHistHeaderFloats;
            if (m_hist_u8.bytes() > 0) {
                const dim3 pgrid(blocks_for(static_cast<int64_t>(payload)));
                fourier_gpu::kernel_pack_history<uint8_t>
                    <<<pgrid, kBlock, 0, st>>>(src_p, m_hist_u8.data(),
                                               static_cast<int64_t>(payload));
            } else if (m_hist_u16.bytes() > 0) {
                const dim3 pgrid(blocks_for(static_cast<int64_t>(payload)));
                fourier_gpu::kernel_pack_history<uint16_t>
                    <<<pgrid, kBlock, 0, st>>>(src_p, m_hist_u16.data(),
                                               static_cast<int64_t>(payload));
            } else {
                gpu_utils::check_gpu_call(
                    cudaMemcpyAsync(hist(), src_p, payload * sizeof(float),
                                    cudaMemcpyDeviceToDevice, st),
                    "DDMTFFT::load_history (device)");
            }
        }
        work.mark();
        m_hist_head = 0;
        m_hist_len  = loaded_len;
        m_hist_zero = false;
    }

    // ---- execute: host memory ----

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        check_float("execute(float)");
        const auto nsamps = rows_nsamps(waterfall.size());
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const SizeType beam_in  = m_nchans * nsamps;
        const auto n_out        = get_output_nsamps(nsamps);
        const SizeType beam_out = m_ndm * n_out;
        reserve_synced(m_in_d, beam_in, "host input staging");
        reserve_synced(m_out_d, beam_out, "host output staging");
        const auto st   = host_begin();
        const auto call = begin_core(nsamps, st);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            if (beam_in > 0) {
                m_host.to_device(m_in_d.data(),
                                 waterfall.data() + (b * beam_in),
                                 beam_in * sizeof(float));
            }
            core_beam(call, b, m_in_d.data(), nsamps, 32, nsamps,
                      m_out_d.data(), st);
            if (beam_out > 0) {
                const gpu_host::ChunkedStager::Segment seg{
                    dmt.data() + (b * beam_out), m_out_d.data(),
                    beam_out * sizeof(float)};
                m_host.to_host(std::span(&seg, 1));
            }
        }
        advance_history_meta(nsamps);
        gpu_utils::check_last_gpu_error("DDMTFFT (" DMT_GPU_NAME ") kernels");
    }

    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<float> dmt) override {
        check_packed("execute(packed)");
        const auto nbits     = m_plan.get_nbits();
        const auto rows      = m_nbeams * m_nchans;
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        check_size(waterfall_packed.size(), rows * row_bytes,
                   "execute (packed input)");
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        host_packed(waterfall_packed, row_bytes, nsamps, false, dmt);
    }

    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<float> dmt) override {
        check_packed("execute_time_major");
        const auto nbits = m_plan.get_nbits();
        const auto samp_bytes =
            bit_pack_utils::packed_row_bytes(m_nchans, nbits);
        check_size(filterbank_packed.size(), m_nbeams * nsamps * samp_bytes,
                   "execute_time_major (input)");
        check_size(dmt.size(), out_size(nsamps), "execute_time_major (output)");
        host_packed(filterbank_packed, samp_bytes, nsamps, true, dmt);
    }

    // ---- execute: device memory ----

    void execute(DeviceSpan<const float> waterfall,
                 DeviceSpan<float> dmt,
                 Stream stream) override {
        check_float("execute(device float)");
        const auto nsamps = rows_nsamps(waterfall.size());
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto st = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, st);
        core(waterfall.data(), nsamps, 32, nsamps, dmt.data(), st);
        work.mark();
    }

    void execute(DeviceSpan<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 DeviceSpan<float> dmt,
                 Stream stream) override {
        check_packed("execute(device packed)");
        const auto nbits     = m_plan.get_nbits();
        const auto rows      = m_nbeams * m_nchans;
        const auto row_bytes = bit_pack_utils::packed_row_bytes(nsamps, nbits);
        check_size(waterfall_packed.size(), rows * row_bytes,
                   "execute (packed input)");
        check_size(dmt.size(), out_size(nsamps), "execute (output)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto st = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, st);
        core(waterfall_packed.data(), row_bytes, nbits, nsamps, dmt.data(), st);
        work.mark();
    }

    void execute_time_major(DeviceSpan<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            DeviceSpan<float> dmt,
                            Stream stream) override {
        check_packed("execute_time_major(device packed)");
        const auto nbits = m_plan.get_nbits();
        const auto samp_bytes =
            bit_pack_utils::packed_row_bytes(m_nchans, nbits);
        check_size(filterbank_packed.size(), m_nbeams * nsamps * samp_bytes,
                   "execute_time_major (input)");
        check_size(dmt.size(), out_size(nsamps), "execute_time_major (output)");
        const gpu_utils::ScopedDevice dev(m_device_id);
        reserve_synced(m_unpacked_d, m_nchans * nsamps,
                       "time-major unpack staging");
        const auto st = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, st);
        const auto call         = begin_core(nsamps, st);
        const SizeType beam_in  = nsamps * samp_bytes;
        const SizeType beam_out = m_ndm * call.n_out;
        for (SizeType b = 0; b < m_nbeams; ++b) {
            if (nsamps > 0) {
                fourier_gpu::unpack_time_major(
                    filterbank_packed.data() + (b * beam_in),
                    m_unpacked_d.data(), nbits, 1, m_nchans, nsamps, st);
            }
            core_beam(call, b, m_unpacked_d.data(), nsamps, 32, nsamps,
                      dmt.data() + (b * beam_out), st);
        }
        advance_history_meta(nsamps);
        gpu_utils::check_last_gpu_error("DDMTFFT (" DMT_GPU_NAME ") kernels");
        work.mark();
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        const SizeType nbits = m_plan.get_nbits();
        const SizeType elem  = nbits <= 8    ? sizeof(uint8_t)
                               : nbits == 16 ? sizeof(uint16_t)
                                             : sizeof(float);
        return m_nchans * m_ctx * elem;
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override {
        detail::BeamScalars sc{};
        sc.words[0] = 0;
        sc.words[1] = static_cast<uint64_t>(m_model.guard);
        return sc;
    }
    [[nodiscard]] uint64_t beam_state_layout_hash() const noexcept override {
        return m_hist_hash;
    }
    [[nodiscard]] Stream beam_host_stream() noexcept override {
        return Stream{m_host.stream()};
    }
    void import_beam_state(const void* src,
                           const detail::BeamScalars& sc,
                           Stream s_in) override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            const gpu_utils::ScopedDevice dev(m_device_id);
            const auto st = to_cuda(s_in);
            void* dst_h   = m_hist_u8.bytes() > 0
                                ? static_cast<void*>(m_hist_u8.data())
                                : (m_hist_u16.bytes() > 0
                                       ? static_cast<void*>(m_hist_u16.data())
                                       : static_cast<void*>(hist()));
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                dst_h, src, bytes, cudaMemcpyDeviceToDevice, st));
        }
        m_hist_head = static_cast<SizeType>(sc.words[0]);
        m_hist_len  = static_cast<SizeType>(sc.words[1]);
        m_hist_zero = false;
    }
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream s_in) const override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            const gpu_utils::ScopedDevice dev(m_device_id);
            const auto st = to_cuda(s_in);
            if (m_hist_zero) {
                gpu_utils::check_gpu_call(cudaMemsetAsync(dst, 0, bytes, st));
            } else {
                const void* src_h =
                    m_hist_u8.bytes() > 0
                        ? static_cast<const void*>(m_hist_u8.data())
                        : (m_hist_u16.bytes() > 0
                               ? static_cast<const void*>(m_hist_u16.data())
                               : static_cast<const void*>(hist()));
                gpu_utils::check_gpu_call(cudaMemcpyAsync(
                    dst, src_h, bytes, cudaMemcpyDeviceToDevice, st));
            }
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_hist_head);
        sc.words[1] = static_cast<uint64_t>(m_hist_len);
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return detail::kGPUBackend;
    }

private:
    const plans::DDMTPlan& m_plan; // owned by the DDMTFFT facade
    int m_device_id;
    SizeType m_nbeams;
    DDMTFFTOptions m_opts;
    ddmt_fft::DelayModel m_model;
    SizeType m_nchans;
    SizeType m_ndm;
    SizeType m_nact;
    SizeType m_ctx;
    SizeType m_seg_n{};
    SizeType m_hist_len{0};
    uint64_t m_hist_hash{0};
    bool m_hist_zero{false}; // history must be zeroed before next use
    mutable gpu_utils::DeviceWorkFence m_device_work;
    gpu_host::ChunkedStager m_host;

    // Estimate-only engines: the buffers sized, not allocated (declared
    // before every device buffer, which deregisters from it).
    gpu_utils::PendingList m_deferred;
    bool m_spread_smem_set{false};
    // Methods: NUFFT sub-runs (plans per distinct length) and the trials
    // left to brute force (their output rows and exact delays).
    std::map<SizeType, std::unique_ptr<nufft::Type1Plan>> m_plans;
    std::vector<std::unique_ptr<GpuRun>> m_runs;
    SizeType m_nruns_model{0}; // the grid's runs that use the NUFFT
    std::vector<unsigned> m_brute_rows;
    SizeType m_nf_max{0};
    SizeType m_out_rows{0}; // max DM rows materialized in m_out_spec_d at once
    SizeType m_brute_batch{0};
    SizeType m_last_ch_slab{0};
    int m_width{0};
    DevBuf<unsigned> m_brute_rows_d;

    DevBuf<float> m_hist;
    DevBuf<uint8_t> m_hist_u8;
    DevBuf<uint16_t> m_hist_u16;
    SizeType m_hist_head{0};
    DevBuf<unsigned> m_active_d;
    DevBuf<uint8_t> m_kill_d;
    DevBuf<float> m_rows_d;       // strip-mined fill rows, then C2R output
    DevBuf<float2> m_r2c_spec_d;  // strip-mined R2C output before transpose
    DevBuf<float2> m_spec_d;      // transposed [n_bins][nact] channel spectra
    DevBuf<float2> m_out_spec_d;  // per-run / brute-batch [out_rows][n_bins]
    DevBuf<float2> m_grids_d;     // bin-chunked NUFFT fine grids [B_nu][nf]
    DevBuf<int> m_bin_exp_d;      // per-bin exact power-of-two exponent
    DevBuf<double2> m_dc_sum_d;   // exact FP64 DC bin complex sum
    DevBuf<double> m_stat_l1_d;   // [n_bins][n_a_tiles] fused L1 partials
    DevBuf<double2> m_stat_dc_d;  // [n_a_tiles] fused DC partials
    DevBuf<uint8_t> m_cufft_work; // shared cuFFT work area across all geos
    DevBuf<float> m_unpacked_d;
    DevBuf<uint8_t> m_packed_d;
    DevBuf<float> m_in_d;
    DevBuf<float> m_out_d;
    std::map<SizeType, GpuGeometry> m_geos;
    std::vector<SizeType> m_geo_lru;

    [[nodiscard]] float* hist() const noexcept { return m_hist.data(); }

    void setup_methods() {
        std::vector<bool> by_nufft(m_ndm, false);
        SizeType subrun_cap = kMaxSubRun;
        if (m_opts.max_memory_bytes > 0 && m_ctx > 0) {
            const SizeType hist_elem_sz =
                m_plan.get_nbits() <= 8
                    ? sizeof(uint8_t)
                    : (m_plan.get_nbits() == 16 ? sizeof(uint16_t)
                                                : sizeof(float));
            const SizeType hist_b = m_nbeams * m_nchans * m_ctx * hist_elem_sz;
            const SizeType avail  = m_opts.max_memory_bytes > hist_b
                                        ? (m_opts.max_memory_bytes - hist_b)
                                        : SizeType{0};
            const SizeType est_bins = std::max<SizeType>(
                (utils::next_fft_size(m_ctx + 1) / 2) + 1, 1);
            const auto run_mem = [&](SizeType cap) -> SizeType {
                SizeType max_r  = 0;
                SizeType n_subs = 0;
                for (const auto& r : m_model.runs) {
                    if (!m_model.nufft_run(r, /*explicit_nufft=*/true)) {
                        continue;
                    }
                    const SizeType ns = (r.count + cap - 1) / cap;
                    n_subs += ns;
                    max_r = std::max(max_r, (r.count + ns - 1) / ns);
                }
                // Output spectrum + worst-case 2 cached geometries of xr/sr
                // tables.
                return (max_r * est_bins * sizeof(float2)) +
                       (n_subs * 4 * m_nact * sizeof(unsigned long long));
            };
            const SizeType budget_rows =
                (avail / 8) / std::max<SizeType>(est_bins * sizeof(float2), 1);
            SizeType best_cost = run_mem(subrun_cap);
            for (const SizeType cand :
                 {SizeType{2048}, SizeType{1024}, SizeType{512}, SizeType{256},
                  SizeType{128}}) {
                if (subrun_cap <= budget_rows) {
                    break;
                }
                const SizeType cost = run_mem(cand);
                if (cost < best_cost) {
                    subrun_cap = cand;
                    best_cost  = cost;
                } else {
                    break;
                }
            }
        }
        SizeType max_run_count = 0;
        if (m_opts.method == DDMTFFTMethod::kNUFFT && m_nact > 0) {
            // Prefer single-tile 16-byte fixed-point cells; runtime nf-tiling
            // handles larger grids cleanly on 64 KiB LDS devices.
            const SizeType cells = spread_tile_cells();
            for (const auto& r : m_model.runs) {
                if (!m_model.nufft_run(r, /*explicit_nufft=*/true)) {
                    continue;
                }
                ++m_nruns_model;
                auto nsub       = (r.count + subrun_cap - 1) / subrun_cap;
                const auto fits = [&](SizeType n) {
                    for (const SizeType m :
                         {r.count / n, (r.count + n - 1) / n}) {
                        if (m > 0 && nufft::Type1Plan::fine_grid_for(
                                         m, m_opts.tolerance) > cells) {
                            return false;
                        }
                    }
                    return true;
                };
                while (nsub < r.count && !fits(nsub)) {
                    ++nsub;
                }
                for (SizeType i = 0; i < nsub; ++i) {
                    const auto b0 = (r.count * i) / nsub;
                    const auto b1 = (r.count * (i + 1)) / nsub;
                    max_run_count = std::max(max_run_count, b1 - b0);
                    add_run({.begin = r.begin + b0,
                             .count = b1 - b0,
                             .dm0   = r.dm0 + (static_cast<double>(b0) * r.ddm),
                             .ddm   = r.ddm});
                }
                std::fill_n(by_nufft.begin() +
                                static_cast<std::ptrdiff_t>(r.begin),
                            r.count, true);
            }
        }
        for (SizeType d = 0; d < m_ndm; ++d) {
            if (!by_nufft[d]) {
                m_brute_rows.push_back(static_cast<unsigned>(d));
            }
        }
        if (!m_brute_rows.empty()) {
            m_brute_rows_d.upload(m_brute_rows);
        }
        const SizeType brute_cap = std::min(subrun_cap, SizeType{2048});
        m_brute_batch            = std::min(m_brute_rows.size(), brute_cap);
        m_out_rows = std::max({max_run_count, m_brute_batch, SizeType{1}});
    }

    void add_run(const ddmt_fft::UniformRun& r) {
        auto& p = m_plans[r.count];
        if (!p) {
            p = std::make_unique<nufft::Type1Plan>(r.count, m_opts.tolerance,
                                                   /*with_cpu_fft=*/false);
        }
        const auto limit = spread_smem_limit();
        if (limit < static_cast<SizeType>(kSpreadThr) * 16U) {
            throw std::runtime_error(fmt::format(
                "DDMTFFT (" DMT_GPU_NAME
                "): dynamic shared memory limit {} B is too small for NUFFT "
                "spreading",
                limit));
        }
        if (static_cast<SizeType>(p->width()) > kMaxWidth ||
            p->kernel_degree() != p->width() + 2) {
            throw std::logic_error("DDMTFFT (" DMT_GPU_NAME
                                   "): unexpected NUFFT kernel");
        }
        auto run  = std::make_unique<GpuRun>();
        run->run  = r;
        run->plan = p.get();
        run->inv_psi.upload(p->deconvolution());
        run->coef.upload(p->kernel_monomials());
        m_runs.push_back(std::move(run));
        m_nf_max = std::max(m_nf_max, p->fine_grid());
        m_width  = p->width();
    }

    [[nodiscard]] bool use_u64_spread() const noexcept {
#if defined(__HIP_PLATFORM_AMD__)
        return true;
#else
        return m_nact > 131072;
#endif
    }

    // Dynamic shared memory the spread kernel of this tolerance's width can
    // take: the device's per-block limit less its static arrays.
    // A read-only query (estimates included).
    [[nodiscard]] SizeType spread_smem_limit() const {
        SizeType limit    = 0;
        const bool is_u64 = use_u64_spread();
        dispatch_width(
            nufft::Type1Plan::width_for(m_opts.tolerance), [&](auto w) {
                constexpr int kW = decltype(w)::value;
                if (is_u64) {
                    limit = gpu_utils::dynamic_smem_limit(
                        kernel_nufft_spread<kW, true>, m_device_id,
                        "DDMTFFT (" DMT_GPU_NAME "): shared memory limit");
                } else {
                    limit = gpu_utils::dynamic_smem_limit(
                        kernel_nufft_spread<kW, false>, m_device_id,
                        "DDMTFFT (" DMT_GPU_NAME "): shared memory limit");
                }
            });
        return limit;
    }

    [[nodiscard]] SizeType spread_stage_bytes() const noexcept {
        return use_u64_spread()
                   ? 0U
                   : static_cast<SizeType>(kStageChans) * sizeof(float2);
    }

    [[nodiscard]] SizeType spread_tile_cells() const {
        const SizeType limit = spread_smem_limit();
        const SizeType stage = spread_stage_bytes();
        const SizeType avail = limit > stage ? (limit - stage) : 0U;
        return std::max<SizeType>(256, avail / 16U);
    }

    [[nodiscard]] SizeType spread_smem_bytes(SizeType nf) const {
        const SizeType tile = std::min(nf, spread_tile_cells());
        return (tile * 16U) + spread_stage_bytes();
    }

    // The spread kernel's shared-memory opt-in, once, at the first call
    // (kernel attributes are process state: estimates never set them).
    void ensure_spread_smem() {
        if (m_spread_smem_set || m_runs.empty()) {
            return;
        }
        const SizeType bytes = spread_smem_bytes(m_nf_max);
        const bool is_u64    = use_u64_spread();
        dispatch_width(m_width, [&](auto w) {
            constexpr int kW = decltype(w)::value;
            if (is_u64) {
                gpu_utils::raise_dynamic_smem(
                    kernel_nufft_spread<kW, true>, bytes,
                    "DDMTFFT (" DMT_GPU_NAME "): NUFFT shared memory");
            } else {
                gpu_utils::raise_dynamic_smem(
                    kernel_nufft_spread<kW, false>, bytes,
                    "DDMTFFT (" DMT_GPU_NAME "): NUFFT shared memory");
            }
        });
        m_spread_smem_set = true;
    }

    template <typename F> static void dispatch_width(int w, const F& f) {
        switch (w) {
        case 3:
            f(std::integral_constant<int, 3>{});
            break;
        case 4:
            f(std::integral_constant<int, 4>{});
            break;
        case 5:
            f(std::integral_constant<int, 5>{});
            break;
        case 6:
            f(std::integral_constant<int, 6>{});
            break;
        case 7:
            f(std::integral_constant<int, 7>{});
            break;
        case 8:
            f(std::integral_constant<int, 8>{});
            break;
        default:
            throw std::logic_error(fmt::format(
                "DDMTFFT (" DMT_GPU_NAME "): NUFFT width {} unsupported", w));
        }
    }

    // Longest transform: the CPU engine's (same segments, same result
    // bits), capped by max_segment when set.
    [[nodiscard]] SizeType segment_cap(SizeType max_segment) const {
        auto cap =
            ddmt_fft::max_segment_length(m_ctx, m_nact, kMaxSpectraBytes);
        if (max_segment > 0) {
            cap = std::min(cap, max_segment);
        }
        return cap;
    }

    void check_float(std::string_view what) const {
        if (m_plan.get_nbits() != 32) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::{}: plan nbits={} != 32; use the packed overload",
                what, m_plan.get_nbits()));
        }
    }
    void check_packed(std::string_view what) const {
        if (!bit_pack_utils::detail::is_packed_nbits(
                static_cast<unsigned>(m_plan.get_nbits()))) {
            throw std::invalid_argument(
                fmt::format("DDMTFFT::{}: plan nbits={} is not a packed width "
                            "(1,2,4,8,16); use the float overload",
                            what, m_plan.get_nbits()));
        }
    }
    static void
    check_size(SizeType got, SizeType expected, std::string_view what) {
        if (got != expected) {
            throw std::invalid_argument(
                fmt::format("DDMTFFT: {} buffer size mismatch: expected {}, "
                            "got {}",
                            what, expected, got));
        }
    }
    [[nodiscard]] SizeType rows_nsamps(SizeType size) const {
        const auto rows = m_nbeams * m_nchans;
        if (size % rows != 0) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::execute: waterfall size {} is not a multiple of "
                "nbeams * nchans = {}",
                size, rows));
        }
        return size / rows;
    }
    // Packed host input of a call: channel-major rows or time-major spectra.
    [[nodiscard]] SizeType out_size(SizeType nsamps) const noexcept {
        return m_nbeams * m_ndm * get_output_nsamps(nsamps);
    }

    template <typename T>
    void reserve_synced(DevBuf<T>& buf, SizeType n, std::string_view what) {
        if (n <= buf.capacity()) {
            return;
        }
        if (planned::active_pending() == nullptr) {
            m_device_work.wait();
            const SizeType extra = (n - buf.capacity()) * sizeof(T);
            const auto before    = gpu_utils::device_memory_info();
            gpu_utils::check_free_memory(
                fmt::format("DDMTFFT (" DMT_GPU_NAME "): {}", what), extra,
                before, gpu_utils::kAdviceBudget);
        }
        buf.reserve(n);
    }

    static SizeType nu_batch_rows(SizeType nb,
                                  SizeType nf,
                                  SizeType strip_elems,
                                  bool use_half) noexcept {
        const SizeType raw = utils::strip_batch_rows(nb, nf, strip_elems);
        if (use_half && raw < nb && raw >= 2) {
            return (raw / 2) * 2;
        }
        return raw;
    }

    static SizeType
    fwd_batch_rows(SizeType slab, SizeType n, SizeType strip_elems) noexcept {
        const SizeType raw = utils::strip_batch_rows(slab, n, strip_elems);
        if (n % 2 == 0) {
            if (raw >= slab) {
                return slab;
            }
            return std::max<SizeType>(kTile,
                                      (raw / static_cast<SizeType>(kTile)) *
                                          static_cast<SizeType>(kTile));
        }
        return raw;
    }

    GpuGeometry& geometry(SizeType n,
                          SizeType ch_slab     = 0,
                          SizeType strip_elems = utils::kTargetFFTStripElems) {
        constexpr SizeType kMaxGeometries = 4;
        const SizeType want_slab =
            (ch_slab > 0 && ch_slab < m_nact) ? ch_slab : m_nact;
        const bool is_new = !m_geos.contains(n);
        if (!is_new) {
            if (const auto lru =
                    std::find(m_geo_lru.begin(), m_geo_lru.end(), n);
                lru != m_geo_lru.end()) {
                std::rotate(lru, lru + 1, m_geo_lru.end());
            }
        } else {
            if (planned::active_pending() == nullptr) {
                m_device_work.wait();
            }
            if (m_geos.size() >= kMaxGeometries && !m_geo_lru.empty()) {
                m_geos.erase(m_geo_lru.front());
                m_geo_lru.erase(m_geo_lru.begin());
            }
            m_geo_lru.push_back(n);
        }
        auto& g = m_geos[n];
        if (!g.initialized) {
            try {
                const bool defer    = planned::active_pending() != nullptr;
                g.n_fft             = n;
                g.n_bins            = (n / 2) + 1;
                g.ch_slab           = want_slab;
                g.strip_elems       = strip_elems;
                const bool use_half = (n % 2 == 0);
                const SizeType rbat = fwd_batch_rows(want_slab, n, strip_elems);
                const SizeType c2r_b =
                    std::min(m_out_rows, utils::strip_batch_rows(m_out_rows, n,
                                                                 strip_elems));
                bool any_half_inv = false;
                bool need_c2r     = !use_half || !m_brute_rows.empty();
                for (const auto& run : m_runs) {
                    const SizeType b_nu =
                        nu_batch_rows(g.n_bins, run->plan->fine_grid(),
                                      strip_elems, use_half);
                    if (use_half && b_nu >= 2) {
                        any_half_inv = true;
                    } else {
                        need_c2r = true;
                    }
                }
                SizeType need_grid = 0;
                if (defer) {
                    const SizeType fwd_work =
                        use_half ? utils::query_batched_workspace_bytes(
                                       utils::FFTKind::kC2CForward, n / 2, rbat,
                                       rbat, m_device_id)
                                 : utils::query_batched_workspace_bytes(
                                       utils::FFTKind::kR2C, n, rbat, rbat,
                                       m_device_id);
                    g.max_fft_work = fwd_work;
                    if (any_half_inv) {
                        g.max_fft_work =
                            std::max(g.max_fft_work,
                                     utils::query_batched_workspace_bytes(
                                         utils::FFTKind::kC2CBackward, n / 2,
                                         c2r_b, c2r_b, m_device_id));
                    }
                    if (need_c2r) {
                        g.max_fft_work =
                            std::max(g.max_fft_work,
                                     utils::query_batched_workspace_bytes(
                                         utils::FFTKind::kC2R, n, c2r_b, c2r_b,
                                         m_device_id));
                    }
                    std::map<SizeType, SizeType> seen_nf;
                    for (const auto& run : m_runs) {
                        const auto nf = run->plan->fine_grid();
                        const SizeType b_nu =
                            nu_batch_rows(g.n_bins, nf, strip_elems, use_half);
                        if (!seen_nf.contains(nf)) {
                            const SizeType w =
                                utils::query_batched_workspace_bytes(
                                    utils::FFTKind::kC2CBackward, nf, g.n_bins,
                                    b_nu, m_device_id);
                            seen_nf[nf]    = w;
                            g.max_fft_work = std::max(g.max_fft_work, w);
                        }
                        need_grid = std::max(need_grid, b_nu * nf);
                        g.xr.emplace_back().reserve(m_nact);
                        g.sr.emplace_back().reserve(m_nact);
                    }
                    if (!m_brute_rows.empty()) {
                        g.brute.reserve(m_brute_rows.size() * m_nact);
                    }
                } else {
                    if (use_half) {
                        g.half = utils::BatchedCUFFT(
                            utils::FFTKind::kC2CForward, n / 2, rbat, rbat,
                            m_device_id, 0, n / 2);
                        g.s1 = phase_fixed(1.0, n);
                    } else {
                        g.r2c = utils::BatchedCUFFT(utils::FFTKind::kR2C, n,
                                                    rbat, rbat, m_device_id);
                    }
                    g.max_fft_work = use_half ? g.half.max_workspace_bytes()
                                              : g.r2c.max_workspace_bytes();
                    if (any_half_inv) {
                        g.half_inv = utils::BatchedCUFFT(
                            utils::FFTKind::kC2CBackward, n / 2, c2r_b, c2r_b,
                            m_device_id, 0, n / 2);
                        g.max_fft_work = std::max(
                            g.max_fft_work, g.half_inv.max_workspace_bytes());
                    }
                    if (need_c2r) {
                        g.c2r = utils::BatchedCUFFT(utils::FFTKind::kC2R, n,
                                                    c2r_b, c2r_b, m_device_id);
                        g.max_fft_work = std::max(g.max_fft_work,
                                                  g.c2r.max_workspace_bytes());
                    }
                    std::vector<unsigned long long> xr(m_nact);
                    std::vector<unsigned long long> sr(m_nact);
                    for (const auto& run : m_runs) {
                        const auto nf = run->plan->fine_grid();
                        if (!g.nu.contains(nf)) {
                            const SizeType b_nu = nu_batch_rows(
                                g.n_bins, nf, strip_elems, use_half);
                            g.nu.emplace(nf,
                                         utils::BatchedCUFFT(
                                             utils::FFTKind::kC2CBackward, nf,
                                             g.n_bins, b_nu, m_device_id));
                            g.max_fft_work =
                                std::max(g.max_fft_work,
                                         g.nu.at(nf).max_workspace_bytes());
                        }
                        need_grid =
                            std::max(need_grid, g.nu.at(nf).batch_rows * nf);
                        const double shift =
                            run->run.dm0 +
                            (static_cast<double>(run->plan->half()) *
                             run->run.ddm);
                        for (SizeType a = 0; a < m_nact; ++a) {
                            const double r = m_model.rate[m_model.active[a]];
                            xr[a] = phase_fixed(-(run->run.ddm * r), n);
                            sr[a] = phase_fixed(-(shift * r), n);
                        }
                        g.xr.emplace_back().upload(xr);
                        g.sr.emplace_back().upload(sr);
                    }
                    if (!m_brute_rows.empty()) {
                        const auto nb = m_brute_rows.size();
                        std::vector<unsigned long long> s(nb * m_nact);
                        for (SizeType i = 0; i < nb; ++i) {
                            for (SizeType a = 0; a < m_nact; ++a) {
                                s[(i * m_nact) + a] =
                                    phase_fixed(-m_model.tau(m_brute_rows[i],
                                                             m_model.active[a]),
                                                n);
                            }
                        }
                        g.brute.upload(s);
                    }
                }
                // Check free memory for shared transform buffers BEFORE
                // growing any of them so an OOM rolls back cleanly.
                const SizeType need_rows =
                    (need_c2r ? std::max(rbat, c2r_b) : rbat) * n;
                const SizeType need_r2c_spec = use_half ? 0 : (rbat * g.n_bins);
                const SizeType need_spec     = want_slab * g.n_bins;
                const SizeType out_rows_pad =
                    ((m_out_rows + c2r_b - 1) / c2r_b) * c2r_b;
                const SizeType need_out =
                    out_rows_pad * (need_c2r ? g.n_bins : (n / 2));
                const SizeType need_bexp = m_runs.empty() ? 0 : g.n_bins;
                const SizeType need_dc   = m_runs.empty() ? 0 : 1;
                const SizeType n_a_tiles =
                    (want_slab + static_cast<SizeType>(kTile) - 1) /
                    static_cast<SizeType>(kTile);
                const SizeType need_sl1 =
                    (!m_runs.empty() && use_half) ? (g.n_bins * n_a_tiles) : 0;
                const SizeType need_sdc =
                    (!m_runs.empty() && use_half) ? n_a_tiles : 0;
                const SizeType need_work =
                    std::max(m_cufft_work.bytes(), g.max_fft_work);
                const auto delta = [](SizeType req, SizeType cap,
                                      SizeType elem) -> SizeType {
                    return req > cap ? (req - cap) * elem : 0;
                };
                const SizeType extra_bytes =
                    delta(need_rows, m_rows_d.capacity(), sizeof(float)) +
                    delta(need_r2c_spec, m_r2c_spec_d.capacity(),
                          sizeof(float2)) +
                    delta(need_spec, m_spec_d.capacity(), sizeof(float2)) +
                    delta(need_out, m_out_spec_d.capacity(), sizeof(float2)) +
                    delta(need_grid, m_grids_d.capacity(), sizeof(float2)) +
                    delta(need_bexp, m_bin_exp_d.capacity(), sizeof(int)) +
                    delta(need_dc, m_dc_sum_d.capacity(), sizeof(double2)) +
                    delta(need_sl1, m_stat_l1_d.capacity(), sizeof(double)) +
                    delta(need_sdc, m_stat_dc_d.capacity(), sizeof(double2)) +
                    delta(need_work, m_cufft_work.capacity(), 1);
                if (!defer && extra_bytes > 0) {
                    const auto before = gpu_utils::device_memory_info();
                    gpu_utils::check_free_memory(
                        "DDMTFFT (" DMT_GPU_NAME "): transform buffers",
                        extra_bytes, before, gpu_utils::kAdviceBudget);
                }
                m_rows_d.reserve_zeroed(need_rows);
                if (need_r2c_spec > 0) {
                    m_r2c_spec_d.reserve(need_r2c_spec);
                }
                m_spec_d.reserve(need_spec);
                m_out_spec_d.reserve_zeroed(need_out);
                if (need_grid > 0) {
                    m_grids_d.reserve(need_grid);
                }
                if (need_bexp > 0) {
                    m_bin_exp_d.reserve(need_bexp);
                    m_dc_sum_d.reserve(need_dc);
                }
                if (need_sl1 > 0) {
                    m_stat_l1_d.reserve(need_sl1);
                    m_stat_dc_d.reserve(need_sdc);
                }
                const bool work_grew = need_work > m_cufft_work.capacity();
                if (work_grew) {
                    m_cufft_work.reserve(need_work);
                }
                if (!defer && m_cufft_work.bytes() > 0) {
                    if (work_grew) {
                        for (const auto& [gn, geo] : m_geos) {
                            geo.bind_work(m_cufft_work.data(),
                                          m_cufft_work.bytes());
                        }
                    } else {
                        g.bind_work(m_cufft_work.data(), m_cufft_work.bytes());
                    }
                }
                g.initialized = true;
            } catch (...) {
                m_geos.erase(n);
                std::erase(m_geo_lru, n);
                throw;
            }
        }
        m_last_ch_slab = g.ch_slab;
        return g;
    }

    struct BudgetPlan {
        ddmt_fft::Segmentation seg;
        SizeType ch_slab{0};
        SizeType strip_elems{utils::kTargetFFTStripElems};
    };

    BudgetPlan budgeted_segments(SizeType n_out) {
        auto seg = ddmt_fft::plan_segments(n_out, m_ctx, m_seg_n);
        if (m_opts.max_memory_bytes == 0) {
            return {.seg         = seg,
                    .ch_slab     = m_nact,
                    .strip_elems = utils::kTargetFFTStripElems};
        }
        // Check projected total with (n, ch_slab, strip_elems).
        const auto check_fit = [&](SizeType n, SizeType ch_slab,
                                   SizeType strip_elems) -> SizeType {
            const bool cached = m_geos.contains(n);
            const SizeType slab =
                cached ? m_geos.at(n).ch_slab : std::min(ch_slab, m_nact);
            const SizeType se = cached ? m_geos.at(n).strip_elems : strip_elems;
            const bool use_half = (n % 2 == 0);
            const SizeType nb   = (n / 2) + 1;
            const SizeType rbat = fwd_batch_rows(slab, n, se);
            const SizeType cbat = std::min(
                m_out_rows, utils::strip_batch_rows(m_out_rows, n, se));
            bool any_half_inv = false;
            bool need_c2r     = !use_half || !m_brute_rows.empty();
            for (const auto& run : m_runs) {
                const SizeType b_nu =
                    nu_batch_rows(nb, run->plan->fine_grid(), se, use_half);
                if (use_half && b_nu >= 2) {
                    any_half_inv = true;
                } else {
                    need_c2r = true;
                }
            }
            const SizeType rows =
                (need_c2r ? std::max(rbat, cbat) : rbat) * n * sizeof(float);
            const SizeType r2csp = use_half ? 0 : (rbat * nb * sizeof(float2));
            const SizeType spec  = slab * nb * sizeof(float2);
            const SizeType out_pad = ((m_out_rows + cbat - 1) / cbat) * cbat;
            const SizeType outsp =
                out_pad * (need_c2r ? nb : (n / 2)) * sizeof(float2);
            const SizeType bexp = m_runs.empty() ? 0 : nb * sizeof(int);
            const SizeType dcs  = m_runs.empty() ? 0 : sizeof(double2);
            const SizeType n_at = (slab + static_cast<SizeType>(kTile) - 1) /
                                  static_cast<SizeType>(kTile);
            const SizeType sl1  = (!m_runs.empty() && use_half)
                                      ? (nb * n_at * sizeof(double))
                                      : 0;
            const SizeType sdc =
                (!m_runs.empty() && use_half) ? (n_at * sizeof(double2)) : 0;
            SizeType grids       = 0;
            const auto u         = memory_usage();
            SizeType prev_tables = 0;
            for (const auto& [k, g] : m_geos) {
                prev_tables += g.table_bytes();
            }
            SizeType new_tables = 0;
            SizeType new_work   = m_cufft_work.bytes();
            if (!cached) {
                const SizeType fwd_work =
                    use_half
                        ? utils::query_batched_workspace_bytes(
                              utils::FFTKind::kC2CForward, n / 2, rbat, rbat,
                              m_device_id)
                        : utils::query_batched_workspace_bytes(
                              utils::FFTKind::kR2C, n, rbat, rbat, m_device_id);
                new_work = std::max(new_work, fwd_work);
                if (any_half_inv) {
                    new_work =
                        std::max(new_work, utils::query_batched_workspace_bytes(
                                               utils::FFTKind::kC2CBackward,
                                               n / 2, cbat, cbat, m_device_id));
                }
                if (need_c2r) {
                    new_work =
                        std::max(new_work, utils::query_batched_workspace_bytes(
                                               utils::FFTKind::kC2R, n, cbat,
                                               cbat, m_device_id));
                }
                std::map<SizeType, SizeType> seen_nf;
                for (const auto& run : m_runs) {
                    const auto nf       = run->plan->fine_grid();
                    const SizeType b_nu = nu_batch_rows(nb, nf, se, use_half);
                    grids = std::max(grids, b_nu * nf * sizeof(float2));
                    if (!seen_nf.contains(nf)) {
                        seen_nf[nf] = utils::query_batched_workspace_bytes(
                            utils::FFTKind::kC2CBackward, nf, nb, b_nu,
                            m_device_id);
                        new_work = std::max(new_work, seen_nf[nf]);
                    }
                    new_tables += 2 * m_nact * sizeof(unsigned long long);
                }
                new_tables +=
                    m_brute_rows.size() * m_nact * sizeof(unsigned long long);
            } else {
                for (const auto& run : m_runs) {
                    const auto nf       = run->plan->fine_grid();
                    const SizeType b_nu = nu_batch_rows(nb, nf, se, use_half);
                    grids = std::max(grids, b_nu * nf * sizeof(float2));
                }
            }
            const SizeType max_bufs = std::max(m_rows_d.bytes(), rows) +
                                      std::max(m_r2c_spec_d.bytes(), r2csp) +
                                      std::max(m_spec_d.bytes(), spec) +
                                      std::max(m_out_spec_d.bytes(), outsp) +
                                      std::max(m_grids_d.bytes(), grids) +
                                      std::max(m_bin_exp_d.bytes(), bexp) +
                                      std::max(m_dc_sum_d.bytes(), dcs) +
                                      std::max(m_stat_l1_d.bytes(), sl1) +
                                      std::max(m_stat_dc_d.bytes(), sdc) +
                                      new_work;
            return u.plan + u.history + max_bufs + prev_tables + new_tables;
        };
        // Lexicographic fit at fixed n_fft: full strip -> narrower strip ->
        // channel slabs (2x, 4x, ... down to 256 ch).
        const auto try_n = [&](const ddmt_fft::Segmentation& s,
                               BudgetPlan& out_bp,
                               SizeType& best_bytes) -> bool {
            constexpr SizeType kStrips[] = {
                utils::kTargetFFTStripElems, SizeType{16} << 20,
                SizeType{8} << 20, SizeType{4} << 20};
            for (const SizeType se : kStrips) {
                const SizeType b = check_fit(s.n_fft, m_nact, se);
                best_bytes       = std::min(best_bytes, b);
                if (b <= m_opts.max_memory_bytes) {
                    out_bp = {.seg = s, .ch_slab = m_nact, .strip_elems = se};
                    return true;
                }
            }
            const SizeType min_slab = std::min<SizeType>(m_nact, 256);
            for (SizeType divs = 2; m_nact > min_slab; divs *= 2) {
                const SizeType slab =
                    std::max(min_slab, (m_nact + divs - 1) / divs);
                const SizeType b = check_fit(s.n_fft, slab, SizeType{4} << 20);
                best_bytes       = std::min(best_bytes, b);
                if (b <= m_opts.max_memory_bytes) {
                    out_bp = {.seg         = s,
                              .ch_slab     = slab,
                              .strip_elems = SizeType{4} << 20};
                    return true;
                }
                if (slab <= min_slab) {
                    break;
                }
            }
            return false;
        };
        BudgetPlan chosen{};
        SizeType best_bytes = std::numeric_limits<SizeType>::max();
        if (try_n(seg, chosen, best_bytes)) {
            return chosen;
        }
        // Reuse an already-cached geometry (zero new tables/buffers) before
        // shortening segments further: prevents cold->warm partial calls from
        // overflowing tight budgets with a second throwaway geometry.
        for (const auto& [gn, geo] : m_geos) {
            if (gn <= m_ctx) {
                continue;
            }
            const SizeType b = check_fit(gn, geo.ch_slab, geo.strip_elems);
            best_bytes       = std::min(best_bytes, b);
            if (b <= m_opts.max_memory_bytes) {
                const SizeType hop = gn - m_ctx;
                return {.seg         = {.n_fft = gn,
                                        .hop   = hop,
                                        .nseg  = (n_out + hop - 1) / hop},
                        .ch_slab     = geo.ch_slab,
                        .strip_elems = geo.strip_elems};
            }
        }
        const SizeType n_min = utils::next_fft_size(m_ctx + 1);
        SizeType cap         = seg.n_fft;
        while (cap > n_min) {
            cap = std::max(n_min, (cap / 2) + (m_ctx / 2));
            if (cap >= seg.n_fft) {
                cap = n_min;
            }
            seg = ddmt_fft::plan_segments(n_out, m_ctx, cap);
            if (try_n(seg, chosen, best_bytes)) {
                return chosen;
            }
            if (seg.n_fft <= n_min) {
                break;
            }
        }
        throw MemoryBudgetError(
            fmt::format(
                "DDMTFFT (" DMT_GPU_NAME
                "): needs {:.2f} GiB (n_fft={}), over max_memory_bytes "
                "({:.2f} GiB)",
                static_cast<double>(best_bytes) / 1073741824.0, seg.n_fft,
                static_cast<double>(m_opts.max_memory_bytes) / 1073741824.0),
            best_bytes, m_opts.max_memory_bytes);
    }

    struct CallPlan {
        SizeType n_out{};
        ddmt_fft::Segmentation seg;
        GpuGeometry* g{nullptr}; // null: nothing to transform
    };

    // The transforms of one call on `hist_len` history samples (execute()
    // and estimate() alike).
    CallPlan prepare_call(SizeType hist_len, SizeType n_new) {
        const auto total = hist_len + n_new;
        CallPlan c{.n_out = total > m_ctx ? total - m_ctx : 0, .seg = {}};
        const bool work = m_ndm > 0 && m_nact > 0;
        if (work && hist_len < m_ctx && n_new > 0) {
            const auto bp = budgeted_segments(n_new);
            geometry(bp.seg.n_fft, bp.ch_slab, bp.strip_elems);
        }
        if (c.n_out > 0 && work) {
            const auto bp = budgeted_segments(c.n_out);
            c.seg         = bp.seg;
            c.g           = &geometry(bp.seg.n_fft, bp.ch_slab, bp.strip_elems);
        }
        return c;
    }

    // Host calls run on the stager's stream, after earlier device calls.
    cudaStream_t host_begin() {
        const auto st = m_host.stream();
        m_device_work.order(st);
        return st;
    }

    // Host packed input: stage one beam at a time so VRAM stays O(1) beam.
    void host_packed(std::span<const uint8_t> packed,
                     SizeType row_bytes,
                     SizeType nsamps,
                     bool time_major,
                     std::span<float> dmt) {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const SizeType beam_bytes = packed.size() / m_nbeams;
        const auto n_out          = get_output_nsamps(nsamps);
        const SizeType beam_out   = m_ndm * n_out;
        reserve_synced(m_packed_d, beam_bytes, "packed input staging");
        if (time_major) {
            reserve_synced(m_unpacked_d, m_nchans * nsamps,
                           "time-major unpack staging");
        }
        reserve_synced(m_out_d, beam_out, "host output staging");
        const auto st   = host_begin();
        const auto call = begin_core(nsamps, st);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            if (beam_bytes > 0) {
                m_host.to_device(m_packed_d.data(),
                                 packed.data() + (b * beam_bytes), beam_bytes);
            }
            if (time_major) {
                if (nsamps > 0) {
                    fourier_gpu::unpack_time_major(
                        m_packed_d.data(), m_unpacked_d.data(),
                        m_plan.get_nbits(), 1, m_nchans, nsamps, st);
                }
                core_beam(call, b, m_unpacked_d.data(), nsamps, 32, nsamps,
                          m_out_d.data(), st);
            } else {
                core_beam(call, b, m_packed_d.data(), row_bytes,
                          m_plan.get_nbits(), nsamps, m_out_d.data(), st);
            }
            if (beam_out > 0) {
                const gpu_host::ChunkedStager::Segment seg{
                    dmt.data() + (b * beam_out), m_out_d.data(),
                    beam_out * sizeof(float)};
                m_host.to_host(std::span(&seg, 1));
            }
        }
        advance_history_meta(nsamps);
        gpu_utils::check_last_gpu_error("DDMTFFT (" DMT_GPU_NAME ") kernels");
    }

    CallPlan begin_core(SizeType n_new, cudaStream_t st) {
        ensure_spread_smem();
        if (m_hist_zero) {
            if (m_hist_u8.bytes() > 0) {
                gpu_utils::check_gpu_call(
                    cudaMemsetAsync(m_hist_u8.data(), 0, m_hist_u8.bytes(), st),
                    "DDMTFFT: reset u8 history");
            } else if (m_hist_u16.bytes() > 0) {
                gpu_utils::check_gpu_call(cudaMemsetAsync(m_hist_u16.data(), 0,
                                                          m_hist_u16.bytes(),
                                                          st),
                                          "DDMTFFT: reset u16 history");
            } else if (m_hist.bytes() > 0) {
                gpu_utils::check_gpu_call(
                    cudaMemsetAsync(hist(), 0, m_hist.bytes(), st),
                    "DDMTFFT: reset history");
            }
            m_hist_head = 0;
            m_hist_zero = false;
        }
        return prepare_call(m_hist_len, n_new);
    }

    void core_beam(const CallPlan& call,
                   SizeType b,
                   const void* data_b,
                   SizeType row_len,
                   SizeType nbits,
                   SizeType n_new,
                   float* out_b,
                   cudaStream_t st) {
        const auto n_out = call.n_out;
        if (call.g != nullptr) {
            const auto& seg = call.seg;
            auto& g         = *call.g;
            for (SizeType s = 0; s < seg.nseg; ++s) {
                const auto p0  = s * seg.hop;
                const auto cnt = std::min(seg.hop, n_out - p0);
                run_segment(g, data_b, row_len, nbits, n_new, b, p0, cnt, n_out,
                            out_b, st);
            }
        } else if (n_out > 0) {
            gpu_utils::check_gpu_call(
                cudaMemsetAsync(out_b, 0, m_ndm * n_out * sizeof(float), st),
                "DDMTFFT: zero output");
        }
        update_history_beam(b, data_b, row_len, nbits, n_new, st);
    }

    void core(const void* data,
              SizeType row_len,
              SizeType nbits,
              SizeType n_new,
              float* out,
              cudaStream_t st) {
        const auto call         = begin_core(n_new, st);
        const SizeType beam_out = m_ndm * call.n_out;
        const SizeType in_stride =
            m_nchans * row_len *
            (nbits == 32 ? sizeof(float) : sizeof(uint8_t));
        for (SizeType b = 0; b < m_nbeams; ++b) {
            const void* data_b =
                data != nullptr
                    ? static_cast<const uint8_t*>(data) + (b * in_stride)
                    : nullptr;
            core_beam(call, b, data_b, row_len, nbits, n_new,
                      out + (b * beam_out), st);
        }
        advance_history_meta(n_new);
        gpu_utils::check_last_gpu_error("DDMTFFT (" DMT_GPU_NAME ") kernels");
    }

    // Strip-mined C2R + trim for `nrows` spectra in `m_out_spec_d[0..nrows)`
    // into contiguous `out[0..nrows)` (when row_idx == nullptr) or scattered
    // `out[row_idx[r]]` (for brute batches).
    void c2r_and_trim(GpuGeometry& g,
                      SizeType nrows,
                      const unsigned* row_idx,
                      float* out,
                      SizeType p0,
                      SizeType cnt,
                      SizeType n_out,
                      bool accumulate,
                      bool use_half_inv,
                      cudaStream_t st) {
        const SizeType c2r_b =
            use_half_inv ? g.half_inv.batch_rows : g.c2r.batch_rows;
        const SizeType half_m = g.n_fft / 2;
        for (SizeType r0 = 0; r0 < nrows; r0 += c2r_b) {
            const SizeType strip = std::min(c2r_b, nrows - r0);
            const float* time_in = nullptr;
            if (use_half_inv) {
                float2* sp = m_out_spec_d.data() + (r0 * half_m);
                g.half_inv.execute_strip(
                    cuda::std::span<ComplexTypeGPU>(
                        reinterpret_cast<ComplexTypeGPU*>(sp), c2r_b * half_m),
                    c2r_b, st);
                time_in = reinterpret_cast<const float*>(sp);
            } else {
                float2* sp = m_out_spec_d.data() + (r0 * g.n_bins);
                fourier_gpu::hermitian_edges(sp, c2r_b, g.n_bins, g.n_bins,
                                             g.n_fft, st);
                g.c2r.execute_strip(
                    cuda::std::span<float>(m_rows_d.data(), c2r_b * g.n_fft),
                    cuda::std::span<ComplexTypeGPU>(
                        reinterpret_cast<ComplexTypeGPU*>(sp),
                        c2r_b * g.n_bins),
                    c2r_b, st);
                time_in = m_rows_d.data();
            }
            const dim3 tgrid(blocks_for(static_cast<int64_t>(cnt)),
                             grid_y(static_cast<int64_t>(strip)));
            if (row_idx == nullptr) {
                fourier_gpu::kernel_trim<<<tgrid, kBlock, 0, st>>>(
                    time_in, out + (r0 * n_out), static_cast<int64_t>(strip),
                    static_cast<int64_t>(g.n_fft), static_cast<int64_t>(n_out),
                    static_cast<int64_t>(p0), static_cast<int64_t>(cnt),
                    static_cast<int64_t>(m_model.out_start()), accumulate);
            } else {
                kernel_trim_indexed<<<tgrid, kBlock, 0, st>>>(
                    time_in, row_idx + r0, out, static_cast<int64_t>(strip),
                    static_cast<int64_t>(g.n_fft), static_cast<int64_t>(n_out),
                    static_cast<int64_t>(p0), static_cast<int64_t>(cnt),
                    static_cast<int64_t>(m_model.out_start()), accumulate);
            }
        }
    }

    void run_segment(GpuGeometry& g,
                     const void* data,
                     SizeType row_len,
                     SizeType nbits,
                     SizeType n_new,
                     SizeType beam,
                     SizeType p0,
                     SizeType cnt,
                     SizeType n_out,
                     float* out,
                     cudaStream_t st) {
        const auto nb       = static_cast<int64_t>(g.n_bins);
        const float inv_n   = 1.0F / static_cast<float>(g.n_fft);
        const bool use_half = static_cast<bool>(g.half);
        const SizeType rbat = use_half ? g.half.batch_rows : g.r2c.batch_rows;
        const SizeType slab_step =
            g.ch_slab > 0 ? g.ch_slab : std::max<SizeType>(m_nact, 1);

        // Channel-slab loop: 1 pass (c0 == 0, acc == false) at unconstrained
        // budgets; multiple slabs (time-domain linear accumulation) under tight
        // memory budgets to bound m_spec_d[n_bins][ch_slab].
        for (SizeType c0 = 0; c0 < m_nact; c0 += slab_step) {
            const SizeType slab_nact = std::min(slab_step, m_nact - c0);
            const bool acc           = (c0 > 0);
            const auto n_a_tiles =
                static_cast<int64_t>((slab_nact + kTile - 1) / kTile);
            const auto half_m  = static_cast<int64_t>(g.n_fft / 2);
            const auto n_pairs = (half_m / 2) + 1;
            // 1. Strip-mined forward FFT + 32x32 tiled transpose -> m_spec_d.
            for (SizeType a0 = 0; a0 < slab_nact; a0 += rbat) {
                const SizeType cnt_a = std::min(rbat, slab_nact - a0);
                const dim3 fill_grid(blocks_for(static_cast<int64_t>(g.n_fft)),
                                     grid_y(static_cast<int64_t>(cnt_a)));
                const SizeType h_off = beam * m_nchans * m_ctx;
                bit_pack_utils::dispatch_nbits(
                    nbits,
                    [&]<unsigned NB>() {
                        if (m_hist_u8.bytes() > 0) {
                            kernel_fill_rows<static_cast<int>(NB), uint8_t>
                                <<<fill_grid, kBlock, 0, st>>>(
                                    m_hist_u8.data() + h_off, data,
                                    static_cast<int64_t>(row_len),
                                    m_active_d.data(), m_rows_d.data(), 0,
                                    static_cast<int64_t>(m_nchans),
                                    static_cast<int64_t>(c0 + a0),
                                    static_cast<int64_t>(cnt_a),
                                    static_cast<int64_t>(m_ctx),
                                    static_cast<int64_t>(m_hist_head),
                                    static_cast<int64_t>(m_hist_len),
                                    static_cast<int64_t>(n_new),
                                    static_cast<int64_t>(p0),
                                    static_cast<int64_t>(g.n_fft));
                        } else if (m_hist_u16.bytes() > 0) {
                            kernel_fill_rows<static_cast<int>(NB), uint16_t>
                                <<<fill_grid, kBlock, 0, st>>>(
                                    m_hist_u16.data() + h_off, data,
                                    static_cast<int64_t>(row_len),
                                    m_active_d.data(), m_rows_d.data(), 0,
                                    static_cast<int64_t>(m_nchans),
                                    static_cast<int64_t>(c0 + a0),
                                    static_cast<int64_t>(cnt_a),
                                    static_cast<int64_t>(m_ctx),
                                    static_cast<int64_t>(m_hist_head),
                                    static_cast<int64_t>(m_hist_len),
                                    static_cast<int64_t>(n_new),
                                    static_cast<int64_t>(p0),
                                    static_cast<int64_t>(g.n_fft));
                        } else {
                            kernel_fill_rows<static_cast<int>(NB), float>
                                <<<fill_grid, kBlock, 0, st>>>(
                                    m_ctx > 0 ? hist() + h_off : nullptr, data,
                                    static_cast<int64_t>(row_len),
                                    m_active_d.data(), m_rows_d.data(), 0,
                                    static_cast<int64_t>(m_nchans),
                                    static_cast<int64_t>(c0 + a0),
                                    static_cast<int64_t>(cnt_a),
                                    static_cast<int64_t>(m_ctx),
                                    static_cast<int64_t>(m_hist_head),
                                    static_cast<int64_t>(m_hist_len),
                                    static_cast<int64_t>(n_new),
                                    static_cast<int64_t>(p0),
                                    static_cast<int64_t>(g.n_fft));
                        }
                    },
                    "DDMTFFT (" DMT_GPU_NAME ")");
                if (use_half) {
                    g.half.execute_strip(
                        cuda::std::span<ComplexTypeGPU>(
                            reinterpret_cast<ComplexTypeGPU*>(m_rows_d.data()),
                            rbat * (g.n_fft / 2)),
                        rbat, st);
                    const dim3 tgrid(
                        blocks_for(n_pairs, kTile),
                        grid_y((static_cast<int64_t>(cnt_a) + kTile - 1) /
                               kTile));
                    const dim3 tblock(kTile, kTileRows);
                    kernel_unpack_transpose_stats<<<tgrid, tblock, 0, st>>>(
                        reinterpret_cast<const float2*>(m_rows_d.data()),
                        m_spec_d.data(),
                        m_runs.empty() ? nullptr : m_stat_l1_d.data(),
                        m_runs.empty() ? nullptr : m_stat_dc_d.data(),
                        static_cast<int64_t>(a0), static_cast<int64_t>(cnt_a),
                        static_cast<int64_t>(slab_nact), half_m, n_a_tiles,
                        g.s1);
                } else {
                    g.r2c.execute_strip(
                        cuda::std::span<float>(m_rows_d.data(), rbat * g.n_fft),
                        cuda::std::span<ComplexTypeGPU>(
                            reinterpret_cast<ComplexTypeGPU*>(
                                m_r2c_spec_d.data()),
                            rbat * g.n_bins),
                        rbat, st);
                    const dim3 tgrid(
                        blocks_for(nb, kTile),
                        grid_y((static_cast<int64_t>(cnt_a) + kTile - 1) /
                               kTile));
                    const dim3 tblock(kTile, kTileRows);
                    kernel_transpose_spec_strip<<<tgrid, tblock, 0, st>>>(
                        m_r2c_spec_d.data(), m_spec_d.data(),
                        static_cast<int64_t>(a0), static_cast<int64_t>(cnt_a),
                        static_cast<int64_t>(slab_nact), nb);
                }
            }
            // 2. Finalize per-bin power-of-two scale + DC sum.
            if (!m_runs.empty()) {
                const dim3 stgrid(static_cast<unsigned>(g.n_bins));
                gpu_utils::check_kernel_launch_params(stgrid, dim3(kStatsThr));
                if (use_half) {
                    kernel_bin_stats_reduce<<<stgrid, kStatsThr, 0, st>>>(
                        m_stat_l1_d.data(), m_stat_dc_d.data(),
                        m_bin_exp_d.data(), m_dc_sum_d.data(), n_a_tiles, nb);
                } else {
                    kernel_bin_stats<<<stgrid, kStatsThr, 0, st>>>(
                        m_spec_d.data(), m_bin_exp_d.data(), m_dc_sum_d.data(),
                        static_cast<int>(slab_nact), nb);
                }
            }
            // 3. Per-run bin-chunked NUFFT -> deconv -> immediate C2R + trim.
            for (SizeType q = 0; q < m_runs.size(); ++q) {
                const auto& run         = *m_runs[q];
                const auto& p           = *run.plan;
                const auto nf           = p.fine_grid();
                const auto& nu_plan     = g.nu.at(nf);
                const SizeType b_nu     = nu_plan.batch_rows;
                const auto tile_cells   = std::min(nf, spread_tile_cells());
                const auto smem_bytes   = spread_smem_bytes(nf);
                const bool use_half_c2r = use_half && b_nu >= 2;
                if (use_half_c2r) {
                    const SizeType p_batch =
                        (b_nu >= g.n_bins) ? static_cast<SizeType>(n_pairs)
                                           : (b_nu / 2);
                    for (SizeType kp0 = 0; kp0 < static_cast<SizeType>(n_pairs);
                         kp0 += p_batch) {
                        const SizeType np = std::min(
                            p_batch, static_cast<SizeType>(n_pairs) - kp0);
                        const bool has_mid =
                            (kp0 + np == static_cast<SizeType>(n_pairs)) &&
                            (half_m % 2 == 0);
                        const SizeType kb = has_mid ? (2 * np - 1) : (2 * np);
                        const dim3 sgrid(static_cast<unsigned>(kb));
                        gpu_utils::check_kernel_launch_params(sgrid,
                                                              dim3(kSpreadThr));
                        const bool is_u64 = use_u64_spread();
                        dispatch_width(p.width(), [&](auto w) {
                            constexpr int kW = decltype(w)::value;
                            if (is_u64) {
                                kernel_nufft_spread<kW, true>
                                    <<<sgrid, kSpreadThr, smem_bytes, st>>>(
                                        m_spec_d.data(), m_bin_exp_d.data(),
                                        m_dc_sum_d.data(), g.xr[q].data() + c0,
                                        g.sr[q].data() + c0, run.coef.data(),
                                        m_grids_d.data(),
                                        static_cast<int>(slab_nact),
                                        static_cast<int64_t>(kp0),
                                        static_cast<int>(nf),
                                        static_cast<int>(tile_cells),
                                        static_cast<int64_t>(np), half_m);
                            } else {
                                kernel_nufft_spread<kW, false>
                                    <<<sgrid, kSpreadThr, smem_bytes, st>>>(
                                        m_spec_d.data(), m_bin_exp_d.data(),
                                        m_dc_sum_d.data(), g.xr[q].data() + c0,
                                        g.sr[q].data() + c0, run.coef.data(),
                                        m_grids_d.data(),
                                        static_cast<int>(slab_nact),
                                        static_cast<int64_t>(kp0),
                                        static_cast<int>(nf),
                                        static_cast<int>(tile_cells),
                                        static_cast<int64_t>(np), half_m);
                            }
                        });
                        nu_plan.execute_strip(
                            cuda::std::span<ComplexTypeGPU>(
                                reinterpret_cast<ComplexTypeGPU*>(
                                    m_grids_d.data()),
                                kb * nf),
                            kb, st);
                        const dim3 dgrid(
                            blocks_for(static_cast<int64_t>(np), kTile),
                            grid_y((static_cast<int64_t>(run.run.count) +
                                    kTile - 1) /
                                   kTile));
                        const dim3 dblock(kTile, kTileRows);
                        kernel_nufft_deconv_c2r<<<dgrid, dblock, 0, st>>>(
                            m_grids_d.data(), run.inv_psi.data(),
                            m_out_spec_d.data(),
                            static_cast<int>(run.run.count),
                            static_cast<int64_t>(kp0), static_cast<int64_t>(np),
                            half_m, static_cast<int>(nf),
                            static_cast<int>(p.half()), inv_n, g.s1);
                    }
                } else {
                    for (SizeType k0 = 0; k0 < g.n_bins; k0 += b_nu) {
                        const SizeType kb = std::min(b_nu, g.n_bins - k0);
                        const dim3 sgrid(static_cast<unsigned>(kb));
                        gpu_utils::check_kernel_launch_params(sgrid,
                                                              dim3(kSpreadThr));
                        const bool is_u64 = use_u64_spread();
                        dispatch_width(p.width(), [&](auto w) {
                            constexpr int kW = decltype(w)::value;
                            if (is_u64) {
                                kernel_nufft_spread<kW, true>
                                    <<<sgrid, kSpreadThr, smem_bytes, st>>>(
                                        m_spec_d.data(), m_bin_exp_d.data(),
                                        m_dc_sum_d.data(), g.xr[q].data() + c0,
                                        g.sr[q].data() + c0, run.coef.data(),
                                        m_grids_d.data(),
                                        static_cast<int>(slab_nact),
                                        static_cast<int64_t>(k0),
                                        static_cast<int>(nf),
                                        static_cast<int>(tile_cells), 0, 0);
                            } else {
                                kernel_nufft_spread<kW, false>
                                    <<<sgrid, kSpreadThr, smem_bytes, st>>>(
                                        m_spec_d.data(), m_bin_exp_d.data(),
                                        m_dc_sum_d.data(), g.xr[q].data() + c0,
                                        g.sr[q].data() + c0, run.coef.data(),
                                        m_grids_d.data(),
                                        static_cast<int>(slab_nact),
                                        static_cast<int64_t>(k0),
                                        static_cast<int>(nf),
                                        static_cast<int>(tile_cells), 0, 0);
                            }
                        });
                        nu_plan.execute_strip(
                            cuda::std::span<ComplexTypeGPU>(
                                reinterpret_cast<ComplexTypeGPU*>(
                                    m_grids_d.data()),
                                kb * nf),
                            kb, st);
                        const dim3 dgrid(
                            blocks_for(static_cast<int64_t>(kb), kTile),
                            grid_y((static_cast<int64_t>(run.run.count) +
                                    kTile - 1) /
                                   kTile));
                        const dim3 dblock(kTile, kTileRows);
                        kernel_nufft_deconv<<<dgrid, dblock, 0, st>>>(
                            m_grids_d.data(), run.inv_psi.data(),
                            m_out_spec_d.data(),
                            static_cast<int>(run.run.count),
                            static_cast<int64_t>(k0), static_cast<int64_t>(kb),
                            nb, static_cast<int>(nf),
                            static_cast<int>(p.half()), inv_n);
                    }
                }
                c2r_and_trim(g, run.run.count, nullptr,
                             out + (run.run.begin * n_out), p0, cnt, n_out, acc,
                             use_half_c2r, st);
            }
            // 4. Batched brute-force trials -> immediate C2R + indexed trim.
            if (!m_brute_rows.empty()) {
                const auto ntiles = (nb + kBBins - 1) / kBBins;
                for (SizeType b0 = 0; b0 < m_brute_rows.size();
                     b0 += m_brute_batch) {
                    const SizeType cnt_b =
                        std::min(m_brute_batch, m_brute_rows.size() - b0);
                    for (int64_t t0 = 0; t0 < ntiles;
                         t0 += fourier_gpu::kMaxGridY) {
                        const dim3 bgrid(
                            static_cast<unsigned>(
                                (static_cast<int64_t>(cnt_b) + kBTrials - 1) /
                                kBTrials),
                            static_cast<unsigned>(std::min<int64_t>(
                                ntiles - t0, fourier_gpu::kMaxGridY)));
                        gpu_utils::check_kernel_launch_params(bgrid,
                                                              dim3(kBThreads));
                        kernel_brute<<<bgrid, kBThreads, 0, st>>>(
                            m_spec_d.data(), g.brute.data(),
                            m_out_spec_d.data(), static_cast<int>(slab_nact),
                            static_cast<int>(m_nact), static_cast<int>(c0),
                            static_cast<int>(b0), static_cast<int>(cnt_b), nb,
                            inv_n, static_cast<int>(t0));
                    }
                    c2r_and_trim(g, cnt_b, m_brute_rows_d.data() + b0, out, p0,
                                 cnt, n_out, acc, false, st);
                }
            }
        }
    }

    void advance_history_meta(SizeType n_new) noexcept {
        if (m_ctx == 0 || n_new == 0) {
            return;
        }
        if (n_new >= m_ctx) {
            m_hist_head = 0;
            m_hist_len  = m_ctx;
        } else if (m_hist_len + n_new <= m_ctx) {
            m_hist_len += n_new;
        } else {
            m_hist_head = (m_hist_head + m_hist_len + n_new - m_ctx) % m_ctx;
            m_hist_len  = m_ctx;
        }
    }

    void update_history_beam(SizeType beam,
                             const void* data_b,
                             SizeType row_len,
                             SizeType nbits,
                             SizeType n_new,
                             cudaStream_t st) {
        if (m_ctx == 0 || n_new == 0) {
            return;
        }
        const SizeType count   = std::min(n_new, m_ctx);
        const SizeType src_off = n_new >= m_ctx ? (n_new - m_ctx) : SizeType{0};
        const SizeType wstart =
            n_new >= m_ctx ? SizeType{0} : ((m_hist_head + m_hist_len) % m_ctx);
        const SizeType h_off = beam * m_nchans * m_ctx;
        const dim3 grid(blocks_for(static_cast<int64_t>(count)),
                        grid_y(static_cast<int64_t>(m_nchans)));
        bit_pack_utils::dispatch_nbits(
            nbits,
            [&]<unsigned NB>() {
                const uint8_t* kp =
                    m_kill_d.capacity() > 0 ? m_kill_d.data() : nullptr;
                if (m_hist_u8.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint8_t>
                        <<<grid, kBlock, 0, st>>>(
                            data_b, static_cast<int64_t>(row_len), kp,
                            m_hist_u8.data() + h_off,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count));
                } else if (m_hist_u16.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint16_t>
                        <<<grid, kBlock, 0, st>>>(
                            data_b, static_cast<int64_t>(row_len), kp,
                            m_hist_u16.data() + h_off,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count));
                } else {
                    kernel_update_history_ring<static_cast<int>(NB), float>
                        <<<grid, kBlock, 0, st>>>(
                            data_b, static_cast<int64_t>(row_len), kp,
                            hist() + h_off, static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_ctx),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count));
                }
            },
            "DDMTFFT (" DMT_GPU_NAME ")");
    }
};

} // namespace

std::unique_ptr<detail::DDMTFFTEngine>
detail::make_ddmt_fft_gpu(const plans::DDMTPlan& plan,
                          const detail::DDMTFFTEngineConfig& cfg) {
    return std::make_unique<DDMTFFTCudaEngine>(plan, cfg);
}

} // namespace dmt::algorithms
