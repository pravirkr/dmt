#include "dmt/algorithms/fdmt_fft.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/fdmt_fft_common.hpp"
#include "dmt/fdmt_fft_tree.hpp"
#include "dmt/fft_cuda.cuh"
#include "dmt/fourier_gpu.cuh"
#include "dmt/fourier_history.hpp"
#include "dmt/gpu_compat.cuh"
#include "dmt/gpu_planned_vector.cuh"
#include "dmt/gpu_utils.cuh"
#include "dmt/host_staging.cuh"
#include "dmt/logging.hpp"
#include "dmt/modes.hpp"

// FDMT-FFT on the GPU.
//
// Every frequency bin runs the same tree, node = tail + head * W^(s * k), so
// the tree is run as programs over tiles of 32 bins (one bin per lane): each
// warp applies one merge to 32 bins at a time, so the merge list is read
// once per 32 bins. The tree is cut into stages (fdmt_fft_tree.hpp); a
// stage's programs keep their intermediate levels in shared memory and only
// the stage boundaries go through device memory. At the reference point
// (4096 channels, 2049 trials) that is two stages, meeting near level 7:
// about 90 KB of device traffic per bin instead of ~770 KB for a
// level-by-level tree. Per call and overlap-save segment (the segment rule
// every engine shares):
//
//   1. fill the channel windows (float or packed input, history, kill mask)
//   2. R2C of every channel row                 spectra [beam][chan][bins]
//   3. tree stages                              out_spec [beam][dm][bins]
//   4. C2R of every DM row, trimmed into the output
//
// Phases W^(s k) = exp(-2 pi i s k / N) come from an exact 0.64 fixed-point
// turn count per shift (s / N mod 1), multiplied by k modulo 2^64, then
// sincospi: no tables, no FP64, integer and fractional shifts alike. 1/N is
// folded into the level-0 windows.
//
// The stepper (reset/advance/view/finalize) runs one single-level stage per
// advance on full-width state at the single-transform length, allocated on
// first use.

namespace dmt::algorithms {

namespace {

using fourier_gpu::blocks_for;
using fourier_gpu::cfma;
using fourier_gpu::cmul;
using fourier_gpu::DevBuf;
using fourier_gpu::grid_y;
using fourier_gpu::kBlock;
using fourier_gpu::kMaxGridY;
using fourier_gpu::phase_fixed;
using fourier_gpu::phasor;

constexpr int kTileBins     = 32;  // bins per program tile (one per lane)
constexpr int kStageThreads = 768; // 24 warps: two blocks/SM (odd-N fallback)
constexpr int kPairStageThreads =
    1024; // 32 warps: high occupancy at 1 block/SM
// Intermediate nodes per program (two shared-memory buffers of 32 bins).
constexpr SizeType kNodeBudget = 96;
// Output nodes per program (bounds the work of one block).
constexpr SizeType kMaxOut = 512;
// Rows per C2R batch of the stepper views.
constexpr SizeType kViewBatch = 256;

// Sample s of row `row` of the input: float32 (NB = 32) or packed at NB bits.
template <int NB>
__device__ __forceinline__ float read_sample(const void* __restrict__ src,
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

// Transform input of one segment: window row (beam, chan) sample t is v[p0 +
// t] of v = [zeros(z) | history (lov) | block (nsamps) | zeros...]. History is
// a circular ring of length `lov` starting at `hist_head`. Killed channels read
// as zero. row_len: floats (NB = 32) or bytes per input row.
template <int NB, typename HistT>
__global__ void kernel_fill(const void* __restrict__ src,
                            int64_t row_len,
                            const HistT* __restrict__ hist,
                            const uint8_t* __restrict__ keep,
                            float* __restrict__ win,
                            int64_t nrows,
                            int64_t row_base,
                            int nchans,
                            int64_t nsamps,
                            int64_t n_fft,
                            int64_t p0,
                            int64_t z,
                            int64_t lov,
                            int64_t hist_head,
                            float bias,
                            int64_t search_pos,
                            uint64_t eof_pos) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= n_fft) {
        return;
    }
    for (int64_t lrow = blockIdx.y; lrow < nrows; lrow += gridDim.y) {
        const int64_t row = row_base + lrow;
        const auto chan   = static_cast<int>(row % nchans);
        const auto q      = p0 + t;
        float v           = 0.0F;
        if (keep == nullptr || keep[chan] != 0) {
            if (q >= z && q < z + lov) {
                int64_t hi = (q - z) + hist_head;
                if (hi >= lov) {
                    hi -= lov;
                }
                if constexpr (std::is_same_v<HistT, float>) {
                    v = hist[(row * lov) + hi];
                } else {
                    const int64_t st = search_pos + (q - z - lov);
                    if (st >= 0 && static_cast<uint64_t>(st) < eof_pos) {
                        v = static_cast<float>(hist[(row * lov) + hi]) - bias;
                    }
                }
            } else if (q >= z + lov && q < z + lov + nsamps && src != nullptr) {
                const int64_t st = search_pos + (q - z - lov);
                if (eof_pos == UINT64_MAX ||
                    (st >= 0 && static_cast<uint64_t>(st) < eof_pos)) {
                    v = read_sample<NB>(src, row, row_len, q - z - lov) - bias;
                }
            }
        }
        win[(lrow * n_fft) + t] = v;
    }
}

// In-place circular-ring history update: writes `count = min(nsamps, len)`
// newest samples from `src[src_off .. src_off + count)` into circular slots
// `(write_start + i) % len` of `hist`. Samples >= n_valid and killed channels
// write zero.
template <int NB, typename HistT>
__global__ void kernel_update_history_ring(const void* __restrict__ src,
                                           int64_t row_len,
                                           const uint8_t* __restrict__ keep,
                                           HistT* __restrict__ hist,
                                           int64_t nrows,
                                           int64_t nchans,
                                           int64_t len,
                                           int64_t write_start,
                                           int64_t src_off,
                                           int64_t count,
                                           int64_t n_valid,
                                           float bias) {
    const auto i =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= count) {
        return;
    }
    int64_t dst = write_start + i;
    if (dst >= len) {
        dst -= len;
    }
    const int64_t s = src_off + i;
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const bool killed = keep != nullptr && keep[row % nchans] == 0;
        if (killed || s >= n_valid || src == nullptr) {
            hist[(row * len) + dst] = HistT{0};
        } else if constexpr (std::is_same_v<HistT, float>) {
            hist[(row * len) + dst] =
                read_sample<NB>(src, row, row_len, s) - bias;
        } else {
            hist[(row * len) + dst] =
                static_cast<HistT>(read_sample<NB>(src, row, row_len, s));
        }
    }
}

// Level-0 windows W0[s][k] = (box ? box_wf[s] * sum_{u <= s} W^(u k) :
// W^(s k)) / N, box_wf[s] the box-mean weight of a box of s + 1 samples
// (fdmt_box_weights.hpp).
__global__ void
kernel_level0_windows(const unsigned long long* __restrict__ sfx,
                      float2* __restrict__ w0,
                      int dt0_max,
                      int nb,
                      const float* __restrict__ box_wf,
                      float norm) {
    const auto k = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (k >= nb) {
        return;
    }
    float2 acc{0.0F, 0.0F};
    for (int s = 0; s <= dt0_max; ++s) {
        const float2 w = phasor(sfx[s], static_cast<unsigned>(k));
        acc.x += w.x;
        acc.y += w.y;
        const float2 v    = box_wf != nullptr ? acc : w;
        const float scale = box_wf != nullptr ? norm * box_wf[s] : norm;
        w0[(static_cast<int64_t>(s) * nb) + k] = {v.x * scale, v.y * scale};
    }
}

// chan_dm plans: window u = (box ? box_wf[s_u] * sum_{d <= s_u}
// W^((lag_u + d) k) : W^(lag_u k)) / N, (lag_u, s_u) = win[2u], win[2u + 1].
__global__ void
kernel_level0_windows_lag(const unsigned long long* __restrict__ sfx,
                          float2* __restrict__ w0,
                          const int* __restrict__ win,
                          int nwin,
                          int nb,
                          const float* __restrict__ box_wf,
                          float norm) {
    const auto k = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (k >= nb) {
        return;
    }
    for (int u = 0; u < nwin; ++u) {
        const int lag = win[2 * u];
        const int sl  = win[(2 * u) + 1];
        float2 acc{0.0F, 0.0F};
        for (int d = 0; d <= sl; ++d) {
            const float2 w = phasor(sfx[lag + d], static_cast<unsigned>(k));
            acc.x += w.x;
            acc.y += w.y;
        }
        const float scale = box_wf != nullptr ? norm * box_wf[sl] : norm;
        w0[(static_cast<int64_t>(u) * nb) + k] = {acc.x * scale, acc.y * scale};
    }
}

// One tree stage (fdmt_fft_tree.hpp): program (prog_ids ? prog_ids[blockIdx.x]
// : blockIdx.x) on bins [32 * (blockIdx.y + tile0), + 32) of beam blockIdx.z.
// Warps take the ops of a level in turn; intermediate levels live in shared
// memory (two buffers of max_nodes x 32 bins, pointer-swapped in registers to
// avoid local stack spills), and the last level goes to `out` at local bin
// `k - out_k0` with stride `out_nb` and row offset `out_row_base`.
template <bool kL0>
__global__ void __launch_bounds__(kStageThreads)
    kernel_tree_stage(const uint32_t* __restrict__ out_begin,
                      const uint32_t* __restrict__ lvl_off,
                      const uint4* __restrict__ ops,
                      const uint32_t* __restrict__ prog_ids,
                      const unsigned long long* __restrict__ sfx,
                      const float2* __restrict__ in,
                      int64_t in_beam,
                      const uint32_t* __restrict__ l0_chan,
                      const uint32_t* __restrict__ l0_shift,
                      const float2* __restrict__ w0,
                      float2* __restrict__ out,
                      int64_t out_beam,
                      int64_t w0_nb,
                      int64_t in_nb,
                      int64_t out_nb,
                      int64_t in_k0,
                      int64_t out_k0,
                      uint32_t out_row_base,
                      int nlev,
                      int max_nodes,
                      int tile0,
                      int64_t half_m,
                      unsigned long long s1) {
    extern __shared__ float2 smem[];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int nwarp = static_cast<int>(blockDim.x) >> 5;
    const auto p    = static_cast<int64_t>(
        prog_ids != nullptr ? prog_ids[blockIdx.x] : blockIdx.x);
    const auto k =
        ((static_cast<int64_t>(blockIdx.y) + tile0) * kTileBins) + lane;
    const auto beam     = static_cast<int64_t>(blockIdx.z);
    const float2* src   = in + (beam * in_beam);
    float2* dst         = out + (beam * out_beam);
    float2* prev        = smem + (static_cast<int64_t>(max_nodes) * 32);
    float2* next        = smem;
    const uint32_t* off = lvl_off + (p * nlev);
    const uint32_t ob   = out_begin[p] - out_row_base;
    // kL0 with half_m > 0: `in` holds the length-M complex FFTs of the
    // channel rows read as x[2n] + i x[2n + 1] (M = N / 2); bin k of the
    // real FFT is E + W^k O from Z[k] and conj(Z[M - k]).
    const float2 wk = (kL0 && half_m > 0) ? phasor(s1, static_cast<unsigned>(k))
                                          : float2{1.0F, 0.0F};
    for (int lev = 0; lev < nlev; ++lev) {
        const uint32_t o0 = off[lev];
        const uint32_t o1 = off[lev + 1];
        const bool last   = lev == nlev - 1;
        const auto fetch  = [&](uint32_t idx) -> float2 {
            if (lev == 0) {
                if constexpr (kL0) {
                    const float2 w =
                        w0[(static_cast<int64_t>(l0_shift[idx]) * w0_nb) + k];
                    if (half_m == 0) {
                        return cmul(
                            src[(static_cast<int64_t>(l0_chan[idx]) * in_nb) +
                                (k - in_k0)],
                            w);
                    }
                    if (k > half_m) {
                        return float2{0.0F, 0.0F};
                    }
                    const float2* z =
                        src + (static_cast<int64_t>(l0_chan[idx]) * half_m);
                    const float2 a  = z[k == half_m ? 0 : k];
                    const float2 bz = z[k == 0 ? 0 : half_m - k];
                    // E = (a + conj(bz)) / 2, D = (a - conj(bz)) / 2,
                    // O = -i D, X = E + W^k O.
                    const float2 e{0.5F * (a.x + bz.x), 0.5F * (a.y - bz.y)};
                    const float2 d{0.5F * (a.x - bz.x), 0.5F * (a.y + bz.y)};
                    const float2 x = cfma(e, float2{d.y, -d.x}, wk);
                    return cmul(x, w);
                } else {
                    return src[(static_cast<int64_t>(idx) * in_nb) +
                               (k - in_k0)];
                }
            }
            return prev[(static_cast<int64_t>(idx) * 32) + lane];
        };
        for (uint32_t j = o0 + warp; j < o1; j += nwarp) {
            const uint4 op = ops[j];
            float2 r       = fetch(op.x);
            if (op.y != fdmt_fft::kTreeCopy) {
                r = cfma(r, fetch(op.y),
                         phasor(sfx[op.z], static_cast<unsigned>(k)));
            }
            if (last) {
                dst[((static_cast<int64_t>(ob) + (j - o0)) * out_nb) +
                    (k - out_k0)] = r;
            } else {
                next[(static_cast<int64_t>(j - o0) * 32) + lane] = r;
            }
        }
        __syncthreads();
        float2* tmp = prev;
        prev        = next;
        next        = tmp;
    }
}

// Mirror-pair tree stage (even N, M = N/2): each lane processes BOTH bin k and
// its Hermitian mirror M - k (0 <= k <= M/2) in float4 {re_k, im_k, re_m,
// im_m}. Stage 0 unpacks both X[k] and X[M-k] from ONE pair of Z[k], Z[M-k]
// loads; merges compute phasor W^{s k} once and derive W^{s(M-k)} = c_m[sid] *
// conj(w); when kFusedOut is true, the final level fuses the real-FFT C2R
// preprocess directly into Z_out[0..M-1] (deleting cuFFT's preprocess_kernel +
// hermitian_edges).
template <bool kL0, bool kFusedOut>
__global__ void __launch_bounds__(kPairStageThreads)
    kernel_tree_stage_pair(const uint32_t* __restrict__ out_begin,
                           const uint32_t* __restrict__ lvl_off,
                           const uint4* __restrict__ ops,
                           const uint32_t* __restrict__ prog_ids,
                           const unsigned long long* __restrict__ sfx,
                           const float2* __restrict__ c_m,
                           const float2* __restrict__ in_csrc,
                           const float4* __restrict__ in_mid,
                           const uint32_t* __restrict__ l0_chan,
                           const uint32_t* __restrict__ l0_shift,
                           const float2* __restrict__ w0,
                           float4* __restrict__ out_mid,
                           float2* __restrict__ out_z,
                           int64_t w0_nb,
                           int64_t in_np,
                           int64_t out_np,
                           int64_t in_p0,
                           int64_t out_p0,
                           uint32_t out_row_base,
                           int nlev,
                           int max_nodes,
                           int tile0,
                           int64_t half_m,
                           unsigned long long s1) {
    extern __shared__ float4 smem_p[];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int nwarp = static_cast<int>(blockDim.x) >> 5;
    const auto p    = static_cast<int64_t>(
        prog_ids != nullptr ? prog_ids[blockIdx.x] : blockIdx.x);
    const auto k =
        ((static_cast<int64_t>(blockIdx.y) + tile0) * kTileBins) + lane;
    const int64_t n_pairs = (half_m / 2) + 1;
    const bool valid_k    = k < n_pairs;
    const int64_t km      = valid_k ? (half_m - k) : int64_t{0};
    float4* prev          = smem_p + (static_cast<int64_t>(max_nodes) * 32);
    float4* next          = smem_p;
    const uint32_t* off   = lvl_off + (p * nlev);
    const uint32_t ob     = out_begin[p] - out_row_base;
    const float2 wk       = ((kL0 || kFusedOut) && valid_k)
                                ? phasor(s1, static_cast<unsigned>(k))
                                : float2{1.0F, 0.0F};
    for (int lev = 0; lev < nlev; ++lev) {
        const uint32_t o0 = off[lev];
        const uint32_t o1 = off[lev + 1];
        const bool last   = lev == nlev - 1;
        const auto fetch  = [&](uint32_t idx) -> float4 {
            if (lev == 0) {
                if constexpr (kL0) {
                    if (!valid_k) {
                        return {0.0F, 0.0F, 0.0F, 0.0F};
                    }
                    const float2* z =
                        in_csrc + (static_cast<int64_t>(l0_chan[idx]) * half_m);
                    const float2 a  = z[k];
                    const float2 bz = z[k == 0 ? 0 : km];
                    const float2 e{0.5F * (a.x + bz.x), 0.5F * (a.y - bz.y)};
                    const float2 d{0.5F * (a.x - bz.x), 0.5F * (a.y + bz.y)};
                    const float2 t = cmul(float2{d.y, -d.x}, wk);
                    const float2 xk{e.x + t.x, e.y + t.y};
                    const float2 xm{e.x - t.x, t.y - e.y};
                    const int64_t wb =
                        static_cast<int64_t>(l0_shift[idx]) * w0_nb;
                    const float2 rk = cmul(xk, w0[wb + k]);
                    const float2 rm = cmul(xm, w0[wb + km]);
                    return {rk.x, rk.y, rm.x, rm.y};
                } else {
                    return in_mid[(static_cast<int64_t>(idx) * in_np) +
                                  (k - in_p0)];
                }
            }
            return prev[(static_cast<int64_t>(idx) * 32) + lane];
        };
        for (uint32_t j = o0 + warp; j < o1; j += nwarp) {
            const uint4 op = ops[j];
            float4 r       = fetch(op.x);
            if (op.y != fdmt_fft::kTreeCopy) {
                const float4 h  = fetch(op.y);
                const float2 w  = phasor(sfx[op.z], static_cast<unsigned>(k));
                const float2 wm = cmul(c_m[op.z], float2{w.x, -w.y});
                const float2 rk = cfma(float2{r.x, r.y}, float2{h.x, h.y}, w);
                const float2 rm = cfma(float2{r.z, r.w}, float2{h.z, h.w}, wm);
                r               = {rk.x, rk.y, rm.x, rm.y};
            }
            if (last) {
                if constexpr (kFusedOut) {
                    if (valid_k) {
                        float2 xk{r.x, r.y};
                        float2 xm{r.z, r.w};
                        if (k == 0) {
                            xk.y = 0.0F;
                            xm.y = 0.0F;
                        }
                        // Unnormalized factor-2 C2R preprocess so
                        // C2CBackward(M) matches C2R(N) directly without a
                        // separate kernel.
                        const float2 E{xk.x + xm.x, xk.y - xm.y};
                        const float2 D{xk.x - xm.x, xk.y + xm.y};
                        const float2 O = cmul(float2{wk.x, -wk.y}, D);
                        float2* row =
                            out_z +
                            ((static_cast<int64_t>(ob) + (j - o0)) * half_m);
                        row[k] = {E.x - O.y, E.y + O.x};
                        if (k > 0 && k < km) {
                            row[km] = {E.x + O.y, O.x - E.y};
                        }
                    }
                } else {
                    out_mid[((static_cast<int64_t>(ob) + (j - o0)) * out_np) +
                            (k - out_p0)] = r;
                }
            } else {
                next[(static_cast<int64_t>(j - o0) * 32) + lane] = r;
            }
        }
        __syncthreads();
        float4* tmp = prev;
        prev        = next;
        next        = tmp;
    }
}

// Level-0 state (stepper): state[beam][node][k] = spectrum * window.
// Bins >= n_bins are zeroed (padding up to nb).
__global__ void kernel_level0_state(const float2* __restrict__ spec,
                                    const uint32_t* __restrict__ l0_chan,
                                    const uint32_t* __restrict__ l0_shift,
                                    const float2* __restrict__ w0,
                                    float2* __restrict__ state,
                                    int64_t nodes,
                                    int64_t n_bins,
                                    int64_t nb,
                                    int64_t spec_beam,
                                    int64_t state_beam,
                                    int64_t nbeams) {
    const auto k =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (k >= nb) {
        return;
    }
    for (int64_t beam = blockIdx.z; beam < nbeams; beam += gridDim.z) {
        for (int64_t n = blockIdx.y; n < nodes; n += gridDim.y) {
            state[(beam * state_beam) + (n * nb) + k] =
                k < n_bins
                    ? cmul(spec[(beam * spec_beam) +
                                (static_cast<int64_t>(l0_chan[n]) * nb) + k],
                           w0[(static_cast<int64_t>(l0_shift[n]) * nb) + k])
                    : float2{0.0F, 0.0F};
        }
    }
}

// Copies `nrows` spectrum rows (stride nb).
__global__ void kernel_copy_rows(const float2* __restrict__ src,
                                 float2* __restrict__ dst,
                                 int64_t nrows,
                                 int64_t nb) {
    const auto k =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (k >= nb) {
        return;
    }
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        dst[(row * nb) + k] = src[(row * nb) + k];
    }
}

// ---- host helpers ----

template <typename T> cuda::std::span<T> to_cuda(DeviceSpan<T> span) {
    return {span.data(), span.size()};
}

cudaStream_t to_cuda(Stream stream) {
    return static_cast<cudaStream_t>(stream.native);
}

bool valid_nbits(SizeType nbits) {
    return nbits == 1 || nbits == 2 || nbits == 4 || nbits == 8 || nbits == 16;
}

// Device image of a list of tree stages (one upload).
struct StagesD {
    struct Stage {
        SizeType level_in;
        SizeType level_out;
        SizeType nprog;
        SizeType nlev;
        SizeType max_nodes;
        SizeType out_off; // offsets into the flat arrays
        SizeType lvl_off;
        SizeType ops_off;
    };
    std::vector<Stage> stages;
    DevBuf<uint32_t> out_begin;
    DevBuf<uint32_t> lvl_off;
    DevBuf<uint4> ops;
    DevBuf<uint32_t> prog_order; // per-stage programs sorted by descending ops

    [[nodiscard]] SizeType bytes() const noexcept {
        return out_begin.bytes() + lvl_off.bytes() + ops.bytes() +
               prog_order.bytes();
    }

    void build(const std::vector<fdmt_fft::TreeStage>& ts) {
        std::vector<uint32_t> ob;
        std::vector<uint32_t> lo;
        std::vector<uint4> op;
        std::vector<uint32_t> po;
        stages.clear();
        for (const auto& s : ts) {
            const SizeType np = s.nprograms();
            const SizeType nl = s.nlevels();
            stages.push_back({
                .level_in  = s.level_in,
                .level_out = s.level_out,
                .nprog     = np,
                .nlev      = nl,
                .max_nodes = s.max_nodes,
                .out_off   = ob.size(),
                .lvl_off   = lo.size(),
                .ops_off   = op.size(),
            });
            ob.insert(ob.end(), s.out_begin.begin(), s.out_begin.end());
            lo.insert(lo.end(), s.lvl_off.begin(), s.lvl_off.end());
            for (const auto& o : s.ops) {
                op.push_back({o.tail, o.head, o.sid, 0U});
            }
            std::vector<uint32_t> ord(np);
            for (SizeType p = 0; p < np; ++p) {
                ord[p] = static_cast<uint32_t>(p);
            }
            std::stable_sort(
                ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    const auto ca = s.lvl_off[(a + 1) * nl] - s.lvl_off[a * nl];
                    const auto cb = s.lvl_off[(b + 1) * nl] - s.lvl_off[b * nl];
                    return ca > cb;
                });
            po.insert(po.end(), ord.begin(), ord.end());
        }
        out_begin.upload(ob);
        lvl_off.upload(lo);
        ops.upload(op);
        prog_order.upload(po);
    }
};

// One transform length: strip-mined FFT plans sharing one cuFFT work area,
// phase and window tables.
struct Geo {
    SizeType n_fft{};
    SizeType n_bins{};
    SizeType nb{};      // spectrum row distance: n_bins rounded up to the tile
    SizeType n_pairs{}; // even N: (N/2)/2 + 1 Hermitian bin pairs
    SizeType npb{};     // n_pairs rounded up to kTileBins
    utils::BatchedCUFFT r2c; // nbeams * nchans rows (lazy when half is used)
    utils::BatchedCUFFT c2r; // nbeams * ndms rows (lazy when half_inv is used)
    // Even N: forward/inverse transforms as in-place length-N/2 C2C of the
    // real rows (unpack/preprocess fused into the first/last tree stages).
    utils::BatchedCUFFT half;
    utils::BatchedCUFFT half_inv;
    DevBuf<uint8_t> work;           // shared cuFFT work area across plans
    unsigned long long s1{};        // phase_fixed(1, N)
    DevBuf<unsigned long long> sfx; // per merge sid
    DevBuf<float2> c_m;             // per merge sid: exp(-i pi shift)
    DevBuf<float2> w0;              // [dt0_max + 1][nb]

    [[nodiscard]] SizeType table_bytes() const noexcept {
        return sfx.bytes() + c_m.bytes() + w0.bytes();
    }
    [[nodiscard]] SizeType max_plan_work() const noexcept {
        return std::max({r2c.max_workspace_bytes(), c2r.max_workspace_bytes(),
                         half.max_workspace_bytes(),
                         half_inv.max_workspace_bytes()});
    }
    void bind_work() const {
        if (work.bytes() > 0 && work.data() != nullptr) {
            r2c.set_work_area(work.data(), work.bytes());
            c2r.set_work_area(work.data(), work.bytes());
            half.set_work_area(work.data(), work.bytes());
            half_inv.set_work_area(work.data(), work.bytes());
        }
    }
    // The shared cuFFT work area.
    [[nodiscard]] SizeType fft_bytes() const noexcept { return work.bytes(); }
};

class FDMTFFTCudaEngine final : public detail::FDMTFFTEngine {
public:
    // Keep the host-span overload visible next to the device one below.
    using detail::FDMTFFTEngine::execute_search;

    FDMTFFTCudaEngine(const plans::FDMTPlan& plan,
                      const detail::FDMTFFTEngineConfig& cfg)
        : m_nchans(plan.get_nchans()),
          m_nsamps(plan.get_nsamps()),
          m_nbeams(cfg.nbeams),
          m_device_id(cfg.exec.device),
          m_use_box_smearing(cfg.use_box_smearing),
          m_mode(cfg.mode),
          m_frac(cfg.fractional_delays),
          m_search(cfg.search),
          m_search_nbits(cfg.search_nbits),
          m_search_mean(cfg.search_mean),
          m_max_segment(cfg.max_segment),
          m_max_dm_batch(cfg.max_dm_batch),
          m_max_slab_bins(cfg.max_slab_bins),
          m_strip_elems(cfg.max_strip_elems > 0 ? cfg.max_strip_elems
                                                : utils::kTargetFFTStripElems),
          m_plan(&plan),
          m_host(cfg.exec.device) {
        if (m_nbeams == 0) {
            throw std::invalid_argument("FDMTFFT: nbeams must be positive");
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        {
            // Deferred: every device buffer, table upload, level-0 window
            // and cuFFT work area waits for allocate().
            const gpu_utils::DeferScope defer(cfg.defer_allocation ? &m_deferred
                                                                   : nullptr);
            initialize(cfg.kill_mask);
        }
        if (!cfg.defer_allocation) {
            set_kernel_attributes();
            m_allocated = true;
        }
    }

    // Kernel attributes are process state: set once the engine allocates,
    // never by an estimate.
    void set_kernel_attributes() const {
        if (m_use_pair) {
            for (const auto kernel : {kernel_tree_stage_pair<true, false>,
                                      kernel_tree_stage_pair<false, false>,
                                      kernel_tree_stage_pair<false, true>,
                                      kernel_tree_stage_pair<true, true>}) {
                gpu_utils::raise_dynamic_smem(kernel, m_stage_smem,
                                              "FDMTFFT (" DMT_GPU_NAME
                                              "): shared-memory opt-in");
            }
        } else {
            for (const auto kernel :
                 {kernel_tree_stage<true>, kernel_tree_stage<false>}) {
                gpu_utils::raise_dynamic_smem(kernel, m_stage_smem,
                                              "FDMTFFT (" DMT_GPU_NAME
                                              "): shared-memory opt-in");
            }
        }
    }

    void allocate() override {
        if (m_allocated) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto planned = memory_usage();
        const auto before  = gpu_utils::device_memory_info();
        gpu_utils::check_free_memory("FDMTFFT (" DMT_GPU_NAME ")",
                                     planned.total(), before,
                                     gpu_utils::kAdviceBudget);
        try {
            m_deferred.materialize();
            for (const auto& fill : m_after_alloc) {
                fill();
            }
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure("FDMTFFT (" DMT_GPU_NAME ")",
                                                planned.total(), before, e,
                                                gpu_utils::kAdviceBudget);
        }
        m_after_alloc.clear();
        set_kernel_attributes();
        const auto got = memory_usage();
        if (got.plan != planned.plan || got.state != planned.state ||
            got.history != planned.history ||
            got.workspace != planned.workspace) {
            throw std::logic_error(
                "FDMTFFT (" DMT_GPU_NAME
                "): allocation differs from the planned sizes");
        }
        m_allocated = true;
    }

    ~FDMTFFTCudaEngine() override {
        const gpu_utils::ScopedDevice dev(m_device_id,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_device_work.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
        if (m_util_stream != nullptr) {
            (void)cudaStreamDestroy(m_util_stream);
        }
    }

    FDMTFFTCudaEngine(const FDMTFFTCudaEngine&)            = delete;
    FDMTFFTCudaEngine& operator=(const FDMTFFTCudaEngine&) = delete;
    FDMTFFTCudaEngine(FDMTFFTCudaEngine&&)                 = delete;
    FDMTFFTCudaEngine& operator=(FDMTFFTCudaEngine&&)      = delete;

    // ---- execute ----

    void execute(std::span<const float> waterfall,
                 std::span<float> dmt) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_sizes(waterfall.size(), dmt.size(), "execute");
        const SizeType beam_in  = m_nchans * m_nsamps;
        const SizeType beam_out = m_ndms * m_nsamps_out;
        reserve_synced(m_in_d, beam_in, "host input staging");
        reserve_synced(m_out_d, beam_out, "host output staging");
        const auto s = host_begin();
        flush_hist_zero(s);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            m_host.to_device(m_in_d.data(), waterfall.data() + (b * beam_in),
                             beam_in * sizeof(float));
            run_beam(
                b,
                Input{.data = m_in_d.data(), .row_len = m_nsamps, .nbits = 32},
                m_out_d.data(), s);
            const gpu_host::ChunkedStager::Segment seg{
                dmt.data() + (b * beam_out), m_out_d.data(),
                beam_out * sizeof(float)};
            m_host.to_host(std::span(&seg, 1));
        }
        advance_hist_head();
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
    }

    void execute(std::span<const uint8_t> packed,
                 SizeType nbits,
                 bool time_major,
                 std::span<float> dmt) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_nbits(nbits, time_major ? "execute_time_major" : "execute");
        const auto bytes = time_major ? tm_bytes(nbits) : cm_bytes(nbits);
        if (packed.size() != bytes) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected {} packed bytes, got {}",
                            time_major ? "execute_time_major" : "execute",
                            bytes, packed.size()));
        }
        check_out(dmt.size(), "execute");
        const SizeType beam_bytes = bytes / m_nbeams;
        const SizeType beam_out   = m_ndms * m_nsamps_out;
        reserve_synced(m_packed_d, beam_bytes, "packed input staging");
        if (time_major) {
            reserve_synced(m_unpacked_d, m_nchans * m_nsamps,
                           "time-major unpack staging");
        }
        reserve_synced(m_out_d, beam_out, "host output staging");
        const auto s = host_begin();
        flush_hist_zero(s);
        for (SizeType b = 0; b < m_nbeams; ++b) {
            m_host.to_device(m_packed_d.data(),
                             packed.data() + (b * beam_bytes), beam_bytes);
            Input in_b{};
            if (time_major) {
                fourier_gpu::unpack_time_major(m_packed_d.data(),
                                               m_unpacked_d.data(), nbits, 1,
                                               m_nchans, m_nsamps, s);
                in_b = Input{.data    = m_unpacked_d.data(),
                             .row_len = m_nsamps,
                             .nbits   = 32};
            } else {
                in_b = packed_input(m_packed_d.data(), nbits);
            }
            run_beam(b, in_b, m_out_d.data(), s);
            const gpu_host::ChunkedStager::Segment seg{
                dmt.data() + (b * beam_out), m_out_d.data(),
                beam_out * sizeof(float)};
            m_host.to_host(std::span(&seg, 1));
        }
        advance_hist_head();
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
    }

    void execute(DeviceSpan<const float> d_waterfall,
                 DeviceSpan<float> d_dmt,
                 Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_sizes(d_waterfall.size(), d_dmt.size(), "execute");
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        run(Input{.data = d_waterfall.data(), .row_len = m_nsamps, .nbits = 32},
            d_dmt.data(), s);
        work.mark();
    }

    void execute_search(std::span<const float> waterfall,
                        detail::FDMTSearchSink& sink) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        if (waterfall.size() != m_nbeams * m_nchans * m_nsamps) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} samples, got {}",
                m_nbeams * m_nchans * m_nsamps, waterfall.size()));
        }
        const SizeType beam_in = m_nchans * m_nsamps;
        reserve_synced(m_in_d, beam_in, "host search input staging");
        gpu_utils::ScopedDeviceWork work(m_device_work, nullptr);
        flush_hist_zero(nullptr);
        if (m_valid_nsamps < m_nsamps) {
            m_eof_pos = std::min(m_eof_pos, m_search_pos + m_valid_nsamps);
        }
        for (SizeType b = 0; b < m_nbeams; ++b) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(m_in_d.data(), waterfall.data() + (b * beam_in),
                                beam_in * sizeof(float), cudaMemcpyHostToDevice,
                                nullptr),
                "FDMTFFT (" DMT_GPU_NAME "): upload float search block");
            run_beam(
                b,
                Input{.data = m_in_d.data(), .row_len = m_nsamps, .nbits = 32},
                nullptr, nullptr, &sink);
        }
        advance_hist_head();
        m_search_pos += m_nsamps;
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
        work.mark();
        gpu_utils::check_gpu_call(cudaStreamSynchronize(nullptr),
                                  "FDMTFFT (" DMT_GPU_NAME
                                  "): sync float search");
    }

    void execute_search(DeviceSpan<const float> d_waterfall,
                        detail::FDMTSearchSink& sink,
                        Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        if (d_waterfall.size() != m_nbeams * m_nchans * m_nsamps) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} samples, got {}",
                m_nbeams * m_nchans * m_nsamps, d_waterfall.size()));
        }
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        run(Input{.data = d_waterfall.data(), .row_len = m_nsamps, .nbits = 32},
            nullptr, s, &sink);
        work.mark();
    }

    void execute_search(std::span<const uint8_t> packed,
                        SizeType nbits,
                        detail::FDMTSearchSink& sink) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        check_nbits(nbits, "execute_search");
        const auto bytes = cm_bytes(nbits);
        if (packed.size() != bytes) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} packed bytes, got {}",
                bytes, packed.size()));
        }
        const SizeType beam_bytes = bytes / m_nbeams;
        reserve_synced(m_packed_d, beam_bytes, "packed search input staging");
        gpu_utils::ScopedDeviceWork work(m_device_work, nullptr);
        flush_hist_zero(nullptr);
        if (m_valid_nsamps < m_nsamps) {
            m_eof_pos = std::min(m_eof_pos, m_search_pos + m_valid_nsamps);
        }
        for (SizeType b = 0; b < m_nbeams; ++b) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(m_packed_d.data(),
                                packed.data() + (b * beam_bytes), beam_bytes,
                                cudaMemcpyHostToDevice, nullptr),
                "FDMTFFT (" DMT_GPU_NAME "): upload packed search block");
            Input in_b = packed_input(m_packed_d.data(), nbits);
            in_b.bias  = m_search_mean;
            run_beam(b, in_b, nullptr, nullptr, &sink);
        }
        advance_hist_head();
        m_search_pos += m_nsamps;
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
        work.mark();
        gpu_utils::check_gpu_call(cudaStreamSynchronize(nullptr),
                                  "FDMTFFT (" DMT_GPU_NAME
                                  "): sync packed search");
    }

    void execute_search(DeviceSpan<const uint8_t> d_packed,
                        SizeType nbits,
                        detail::FDMTSearchSink& sink,
                        Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        check_nbits(nbits, "execute_search");
        const auto bytes = cm_bytes(nbits);
        if (d_packed.size() != bytes) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::execute_search: expected {} packed bytes, got {}",
                bytes, d_packed.size()));
        }
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        Input in = packed_input(d_packed.data(), nbits);
        in.bias  = m_search_mean;
        run(in, nullptr, s, &sink);
        work.mark();
    }

    void execute_search_zero(detail::FDMTSearchSink& sink) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        if (m_mode != FDMTMode::kValid) {
            throw std::logic_error("FDMTFFT: search requires valid mode");
        }
        const SizeType saved = m_valid_nsamps;
        struct Guard {
            SizeType& slot;
            SizeType prev;
            ~Guard() { slot = prev; }
        } guard{m_valid_nsamps, saved};
        m_valid_nsamps = 0;
        gpu_utils::ScopedDeviceWork work(m_device_work, nullptr);
        const Input zero_in{.data    = nullptr,
                            .row_len = 0,
                            .nbits   = m_search_nbits,
                            .bias    = m_search_mean};
        run(zero_in, nullptr, nullptr, &sink);
        work.mark();
    }

    [[nodiscard]] bool stages_host_input() const noexcept override {
        return m_search;
    }
    [[nodiscard]] SizeType host_staging_bytes() const noexcept override {
        return (m_search && m_search_nbits == 32) ? m_in_d.bytes()
                                                  : SizeType{0};
    }

    [[nodiscard]] SizeType search_nbits() const noexcept override {
        return m_search ? m_search_nbits : SizeType{32};
    }

    void reset_search_history(Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        if (m_hist_len > 0) {
            zero_hist_async(s);
            m_hist_head = 0;
            m_hist_zero = false;
        }
        m_search_pos = 0;
        m_eof_pos    = std::numeric_limits<uint64_t>::max();
        work.mark();
    }

    [[nodiscard]] bool search_zero_supported() const noexcept override {
        return true;
    }

    [[nodiscard]] SizeType segment_nsamps() const noexcept override {
        return m_seg.hop;
    }

    [[nodiscard]] std::string selected_path() const override {
        if (m_dm_batch < m_ndms) {
            return fmt::format("fft-{} (seg={}, dm_batch={}, slab={})",
                               m_frac ? "frac" : "int", m_seg.hop, m_dm_batch,
                               m_slab_bins);
        }
        return fmt::format("fft-{} (seg={}, slab={})", m_frac ? "frac" : "int",
                           m_seg.hop, m_slab_bins);
    }

    void set_valid_nsamps(SizeType n_valid) noexcept override {
        m_valid_nsamps = n_valid;
    }

    [[nodiscard]] FDMTMemoryUsage memory_usage() const noexcept override {
        // The stepper's own geometry, when it is not the execute() one.
        const Geo* step           = m_step_geo_own.get();
        const SizeType geo_tables = (m_geo ? m_geo->table_bytes() : 0) +
                                    (step != nullptr ? step->table_bytes() : 0);
        const SizeType fft_work =
            (m_geo ? m_geo->fft_bytes() : 0) +
            (step != nullptr ? step->fft_bytes() : 0) +
            (m_view_c2r ? m_view_c2r->workspace_bytes() : 0);
        return {
            .plan    = m_l0_chan.bytes() + m_l0_shift.bytes() + m_keep.bytes() +
                       m_stages.bytes() + m_batch_progs.bytes() +
                       m_step_stages.bytes() + geo_tables,
            .state   = m_spec.bytes() + m_mid[0].bytes() + m_mid[1].bytes() +
                       m_out_spec.bytes() + m_step_spec.bytes() +
                       m_state[0].bytes() + m_state[1].bytes(),
            .history = m_hist.bytes() + m_hist_u8.bytes() + m_hist_u16.bytes(),
            .workspace = m_win.bytes() + m_c2r_buf.bytes() + m_in_d.bytes() +
                         m_out_d.bytes() + m_packed_d.bytes() +
                         m_unpacked_d.bytes() + m_step_win.bytes() +
                         m_step_time_d.bytes() + m_step_in_d.bytes() +
                         m_view_spec.bytes() + m_view_time.bytes() +
                         m_view_d.bytes() + fft_work,
            .output    = m_nbeams * m_plan->get_dmt_size() * sizeof(float),
            .pinned    = m_host.pinned_bytes(),
        };
    }

    void execute(DeviceSpan<const uint8_t> d_packed,
                 SizeType nbits,
                 bool time_major,
                 DeviceSpan<float> d_dmt,
                 Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        const char* what = time_major ? "execute_time_major" : "execute";
        check_nbits(nbits, what);
        const auto bytes = time_major ? tm_bytes(nbits) : cm_bytes(nbits);
        if (d_packed.size() != bytes) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected {} packed bytes, got {}",
                            what, bytes, d_packed.size()));
        }
        check_out(d_dmt.size(), what);
        const auto s = to_cuda(stream);
        if (time_major) {
            reserve_synced(m_unpacked_d, m_nchans * m_nsamps,
                           "time-major unpack staging");
            gpu_utils::ScopedDeviceWork work(m_device_work, s);
            flush_hist_zero(s);
            const SizeType beam_bytes = bytes / m_nbeams;
            const SizeType beam_out   = m_ndms * m_nsamps_out;
            for (SizeType b = 0; b < m_nbeams; ++b) {
                fourier_gpu::unpack_time_major(
                    d_packed.data() + (b * beam_bytes), m_unpacked_d.data(),
                    nbits, 1, m_nchans, m_nsamps, s);
                run_beam(b,
                         Input{.data    = m_unpacked_d.data(),
                               .row_len = m_nsamps,
                               .nbits   = 32},
                         d_dmt.data() + (b * beam_out), s);
            }
            advance_hist_head();
            gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME
                                            "): execute");
            work.mark();
        } else {
            gpu_utils::ScopedDeviceWork work(m_device_work, s);
            run(packed_input(d_packed.data(), nbits), d_dmt.data(), s);
            work.mark();
        }
    }

    // ---- stepper ----

    void reset(std::span<const float> waterfall,
               std::span<float> dmt) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_sizes(waterfall.size(), dmt.size(), "reset");
        const auto s = host_begin();
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        m_step_in_d.reserve(waterfall.size());
        m_host.to_device(m_step_in_d.data(), waterfall.data(),
                         waterfall.size_bytes());
        start_stepper(
            Input{.data = m_step_in_d.data(), .row_len = m_nsamps, .nbits = 32},
            out_stage(), s);
        work.mark();
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                  "FDMTFFT (" DMT_GPU_NAME "): reset");
        m_host_dmt = dmt;
    }

    void reset(std::span<const uint8_t> packed,
               SizeType nbits,
               std::span<float> dmt) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_nbits(nbits, "reset");
        if (packed.size() != cm_bytes(nbits)) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::reset: expected {} packed bytes, got {}",
                            cm_bytes(nbits), packed.size()));
        }
        check_out(dmt.size(), "reset");
        const auto s = host_begin();
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        m_step_in_d.reserve((packed.size() + 3) / 4);
        m_host.to_device(m_step_in_d.data(), packed.data(), packed.size());
        start_stepper(packed_input(m_step_in_d.data(), nbits), out_stage(), s);
        work.mark();
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                  "FDMTFFT (" DMT_GPU_NAME "): reset");
        m_host_dmt = dmt;
    }

    void reset(DeviceSpan<const float> d_waterfall,
               DeviceSpan<float> d_dmt,
               Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_sizes(d_waterfall.size(), d_dmt.size(), "reset");
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        start_stepper(
            Input{.data = d_waterfall.data(), .row_len = m_nsamps, .nbits = 32},
            d_dmt.data(), s);
        m_host_dmt = {};
        work.mark();
    }

    void reset(DeviceSpan<const uint8_t> d_packed,
               SizeType nbits,
               DeviceSpan<float> d_dmt,
               Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device_id);
        check_previous_block_finished();
        check_nbits(nbits, "reset");
        if (d_packed.size() != cm_bytes(nbits)) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::reset: expected {} packed bytes, got {}",
                            cm_bytes(nbits), d_packed.size()));
        }
        check_out(d_dmt.size(), "reset");
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        start_stepper(packed_input(d_packed.data(), nbits), d_dmt.data(), s);
        m_host_dmt = {};
        work.mark();
    }

    void advance(SizeType levels, Stream stream) override {
        require_stepper();
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto s = active(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        while (levels > 0 && m_level < total_levels() - 1) {
            const auto& st = m_step_stages.stages[m_level];
            launch_stage(m_step_stages, st, *m_step_geo, m_step_in, m_step_out,
                         m_max_coords * m_step_geo->nb,
                         m_max_coords * m_step_geo->nb, m_step_geo->nb,
                         m_step_geo->nb, 0, 0, 0, m_step_geo->nb / kTileBins, 0,
                         nullptr, st.nprog, m_nbeams, false, s);
            std::swap(m_step_in, m_step_out);
            ++m_level;
            m_view_valid = false;
            --levels;
        }
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): advance");
        work.mark();
    }

    void advance_until_remaining(SizeType remaining_levels,
                                 Stream stream) override {
        require_stepper();
        const auto total_lvl = total_levels();
        if (remaining_levels >= total_lvl) {
            return;
        }
        const SizeType target = total_lvl - 1 - remaining_levels;
        if (target > m_level) {
            advance(target - m_level, stream);
        }
    }

    void finalize(Stream stream) override {
        require_stepper();
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto s = active(stream);
        {
            gpu_utils::ScopedDeviceWork work(m_device_work, s);
            if (!is_finished()) {
                advance_until_remaining(0, Stream{s});
            }
            auto& g = *m_step_geo;
            // Root rows of every beam -> out_spec layout, then C2R per beam.
            const dim3 grid(blocks_for(static_cast<int64_t>(g.nb)),
                            grid_y(static_cast<int64_t>(m_ndms)));
            for (SizeType b = 0; b < m_nbeams; ++b) {
                kernel_copy_rows<<<grid, kBlock, 0, s>>>(
                    m_step_in + (b * m_max_coords * g.nb), m_step_out,
                    static_cast<int64_t>(m_ndms), static_cast<int64_t>(g.nb));
                inverse_rows_trimmed(g, m_step_out, m_step_time_d.data(),
                                     m_step_dmt + (b * m_ndms * m_nsamps_out),
                                     m_ndms, m_geom.skip, 0, m_nsamps_out,
                                     /*padded_c2r=*/false,
                                     /*use_half_inv=*/false, s);
            }
            if (m_mode == FDMTMode::kValid) {
                update_history(m_step_src, s);
            }
            gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME
                                            "): finalize");
            work.mark();
        }
        if (!m_host_dmt.empty()) {
            m_device_work.order(m_host.stream());
            host_finish(m_host_dmt);
            m_host_dmt = {};
        }
        m_initialized = false;
        m_view_valid  = false;
    }

    [[nodiscard]] SizeType current_level() const noexcept override {
        return m_level;
    }
    [[nodiscard]] SizeType num_subbands() const override {
        require_stepper();
        return m_plan->get_container().grids[m_level].size();
    }
    [[nodiscard]] bool is_finished() const noexcept override {
        return m_initialized && (m_level >= total_levels() - 1);
    }

    [[nodiscard]] DeviceSpan<const float>
    view_level_data_device() const override {
        require_stepper();
        materialize_view();
        const auto& shape = m_plan->get_container().state_shape[m_level];
        return {m_view_d.data(), shape.ncoords * view_nsamps(), device()};
    }

    [[nodiscard]] std::span<const float> view_level_data() const override {
        const float* v    = host_view();
        const auto& shape = m_plan->get_container().state_shape[m_level];
        return {v, shape.ncoords * view_nsamps()};
    }

    [[nodiscard]] FDMTSubbandView
    view_subband(SizeType subband_idx) const override {
        const auto dev    = view_subband_device(subband_idx);
        const float* view = host_view();
        const auto offset =
            static_cast<SizeType>(dev.data.data() - m_view_d.data());
        return FDMTSubbandView{
            .data = std::span<const float>(view + offset, dev.data.size()),
            .subband_idx = dev.subband_idx,
            .ndt         = dev.ndt,
            .nsamps      = dev.nsamps,
            .f_start     = dev.f_start,
            .f_end       = dev.f_end,
            .dt_grid     = dev.dt_grid,
            .chan_begin  = dev.chan_begin,
            .chan_end    = dev.chan_end,
            .staggered   = dev.staggered,
        };
    }

    [[nodiscard]] FDMTSubbandDeviceView
    view_subband_device(SizeType subband_idx) const override {
        require_stepper();
        materialize_view();
        const auto& plan_c = m_plan->get_container();
        const auto nsubs   = plan_c.grids[m_level].size();
        if (subband_idx >= nsubs) {
            throw std::out_of_range(fmt::format(
                "FDMTFFT: Subband index {} out of range ({} subbands)",
                subband_idx, nsubs));
        }
        const auto& grid    = plan_c.grids[m_level][subband_idx];
        const auto nsamps_v = view_nsamps();
        return FDMTSubbandDeviceView{
            .data = DeviceSpan<const float>(m_view_d.data() +
                                                (grid.coord_offset * nsamps_v),
                                            grid.ndt * nsamps_v, device()),
            .subband_idx = subband_idx,
            .ndt         = grid.ndt,
            .nsamps      = nsamps_v,
            .f_start     = grid.f_start,
            .f_end       = grid.f_end,
            .dt_grid     = std::span<const IndexType>(grid.dt_grid.data(),
                                                      grid.dt_grid.size()),
            .chan_begin  = grid.chan_begin,
            .chan_end    = grid.chan_end,
            .staggered   = grid.staggered,
        };
    }

    // ---- history ----

    void reset_history() noexcept override {
        m_search_pos = 0;
        // Abandons any unfinished stepper block along with its stream.
        m_host_dmt     = {};
        m_initialized  = false;
        m_view_valid   = false;
        m_view_h_valid = false;
        // Zeroing is deferred to the next call's stream (checked, off stream
        // 0).
        m_hist_head = 0;
        if (m_hist_len > 0) {
            m_hist_zero = true;
        }
    }

    [[nodiscard]] SizeType hist_payload_elems() const noexcept {
        return m_nbeams * m_nchans * m_hist_len;
    }

    [[nodiscard]] SizeType history_state_size() const noexcept override {
        return m_hist_len == 0
                   ? 0
                   : detail::kFourierHistHeaderFloats + hist_payload_elems();
    }

    void save_history(std::span<float> out) const override {
        check_previous_block_finished();
        check_history(out.size(), "save_history");
        if (out.empty()) {
            return;
        }
        detail::write_fourier_history_header(
            out.first(detail::kFourierHistHeaderFloats),
            detail::kFDMTFFTHistMagic, m_hist_hash, m_search_pos);
        auto payload = out.subspan(detail::kFourierHistHeaderFloats);
        if (m_hist_zero) {
            std::ranges::fill(payload, 0.0F);
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        gpu_utils::check_gpu_call(cudaMemcpy(payload.data(), m_hist.data(),
                                             payload.size_bytes(),
                                             cudaMemcpyDeviceToHost),
                                  "FDMTFFT::save_history");
        const SizeType nrows = m_nbeams * m_nchans;
        for (SizeType r = 0; r < nrows; ++r) {
            float* rp = payload.data() + (r * m_hist_len);
            if (m_has_kill && m_kill_host[r % m_nchans] == 0) {
                std::fill_n(rp, m_hist_len, 0.0F);
            } else if (m_hist_head != 0) {
                std::rotate(rp, rp + m_hist_head, rp + m_hist_len);
            }
        }
    }

    void load_history(std::span<const float> in) override {
        check_history(in.size(), "load_history");
        if (in.empty()) {
            m_hist_head    = 0;
            m_hist_zero    = false;
            m_host_dmt     = {};
            m_initialized  = false;
            m_view_valid   = false;
            m_view_h_valid = false;
            return;
        }
        const uint64_t pos = detail::check_fourier_history_header(
            in.first(detail::kFourierHistHeaderFloats),
            detail::kFDMTFFTHistMagic, m_hist_hash, 0, false, "FDMTFFT");
        const auto payload = in.subspan(detail::kFourierHistHeaderFloats);
        const gpu_utils::ScopedDevice dev(m_device_id);
        m_device_work.wait();
        gpu_utils::check_gpu_call(cudaMemcpy(m_hist.data(), payload.data(),
                                             payload.size_bytes(),
                                             cudaMemcpyHostToDevice),
                                  "FDMTFFT::load_history");
        m_search_pos   = pos;
        m_hist_head    = 0;
        m_hist_zero    = false;
        m_host_dmt     = {};
        m_initialized  = false;
        m_view_valid   = false;
        m_view_h_valid = false;
    }

    void save_history(DeviceSpan<float> out, Stream stream) const override {
        check_previous_block_finished();
        check_history(out.size(), "save_history");
        if (out.size() == 0) {
            return;
        }
        std::array<float, detail::kFourierHistHeaderFloats> hdr{};
        detail::write_fourier_history_header(hdr, detail::kFDMTFFTHistMagic,
                                             m_hist_hash, m_search_pos);
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto s = to_cuda(stream);
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        gpu_utils::check_gpu_call(cudaMemcpyAsync(out.data(), hdr.data(),
                                                  sizeof(hdr),
                                                  cudaMemcpyHostToDevice, s),
                                  "FDMTFFT::save_history (device header)");
        const SizeType payload = out.size() - detail::kFourierHistHeaderFloats;
        if (payload > 0) {
            if (m_hist_zero) {
                gpu_utils::check_gpu_call(
                    cudaMemsetAsync(out.data() +
                                        detail::kFourierHistHeaderFloats,
                                    0, payload * sizeof(float), s),
                    "FDMTFFT::save_history");
            } else {
                const auto nrows = static_cast<int64_t>(m_nbeams * m_nchans);
                const dim3 grid(blocks_for(static_cast<int64_t>(m_hist_len)),
                                grid_y(nrows));
                fourier_gpu::kernel_unwrap_history<<<grid, kBlock, 0, s>>>(
                    m_hist.data(), m_has_kill ? m_keep.data() : nullptr,
                    out.data() + detail::kFourierHistHeaderFloats, nrows,
                    static_cast<int64_t>(m_nchans),
                    static_cast<int64_t>(m_hist_len),
                    static_cast<int64_t>(m_hist_head),
                    static_cast<int64_t>(m_hist_len));
            }
        }
        work.mark();
    }

    void load_history(DeviceSpan<const float> in, Stream stream) override {
        check_history(in.size(), "load_history");
        if (in.size() == 0) {
            m_hist_head    = 0;
            m_hist_zero    = false;
            m_host_dmt     = {};
            m_initialized  = false;
            m_view_valid   = false;
            m_view_h_valid = false;
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto s = to_cuda(stream);
        std::array<float, detail::kFourierHistHeaderFloats> hdr{};
        gpu_utils::check_gpu_call(cudaMemcpyAsync(hdr.data(), in.data(),
                                                  sizeof(hdr),
                                                  cudaMemcpyDeviceToHost, s),
                                  "FDMTFFT::load_history (device header)");
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                  "FDMTFFT::load_history sync");
        const uint64_t pos = detail::check_fourier_history_header(
            hdr, detail::kFDMTFFTHistMagic, m_hist_hash, 0, false, "FDMTFFT");
        const SizeType payload = in.size() - detail::kFourierHistHeaderFloats;
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        if (payload > 0) {
            gpu_utils::check_gpu_call(
                cudaMemcpyAsync(
                    m_hist.data(), in.data() + detail::kFourierHistHeaderFloats,
                    payload * sizeof(float), cudaMemcpyDeviceToDevice, s),
                "FDMTFFT::load_history");
        }
        work.mark();
        m_search_pos   = pos;
        m_hist_head    = 0;
        m_hist_zero    = false;
        m_host_dmt     = {};
        m_initialized  = false;
        m_view_valid   = false;
        m_view_h_valid = false;
    }

    [[nodiscard]] SizeType beam_state_bytes() const noexcept override {
        const SizeType elem =
            (m_search && m_search_nbits <= 8)
                ? sizeof(uint8_t)
                : ((m_search && m_search_nbits == 16) ? sizeof(uint16_t)
                                                      : sizeof(float));
        return m_nchans * m_hist_len * elem;
    }
    [[nodiscard]] detail::BeamScalars
    default_beam_scalars() const noexcept override {
        detail::BeamScalars sc{};
        sc.words[0] = 0;
        sc.words[1] = 0;
        sc.words[2] = std::numeric_limits<uint64_t>::max();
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
            const auto s = to_cuda(s_in);
            void* dst_h  = m_hist_u8.bytes() > 0
                               ? static_cast<void*>(m_hist_u8.data())
                               : (m_hist_u16.bytes() > 0
                                      ? static_cast<void*>(m_hist_u16.data())
                                      : static_cast<void*>(m_hist.data()));
            gpu_utils::check_gpu_call(cudaMemcpyAsync(
                dst_h, src, bytes, cudaMemcpyDeviceToDevice, s));
        }
        m_hist_head    = static_cast<SizeType>(sc.words[0]);
        m_search_pos   = sc.words[1];
        m_eof_pos      = sc.words[2];
        m_hist_zero    = false;
        m_host_dmt     = {};
        m_initialized  = false;
        m_view_valid   = false;
        m_view_h_valid = false;
    }
    void export_beam_state(void* dst,
                           detail::BeamScalars& sc,
                           Stream s_in) const override {
        const SizeType bytes = beam_state_bytes();
        if (bytes > 0) {
            const gpu_utils::ScopedDevice dev(m_device_id);
            const auto s = to_cuda(s_in);
            if (m_hist_zero) {
                gpu_utils::check_gpu_call(cudaMemsetAsync(dst, 0, bytes, s));
            } else {
                const void* src_h =
                    m_hist_u8.bytes() > 0
                        ? static_cast<const void*>(m_hist_u8.data())
                        : (m_hist_u16.bytes() > 0
                               ? static_cast<const void*>(m_hist_u16.data())
                               : static_cast<const void*>(m_hist.data()));
                gpu_utils::check_gpu_call(cudaMemcpyAsync(
                    dst, src_h, bytes, cudaMemcpyDeviceToDevice, s));
            }
        }
        sc          = {};
        sc.words[0] = static_cast<uint64_t>(m_hist_head);
        sc.words[1] = m_search_pos;
        sc.words[2] = m_eof_pos;
    }

protected:
    [[nodiscard]] Backend backend() const noexcept override {
        return detail::kGPUBackend;
    }

private:
    // One call's input rows on the device: float32 (nbits 32, row_len =
    // floats per row) or packed (row_len = bytes per row).
    struct Input {
        const void* data{nullptr};
        SizeType row_len{0};
        SizeType nbits{32};
        float bias{0.0F};
    };

    SizeType m_nchans;
    SizeType m_nsamps;
    SizeType m_nbeams;
    int m_device_id;
    bool m_use_box_smearing;
    FDMTMode m_mode;
    bool m_frac;
    bool m_search{false};
    SizeType m_search_nbits{32};
    float m_search_mean{0.0F};
    SizeType m_max_segment;      // transform length cap (0: none)
    SizeType m_max_dm_batch{0};  // DM batch cap (0: all ndms)
    SizeType m_max_slab_bins{0}; // bin slab cap (0: auto L2)
    SizeType m_strip_elems{utils::kTargetFFTStripElems};
    const plans::FDMTPlan* m_plan; // owned by the FDMTFFT facade

    fdmt_fft::Geometry m_geom;
    fdmt_fft::TreeDag m_dag;
    fdmt_fft::Segments m_seg;
    SizeType m_ndms{};
    SizeType m_nsamps_out{};
    SizeType m_max_coords{};
    SizeType m_mid_rows{}; // rows of the largest inner stage boundary
    SizeType m_slab_bins{};
    SizeType m_slab_pairs{};
    bool m_use_pair{false};
    SizeType m_dm_batch{};
    /// Dynamic shared memory of the largest tree stage (opted in by
    /// set_kernel_attributes()).
    SizeType m_stage_smem{};

    struct BatchStage {
        SizeType off{0};
        SizeType count{0};
    };
    struct DmBatch {
        SizeType q0{0};
        SizeType q1{0};
        std::vector<BatchStage> stages;
    };
    std::vector<DmBatch> m_dm_batches;
    DevBuf<uint32_t> m_batch_progs;

    DevBuf<uint32_t> m_l0_chan;
    DevBuf<uint32_t> m_l0_shift;
    DevBuf<uint8_t> m_keep; // empty: keep every channel
    std::vector<uint8_t> m_kill_host;
    bool m_has_kill{false};

    // execute()
    std::unique_ptr<Geo> m_geo;
    StagesD m_stages;
    DevBuf<float> m_win;       // windows, then C2R output (when unbatched)
    DevBuf<float> m_c2r_buf;   // C2R scratch when DM-batched (preserves m_win)
    DevBuf<float2> m_spec;     // [chan][nb] (or [beam][chan][nb] in search)
    DevBuf<float2> m_mid[2];   // L2-resident bin slab [rows][m_slab_bins]
    DevBuf<float2> m_out_spec; // [dm_batch][nb] (or [beam][ndm][nb] in search)

    uint64_t m_search_pos{0}; // execute_search(): stream position
    uint64_t m_eof_pos{std::numeric_limits<uint64_t>::max()};
    uint64_t m_hist_hash{0};
    // Samples per row that are data (execute_tail()); later ones read zero.
    SizeType m_valid_nsamps{std::numeric_limits<SizeType>::max()};

    // Single circular history ring [beam][chan][m_hist_len] (valid mode):
    // compact u8/u16 for fixed-bit packed search, float32 otherwise.
    SizeType m_hist_len{0};
    DevBuf<float> m_hist;
    DevBuf<uint8_t> m_hist_u8;
    DevBuf<uint16_t> m_hist_u16;
    mutable SizeType m_hist_head{0};
    mutable bool m_hist_zero{false};

    // Host-memory calls.
    gpu_host::ChunkedStager m_host;
    cudaStream_t m_util_stream{nullptr};
    DevBuf<float> m_in_d;
    DevBuf<uint8_t> m_packed_d;
    DevBuf<float> m_unpacked_d; // time-major input, channel-major float
    DevBuf<float> m_out_d;
    std::span<float> m_host_dmt; // stepper result destination (host reset)
    mutable gpu_utils::DeviceWorkFence m_device_work;

    // Stepper (lazy).
    std::unique_ptr<Geo> m_step_geo_own;
    Geo* m_step_geo{nullptr};
    StagesD m_step_stages;
    DevBuf<float> m_step_win;
    DevBuf<float2> m_step_spec;
    DevBuf<float2> m_state[2];
    DevBuf<float> m_step_time_d;
    DevBuf<float> m_step_in_d; // host reset(): the staged block
    float2* m_step_in{nullptr};
    float2* m_step_out{nullptr};
    float* m_step_dmt{nullptr};
    Input m_step_src{};
    cudaStream_t m_step_stream{nullptr};
    SizeType m_level{0};
    bool m_initialized{false};
    mutable bool m_view_valid{false};
    mutable DevBuf<float2> m_view_spec;
    mutable DevBuf<float> m_view_time;
    mutable DevBuf<float> m_view_d;
    mutable std::unique_ptr<utils::CUFFTManager> m_view_c2r;
    mutable std::vector<float> m_view_h;
    mutable bool m_view_h_valid{false};

    // Deferred construction (FDMTFFTEngineConfig::defer_allocation): the
    // set-up kernels that wait for their buffers, and the buffers (declared
    // last: destroyed first, while every buffer is still alive).
    std::vector<std::function<void()>> m_after_alloc;
    bool m_allocated{false};
    gpu_utils::PendingList m_deferred;

    [[nodiscard]] Device device() const noexcept {
        return {.backend = detail::kGPUBackend, .id = m_device_id};
    }
    [[nodiscard]] SizeType total_levels() const noexcept {
        return m_plan->get_niters() + 1;
    }
    [[nodiscard]] cudaStream_t active(Stream stream) const noexcept {
        const auto s = to_cuda(stream);
        return s != nullptr ? s : m_step_stream;
    }

    // ---- set-up ----

    void initialize(const std::vector<uint8_t>& kill_mask) {
        m_geom       = fdmt_fft::make_geometry(*m_plan, m_mode, m_frac,
                                               m_use_box_smearing);
        m_ndms       = m_plan->get_dmt_ndms();
        m_nsamps_out = m_plan->get_dmt_nsamps();
        if (m_mode == FDMTMode::kValid && m_nsamps_out != m_nsamps) {
            throw std::logic_error("FDMTFFT: valid mode expects nsamps output");
        }
        if (m_geom.skip + m_nsamps_out > m_geom.n_fft) {
            throw std::logic_error("FDMTFFT: output exceeds the FFT length");
        }
        m_dag = fdmt_fft::make_tree_dag(*m_plan, m_frac, m_use_box_smearing);
        if (m_dag.ncoords.back() != m_ndms) {
            throw std::logic_error("FDMTFFT: root coordinates != DM trials");
        }
        m_max_coords = *std::ranges::max_element(m_dag.ncoords);
        m_l0_chan.upload(m_dag.l0_chan);
        m_l0_shift.upload(m_dag.l0_shift);
        if (!kill_mask.empty()) {
            m_keep.upload(kill_mask);
            m_kill_host = kill_mask;
            m_has_kill  = true;
        }
        m_hist_len  = m_mode == FDMTMode::kValid ? m_geom.overlap : 0;
        m_hist_hash = detail::fdmt_fft_history_hash(
            *m_plan, m_nbeams, m_use_box_smearing, m_frac, m_geom.overlap,
            m_geom.guard, m_geom.latency);
        if (m_hist_len > 0) {
            if (m_search && m_search_nbits <= 8) {
                m_hist_u8.reserve_zeroed(hist_payload_elems());
            } else if (m_search && m_search_nbits == 16) {
                m_hist_u16.reserve_zeroed(hist_payload_elems());
            } else {
                m_hist.reserve_zeroed(hist_payload_elems());
            }
        }
        if (m_search) {
            if (m_search_nbits == 32) {
                m_in_d.reserve(m_nchans * m_nsamps);
            } else {
                m_packed_d.reserve(m_nchans * bit_pack_utils::packed_row_bytes(
                                                  m_nsamps, m_search_nbits));
            }
        }

        m_seg      = fdmt_fft::choose_segments(m_geom, m_mode, m_nsamps_out,
                                               m_dag.ncoords[0] + m_dag.nops(),
                                               m_nchans, m_ndms, segment_cap());
        m_use_pair = (m_seg.n_fft % 2 == 0);

        // Stage node budget from the dynamic shared memory the stage kernels
        // can take. In mirror-pair mode (float4/bin-pair) we target 1 block/SM
        // so the node budget stays identical across 64 KiB and 100+ KiB GPUs;
        // in odd-N fallback (float2/bin) we target 2 blocks/SM.
        const SizeType node_bytes =
            2 * kTileBins * (m_use_pair ? sizeof(float4) : sizeof(float2));
        SizeType smem_limit = 0;
        if (m_use_pair) {
            smem_limit = std::min({
                gpu_utils::dynamic_smem_limit(
                    kernel_tree_stage_pair<true, false>, m_device_id,
                    "FDMTFFT (" DMT_GPU_NAME "): shared memory"),
                gpu_utils::dynamic_smem_limit(
                    kernel_tree_stage_pair<false, false>, m_device_id,
                    "FDMTFFT (" DMT_GPU_NAME "): shared memory"),
                gpu_utils::dynamic_smem_limit(
                    kernel_tree_stage_pair<false, true>, m_device_id,
                    "FDMTFFT (" DMT_GPU_NAME "): shared memory"),
                gpu_utils::dynamic_smem_limit(
                    kernel_tree_stage_pair<true, true>, m_device_id,
                    "FDMTFFT (" DMT_GPU_NAME "): shared memory"),
            });
        } else {
            smem_limit =
                std::min(gpu_utils::dynamic_smem_limit(
                             kernel_tree_stage<true>, m_device_id,
                             "FDMTFFT (" DMT_GPU_NAME "): shared memory"),
                         gpu_utils::dynamic_smem_limit(
                             kernel_tree_stage<false>, m_device_id,
                             "FDMTFFT (" DMT_GPU_NAME "): shared memory"));
        }
        int smem_per_sm      = 0;
        SizeType smem_target = smem_limit;
        if (!m_use_pair &&
            cudaDeviceGetAttribute(&smem_per_sm,
                                   cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                                   m_device_id) == cudaSuccess &&
            smem_per_sm > 0) {
            smem_target = std::min<SizeType>(
                smem_limit, static_cast<SizeType>(smem_per_sm) / 2U);
        }
        const auto budget =
            std::clamp<SizeType>(smem_target / node_bytes, 16, kNodeBudget);
        m_dm_batch = (m_max_dm_batch > 0 && m_max_dm_batch < m_ndms)
                         ? m_max_dm_batch
                         : m_ndms;
        const SizeType stage_max_out =
            m_dm_batch < m_ndms ? std::min(kMaxOut, m_dm_batch) : kMaxOut;
        const auto stages =
            fdmt_fft::plan_tree_stages(m_dag, budget, stage_max_out);
        m_mid_rows   = 0;
        m_stage_smem = 0;
        for (SizeType i = 0; i < stages.size(); ++i) {
            if (i + 1 < stages.size()) {
                m_mid_rows =
                    std::max(m_mid_rows, m_dag.ncoords[stages[i].level_out]);
            }
            m_stage_smem =
                std::max(m_stage_smem, stages[i].max_nodes * node_bytes);
        }
        m_stages.build(stages);
        build_dm_batches(stages);

        m_geo = make_geo(m_seg.n_fft);
        // L2-resident bin slab for inner stage boundaries `m_mid`: queried from
        // the device's L2 cache size (portable across GPU generations).
        if (stages.size() > 1 && m_mid_rows > 0) {
            int l2_bytes = 0;
            if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize,
                                       m_device_id) != cudaSuccess ||
                l2_bytes <= 0) {
                l2_bytes = 4 << 20;
            }
            const SizeType n_mid_bufs   = stages.size() > 2 ? 2 : 1;
            const SizeType target_bytes = std::max<SizeType>(
                static_cast<SizeType>(l2_bytes) / 2U, SizeType{4} << 20);
            if (m_use_pair) {
                SizeType slab_p =
                    target_bytes / (n_mid_bufs * m_mid_rows * sizeof(float4));
                slab_p = (slab_p / kTileBins) * kTileBins;
                slab_p = std::clamp<SizeType>(slab_p, kTileBins, m_geo->npb);
                if (m_max_slab_bins > 0) {
                    const SizeType cap_p = std::max<SizeType>(
                        kTileBins,
                        ((m_max_slab_bins / 2) / kTileBins) * kTileBins);
                    slab_p = std::min(slab_p, cap_p);
                }
                m_slab_pairs = slab_p;
                m_slab_bins  = 2 * slab_p;
            } else {
                SizeType slab =
                    target_bytes / (n_mid_bufs * m_mid_rows * sizeof(float2));
                slab = (slab / kTileBins) * kTileBins;
                slab = std::clamp<SizeType>(slab, kTileBins, m_geo->nb);
                if (m_max_slab_bins > 0) {
                    const SizeType cap = std::max<SizeType>(
                        kTileBins, (m_max_slab_bins / kTileBins) * kTileBins);
                    slab = std::min(slab, cap);
                }
                m_slab_bins  = slab;
                m_slab_pairs = 0;
            }
        } else {
            m_slab_pairs = m_use_pair ? m_geo->npb : SizeType{0};
            m_slab_bins  = m_use_pair ? (2 * m_geo->npb) : m_geo->nb;
        }

        {
            if (m_use_pair && m_geo->half_inv) {
                const SizeType inv_b  = m_geo->half_inv.batch_rows;
                const SizeType half_m = m_seg.n_fft / 2;
                m_win.reserve(m_nchans * m_seg.n_fft);
                if (m_dm_batch < m_ndms) {
                    const SizeType out_rows =
                        ((m_dm_batch + inv_b - 1) / inv_b) * inv_b;
                    m_out_spec.reserve_zeroed(out_rows * half_m);
                } else {
                    m_out_spec.reserve(m_ndms * half_m);
                }
            } else {
                const SizeType c2r_b = m_geo->c2r.batch_rows;
                if (m_dm_batch < m_ndms) {
                    m_win.reserve(m_nchans * m_seg.n_fft);
                    m_c2r_buf.reserve(c2r_b * m_seg.n_fft);
                    const SizeType out_rows =
                        ((m_dm_batch + c2r_b - 1) / c2r_b) * c2r_b;
                    m_out_spec.reserve_zeroed(out_rows * m_geo->nb);
                } else {
                    const auto rows_win = std::max(m_nchans, c2r_b);
                    m_win.reserve(rows_win * m_seg.n_fft);
                    m_out_spec.reserve(m_ndms * m_geo->nb);
                }
                if (!m_geo->half) {
                    m_spec.reserve_zeroed(m_nchans * m_geo->nb);
                }
            }
        }
        if (stages.size() > 1) {
            m_mid[0].reserve(m_mid_rows * m_slab_bins);
        }
        if (stages.size() > 2) {
            m_mid[1].reserve(m_mid_rows * m_slab_bins);
        }
        std::string split;
        for (const auto& st : stages) {
            split += fmt::format(" {}->{}({} prog, {} nodes)", st.level_in,
                                 st.level_out, st.nprograms(), st.max_nodes);
        }
        logging::debug("FDMTFFT cuda: transform length {} x {} segment(s) "
                       "(single {}), fractional {}, dm_batch {}, slab {}, "
                       "stages{}",
                       m_seg.n_fft, m_seg.nseg, m_geom.n_fft, m_frac,
                       m_dm_batch, m_slab_bins, split);
    }

    // Monotone root-to-node dependency closure for DM-batched execution
    // (m_dm_batch < m_ndms): each batch owns consecutive final-stage programs
    // whose total output rows <= m_dm_batch, and runs only the ancestor
    // programs needed by those root rows.
    void build_dm_batches(const std::vector<fdmt_fft::TreeStage>& stages) {
        m_dm_batches.clear();
        if (m_dm_batch >= m_ndms || stages.empty()) {
            return;
        }
        const auto& last_st  = stages.back();
        const SizeType nprog = last_st.nprograms();
        auto prog_end        = [&](const fdmt_fft::TreeStage& st, SizeType p) {
            return (p + 1 < st.nprograms())
                       ? static_cast<SizeType>(st.out_begin[p + 1])
                       : m_dag.ncoords[st.level_out];
        };
        std::vector<uint32_t> flat_progs;
        for (SizeType p0 = 0; p0 < nprog;) {
            const SizeType q0 = last_st.out_begin[p0];
            SizeType p1       = p0 + 1;
            while (p1 < nprog && (prog_end(last_st, p1) - q0) <= m_dm_batch) {
                ++p1;
            }
            const SizeType q1 = prog_end(last_st, p1 - 1);
            DmBatch batch{.q0 = q0, .q1 = q1, .stages = {}};
            batch.stages.resize(stages.size());
            std::vector<std::vector<uint32_t>> active(stages.size());
            active.back().reserve(p1 - p0);
            for (SizeType p = p0; p < p1; ++p) {
                active.back().push_back(static_cast<uint32_t>(p));
            }
            for (SizeType s = stages.size(); s-- > 1;) {
                const auto& st   = stages[s];
                const auto& prev = stages[s - 1];
                std::vector<uint8_t> need(m_dag.ncoords[st.level_in], 0);
                const SizeType nl = st.nlevels();
                for (const uint32_t p : active[s]) {
                    const uint32_t o0 = st.lvl_off[p * nl];
                    const uint32_t o1 = st.lvl_off[(p * nl) + 1];
                    for (uint32_t j = o0; j < o1; ++j) {
                        const auto& op = st.ops[j];
                        need[op.tail]  = 1;
                        if (op.head != fdmt_fft::kTreeCopy) {
                            need[op.head] = 1;
                        }
                    }
                }
                for (SizeType pp = 0; pp < prev.nprograms(); ++pp) {
                    const SizeType ob = prev.out_begin[pp];
                    const SizeType oe = prog_end(prev, pp);
                    for (SizeType u = ob; u < oe; ++u) {
                        if (need[u] != 0) {
                            active[s - 1].push_back(static_cast<uint32_t>(pp));
                            break;
                        }
                    }
                }
            }
            for (SizeType s = 0; s < stages.size(); ++s) {
                const auto& st    = stages[s];
                const SizeType nl = st.nlevels();
                std::stable_sort(active[s].begin(), active[s].end(),
                                 [&](uint32_t a, uint32_t b) {
                                     const auto ca = st.lvl_off[(a + 1) * nl] -
                                                     st.lvl_off[a * nl];
                                     const auto cb = st.lvl_off[(b + 1) * nl] -
                                                     st.lvl_off[b * nl];
                                     return ca > cb;
                                 });
                batch.stages[s] = {.off   = flat_progs.size(),
                                   .count = active[s].size()};
                flat_progs.insert(flat_progs.end(), active[s].begin(),
                                  active[s].end());
            }
            m_dm_batches.push_back(std::move(batch));
            p0 = p1;
        }
        m_batch_progs.upload(flat_progs);
    }

    // Segment length cap: the configured cap (set by FDMTFFTBoxcar's memory
    // budget). Memory follows the arguments alone: a configuration the device
    // cannot hold fails in allocate().
    [[nodiscard]] SizeType segment_cap() const noexcept {
        return m_max_segment;
    }

    [[nodiscard]] utils::BatchedCUFFT
    make_r2c(SizeType n, SizeType nb, SizeType total_rows) const {
        const SizeType batch =
            utils::strip_batch_rows(total_rows, n, m_strip_elems);
        return utils::BatchedCUFFT(utils::FFTKind::kR2C, n, total_rows, batch,
                                   m_device_id, n, nb);
    }

    [[nodiscard]] std::unique_ptr<Geo>
    make_geo(SizeType n, bool want_half = true, bool for_stepper = false) {
        auto g     = std::make_unique<Geo>();
        g->n_fft   = n;
        g->n_bins  = (n / 2) + 1;
        g->nb      = ((g->n_bins + kTileBins - 1) / kTileBins) * kTileBins;
        g->n_pairs = (n % 2 == 0) ? ((n / 4) + 1) : SizeType{0};
        g->npb     = ((g->n_pairs + kTileBins - 1) / kTileBins) * kTileBins;
        const SizeType ch_rows   = m_nchans;
        const bool use_half_pair = want_half && (n % 2 == 0) && !for_stepper;
        if (use_half_pair) {
            const SizeType half_m = n / 2;
            const SizeType batch =
                utils::strip_batch_rows(ch_rows, half_m, m_strip_elems);
            g->half =
                utils::BatchedCUFFT(utils::FFTKind::kC2CForward, half_m,
                                    ch_rows, batch, m_device_id, 0, half_m);
            g->s1 = phase_fixed(1.0, n);
            if (m_dm_batch < m_ndms) {
                const SizeType inv_b = std::min(
                    m_dm_batch,
                    utils::strip_batch_rows(m_dm_batch, half_m, m_strip_elems));
                g->half_inv =
                    utils::BatchedCUFFT(utils::FFTKind::kC2CBackward, half_m,
                                        inv_b, inv_b, m_device_id, 0, half_m);
            } else {
                const SizeType inv_b =
                    utils::strip_batch_rows(m_ndms, half_m, m_strip_elems);
                g->half_inv =
                    utils::BatchedCUFFT(utils::FFTKind::kC2CBackward, half_m,
                                        m_ndms, inv_b, m_device_id, 0, half_m);
            }
        } else {
            g->r2c = make_r2c(n, g->nb, ch_rows);
            if (!for_stepper && m_dm_batch < m_ndms) {
                const SizeType batch = std::min(
                    m_dm_batch,
                    utils::strip_batch_rows(m_dm_batch, n, m_strip_elems));
                g->c2r = utils::BatchedCUFFT(utils::FFTKind::kC2R, n, batch,
                                             batch, m_device_id, n, g->nb);
            } else {
                const SizeType batch =
                    utils::strip_batch_rows(m_ndms, n, m_strip_elems);
                g->c2r = utils::BatchedCUFFT(utils::FFTKind::kC2R, n, m_ndms,
                                             batch, m_device_id, n, g->nb);
            }
        }
        const SizeType need_work = g->max_plan_work();
        if (need_work > 0) {
            g->work.reserve(need_work);
            auto bind = [gp = g.get()] { gp->bind_work(); };
            if (g->work.pending()) {
                m_after_alloc.emplace_back(std::move(bind));
            } else {
                bind();
            }
        }
        std::vector<unsigned long long> sfx(m_dag.shift.size());
        std::vector<float2> cm(use_half_pair ? m_dag.shift.size() : 0);
        constexpr double kPi = 3.14159265358979323846;
        for (SizeType i = 0; i < sfx.size(); ++i) {
            const double sh = m_dag.shift[i];
            sfx[i]          = phase_fixed(sh, n);
            if (use_half_pair) {
                const double rsh = std::round(sh);
                if (sh == rsh) {
                    const auto parity = static_cast<long long>(rsh) & 1LL;
                    cm[i]             = {parity != 0 ? -1.0F : 1.0F, 0.0F};
                } else {
                    const double ang = -kPi * sh;
                    cm[i]            = {static_cast<float>(std::cos(ang)),
                                        static_cast<float>(std::sin(ang))};
                }
            }
        }
        g->sfx.upload(sfx);
        if (use_half_pair) {
            g->c_m.upload(cm);
        }
        std::vector<unsigned long long> s0(m_dag.dt0_max + 1);
        for (SizeType s = 0; s <= m_dag.dt0_max; ++s) {
            s0[s] = phase_fixed(static_cast<double>(s), n);
        }
        // Box-mean weights w(s + 1) * 2^-b, the FDMT's own.
        std::vector<float> box_wf;
        if (m_use_box_smearing) {
            const auto weights = m_plan->get_box_weights();
            const float unit   = std::ldexp(
                1.0F, -static_cast<int>(m_plan->get_box_fraction_bits()));
            box_wf.resize(weights.size());
            for (SizeType s = 0; s < weights.size(); ++s) {
                box_wf[s] = static_cast<float>(weights[s]) * unit;
            }
        }
        // chan_dm plan: the distinct windows (lag, s).
        std::vector<int> win;
        win.reserve(2 * m_dag.l0_win.size());
        for (const auto& b : m_dag.l0_win) {
            win.push_back(b.lag);
            win.push_back(b.s);
        }
        g->w0.reserve((win.empty() ? m_dag.dt0_max + 1 : m_dag.l0_win.size()) *
                      g->nb);
        // The level-0 windows, computed on the device into w0 (with its
        // inputs uploaded to temporaries): at once, or after allocate().
        auto fill_w0 = [this, w0 = &g->w0, nb = g->nb, n, s0 = std::move(s0),
                        box_wf = std::move(box_wf), win = std::move(win)] {
            const cudaStream_t s = util_stream();
            DevBuf<unsigned long long> s0_d;
            s0_d.upload_async(s0, s);
            DevBuf<float> box_wf_d;
            if (m_use_box_smearing) {
                box_wf_d.upload_async(box_wf, s);
            }
            if (!win.empty()) {
                DevBuf<int> win_d;
                win_d.upload_async(win, s);
                kernel_level0_windows_lag<<<
                    blocks_for(static_cast<int64_t>(nb)), kBlock, 0, s>>>(
                    s0_d.data(), w0->data(), win_d.data(),
                    static_cast<int>(win.size() / 2), static_cast<int>(nb),
                    m_use_box_smearing ? box_wf_d.data() : nullptr,
                    1.0F / static_cast<float>(n));
            } else {
                kernel_level0_windows<<<blocks_for(static_cast<int64_t>(nb)),
                                        kBlock, 0, s>>>(
                    s0_d.data(), w0->data(), static_cast<int>(m_dag.dt0_max),
                    static_cast<int>(nb),
                    m_use_box_smearing ? box_wf_d.data() : nullptr,
                    1.0F / static_cast<float>(n));
            }
            gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME
                                            "): level-0 windows");
            gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                      "FDMTFFT (" DMT_GPU_NAME
                                      "): level-0 windows");
        };
        if (g->w0.pending()) {
            m_after_alloc.emplace_back(std::move(fill_w0));
        } else {
            fill_w0();
        }
        return g;
    }

    // ---- checks ----

    void check_sizes(SizeType in, SizeType out, std::string_view what) const {
        const auto total_in = m_nbeams * m_nchans * m_nsamps;
        if (in != total_in) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected waterfall size {}, got {}",
                            what, total_in, in));
        }
        check_out(out, what);
    }
    void check_out(SizeType out, std::string_view what) const {
        const auto total_out = m_nbeams * m_ndms * m_nsamps_out;
        if (out < total_out) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: dmt buffer size {} must be >= {}",
                            what, out, total_out));
        }
    }
    static void check_nbits(SizeType nbits, std::string_view what) {
        if (!valid_nbits(nbits)) {
            throw std::invalid_argument(fmt::format(
                "FDMTFFT::{}: nbits must be 1, 2, 4, 8 or 16, got {}", what,
                nbits));
        }
    }
    void check_history(SizeType n, std::string_view what) const {
        if (n != history_state_size()) {
            throw std::invalid_argument(
                fmt::format("FDMTFFT::{}: expected {} floats, got {}", what,
                            history_state_size(), n));
        }
    }
    [[nodiscard]] SizeType cm_bytes(SizeType nbits) const {
        return m_nbeams * m_nchans *
               bit_pack_utils::packed_row_bytes(m_nsamps, nbits);
    }
    [[nodiscard]] SizeType tm_bytes(SizeType nbits) const {
        return m_nbeams * m_nsamps *
               bit_pack_utils::packed_row_bytes(m_nchans, nbits);
    }
    void require_stepper() const {
        if (!m_initialized) {
            throw std::logic_error(
                "FDMTFFT: Stepper is not initialized. Call reset() first.");
        }
    }
    // mode='valid' keeps one block's history across calls: a stepper run
    // that was reset() but not finalize()d would lose it.
    void check_previous_block_finished() const {
        if (m_mode == FDMTMode::kValid && m_initialized) {
            throw std::logic_error(fmt::format(
                "FDMTFFT: the previous block's stepper run stopped at level "
                "{} of {}. In mode='valid' every block must be finalized "
                "before the next reset()/execute(), or its cross-block "
                "history is lost. Call finalize(), or reset_history() to "
                "abandon the stream.",
                m_level, total_levels() - 1));
        }
    }

    // ---- host-memory staging ----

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
                fmt::format("FDMTFFT (" DMT_GPU_NAME "): {}", what), extra,
                before, gpu_utils::kAdviceBudget);
        }
        buf.reserve(n);
    }

    [[nodiscard]] Input beam_input(const Input& in, SizeType b) const noexcept {
        if (in.data == nullptr) {
            return in;
        }
        Input out = in;
        const SizeType stride =
            m_nchans * in.row_len *
            (in.nbits == 32 ? sizeof(float) : sizeof(uint8_t));
        out.data = static_cast<const uint8_t*>(in.data) + (b * stride);
        return out;
    }

    // Host calls run on the stager's stream, after earlier device calls.
    cudaStream_t host_begin() {
        const auto s = m_host.stream();
        m_device_work.order(s);
        return s;
    }
    float* out_stage() {
        reserve_synced(m_out_d, m_nbeams * m_ndms * m_nsamps_out,
                       "stepper output staging");
        return m_out_d.data();
    }
    void host_finish(std::span<float> dmt) {
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
        const gpu_host::ChunkedStager::Segment seg{
            dmt.data(), m_out_d.data(),
            m_nbeams * m_ndms * m_nsamps_out * sizeof(float)};
        m_host.to_host(std::span(&seg, 1));
    }

    [[nodiscard]] Input packed_input(const void* data, SizeType nbits) const {
        return {.data    = data,
                .row_len = bit_pack_utils::packed_row_bytes(m_nsamps, nbits),
                .nbits   = nbits};
    }

    // ---- pipeline ----

    void zero_hist_async(cudaStream_t s) const {
        if (m_hist_u8.bytes() > 0) {
            gpu_utils::check_gpu_call(
                cudaMemsetAsync(m_hist_u8.data(), 0, m_hist_u8.bytes(), s),
                "FDMTFFT (" DMT_GPU_NAME "): reset u8 history");
        } else if (m_hist_u16.bytes() > 0) {
            gpu_utils::check_gpu_call(
                cudaMemsetAsync(m_hist_u16.data(), 0, m_hist_u16.bytes(), s),
                "FDMTFFT (" DMT_GPU_NAME "): reset u16 history");
        } else if (m_hist.bytes() > 0) {
            gpu_utils::check_gpu_call(
                cudaMemsetAsync(m_hist.data(), 0, m_hist.bytes(), s),
                "FDMTFFT (" DMT_GPU_NAME "): reset history");
        }
    }

    // Window rows of one segment (p0: its first virtual-input sample) for
    // `nrows` rows starting at `row_base`.
    void fill(const Input& in,
              const Geo& g,
              float* win,
              SizeType nrows,
              SizeType row_base,
              SizeType p0,
              SizeType zeros,
              cudaStream_t s) const {
        const dim3 grid(blocks_for(static_cast<int64_t>(g.n_fft)),
                        grid_y(static_cast<int64_t>(nrows)));
        const auto n_val =
            static_cast<int64_t>(std::min(m_nsamps, m_valid_nsamps));
        const auto spos = static_cast<int64_t>(m_search_pos);
        bit_pack_utils::dispatch_nbits(
            in.nbits,
            [&]<unsigned NB>() {
                if (m_hist_u8.bytes() > 0) {
                    kernel_fill<static_cast<int>(NB), uint8_t>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len),
                            m_hist_u8.data(),
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(nrows),
                            static_cast<int64_t>(row_base),
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in.bias, spos,
                            m_eof_pos);
                } else if (m_hist_u16.bytes() > 0) {
                    kernel_fill<static_cast<int>(NB), uint16_t>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len),
                            m_hist_u16.data(),
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(nrows),
                            static_cast<int64_t>(row_base),
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in.bias, spos,
                            m_eof_pos);
                } else {
                    const float* hist =
                        m_hist_len > 0 ? m_hist.data() : nullptr;
                    kernel_fill<static_cast<int>(NB), float>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len), hist,
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(nrows),
                            static_cast<int64_t>(row_base),
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in.bias, spos,
                            m_eof_pos);
                }
            },
            "FDMTFFT (" DMT_GPU_NAME ")");
    }

    void fill_beam(const Input& in_b,
                   const Geo& g,
                   float* win,
                   SizeType beam,
                   SizeType p0,
                   SizeType zeros,
                   cudaStream_t s) const {
        const dim3 grid(blocks_for(static_cast<int64_t>(g.n_fft)),
                        grid_y(static_cast<int64_t>(m_nchans)));
        const auto n_val =
            static_cast<int64_t>(std::min(m_nsamps, m_valid_nsamps));
        const auto spos      = static_cast<int64_t>(m_search_pos);
        const SizeType h_off = beam * m_nchans * m_hist_len;
        bit_pack_utils::dispatch_nbits(
            in_b.nbits,
            [&]<unsigned NB>() {
                if (m_hist_u8.bytes() > 0) {
                    kernel_fill<static_cast<int>(NB), uint8_t>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len),
                            m_hist_u8.data() + h_off,
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(m_nchans), 0,
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in_b.bias, spos,
                            m_eof_pos);
                } else if (m_hist_u16.bytes() > 0) {
                    kernel_fill<static_cast<int>(NB), uint16_t>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len),
                            m_hist_u16.data() + h_off,
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(m_nchans), 0,
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in_b.bias, spos,
                            m_eof_pos);
                } else {
                    const float* hist =
                        m_hist_len > 0 ? m_hist.data() + h_off : nullptr;
                    kernel_fill<static_cast<int>(NB), float>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len), hist,
                            m_has_kill ? m_keep.data() : nullptr, win,
                            static_cast<int64_t>(m_nchans), 0,
                            static_cast<int>(m_nchans), n_val,
                            static_cast<int64_t>(g.n_fft),
                            static_cast<int64_t>(p0),
                            static_cast<int64_t>(zeros),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(m_hist_head), in_b.bias, spos,
                            m_eof_pos);
                }
            },
            "FDMTFFT (" DMT_GPU_NAME ")");
    }

    void advance_hist_head() noexcept {
        if (m_hist_len == 0 || m_nsamps == 0) {
            return;
        }
        m_hist_head = m_nsamps >= m_hist_len
                          ? SizeType{0}
                          : ((m_hist_head + m_nsamps) % m_hist_len);
    }

    void update_history_beam(const Input& in_b, SizeType beam, cudaStream_t s) {
        if (m_hist_len == 0 || m_nsamps == 0) {
            return;
        }
        const auto nrows     = static_cast<int64_t>(m_nchans);
        const SizeType count = std::min(m_nsamps, m_hist_len);
        const SizeType src_off =
            m_nsamps >= m_hist_len ? (m_nsamps - m_hist_len) : SizeType{0};
        const SizeType wstart =
            m_nsamps >= m_hist_len ? SizeType{0} : m_hist_head;
        const auto n_val =
            static_cast<int64_t>(std::min(m_nsamps, m_valid_nsamps));
        const SizeType h_off = beam * m_nchans * m_hist_len;
        const dim3 grid(blocks_for(static_cast<int64_t>(count)), grid_y(nrows));
        bit_pack_utils::dispatch_nbits(
            in_b.nbits,
            [&]<unsigned NB>() {
                if (m_hist_u8.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint8_t>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len),
                            m_has_kill ? m_keep.data() : nullptr,
                            m_hist_u8.data() + h_off, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in_b.bias);
                } else if (m_hist_u16.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint16_t>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len),
                            m_has_kill ? m_keep.data() : nullptr,
                            m_hist_u16.data() + h_off, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in_b.bias);
                } else {
                    kernel_update_history_ring<static_cast<int>(NB), float>
                        <<<grid, kBlock, 0, s>>>(
                            in_b.data, static_cast<int64_t>(in_b.row_len),
                            m_has_kill ? m_keep.data() : nullptr,
                            m_hist.data() + h_off, nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in_b.bias);
                }
            },
            "FDMTFFT (" DMT_GPU_NAME ")");
    }

    void update_history(const Input& in, cudaStream_t s) {
        if (m_hist_len == 0 || m_nsamps == 0) {
            return;
        }
        const auto nrows     = static_cast<int64_t>(m_nbeams * m_nchans);
        const SizeType count = std::min(m_nsamps, m_hist_len);
        const SizeType src_off =
            m_nsamps >= m_hist_len ? (m_nsamps - m_hist_len) : SizeType{0};
        const SizeType wstart =
            m_nsamps >= m_hist_len ? SizeType{0} : m_hist_head;
        const auto n_val =
            static_cast<int64_t>(std::min(m_nsamps, m_valid_nsamps));
        const dim3 grid(blocks_for(static_cast<int64_t>(count)), grid_y(nrows));
        bit_pack_utils::dispatch_nbits(
            in.nbits,
            [&]<unsigned NB>() {
                if (m_hist_u8.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint8_t>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len),
                            m_has_kill ? m_keep.data() : nullptr,
                            m_hist_u8.data(), nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in.bias);
                } else if (m_hist_u16.bytes() > 0) {
                    kernel_update_history_ring<static_cast<int>(NB), uint16_t>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len),
                            m_has_kill ? m_keep.data() : nullptr,
                            m_hist_u16.data(), nrows,
                            static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in.bias);
                } else {
                    kernel_update_history_ring<static_cast<int>(NB), float>
                        <<<grid, kBlock, 0, s>>>(
                            in.data, static_cast<int64_t>(in.row_len),
                            m_has_kill ? m_keep.data() : nullptr, m_hist.data(),
                            nrows, static_cast<int64_t>(m_nchans),
                            static_cast<int64_t>(m_hist_len),
                            static_cast<int64_t>(wstart),
                            static_cast<int64_t>(src_off),
                            static_cast<int64_t>(count), n_val, in.bias);
                }
            },
            "FDMTFFT (" DMT_GPU_NAME ")");
        m_hist_head = m_nsamps >= m_hist_len
                          ? SizeType{0}
                          : ((m_hist_head + m_nsamps) % m_hist_len);
    }

    void launch_stage(const StagesD& sd,
                      const StagesD::Stage& st,
                      const Geo& g,
                      const float2* in,
                      float2* out,
                      SizeType in_beam,
                      SizeType out_beam,
                      SizeType in_nb,
                      SizeType out_nb,
                      SizeType in_k0,
                      SizeType out_k0,
                      SizeType tile_start,
                      SizeType ntiles_total,
                      uint32_t out_row_base,
                      const uint32_t* prog_ids,
                      SizeType nprog,
                      SizeType nbeams,
                      bool from_level0,
                      cudaStream_t s,
                      bool half = false) const {
        if (nprog == 0 || ntiles_total == 0) {
            return;
        }
        const auto smem = 2 * st.max_nodes * kTileBins * sizeof(float2);
        const auto nt   = static_cast<int64_t>(ntiles_total);
        for (int64_t dt = 0; dt < nt; dt += kMaxGridY) {
            const dim3 grid(
                static_cast<unsigned>(nprog),
                static_cast<unsigned>(std::min<int64_t>(nt - dt, kMaxGridY)),
                static_cast<unsigned>(nbeams));
            gpu_utils::check_kernel_launch_params(grid, dim3(kStageThreads));
            const auto kernel = from_level0 ? kernel_tree_stage<true>
                                            : kernel_tree_stage<false>;
            kernel<<<grid, kStageThreads, smem, s>>>(
                sd.out_begin.data() + st.out_off,
                sd.lvl_off.data() + st.lvl_off, sd.ops.data() + st.ops_off,
                prog_ids, g.sfx.data(), in, static_cast<int64_t>(in_beam),
                m_l0_chan.data(), m_l0_shift.data(), g.w0.data(), out,
                static_cast<int64_t>(out_beam), static_cast<int64_t>(g.nb),
                static_cast<int64_t>(in_nb), static_cast<int64_t>(out_nb),
                static_cast<int64_t>(in_k0), static_cast<int64_t>(out_k0),
                out_row_base, static_cast<int>(st.nlev),
                static_cast<int>(st.max_nodes),
                static_cast<int>(tile_start + static_cast<SizeType>(dt)),
                half ? static_cast<int64_t>(g.n_fft / 2) : int64_t{0}, g.s1);
        }
    }

    void launch_stage_pair(const StagesD& sd,
                           const StagesD::Stage& st,
                           const Geo& g,
                           const float2* in_csrc,
                           const float4* in_mid,
                           float4* out_mid,
                           float2* out_z,
                           SizeType in_np,
                           SizeType out_np,
                           SizeType in_p0,
                           SizeType out_p0,
                           SizeType tile_start,
                           SizeType ntiles_total,
                           uint32_t out_row_base,
                           const uint32_t* prog_ids,
                           SizeType nprog,
                           bool from_level0,
                           bool fused_out,
                           cudaStream_t s) const {
        if (nprog == 0 || ntiles_total == 0) {
            return;
        }
        const auto smem = 2 * st.max_nodes * kTileBins * sizeof(float4);
        const auto nt   = static_cast<int64_t>(ntiles_total);
        const auto hm   = static_cast<int64_t>(g.n_fft / 2);
        for (int64_t dt = 0; dt < nt; dt += kMaxGridY) {
            const dim3 grid(
                static_cast<unsigned>(nprog),
                static_cast<unsigned>(std::min<int64_t>(nt - dt, kMaxGridY)),
                1U);
            gpu_utils::check_kernel_launch_params(grid,
                                                  dim3(kPairStageThreads));
            const auto kernel =
                from_level0
                    ? (fused_out ? kernel_tree_stage_pair<true, true>
                                 : kernel_tree_stage_pair<true, false>)
                    : (fused_out ? kernel_tree_stage_pair<false, true>
                                 : kernel_tree_stage_pair<false, false>);
            kernel<<<grid, kPairStageThreads, smem, s>>>(
                sd.out_begin.data() + st.out_off,
                sd.lvl_off.data() + st.lvl_off, sd.ops.data() + st.ops_off,
                prog_ids, g.sfx.data(), g.c_m.data(), in_csrc, in_mid,
                m_l0_chan.data(), m_l0_shift.data(), g.w0.data(), out_mid,
                out_z, static_cast<int64_t>(g.nb), static_cast<int64_t>(in_np),
                static_cast<int64_t>(out_np), static_cast<int64_t>(in_p0),
                static_cast<int64_t>(out_p0), out_row_base,
                static_cast<int>(st.nlev), static_cast<int>(st.max_nodes),
                static_cast<int>(tile_start + static_cast<SizeType>(dt)), hm,
                g.s1);
        }
    }

    // out_spec rows (`total_rows`, dist nb; overwritten) -> dst[row]
    // samples [o0, o0 + cnt) from transform sample skip, strip-mined through
    // `time` (at least g.c2r.batch_rows * g.n_fft floats). When `g.half_inv`
    // is active, `out_spec` holds fused Z_out[row][N/2] and is inverted
    // in-place directly into interleaved float[N] time rows.
    void inverse_rows_trimmed(const Geo& g,
                              float2* out_spec,
                              float* time,
                              float* dst,
                              SizeType total_rows,
                              SizeType skip,
                              SizeType o0,
                              SizeType cnt,
                              bool padded_c2r,
                              bool use_half_inv,
                              cudaStream_t s) const {
        if (use_half_inv) {
            const SizeType step   = g.half_inv.batch_rows;
            const SizeType half_m = g.n_fft / 2;
            for (SizeType r0 = 0; r0 < total_rows; r0 += step) {
                const SizeType strip     = std::min(step, total_rows - r0);
                const SizeType exec_rows = padded_c2r ? step : strip;
                float2* sp               = out_spec + (r0 * half_m);
                g.half_inv.execute_strip(
                    cuda::std::span<ComplexTypeGPU>(
                        reinterpret_cast<ComplexTypeGPU*>(sp),
                        exec_rows * half_m),
                    exec_rows, s);
                const dim3 grid(blocks_for(static_cast<int64_t>(cnt)),
                                grid_y(static_cast<int64_t>(strip)));
                fourier_gpu::kernel_trim<<<grid, kBlock, 0, s>>>(
                    reinterpret_cast<const float*>(sp),
                    dst + (r0 * m_nsamps_out), static_cast<int64_t>(strip),
                    static_cast<int64_t>(g.n_fft),
                    static_cast<int64_t>(m_nsamps_out),
                    static_cast<int64_t>(o0), static_cast<int64_t>(cnt),
                    static_cast<int64_t>(skip));
            }
            return;
        }
        const SizeType step = g.c2r.batch_rows;
        for (SizeType r0 = 0; r0 < total_rows; r0 += step) {
            const SizeType strip     = std::min(step, total_rows - r0);
            const SizeType exec_rows = padded_c2r ? step : strip;
            float2* sp               = out_spec + (r0 * g.nb);
            fourier_gpu::hermitian_edges(sp, exec_rows, g.nb, g.n_bins, g.n_fft,
                                         s);
            g.c2r.execute_strip(
                cuda::std::span<float>(time, exec_rows * g.n_fft),
                cuda::std::span<ComplexTypeGPU>(
                    reinterpret_cast<ComplexTypeGPU*>(sp), exec_rows * g.nb),
                exec_rows, s);
            const dim3 grid(blocks_for(static_cast<int64_t>(cnt)),
                            grid_y(static_cast<int64_t>(strip)));
            fourier_gpu::kernel_trim<<<grid, kBlock, 0, s>>>(
                time, dst + (r0 * m_nsamps_out), static_cast<int64_t>(strip),
                static_cast<int64_t>(g.n_fft),
                static_cast<int64_t>(m_nsamps_out), static_cast<int64_t>(o0),
                static_cast<int64_t>(cnt), static_cast<int64_t>(skip));
        }
    }

    // Channel spectra of one segment (`nrows` rows starting at `row_base`):
    // R2C into `spec`, or (half) in-place length-N/2 C2C in `win`.
    void forward(const Input& in,
                 const Geo& g,
                 float* win,
                 float2* spec,
                 SizeType nrows,
                 SizeType row_base,
                 SizeType p0,
                 SizeType zeros,
                 cudaStream_t s,
                 bool half = false) const {
        fill(in, g, win, nrows, row_base, p0, zeros, s);
        if (half) {
            g.half.execute(cuda::std::span<ComplexTypeGPU>(
                               reinterpret_cast<ComplexTypeGPU*>(win),
                               nrows * (g.n_fft / 2)),
                           s);
            return;
        }
        g.r2c.execute(
            cuda::std::span<float>(win, nrows * g.n_fft),
            cuda::std::span<ComplexTypeGPU>(
                reinterpret_cast<ComplexTypeGPU*>(spec), nrows * g.nb),
            s);
    }

    // Run all tree stages across bin slabs [0, g.nb) for a single beam's
    // channel spectrum `chan_src` into `out_spec`.
    void run_tree_beam(const Geo& g,
                       const float2* chan_src,
                       float2* out_spec,
                       const DmBatch* batch,
                       bool half,
                       cudaStream_t s) const {
        const auto& sts = m_stages.stages;
        const uint32_t row_off =
            batch != nullptr ? static_cast<uint32_t>(batch->q0) : 0U;
        if (m_use_pair && half && g.half_inv) {
            for (SizeType p0 = 0; p0 < g.npb; p0 += m_slab_pairs) {
                const SizeType sp     = std::min(m_slab_pairs, g.npb - p0);
                const SizeType t0     = p0 / kTileBins;
                const SizeType ntiles = sp / kTileBins;
                for (SizeType i = 0; i < sts.size(); ++i) {
                    const bool first = (i == 0);
                    const bool last  = (i + 1 == sts.size());
                    const float4* in_mid =
                        first ? nullptr
                              : reinterpret_cast<const float4*>(
                                    m_mid[(i - 1) % 2].data());
                    float4* out_mid =
                        last ? nullptr
                             : reinterpret_cast<float4*>(m_mid[i % 2].data());
                    const uint32_t* pids =
                        batch != nullptr
                            ? (m_batch_progs.data() + batch->stages[i].off)
                            : (m_stages.prog_order.data() + sts[i].out_off);
                    const SizeType nprog = batch != nullptr
                                               ? batch->stages[i].count
                                               : sts[i].nprog;
                    launch_stage_pair(
                        m_stages, sts[i], g, first ? chan_src : nullptr, in_mid,
                        out_mid, last ? out_spec : nullptr,
                        first ? g.npb : m_slab_pairs,
                        last ? g.npb : m_slab_pairs, first ? 0 : p0,
                        last ? 0 : p0, t0, ntiles, last ? row_off : 0U, pids,
                        nprog, first, last, s);
                }
            }
            return;
        }
        for (SizeType k0 = 0; k0 < g.nb; k0 += m_slab_bins) {
            const SizeType sb     = std::min(m_slab_bins, g.nb - k0);
            const SizeType t0     = k0 / kTileBins;
            const SizeType ntiles = sb / kTileBins;
            for (SizeType i = 0; i < sts.size(); ++i) {
                const bool first = (i == 0);
                const bool last  = (i + 1 == sts.size());
                const float2* src =
                    first ? chan_src : m_mid[(i - 1) % 2].data();
                float2* dst           = last ? out_spec : m_mid[i % 2].data();
                const SizeType in_nb  = first ? g.nb : m_slab_bins;
                const SizeType out_nb = last ? g.nb : m_slab_bins;
                const SizeType in_k0  = first ? 0 : k0;
                const SizeType out_k0 = last ? 0 : k0;
                const uint32_t* pids =
                    batch != nullptr
                        ? (m_batch_progs.data() + batch->stages[i].off)
                        : (m_stages.prog_order.data() + sts[i].out_off);
                const SizeType nprog =
                    batch != nullptr ? batch->stages[i].count : sts[i].nprog;
                launch_stage(m_stages, sts[i], g, src, dst, 0, 0, in_nb, out_nb,
                             in_k0, out_k0, t0, ntiles, last ? row_off : 0U,
                             pids, nprog, /*nbeams=*/1, first, s,
                             first && half);
            }
        }
    }

    // Strip-mined C2R handing each strip directly to the search sink while
    // warm in L2 cache (eliminates giant nbeams*ndms*n_fft time buffer).
    void inverse_rows_search(const Geo& g,
                             float2* out_spec,
                             float* time,
                             SizeType beam,
                             SizeType q0,
                             SizeType total_rows,
                             SizeType skip,
                             SizeType drop,
                             SizeType cnt,
                             uint64_t sample_begin,
                             bool padded_c2r,
                             detail::FDMTSearchSink& sink,
                             cudaStream_t s) const {
        if (g.half_inv) {
            const SizeType step   = g.half_inv.batch_rows;
            const SizeType half_m = g.n_fft / 2;
            for (SizeType r0 = 0; r0 < total_rows; r0 += step) {
                const SizeType strip     = std::min(step, total_rows - r0);
                const SizeType exec_rows = padded_c2r ? step : strip;
                float2* sp               = out_spec + (r0 * half_m);
                g.half_inv.execute_strip(
                    cuda::std::span<ComplexTypeGPU>(
                        reinterpret_cast<ComplexTypeGPU*>(sp),
                        exec_rows * half_m),
                    exec_rows, s);
                const detail::FDMTSearchInput input{
                    .state = reinterpret_cast<const float*>(sp) + skip + drop,
                    .row_stride        = g.n_fft,
                    .beam_stride       = 0,
                    .nsamps            = cnt - drop,
                    .sample_begin      = sample_begin,
                    .materialized_root = true,
                    .beam_begin        = beam,
                    .beam_count        = 1,
                    .row_begin         = q0 + r0,
                    .row_count         = strip,
                    .stream            = Stream{s},
                };
                sink.consume(m_plan->get_niters(), input);
            }
            return;
        }
        const SizeType step = g.c2r.batch_rows;
        for (SizeType r0 = 0; r0 < total_rows; r0 += step) {
            const SizeType strip     = std::min(step, total_rows - r0);
            const SizeType exec_rows = padded_c2r ? step : strip;
            float2* sp               = out_spec + (r0 * g.nb);
            fourier_gpu::hermitian_edges(sp, exec_rows, g.nb, g.n_bins, g.n_fft,
                                         s);
            g.c2r.execute_strip(
                cuda::std::span<float>(time, exec_rows * g.n_fft),
                cuda::std::span<ComplexTypeGPU>(
                    reinterpret_cast<ComplexTypeGPU*>(sp), exec_rows * g.nb),
                exec_rows, s);
            const detail::FDMTSearchInput input{
                .state             = time + skip + drop,
                .row_stride        = g.n_fft,
                .beam_stride       = 0,
                .nsamps            = cnt - drop,
                .sample_begin      = sample_begin,
                .materialized_root = true,
                .beam_begin        = beam,
                .beam_count        = 1,
                .row_begin         = q0 + r0,
                .row_count         = strip,
                .stream            = Stream{s},
            };
            sink.consume(m_plan->get_niters(), input);
        }
    }

    void forward_beam(const Input& in_b,
                      const Geo& g,
                      float* win,
                      float2* spec,
                      SizeType beam,
                      SizeType p0,
                      SizeType zeros,
                      cudaStream_t s,
                      bool half = false) const {
        fill_beam(in_b, g, win, beam, p0, zeros, s);
        if (half) {
            g.half.execute(cuda::std::span<ComplexTypeGPU>(
                               reinterpret_cast<ComplexTypeGPU*>(win),
                               m_nchans * (g.n_fft / 2)),
                           s);
            return;
        }
        g.r2c.execute(
            cuda::std::span<float>(win, m_nchans * g.n_fft),
            cuda::std::span<ComplexTypeGPU>(
                reinterpret_cast<ComplexTypeGPU*>(spec), m_nchans * g.nb),
            s);
    }

    void run_beam(SizeType b,
                  const Input& in_b,
                  float* beam_dmt,
                  cudaStream_t s,
                  detail::FDMTSearchSink* sink = nullptr) {
        const auto& g        = *m_geo;
        const bool half      = static_cast<bool>(g.half);
        const bool use_h_inv = m_use_pair && half && g.half_inv;
        for (SizeType seg = 0; seg < m_seg.nseg; ++seg) {
            const auto o0      = seg * m_seg.hop;
            const auto cnt     = std::min(m_seg.hop, m_nsamps_out - o0);
            const auto latency = m_geom.latency;
            const auto pos     = m_search_pos + o0;
            const auto drop =
                sink != nullptr && pos < latency
                    ? std::min(cnt, static_cast<SizeType>(latency - pos))
                    : SizeType{0};
            if (drop == cnt) {
                continue;
            }
            forward_beam(in_b, g, m_win.data(), m_spec.data(), b, o0,
                         m_seg.zeros, s, half);
            const float2* csrc =
                half ? reinterpret_cast<const float2*>(m_win.data())
                     : m_spec.data();
            if (sink != nullptr) {
                const uint64_t sb = pos + drop - latency;
                if (m_dm_batches.empty()) {
                    run_tree_beam(g, csrc, m_out_spec.data(), nullptr, half, s);
                    inverse_rows_search(g, m_out_spec.data(), m_win.data(), b,
                                        0, m_ndms, m_seg.skip, drop, cnt, sb,
                                        /*padded_c2r=*/false, *sink, s);
                } else {
                    for (const auto& batch : m_dm_batches) {
                        run_tree_beam(g, csrc, m_out_spec.data(), &batch, half,
                                      s);
                        inverse_rows_search(
                            g, m_out_spec.data(), m_c2r_buf.data(), b, batch.q0,
                            batch.q1 - batch.q0, m_seg.skip, drop, cnt, sb,
                            /*padded_c2r=*/true, *sink, s);
                    }
                }
                continue;
            }
            if (m_dm_batches.empty()) {
                run_tree_beam(g, csrc, m_out_spec.data(), nullptr, half, s);
                inverse_rows_trimmed(g, m_out_spec.data(), m_win.data(),
                                     beam_dmt, m_ndms, m_seg.skip, o0, cnt,
                                     /*padded_c2r=*/false, use_h_inv, s);
            } else {
                for (const auto& batch : m_dm_batches) {
                    run_tree_beam(g, csrc, m_out_spec.data(), &batch, half, s);
                    inverse_rows_trimmed(g, m_out_spec.data(), m_c2r_buf.data(),
                                         beam_dmt + (batch.q0 * m_nsamps_out),
                                         batch.q1 - batch.q0, m_seg.skip, o0,
                                         cnt, /*padded_c2r=*/true, use_h_inv,
                                         s);
                }
            }
        }
        update_history_beam(in_b, b, s);
    }

    // With `sink` (execute_search), each segment's DM rows are handed to it
    // straight from the strip-mined C2R output, in input-stream sample
    // coordinates, instead of being trimmed into `dmt`. Beam-outer so host
    // staging stays O(1) beam and candidate emission order matches CPU.
    void run(const Input& in,
             float* dmt,
             cudaStream_t s,
             detail::FDMTSearchSink* sink = nullptr) {
        flush_hist_zero(s);
        if (sink != nullptr && m_valid_nsamps < m_nsamps) {
            m_eof_pos = std::min(m_eof_pos, m_search_pos + m_valid_nsamps);
        }
        const SizeType beam_out = m_ndms * m_nsamps_out;
        for (SizeType b = 0; b < m_nbeams; ++b) {
            run_beam(b, beam_input(in, b),
                     dmt != nullptr ? dmt + (b * beam_out) : nullptr, s, sink);
        }
        advance_hist_head();
        if (sink != nullptr) {
            m_search_pos += m_nsamps;
        }
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): execute");
    }

    // ---- stepper ----

    void ensure_stepper() {
        if (m_step_geo != nullptr) {
            return;
        }
        if (m_geo->n_fft == m_geom.n_fft && m_dm_batch == m_ndms && !m_search) {
            m_step_geo = m_geo.get();
        } else {
            m_step_geo_own =
                make_geo(m_geom.n_fft, false, /*for_stepper=*/true);
            m_step_geo = m_step_geo_own.get();
        }
        if (!m_step_geo->r2c || !m_step_geo->c2r) {
            if (!m_step_geo->r2c) {
                m_step_geo->r2c =
                    make_r2c(m_step_geo->n_fft, m_step_geo->nb, m_nchans);
            }
            if (!m_step_geo->c2r) {
                const SizeType batch = utils::strip_batch_rows(
                    m_ndms, m_step_geo->n_fft, m_strip_elems);
                m_step_geo->c2r = utils::BatchedCUFFT(
                    utils::FFTKind::kC2R, m_step_geo->n_fft, m_ndms, batch,
                    m_device_id, m_step_geo->n_fft, m_step_geo->nb);
            }
            const SizeType need_work = m_step_geo->max_plan_work();
            if (need_work > m_step_geo->work.bytes()) {
                m_device_work.wait();
                m_step_geo->work.reserve(need_work);
            }
            m_step_geo->bind_work();
        }
        const auto& g = *m_step_geo;
        m_step_stages.build(fdmt_fft::level_tree_stages(m_dag, kMaxOut));
        m_step_win.reserve(m_nchans * g.n_fft);
        m_step_spec.reserve_zeroed(m_nbeams * m_nchans * g.nb);
        for (auto& st : m_state) {
            st.reserve(m_nbeams * m_max_coords * g.nb);
        }
        m_step_time_d.reserve(g.c2r.batch_rows * g.n_fft);
    }

    cudaStream_t util_stream() {
        if (m_util_stream == nullptr) {
            gpu_utils::check_gpu_call(
                cudaStreamCreateWithFlags(&m_util_stream,
                                          cudaStreamNonBlocking),
                "FDMTFFT (" DMT_GPU_NAME "): utility stream creation failed");
        }
        return m_util_stream;
    }

    void flush_hist_zero(cudaStream_t s) const {
        if (m_hist_zero && m_hist_len > 0) {
            zero_hist_async(s);
            m_hist_head = 0;
            m_hist_zero = false;
        }
    }

    void start_stepper(const Input& in, float* dmt, cudaStream_t s) {
        flush_hist_zero(s);
        ensure_stepper();
        const auto& g = *m_step_geo;
        for (SizeType b = 0; b < m_nbeams; ++b) {
            forward(in, g, m_step_win.data(),
                    m_step_spec.data() + (b * m_nchans * g.nb), m_nchans,
                    b * m_nchans, 0, 0, s);
        }
        const dim3 grid(blocks_for(static_cast<int64_t>(g.nb)),
                        grid_y(static_cast<int64_t>(m_dag.ncoords[0])),
                        grid_y(static_cast<int64_t>(m_nbeams)));
        gpu_utils::check_kernel_launch_params(grid, dim3(kBlock));
        kernel_level0_state<<<grid, kBlock, 0, s>>>(
            m_step_spec.data(), m_l0_chan.data(), m_l0_shift.data(),
            g.w0.data(), m_state[0].data(),
            static_cast<int64_t>(m_dag.ncoords[0]),
            static_cast<int64_t>((g.n_fft / 2) + 1), static_cast<int64_t>(g.nb),
            static_cast<int64_t>(m_nchans * g.nb),
            static_cast<int64_t>(m_max_coords * g.nb),
            static_cast<int64_t>(m_nbeams));
        gpu_utils::check_last_gpu_error("FDMTFFT (" DMT_GPU_NAME "): reset");
        m_step_in     = m_state[0].data();
        m_step_out    = m_state[1].data();
        m_step_dmt    = dmt;
        m_step_src    = in;
        m_step_stream = s;
        m_level       = 0;
        m_initialized = true;
        m_view_valid  = false;
    }

    [[nodiscard]] SizeType view_nsamps() const {
        if (m_mode == FDMTMode::kFull) {
            return m_plan->get_container().state_shape[m_level].nsamps;
        }
        return m_nsamps;
    }

    // Beam 0 of the current level in the time domain, in batches of
    // kViewBatch rows through one small C2R plan. The plan is sized once,
    // for the widest level (at most kViewBatch rows), and a partial last
    // batch runs it whole: the rows past the tail hold stale or zeroed
    // spectra and are never trimmed into the view. Re-planning per level or
    // per partial batch cost ~3 ms per level view on an L40S.
    void materialize_view() const {
        if (m_view_valid) {
            return;
        }
        const gpu_utils::ScopedDevice dev(m_device_id);
        const auto& g = *m_step_geo;
        const auto s  = m_step_stream;
        gpu_utils::ScopedDeviceWork work(m_device_work, s);
        const auto rows  = m_plan->get_container().state_shape[m_level].ncoords;
        const auto nsv   = view_nsamps();
        const auto batch = std::min(kViewBatch, m_max_coords);
        if (!m_view_c2r) {
            m_view_c2r = std::make_unique<utils::CUFFTManager>(
                utils::FFTKind::kC2R, g.n_fft, batch, m_device_id, g.n_fft,
                g.nb);
            m_view_spec.reserve(batch * g.nb);
            m_view_time.reserve(batch * g.n_fft);
            // Defined values in the rows a partial batch leaves untouched.
            gpu_utils::check_gpu_call(
                cudaMemsetAsync(m_view_spec.data(), 0, m_view_spec.bytes(), s),
                "FDMTFFT (" DMT_GPU_NAME "): view");
        }
        m_view_d.reserve(m_max_coords * std::max(nsv, m_nsamps_out));
        const auto skip = m_geom.skip;
        const auto cnt  = nsv;
        for (SizeType r0 = 0; r0 < rows; r0 += batch) {
            const auto n = std::min(batch, rows - r0);
            const dim3 grid(blocks_for(static_cast<int64_t>(g.nb)),
                            grid_y(static_cast<int64_t>(n)));
            kernel_copy_rows<<<grid, kBlock, 0, s>>>(
                m_step_in + (r0 * g.nb), m_view_spec.data(),
                static_cast<int64_t>(n), static_cast<int64_t>(g.nb));
            fourier_gpu::hermitian_edges(m_view_spec.data(), n, g.nb, g.n_bins,
                                         g.n_fft, s);
            m_view_c2r->execute(
                cuda::std::span<float>(m_view_time.data(), batch * g.n_fft),
                cuda::std::span<ComplexTypeGPU>(
                    reinterpret_cast<ComplexTypeGPU*>(m_view_spec.data()),
                    batch * g.nb),
                s);
            const dim3 tgrid(blocks_for(static_cast<int64_t>(cnt)),
                             grid_y(static_cast<int64_t>(n)));
            fourier_gpu::kernel_trim<<<tgrid, kBlock, 0, s>>>(
                m_view_time.data(), m_view_d.data() + (r0 * nsv),
                static_cast<int64_t>(n), static_cast<int64_t>(g.n_fft),
                static_cast<int64_t>(nsv), 0, static_cast<int64_t>(cnt),
                static_cast<int64_t>(skip));
        }
        gpu_utils::check_gpu_call(cudaStreamSynchronize(s),
                                  "FDMTFFT (" DMT_GPU_NAME "): view");
        work.mark();
        m_view_valid   = true;
        m_view_h_valid = false;
    }

    [[nodiscard]] const float* host_view() const {
        require_stepper();
        materialize_view();
        if (!m_view_h_valid) {
            const auto n =
                m_plan->get_container().state_shape[m_level].ncoords *
                view_nsamps();
            m_view_h.resize(n);
            gpu_utils::check_gpu_call(
                cudaMemcpy(m_view_h.data(), m_view_d.data(), n * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "FDMTFFT (" DMT_GPU_NAME "): host view");
            m_view_h_valid = true;
        }
        return m_view_h.data();
    }
};

// Packed rows -> float rows (code - mean); samples from n_valid on read 0.
template <int NB>
__global__ void kernel_unpack_minus_mean(const uint8_t* __restrict__ src,
                                         int64_t row_len,
                                         float* __restrict__ dst,
                                         int64_t nrows,
                                         int64_t nsamps,
                                         int64_t n_valid,
                                         float mean) {
    const auto t =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= nsamps) {
        return;
    }
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        dst[(row * nsamps) + t] =
            t < n_valid ? read_sample<NB>(src, row, row_len, t) - mean : 0.0F;
    }
}

class PackedFloatBlockCuda final : public detail::PackedFloatBlock {
public:
    PackedFloatBlockCuda(SizeType rows,
                         SizeType nsamps,
                         SizeType nbits,
                         float mean,
                         int device,
                         bool defer)
        : m_rows(rows),
          m_nsamps(nsamps),
          m_nbits(nbits),
          m_row_bytes(bit_pack_utils::packed_row_bytes(nsamps, nbits)),
          m_mean(mean),
          m_device(device) {
        if (!valid_nbits(nbits)) {
            throw std::invalid_argument(
                "FDMTFFTBoxcar: input_nbits must be 1, 2, 4, 8 or 16");
        }
        const gpu_utils::ScopedDevice dev(m_device);
        const gpu_utils::DeferScope scope(defer ? &m_deferred : nullptr);
        m_packed.reserve(m_rows * m_row_bytes);
    }
    ~PackedFloatBlockCuda() override {
        const gpu_utils::ScopedDevice dev(m_device,
                                          gpu_utils::ScopedDevice::kNoThrow);
        try {
            m_reads.wait();
        } catch (...) { // NOLINT(bugprone-empty-catch)
        }
    }
    PackedFloatBlockCuda(const PackedFloatBlockCuda&)            = delete;
    PackedFloatBlockCuda& operator=(const PackedFloatBlockCuda&) = delete;
    PackedFloatBlockCuda(PackedFloatBlockCuda&&)                 = delete;
    PackedFloatBlockCuda& operator=(PackedFloatBlockCuda&&)      = delete;

    [[nodiscard]] SizeType bytes() const noexcept override {
        return m_packed.bytes();
    }
    void allocate() override {
        const gpu_utils::ScopedDevice dev(m_device);
        const auto before = gpu_utils::device_memory_info();
        try {
            m_deferred.materialize();
        } catch (const std::exception& e) {
            throw gpu_utils::allocation_failure(
                "FDMTFFTBoxcar (" DMT_GPU_NAME ")", bytes(), before, e,
                gpu_utils::kAdviceBoxcar);
        }
    }
    DeviceSpan<const float> unpack(DeviceSpan<const uint8_t> packed,
                                   SizeType n_valid,
                                   float* dst,
                                   Stream stream) override {
        if (packed.size() != m_rows * m_row_bytes) {
            throw std::invalid_argument(
                fmt::format("FDMTFFTBoxcar: expected {} packed bytes, got {}",
                            m_rows * m_row_bytes, packed.size()));
        }
        const gpu_utils::ScopedDevice dev(m_device);
        const auto s = to_cuda(stream);
        m_reads.order(s);
        run(packed.data(), n_valid, dst, s);
        return {dst, m_rows * m_nsamps, {detail::kGPUBackend, m_device}};
    }
    DeviceSpan<const float> upload(std::span<const uint8_t> packed,
                                   SizeType n_valid,
                                   float* dst) override {
        if (packed.size() != m_rows * m_row_bytes) {
            throw std::invalid_argument(
                fmt::format("FDMTFFTBoxcar: expected {} packed bytes, got {}",
                            m_rows * m_row_bytes, packed.size()));
        }
        const gpu_utils::ScopedDevice dev(m_device);
        m_reads.wait();
        gpu_utils::check_gpu_call(
            cudaMemcpy(m_packed.data(), packed.data(), packed.size_bytes(),
                       cudaMemcpyHostToDevice),
            "FDMTFFTBoxcar (" DMT_GPU_NAME "): packed upload");
        run(m_packed.data(), n_valid, dst, nullptr);
        return {dst, m_rows * m_nsamps, {detail::kGPUBackend, m_device}};
    }
    void release(Stream stream) override {
        const gpu_utils::ScopedDevice dev(m_device);
        m_reads.mark(to_cuda(stream));
    }

private:
    void run(const uint8_t* src, SizeType n_valid, float* dst, cudaStream_t s) {
        const auto nrows = static_cast<int64_t>(m_rows);
        const dim3 grid(blocks_for(static_cast<int64_t>(m_nsamps)),
                        grid_y(nrows));
        bit_pack_utils::dispatch_nbits(
            m_nbits,
            [&]<unsigned NB>() {
                kernel_unpack_minus_mean<static_cast<int>(NB)>
                    <<<grid, kBlock, 0, s>>>(
                        src, static_cast<int64_t>(m_row_bytes), dst, nrows,
                        static_cast<int64_t>(m_nsamps),
                        static_cast<int64_t>(std::min(n_valid, m_nsamps)),
                        m_mean);
            },
            "FDMTFFTBoxcar (" DMT_GPU_NAME ")");
        gpu_utils::check_last_gpu_error("FDMTFFTBoxcar (" DMT_GPU_NAME
                                        "): unpack");
    }

    SizeType m_rows;
    SizeType m_nsamps;
    SizeType m_nbits;
    SizeType m_row_bytes;
    float m_mean;
    int m_device;
    gpu_utils::PendingList m_deferred;
    DevBuf<uint8_t> m_packed;
    gpu_utils::DeviceWorkFence m_reads;
};

} // namespace

std::unique_ptr<detail::FDMTFFTEngine>
detail::make_fdmt_fft_gpu(const plans::FDMTPlan& plan,
                          const detail::FDMTFFTEngineConfig& cfg) {
    return std::make_unique<FDMTFFTCudaEngine>(plan, cfg);
}

std::unique_ptr<detail::PackedFloatBlock>
detail::make_packed_float_block_gpu(SizeType rows,
                                    SizeType nsamps,
                                    SizeType nbits,
                                    float mean,
                                    int device,
                                    bool defer) {
    return std::make_unique<PackedFloatBlockCuda>(rows, nsamps, nbits, mean,
                                                  device, defer);
}

} // namespace dmt::algorithms
