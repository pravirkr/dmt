#pragma once

#include <cstdint>
#include <type_traits>

#include "dmt/fdmt_box_weights.hpp"
#include "dmt/fdmt_direct.hpp"
#include "dmt/gpu_compat.cuh"

// Device side of the direct low levels (see fdmt_direct.hpp). Per chunk:
// kernel_direct_prefix writes every channel's running sum over the input
// window (history + chunk) once; kernel_direct_level stages a subband's
// windows in shared memory and evaluates its level-K rows.

namespace dmt::algorithms::detail {

/// Output samples per block of kernel_direct_level, warps per block, and
/// level-K rows per warp (accumulated in registers across channel passes).
inline constexpr int kDirectTile        = 512;
inline constexpr int kDirectWarps       = 8;
inline constexpr int kDirectRowsPerWarp = 2;

/// Threads per block of kernel_direct_prefix, and samples each sums per
/// segment (a segment of kPrefixThreads * kPrefixRun samples is staged in
/// shared memory).
inline constexpr int kPrefixThreads = 256;
inline constexpr int kPrefixRun     = 8;

/// Double-single Knuth TwoSum device helpers for DirectFloat2 (pure FP32 ops:
/// avoids the 1/64 FP64 penalty on Ada/Lovelace/RDNA GPUs while preserving
/// DC-offset and integer exactness for sums < 2^48 and box sums < 2^24).
__device__ __forceinline__ DirectFloat2 direct_two_sum(float a, float b) {
    const float s  = gpu_compat::fadd_rn(a, b);
    const float bb = gpu_compat::fsub_rn(s, a);
    const float e =
        gpu_compat::fadd_rn(gpu_compat::fsub_rn(a, gpu_compat::fsub_rn(s, bb)),
                            gpu_compat::fsub_rn(b, bb));
    return {s, e};
}

__device__ __forceinline__ DirectFloat2 direct_ds_add_f32(DirectFloat2 a,
                                                          float b) {
    const DirectFloat2 se = direct_two_sum(a.hi, b);
    const float e         = gpu_compat::fadd_rn(se.lo, a.lo);
    const float h2        = gpu_compat::fadd_rn(se.hi, e);
    const float l2 = gpu_compat::fsub_rn(e, gpu_compat::fsub_rn(h2, se.hi));
    return {h2, l2};
}

__device__ __forceinline__ DirectFloat2 direct_ds_add(DirectFloat2 a,
                                                      DirectFloat2 b) {
    const DirectFloat2 se = direct_two_sum(a.hi, b.hi);
    const float e = gpu_compat::fadd_rn(se.lo, gpu_compat::fadd_rn(a.lo, b.lo));
    const float h2 = gpu_compat::fadd_rn(se.hi, e);
    const float l2 = gpu_compat::fsub_rn(e, gpu_compat::fsub_rn(h2, se.hi));
    return {h2, l2};
}

__device__ __forceinline__ float direct_ds_diff_f32(DirectFloat2 b,
                                                    DirectFloat2 a) {
    // By Sterbenz's lemma, b.hi - a.hi is exact under cancellation (the
    // DC-offset regime where double-single matters), so 3 FP32 ops suffice
    // instead of a full 9-op TwoSum difference.
    return gpu_compat::fadd_rn(gpu_compat::fsub_rn(b.hi, a.hi),
                               gpu_compat::fsub_rn(b.lo, a.lo));
}

template <typename TP> __device__ __forceinline__ TP direct_zero() {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return {0.0F, 0.0F};
    } else {
        return TP{0};
    }
}

template <typename TP> __device__ __forceinline__ TP direct_from_f32(float v) {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return {v, 0.0F};
    } else {
        return static_cast<TP>(v);
    }
}

template <typename TP> __device__ __forceinline__ TP direct_acc(TP a, TP b) {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return direct_ds_add(a, b);
    } else {
        return a + b;
    }
}

template <typename TP>
__device__ __forceinline__ TP direct_acc_sample(TP a, TP sample) {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return direct_ds_add_f32(a, sample.hi);
    } else {
        return a + sample;
    }
}

template <typename TP>
__device__ __forceinline__ TP direct_shfl_up(TP v, unsigned delta) {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return {gpu_compat::shfl_up(v.hi, delta),
                gpu_compat::shfl_up(v.lo, delta)};
    } else {
        return gpu_compat::shfl_up(v, delta);
    }
}

template <typename TP>
__device__ __forceinline__ TP direct_shfl(TP v, int src) {
    if constexpr (std::is_same_v<TP, DirectFloat2>) {
        return {gpu_compat::shfl(v.hi, src), gpu_compat::shfl(v.lo, src)};
    } else {
        return gpu_compat::shfl(v, src);
    }
}

__device__ __forceinline__ int prefix_swiz(int idx) { return idx + (idx >> 5); }

/**
 * @brief Running sums of every channel over [-window, active) of the chunk:
 * prefix[row][j + 1] = sum of x(-window .. -window + j), prefix[row][0] = 0,
 * rows (beam * nchans + c) `pitch` apart. Samples before the chunk come from
 * `win_in` (the last `window` input samples of each row; zeros if null).
 * One block per row (grid (nchans, 1, beams)): each segment is staged in
 * shared memory, every thread sums a run of kPrefixRun samples, and a
 * block-wide scan of the runs (plus the previous segments' total) gives the
 * running sums.
 */
template <typename Input, typename TP = float>
__global__ __launch_bounds__(kPrefixThreads) void kernel_direct_prefix(
    const Input waterfall,
    const float* __restrict__ win_in,
    int window,
    int nchans,
    int active,
    TP* __restrict__ prefix,
    int pitch,
    int valid_active = -1) {
    // TP: DirectFloat2, float, or uint32_t for packed input (exact integer
    // sums; the engine checks (window + chunk) * maxval fits).
    constexpr int kWarp      = gpu_compat::kLogicalWarp;
    constexpr int kSegment   = kPrefixThreads * kPrefixRun;
    constexpr int kSegStride = kSegment + (kSegment / 32);
    constexpr int kWarps     = kPrefixThreads / kWarp;
    __shared__ TP seg[kSegStride];
    __shared__ TP warp_sums[kWarps];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    const auto row = (static_cast<int64_t>(blockIdx.z) * nchans) +
                     static_cast<int64_t>(blockIdx.x);
    TP* p          = prefix + (row * pitch);
    if (tid == 0) {
        p[0] = direct_zero<TP>();
    }
    const int valid_lim = valid_active < 0 ? active : valid_active;
    const int n         = window + active;
    TP carry            = direct_zero<TP>();
    for (int s0 = 0; s0 < n; s0 += kSegment) {
        for (int j = tid; j < kSegment; j += kPrefixThreads) {
            const int tau = s0 + j - window;
            TP v          = direct_zero<TP>();
            if (s0 + j < n) {
                if (tau >= 0) {
                    if (tau < valid_lim) {
                        v = direct_from_f32<TP>(waterfall.load(row, tau));
                    }
                } else if (win_in != nullptr) {
                    v = direct_from_f32<TP>(win_in[(row * window) + s0 + j]);
                }
            }
            seg[prefix_swiz(j)] = v;
        }
        __syncthreads();
        // This thread's run, then an exclusive scan of the runs.
        TP run = direct_zero<TP>();
#pragma unroll
        for (int k = 0; k < kPrefixRun; ++k) {
            run = direct_acc_sample(run,
                                    seg[prefix_swiz((tid * kPrefixRun) + k)]);
        }
        TP incl = run;
#pragma unroll
        for (int o = 1; o < kWarp; o <<= 1) {
            const TP u = direct_shfl_up(incl, o);
            if (lane >= o) {
                incl = direct_acc(incl, u);
            }
        }
        if (lane == kWarp - 1) {
            warp_sums[warp] = incl;
        }
        __syncthreads();
        TP before = carry;
        TP total  = direct_zero<TP>();
        for (int w = 0; w < kWarps; ++w) {
            if (w < warp) {
                before = direct_acc(before, warp_sums[w]);
            }
            total = direct_acc(total, warp_sums[w]);
        }
        // Exclusive scan from the lane below (causal: no later sample).
        TP excl = direct_shfl_up(incl, 1);
        if (lane == 0) {
            excl = direct_zero<TP>();
        }
        TP acc = direct_acc(before, excl);
#pragma unroll
        for (int k = 0; k < kPrefixRun; ++k) {
            const int sw = prefix_swiz((tid * kPrefixRun) + k);
            acc          = direct_acc_sample(acc, seg[sw]);
            seg[sw]      = acc;
        }
        __syncthreads();
        for (int j = tid; j < kSegment && s0 + j < n; j += kPrefixThreads) {
            p[s0 + j + 1] = seg[prefix_swiz(j)];
        }
        carry = direct_acc(carry, total);
        __syncthreads();
    }
}

/// Packed input to a transform engine (FDMTDirectRound): the tree's
/// level-0 box means of packed input are the integer box sums rounded by
/// their recipe on 2^-F (fdmt_box_weights.hpp), not the float weights, so
/// each leaf applies the recipe to its exact uint32 box sum; rows accumulate
/// in integer units (`round` null without box smearing: each leaf is one
/// sample) and are stored as the level's type: integers as they are, float
/// times `unit` (2^-F, or 1 without box smearing).
struct FDMTDirectRound {
    const FDMTBoxRound* round{nullptr};
    int round_u64{0};
    float unit{1.0F};
};

/// Rounded box mean of packed leaf box sum `sum` (FDMTDirectRound).
__device__ __forceinline__ uint32_t
direct_round_leaf(const FDMTDirectRound& rnd, int s, uint64_t sum) {
    if (rnd.round == nullptr) {
        return static_cast<uint32_t>(sum);
    }
    const FDMTBoxRound r = rnd.round[s];
    return rnd.round_u64 != 0
               ? static_cast<uint32_t>(box_round_apply<uint64_t>(sum, r))
               : box_round_apply<uint32_t>(static_cast<uint32_t>(sum), r);
}

/// An integer-unit row value stored as TStore (FDMTDirectRound).
template <typename TStore>
__device__ __forceinline__ TStore direct_round_store(uint32_t acc, float unit) {
    if constexpr (std::is_floating_point_v<TStore>) {
        return static_cast<float>(acc) * unit;
    } else {
        return static_cast<TStore>(acc);
    }
}

/**
 * @brief Level-K rows of one chunk from the running sums. Block: kRows rows
 * of one subband (blockIdx.y) and one kDirectTile tile of one beam
 * (blockIdx.z = beam * ntiles + tile). The subband's channels are staged in
 * passes of `cpass` channels; each lane accumulates its samples of every
 * row in registers across the passes.
 */
template <typename TP     = float,
          typename TOut   = float,
          bool kRound     = false,
          typename TStore = TOut>
__global__ __launch_bounds__(kDirectWarps * 32) void kernel_direct_level(
    const TP* __restrict__ prefix,
    int pitch,
    int window,
    int nchans,
    const FDMTDirectSub* __restrict__ subs,
    const int32_t* __restrict__ leaf_off,
    const FDMTDirectLeaf* __restrict__ leaves,
    TStore* __restrict__ out,
    int row_stride,
    int64_t out_beam_stride,
    int cpass,
    int active,
    int ntiles,
    FDMTDirectRound rnd = {},
    int64_t total_z     = 0) {
    // Float (DirectFloat2), or packed input: uint32_t running sums, and either
    // integer leaf weights (the search: the exact dyadic box weights, held
    // exactly in the float `w`) and uint32_t / uint64_t rows, or (kRound, the
    // transform) the rounded box means summed in uint32_t and stored as
    // the level's int_tree type; integer sums are exact.
    static_assert(!kRound || (std::is_same_v<TP, uint32_t> &&
                              std::is_same_v<TOut, uint32_t>),
                  "packed rounding: uint32 sums and rows");
    extern __shared__ __align__(16) unsigned char smem_bytes[];
    TP* smem               = reinterpret_cast<TP*>(smem_bytes);
    constexpr int kWarp    = gpu_compat::kLogicalWarp;
    constexpr int kPer     = kDirectTile / kWarp;
    constexpr int kRows    = kDirectRowsPerWarp * kDirectWarps;
    const FDMTDirectSub sb = subs[blockIdx.y];
    const int r0           = static_cast<int>(blockIdx.x) * kRows;
    if (r0 >= sb.nrows) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int64_t z_end =
        total_z > 0 ? total_z : static_cast<int64_t>(gridDim.z);
    for (int64_t z = static_cast<int64_t>(blockIdx.z); z < z_end;
         z += static_cast<int64_t>(gridDim.z)) {
        const int64_t beam = z / ntiles;
        const int t0       = static_cast<int>(z % ntiles) * kDirectTile;
        if (t0 >= active) {
            continue;
        }
        if (z != static_cast<int64_t>(blockIdx.z)) {
            __syncthreads();
        }
        const int n     = min(kDirectTile, active - t0);
        const int width = sb.span + n + 1; // staged running sums per channel

        TOut acc[kDirectRowsPerWarp][kPer];
        int cursor[kDirectRowsPerWarp];
        int row_end[kDirectRowsPerWarp];
#pragma unroll
        for (int q = 0; q < kDirectRowsPerWarp; ++q) {
            const int r = r0 + warp + (q * kDirectWarps);
            cursor[q]   = r < sb.nrows ? leaf_off[sb.row0 + r] : 0;
            row_end[q]  = r < sb.nrows ? leaf_off[sb.row0 + r + 1] : 0;
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                acc[q][j] = TOut{0};
            }
        }
        for (int cb = 0; cb < sb.nc; cb += cpass) {
            const int ncp = min(cpass, sb.nc - cb);
            if (cb > 0) {
                __syncthreads();
            }
            for (int c = 0; c < ncp; ++c) {
                const TP* src = prefix +
                                ((beam * nchans + sb.c0 + cb + c) * pitch) +
                                (window - sb.span) + t0;
                for (int j = static_cast<int>(threadIdx.x); j < width;
                     j += static_cast<int>(blockDim.x)) {
                    smem[(c * width) + j] = src[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < kDirectRowsPerWarp; ++q) {
                for (; cursor[q] < row_end[q]; ++cursor[q]) {
                    const FDMTDirectLeaf lf = leaves[cursor[q]];
                    if (lf.c >= cb + ncp) {
                        break;
                    }
                    // Sample t reads the window at e = t + span - shift.
                    const TP* p = smem + ((lf.c - cb) * width) + sb.span -
                                  lf.shift + lane;
                    if constexpr (kRound) {
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            acc[q][j] += direct_round_leaf(
                                rnd, lf.s,
                                p[(kWarp * j) + 1] - p[(kWarp * j) - lf.s]);
                        }
                    } else if constexpr (std::is_same_v<TP, DirectFloat2>) {
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            acc[q][j] += lf.w * direct_ds_diff_f32(
                                                    p[(kWarp * j) + 1],
                                                    p[(kWarp * j) - lf.s]);
                        }
                    } else if constexpr (std::is_same_v<TOut, float>) {
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            acc[q][j] += lf.w * static_cast<float>(
                                                    p[(kWarp * j) + 1] -
                                                    p[(kWarp * j) - lf.s]);
                        }
                    } else {
                        const auto w = static_cast<TOut>(lf.w);
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            acc[q][j] +=
                                w * static_cast<TOut>(p[(kWarp * j) + 1] -
                                                      p[(kWarp * j) - lf.s]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < kDirectRowsPerWarp; ++q) {
            const int r = r0 + warp + (q * kDirectWarps);
            if (r >= sb.nrows) {
                continue;
            }
            TStore* o = out + (beam * out_beam_stride) +
                        (static_cast<int64_t>(sb.row0 + r) * row_stride) + t0;
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                if (lane + (kWarp * j) < n) {
                    if constexpr (kRound) {
                        o[lane + (kWarp * j)] =
                            direct_round_store<TStore>(acc[q][j], rnd.unit);
                    } else {
                        o[lane + (kWarp * j)] = static_cast<TStore>(acc[q][j]);
                    }
                }
            }
        }
    }
}

/**
 * @brief Rebuilds one level's tree history (ring layout, see
 * kernel_execute_iter) from the input window: coordinate i's head row over
 * the `delay` samples before stream position `pos`, its leaves summed as
 * the level-0 initialisation sums a box (kRound: packed input, the rounded
 * box means summed in integer units as kernel_direct_level does, so the
 * history holds the tree's value times `unit`). Grid (delay / 256, coords,
 * beams).
 */
template <bool kRound = false>
__global__ void
kernel_direct_rebuild_history(const float* __restrict__ win,
                              int window,
                              int nchans,
                              const FDMTDirectHistCoord* __restrict__ coords,
                              int ncoords,
                              const FDMTDirectLeaf* __restrict__ leaves,
                              float* __restrict__ ring,
                              int64_t ring_stride,
                              int64_t ring_base,
                              uint64_t pos,
                              FDMTDirectRound rnd = {}) {
    const auto k    = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto beam = static_cast<int64_t>(blockIdx.z);
    for (int i = static_cast<int>(blockIdx.y); i < ncoords;
         i += static_cast<int>(gridDim.y)) {
        const FDMTDirectHistCoord hc = coords[i];
        if (k >= hc.delay) {
            continue;
        }
        const int tau = k - hc.delay; // sample time relative to pos
        float value   = 0.0F;
        uint32_t acc  = 0U;
        for (int m = hc.leaf_lo; m < hc.leaf_hi; ++m) {
            const FDMTDirectLeaf lf = leaves[m];
            const float* x = win + ((beam * nchans + lf.c) * window) + window +
                             tau - lf.shift;
            if constexpr (kRound) {
                // The window holds the packed codes, exact in float.
                auto sum = static_cast<uint64_t>(x[0]);
                for (int j = 1; j <= lf.s; ++j) {
                    sum += static_cast<uint64_t>(x[-j]);
                }
                acc += direct_round_leaf(rnd, lf.s, sum);
            } else {
                float sum = x[0];
                for (int j = 1; j <= lf.s; ++j) {
                    sum += x[-j];
                }
                value += sum * lf.w;
            }
        }
        if constexpr (kRound) {
            value = direct_round_store<float>(acc, rnd.unit);
        }
        int slot = static_cast<int>(pos % static_cast<uint64_t>(hc.delay)) + k;
        slot -= slot >= hc.delay ? hc.delay : 0;
        ring[(beam * ring_stride) + hc.hist_offset - ring_base + slot] = value;
    }
}

/// Stream sample u's slot in a ring of h samples (u may precede the stream:
/// its zero-initialised slots).
__device__ __forceinline__ int64_t direct_ring_slot(int64_t u, int32_t h) {
    const int64_t slot = u % h;
    return slot < 0 ? slot + h : slot;
}

/**
 * @brief Appends a chunk's `active` samples of every channel into the ragged
 * per-channel circular ring `win_ring` at stream position `pos`.
 */
template <typename Input, typename TW = float>
__global__ void kernel_direct_write_ring(TW* __restrict__ win_ring,
                                         int64_t ring_beam_stride,
                                         const int64_t* __restrict__ ring_off,
                                         const int32_t* __restrict__ ring_len,
                                         const Input waterfall,
                                         int nchans,
                                         int active,
                                         uint64_t pos,
                                         int* nonpacked_flag = nullptr,
                                         int valid_active    = -1) {
    const int t     = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto beam = static_cast<int64_t>(blockIdx.z);
    if (t >= active) {
        return;
    }
    const int valid_lim = valid_active < 0 ? active : valid_active;
    for (int c = static_cast<int>(blockIdx.y); c < nchans;
         c += static_cast<int>(gridDim.y)) {
        const int32_t h = ring_len[c];
        const auto slot = direct_ring_slot(static_cast<int64_t>(pos) + t, h);
        float v         = 0.0F;
        if (t < valid_lim) {
            v = waterfall.load((beam * nchans) + c, t);
            if constexpr (!kFDMTPackedInput<Input> &&
                          std::is_same_v<TW, float>) {
                if (nonpacked_flag != nullptr &&
                    !fdmt_cuda::is_u16_integer_f32(v)) {
                    *nonpacked_flag = 1;
                }
            }
        }
        win_ring[(beam * ring_beam_stride) + ring_off[c] + slot] =
            static_cast<TW>(v);
    }
}

/**
 * @brief Skewed-window level-K evaluation from the ragged per-channel circular
 * ring `win_ring`: each block stages its slice's shifted channel windows into
 * shared memory, computes warp-parallel prefix sums in shared memory, and
 * accumulates the slice's rows. Grid: (nsubs, ntiles, beams).
 */
/// kRound: packed input to a float-output engine (FDMTDirectRound).
template <typename TW     = float,
          typename TP     = float,
          typename TOut   = float,
          bool kRound     = false,
          typename TStore = TOut>
__global__ __launch_bounds__(kDirectWarps * 32) void kernel_direct_level_skewed(
    const TW* __restrict__ win_ring,
    int64_t ring_beam_stride,
    const int64_t* __restrict__ ring_off,
    const int32_t* __restrict__ ring_len,
    const FDMTDirectSub* __restrict__ subs,
    const int32_t* __restrict__ leaf_off,
    const FDMTDirectLeaf* __restrict__ leaves,
    TStore* __restrict__ out,
    int row_stride,
    int64_t out_beam_stride,
    int smem_elems,
    uint64_t pos,
    int active,
    FDMTDirectRound rnd = {}) {
    static_assert(!kRound || (std::is_same_v<TP, uint32_t> &&
                              std::is_same_v<TOut, uint32_t> &&
                              std::is_same_v<TStore, float>),
                  "packed rounding: uint32 sums and rows, float output");
    extern __shared__ __align__(16) unsigned char smem_bytes[];
    TP* smem                    = reinterpret_cast<TP*>(smem_bytes);
    constexpr int kWarp         = gpu_compat::kLogicalWarp;
    constexpr int kPer          = kDirectTile / kWarp;
    const FDMTDirectSub* sb_ptr = subs + blockIdx.x;
    const int sb_c0             = sb_ptr->c0;
    const int sb_nc             = sb_ptr->nc;
    const int sb_row0           = sb_ptr->row0;
    const int sb_nrows          = sb_ptr->nrows;
    const int sb_span           = sb_ptr->span;
    const int sb_extra          = sb_ptr->extra;
    const int sb_out_off        = sb_ptr->out_off;
    const int t0                = static_cast<int>(blockIdx.y) * kDirectTile;
    const auto beam             = static_cast<int64_t>(blockIdx.z);
    const int n_total           = active + sb_extra;
    if (sb_nrows == 0 || t0 >= n_total) {
        return;
    }
    const int n     = min(kDirectTile, n_total - t0);
    const int width = sb_span + n + 1;
    // The leaf loop always reads a full kDirectTile window regardless of n.
    const int cpass =
        min(sb_nc, max(1, (smem_elems - (kDirectTile - n)) / width));
    const int lane        = static_cast<int>(threadIdx.x) % kWarp;
    const int warp        = static_cast<int>(threadIdx.x) / kWarp;
    const int64_t pos_end = static_cast<int64_t>(pos) + active;

    TOut acc[kDirectRowsPerWarp][kPer];
    int cursor[kDirectRowsPerWarp];
    int row_end[kDirectRowsPerWarp];
#pragma unroll
    for (int q = 0; q < kDirectRowsPerWarp; ++q) {
        const int r = warp + (q * kDirectWarps);
        cursor[q]   = r < sb_nrows ? leaf_off[sb_row0 + r] : 0;
        row_end[q]  = r < sb_nrows ? leaf_off[sb_row0 + r + 1] : 0;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            acc[q][j] = TOut{0};
        }
    }
    for (int cb = 0; cb < sb_nc; cb += cpass) {
        const int ncp = min(cpass, sb_nc - cb);
        if (cb > 0) {
            __syncthreads();
        }
        for (int c = 0; c < ncp; ++c) {
            const int ch = sb_c0 + cb + c;
            const TW* chan_ring =
                win_ring + (beam * ring_beam_stride) + ring_off[ch];
            const int32_t h  = ring_len[ch];
            const int64_t u0 = static_cast<int64_t>(pos) -
                               sb_ptr->c_min[cb + c] - sb_span + t0;
            const auto slot0 = static_cast<int32_t>(direct_ring_slot(u0, h));
            // The slice's span is its widest channel's, so a narrower channel
            // stages samples older than its ring keeps (u < pos_end - h, its
            // slots already rewritten): stage zeros there. No leaf reads
            // them (each sums inside its own reach), so the box sums are
            // unchanged, and the slot stays inside this channel's ring.
            const int64_t u_old = pos_end - h;
            for (int j = static_cast<int>(threadIdx.x); j < width - 1;
                 j += static_cast<int>(blockDim.x)) {
                const int64_t u = u0 + j;
                TP val          = direct_zero<TP>();
                if (u >= 0 && u < pos_end && u >= u_old) {
                    int64_t slot = static_cast<int64_t>(slot0) + j;
                    if (slot >= h) {
                        slot -= h;
                        if (slot >= h) {
                            slot %= h;
                        }
                    }
                    if constexpr (std::is_same_v<TP, DirectFloat2>) {
                        val = {static_cast<float>(chan_ring[slot]), 0.0F};
                    } else {
                        val = static_cast<TP>(chan_ring[slot]);
                    }
                }
                smem[(c * width) + 1 + j] = val;
            }
        }
        __syncthreads();
        for (int c = warp; c < ncp; c += kDirectWarps) {
            TP* s = smem + (c * width);
            if (lane == 0) {
                s[0] = direct_zero<TP>();
            }
            TP carry = direct_zero<TP>();
            for (int base = 1; base < width; base += kWarp) {
                const int idx = base + lane;
                TP v          = idx < width ? s[idx] : direct_zero<TP>();
#pragma unroll
                for (int o = 1; o < kWarp; o <<= 1) {
                    const TP u = direct_shfl_up(v, o);
                    if (lane >= o) {
                        v = direct_acc(v, u);
                    }
                }
                v = direct_acc(v, carry);
                if (idx < width) {
                    s[idx] = v;
                }
                carry = direct_shfl(v, kWarp - 1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < kDirectRowsPerWarp; ++q) {
            for (; cursor[q] < row_end[q]; ++cursor[q]) {
                const FDMTDirectLeaf lf = leaves[cursor[q]];
                if (lf.c >= cb + ncp) {
                    break;
                }
                const TP* p =
                    smem + ((lf.c - cb) * width) + sb_span - lf.shift + lane;
                if constexpr (kRound) {
                    if (rnd.round != nullptr) {
                        const FDMTBoxRound r = rnd.round[lf.s];
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            const uint32_t sum =
                                p[(kWarp * j) + 1] - p[(kWarp * j) - lf.s];
                            acc[q][j] +=
                                rnd.round_u64 != 0
                                    ? static_cast<uint32_t>(
                                          box_round_apply<uint64_t>(sum, r))
                                    : box_round_apply<uint32_t>(sum, r);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < kPer; ++j) {
                            acc[q][j] +=
                                p[(kWarp * j) + 1] - p[(kWarp * j) - lf.s];
                        }
                    }
                } else if constexpr (std::is_same_v<TP, DirectFloat2>) {
#pragma unroll
                    for (int j = 0; j < kPer; ++j) {
                        acc[q][j] +=
                            lf.w * direct_ds_diff_f32(p[(kWarp * j) + 1],
                                                      p[(kWarp * j) - lf.s]);
                    }
                } else if constexpr (std::is_same_v<TOut, float>) {
#pragma unroll
                    for (int j = 0; j < kPer; ++j) {
                        acc[q][j] +=
                            lf.w * static_cast<float>(p[(kWarp * j) + 1] -
                                                      p[(kWarp * j) - lf.s]);
                    }
                } else {
                    const auto w = static_cast<TOut>(lf.w);
#pragma unroll
                    for (int j = 0; j < kPer; ++j) {
                        acc[q][j] +=
                            w * static_cast<TOut>(p[(kWarp * j) + 1] -
                                                  p[(kWarp * j) - lf.s]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < kDirectRowsPerWarp; ++q) {
        const int r = warp + (q * kDirectWarps);
        if (r >= sb_nrows) {
            continue;
        }
        TStore* o = out + (beam * out_beam_stride) + sb_out_off +
                    (static_cast<int64_t>(r) * (row_stride + sb_extra)) + t0;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            if (lane + (kWarp * j) < n) {
                if constexpr (kRound) {
                    o[lane + (kWarp * j)] =
                        static_cast<float>(acc[q][j]) * rnd.unit;
                } else {
                    o[lane + (kWarp * j)] = acc[q][j];
                }
            }
        }
    }
}

/// Samples per lane of kernel_direct_top (a warp covers 32 * this).
inline constexpr int kTopSampsPerLane = 8;

/// Level-k value `v` as the direct top's element T: an int_tree integer
/// times `unit` for float T (exact: the tree's merges convert so), else
/// unchanged.
template <typename T, typename TState>
__device__ __forceinline__ T direct_top_value(TState v, float unit) {
    if constexpr (std::is_integral_v<TState> && std::is_floating_point_v<T>) {
        return static_cast<float>(v) * unit;
    } else {
        return v;
    }
}

/**
 * @brief The direct top (fdmt_direct.hpp): final trial f over this chunk as
 * the sum of its level-k rows at their shifts, from the level's state for
 * t >= shift and the rows' rings (stream position `pos` = chunk start)
 * before. One warp per trial and 32 * kTopSampsPerLane samples; grid
 * (trials / warps, samples, beams). An int_tree level k (TState uint8_t /
 * uint16_t, float T) is read as float times `unit`, as the tree's merges
 * and the rings hold it.
 */
template <typename T = float, typename TState = T, typename TRing = T>
__global__ __launch_bounds__(256) void kernel_direct_top(
    const TState* __restrict__ state,
    int64_t state_beam_stride,
    int row_stride,
    const TRing* __restrict__ ring,
    int64_t ring_beam_stride,
    const int64_t* __restrict__ ring_off,
    const int32_t* __restrict__ ring_len,
    const int32_t* __restrict__ leaf_off,
    const FDMTDirectTopLeaf* __restrict__ leaves,
    const int32_t* __restrict__ out_row,
    int ntrials,
    T* __restrict__ out,
    int64_t out_beam_stride,
    int out_row_stride,
    uint64_t pos,
    int active,
    float unit = 1.0F) {
    constexpr int kWarp = 32;
    const int lane      = static_cast<int>(threadIdx.x) % kWarp;
    const int f =
        static_cast<int>(((blockIdx.x * blockDim.x) + threadIdx.x) / kWarp);
    if (f >= ntrials) {
        return;
    }
    const auto beam  = static_cast<int64_t>(blockIdx.z);
    const int t0     = static_cast<int>(blockIdx.y) * kWarp * kTopSampsPerLane;
    const TState* st = state + (beam * state_beam_stride);
    const TRing* rg  = ring + (beam * ring_beam_stride);
    constexpr bool kIntAcc = std::is_same_v<T, float> &&
                             std::is_integral_v<TState> &&
                             std::is_same_v<TRing, TState>;
    using TAcc             = std::conditional_t<kIntAcc, uint32_t, T>;
    TAcc acc[kTopSampsPerLane];
#pragma unroll
    for (int j = 0; j < kTopSampsPerLane; ++j) {
        acc[j] = TAcc{0};
    }
    for (int m = leaf_off[f]; m < leaf_off[f + 1]; ++m) {
        const FDMTDirectTopLeaf lf = leaves[m];
        const TState* row = st + (static_cast<int64_t>(lf.row) * row_stride);
        const int tau0    = t0 + lane - lf.shift;
        if (tau0 >= 0) { // the whole tile reads the state
#pragma unroll
            for (int j = 0; j < kTopSampsPerLane; ++j) {
                const int t = t0 + lane + (kWarp * j);
                if (t < active) {
                    if constexpr (kIntAcc) {
                        acc[j] +=
                            static_cast<uint32_t>(row[tau0 + (kWarp * j)]);
                    } else {
                        acc[j] +=
                            direct_top_value<T>(row[tau0 + (kWarp * j)], unit);
                    }
                }
            }
            continue;
        }
        // Ring slot of sample tau0, then stepped by a warp's stride: one
        // 64-bit remainder per leaf instead of one per sample.
        const int32_t h = ring_len[lf.row];
        const TRing* rr = rg + ring_off[lf.row];
        auto slot       = static_cast<int32_t>(
            direct_ring_slot(static_cast<int64_t>(pos) + tau0, h));
        const int32_t step = kWarp % h;
#pragma unroll
        for (int j = 0; j < kTopSampsPerLane; ++j) {
            const int t   = t0 + lane + (kWarp * j);
            const int tau = tau0 + (kWarp * j);
            if (t < active) {
                if constexpr (kIntAcc) {
                    acc[j] +=
                        static_cast<uint32_t>(tau >= 0 ? row[tau] : rr[slot]);
                } else {
                    acc[j] += tau >= 0 ? direct_top_value<T>(row[tau], unit)
                                       : direct_top_value<T>(rr[slot], unit);
                }
            }
            slot += step;
            slot -= slot >= h ? h : 0;
        }
    }
    T* o = out + (beam * out_beam_stride) +
           (static_cast<int64_t>(out_row[f]) * out_row_stride);
#pragma unroll
    for (int j = 0; j < kTopSampsPerLane; ++j) {
        const int t = t0 + lane + (kWarp * j);
        if (t < active) {
            if constexpr (kIntAcc) {
                o[t] = static_cast<float>(acc[j]) * unit;
            } else {
                o[t] = acc[j];
            }
        }
    }
}

/**
 * @brief Stores each level-k row's newest min(ring_len, active) samples of
 * this chunk into its ring (after the chunk's trials have read it). One warp
 * per (row, segment of kAdvanceSegment-like 256 samples); grid (rows /
 * warps, segments, beams). An int_tree level k is stored as float times
 * `unit` (kernel_direct_top), so the rings serve every input type.
 */
template <typename T = float, typename TState = T>
__global__ __launch_bounds__(256) void kernel_direct_top_ring(
    const TState* __restrict__ state,
    int64_t state_beam_stride,
    int row_stride,
    T* __restrict__ ring,
    int64_t ring_beam_stride,
    const int64_t* __restrict__ ring_off,
    const int32_t* __restrict__ ring_len,
    int nrows,
    uint64_t pos,
    int active,
    float unit = 1.0F) {
    constexpr int kWarp    = gpu_compat::kLogicalWarp;
    constexpr int kSegment = 256;
    const int lane         = static_cast<int>(threadIdx.x) % kWarp;
    const int r =
        static_cast<int>(((blockIdx.x * blockDim.x) + threadIdx.x) / kWarp);
    if (r >= nrows) {
        return;
    }
    const int32_t h  = ring_len[r];
    const int newest = h < active ? h : active;
    const int seg0   = static_cast<int>(blockIdx.y) * kSegment;
    if (seg0 >= newest) {
        return;
    }
    const auto beam   = static_cast<int64_t>(blockIdx.z);
    const TState* row = state + (beam * state_beam_stride) +
                        (static_cast<int64_t>(r) * row_stride);
    T* rr             = ring + (beam * ring_beam_stride) + ring_off[r];
    const int first   = active - newest;
    const int end     = seg0 + kSegment < newest ? seg0 + kSegment : newest;
    auto slot         = static_cast<int32_t>(
        direct_ring_slot(static_cast<int64_t>(pos) + first + seg0 + lane, h));
    const int32_t step = kWarp % h;
    for (int j = seg0 + lane; j < end; j += kWarp) {
        rr[slot] = direct_top_value<T>(row[first + j], unit);
        slot += step;
        slot -= slot >= h ? h : 0;
    }
}

/**
 * @brief Target-side ring direct top: one 256-thread block exclusively owns
 * final trial f (blockIdx.x), accumulates its level-k leaves into trial f's
 * ring at (pos + u + lf.shift), and reads out and zeroes the completed slots
 * [pos, pos + active).
 */
template <typename T = float>
__global__ __launch_bounds__(256) void kernel_direct_top_target(
    const T* __restrict__ state,
    int64_t state_beam_stride,
    int row_stride,
    T* __restrict__ ring,
    int64_t ring_beam_stride,
    const int64_t* __restrict__ ring_off,
    const int32_t* __restrict__ ring_len,
    const int32_t* __restrict__ leaf_off,
    const FDMTDirectTopLeaf* __restrict__ leaves,
    const int32_t* __restrict__ out_row,
    int ntrials,
    T* __restrict__ out,
    int64_t out_beam_stride,
    int out_row_stride,
    uint64_t pos,
    int active,
    int m_lo          = 0,
    int m_hi          = -1,
    bool finalize_out = true) {
    constexpr int kBlock = 256;
    const int tid        = static_cast<int>(threadIdx.x);
    const int f          = static_cast<int>(blockIdx.x);
    if (f >= ntrials) {
        return;
    }
    const auto beam    = static_cast<int64_t>(blockIdx.z);
    const int32_t h    = ring_len[f];
    const T* st        = state + (beam * state_beam_stride);
    T* tr              = ring + (beam * ring_beam_stride) + ring_off[f];
    const int32_t step = kBlock % h;
    const int base_m   = leaf_off[f];
    const int end_m    = (m_hi >= 0) ? (base_m + m_hi) : leaf_off[f + 1];
    for (int m = base_m + m_lo; m < end_m; ++m) {
        const FDMTDirectTopLeaf lf = leaves[m];
        const T* row = st + (static_cast<int64_t>(lf.row) * row_stride);
        auto slot    = static_cast<int32_t>(
            direct_ring_slot(static_cast<int64_t>(pos) + lf.shift + tid, h));
        for (int u = tid; u < active; u += kBlock) {
            tr[slot] += row[u];
            slot += step;
            slot -= slot >= h ? h : 0;
        }
        __syncthreads();
    }
    if (!finalize_out) {
        return;
    }
    T* o      = out + (beam * out_beam_stride) +
                (static_cast<int64_t>(out_row[f]) * out_row_stride);
    auto slot = static_cast<int32_t>(
        direct_ring_slot(static_cast<int64_t>(pos) + tid, h));
    for (int u = tid; u < active; u += kBlock) {
        o[u]     = tr[slot];
        tr[slot] = T{0};
        slot += step;
        slot -= slot >= h ? h : 0;
    }
}

/**
 * @brief Rebuilds one level's tree history (ring layout) above the direct
 * top from the level-k rings, at stream position `pos` (as
 * kernel_direct_rebuild_history does for the low levels).
 */
template <typename TRing>
__global__ void kernel_promote_top_ring(
    const TRing* src, float* dst, int64_t start, int64_t count, float unit) {
    const int64_t tid =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (tid < count) {
        const int64_t i = start + tid;
        const TRing v   = src[i];
        dst[i]          = static_cast<float>(v) * unit;
    }
}

template <typename TRing = float>
__global__ void kernel_direct_top_rebuild_history(
    const TRing* __restrict__ top_ring,
    int64_t top_beam_stride,
    const int64_t* __restrict__ ring_off,
    const int32_t* __restrict__ ring_len,
    const FDMTDirectHistCoord* __restrict__ coords,
    int ncoords,
    const FDMTDirectTopLeaf* __restrict__ leaves,
    float* __restrict__ ring,
    int64_t ring_stride,
    int64_t ring_base,
    uint64_t pos,
    float unit = 1.0F) {
    const auto k    = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const auto beam = static_cast<int64_t>(blockIdx.z);
    const TRing* tr = top_ring + (beam * top_beam_stride);
    for (int i = static_cast<int>(blockIdx.y); i < ncoords;
         i += static_cast<int>(gridDim.y)) {
        const FDMTDirectHistCoord hc = coords[i];
        if (k >= hc.delay) {
            continue;
        }
        const int64_t u = static_cast<int64_t>(pos) + k - hc.delay;
        float value     = 0.0F;
        if constexpr (std::is_integral_v<TRing>) {
            uint32_t acc = 0U;
            for (int m = hc.leaf_lo; m < hc.leaf_hi; ++m) {
                const FDMTDirectTopLeaf lf = leaves[m];
                acc += static_cast<uint32_t>(
                    tr[ring_off[lf.row] +
                       direct_ring_slot(u - lf.shift, ring_len[lf.row])]);
            }
            value = static_cast<float>(acc) * unit;
        } else {
            for (int m = hc.leaf_lo; m < hc.leaf_hi; ++m) {
                const FDMTDirectTopLeaf lf = leaves[m];
                value += tr[ring_off[lf.row] +
                            direct_ring_slot(u - lf.shift, ring_len[lf.row])];
            }
        }
        int slot = static_cast<int>(pos % static_cast<uint64_t>(hc.delay)) + k;
        slot -= slot >= hc.delay ? hc.delay : 0;
        ring[(beam * ring_stride) + hc.hist_offset - ring_base + slot] = value;
    }
}

} // namespace dmt::algorithms::detail
