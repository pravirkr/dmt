#pragma once

#include <cstdint>

#include "dmt/common/types.hpp"

#include "dmt/ddmt_kernel.cuh"
#include "dmt/device_macros.hpp"
#include "dmt/sdmt_gpu_plan.hpp"

/**
 * @file sdmt_kernel.cuh
 * @brief SDMT (exact shared-sum dedispersion) GPU kernel.
 *
 * Runs the per-(DM tile, subband) programs of sdmt_gpu_plan.hpp. Integer
 * results equal DDMT exactly; float results differ only by the order of
 * additions.
 */

namespace dmt::algorithms::sdmt_gpu {

using ddmt_gpu::DDMTAcc;
using ddmt_gpu::DDMTSegments;
using ddmt_gpu::fetch_sample;

/// Arena element:
///  - float32: float (4 B)
///  - <=4-bit: uint8_t (1 B; max L2 sum = 16 * 15 = 240 <= 255, 4x SWAR)
///  - 8/16-bit: uint32_t (4 B; avoids 2-way STS.U16 shared-memory bank
///    conflicts while 8-bit still halves global input bandwidth)
template <unsigned NBITS>
using Elem =
    std::conditional_t<NBITS == 32,
                       float,
                       std::conditional_t<NBITS <= 4, uint8_t, uint32_t>>;

/// Samples packed per shared-memory word in the SDMT arena:
///  - <=4-bit: 4x uint8 packed in uint32_t (SWAR 4-wide add + funnelshift)
///  - 8-bit:   1x uint16_t (2x smaller SMEM than 16-bit, zero funnelshift)
///  - 16-bit:  1x uint32_t
///  - 32-bit:  1x float
template <unsigned NBITS> inline constexpr int kArenaW = NBITS <= 4 ? 4 : 1;

/// Shared-memory word type (uint32_t SWAR for <=4-bit, Elem<NBITS> otherwise).
template <unsigned NBITS>
using ArenaWord = std::conditional_t<NBITS <= 4, uint32_t, Elem<NBITS>>;

static_assert(kSubband == 16, "narrow SDMT arena bounds assume kSubband <= 16");

/// Bytes of the per-block trial-address table (first in shared memory).
DMT_HD constexpr SizeType trial_table_bytes(int tdm) {
    return ((static_cast<SizeType>(tdm) * sizeof(int) + 15) / 16) * 16;
}

/// Bytes of the per-subband node table (after the trial table).
DMT_HD constexpr SizeType node_table_bytes(int max_nodes) {
    return static_cast<SizeType>(max_nodes) * sizeof(Node);
}

/// Dynamic shared memory of a plan: trial table, node table, arena.
template <unsigned NBITS>
DMT_HD constexpr SizeType smem_bytes(int tdm, int max_nodes, int arena) {
    return trial_table_bytes(tdm) + node_table_bytes(max_nodes) +
           (static_cast<SizeType>(arena) * sizeof(Elem<NBITS>));
}

/// Element @p k of a row whose samples start at @p rb.
template <unsigned NBITS>
__device__ __forceinline__ Elem<NBITS> load_elem(const uint8_t* rb, int k) {
    if constexpr (NBITS == 32) {
        return reinterpret_cast<const float*>(rb)[k];
    } else if constexpr (NBITS == 16) {
        // Byte loads: a uint16_t load faults on an odd-aligned device slice.
        return bit_pack_utils::read_packed_sample<16>(rb,
                                                      static_cast<SizeType>(k));
    } else if constexpr (NBITS == 8) {
        return static_cast<uint32_t>(rb[k]);
    } else {
        constexpr int kPer   = 8 / NBITS;
        constexpr uint32_t M = (1U << NBITS) - 1U;
        return static_cast<uint8_t>(
            (static_cast<uint32_t>(rb[k / kPer]) >> ((k % kPer) * NBITS)) & M);
    }
}

/// Packs up to kArenaW<NBITS> consecutive samples from single-segment row @p rb
/// into one ArenaWord (zeros samples >= valid).
template <unsigned NBITS>
__device__ __forceinline__ ArenaWord<NBITS>
load_arena_input_word(const uint8_t* rb, int idx, int valid) {
    if constexpr (kArenaW<NBITS> == 1) {
        return load_elem<NBITS>(rb, idx);
    } else if constexpr (NBITS == 4) {
        if (valid >= 4) {
            const int b = idx >> 1;
            if ((idx & 1) == 0) {
                const uint32_t b0 = rb[b];
                const uint32_t b1 = rb[b + 1];
                return (b0 & 0xFU) | ((b0 & 0xF0U) << 4U) |
                       ((b1 & 0xFU) << 16U) | ((b1 & 0xF0U) << 20U);
            }
            const uint32_t b0 = rb[b];
            const uint32_t b1 = rb[b + 1];
            const uint32_t b2 = rb[b + 2];
            return (b0 >> 4U) | ((b1 & 0xFU) << 8U) | ((b1 & 0xF0U) << 12U) |
                   ((b2 & 0xFU) << 24U);
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<4>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    } else if constexpr (NBITS == 2) {
        if (valid >= 4) {
            const int b          = idx >> 2;
            const unsigned shift = static_cast<unsigned>(idx & 3) * 2U;
            uint32_t raw         = rb[b];
            if (shift != 0U) {
                raw |= static_cast<uint32_t>(rb[b + 1]) << 8U;
            }
            const uint32_t v = (raw >> shift) & 0xFFU;
            return (v & 0x03U) | ((v & 0x0CU) << 6U) | ((v & 0x30U) << 12U) |
                   ((v & 0xC0U) << 18U);
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<2>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    } else {
        // NBITS == 1
        if (valid >= 4) {
            const int b          = idx >> 3;
            const unsigned shift = static_cast<unsigned>(idx & 7);
            uint32_t raw         = rb[b];
            if (shift > 4U) {
                raw |= static_cast<uint32_t>(rb[b + 1]) << 8U;
            }
            const uint32_t nib = (raw >> shift) & 0xFU;
            return (nib * 0x00204081U) & 0x01010101U;
        }
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(load_elem<1>(rb, idx + b))
                     << (8U * b);
            }
        }
        return w;
    }
}

/// Packs up to kArenaW<NBITS> consecutive samples from two-segment view @p seg
/// into one ArenaWord (zeros samples >= valid).
template <unsigned NBITS>
__device__ __forceinline__ ArenaWord<NBITS>
window_arena_word(const DDMTSegments& seg,
                  SizeType row,
                  const uint8_t* rb,
                  int idx0,
                  int g0,
                  int i,
                  int valid) {
    if (rb != nullptr) {
        return load_arena_input_word<NBITS>(rb, idx0 + i, valid);
    }
    if constexpr (kArenaW<NBITS> == 1) {
        return static_cast<ArenaWord<NBITS>>(
            fetch_sample<NBITS>(seg, row, g0 + i));
    } else {
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < valid) {
                w |= static_cast<uint32_t>(
                         fetch_sample<NBITS>(seg, row, g0 + i + b))
                     << (8U * b);
            }
        }
        return w;
    }
}

/// Branchless unaligned 32-bit SWAR word read at sample offset @p q * 4 + r.
/// Every row has a zeroed guard word at A32[nwords], so A32[q + qw + 1] is
/// always in-bounds even when shift_bits == 0.
__device__ __forceinline__ uint32_t read_swar_word(
    const uint32_t* __restrict__ A32, int q, unsigned shift_bits, int qw) {
    const uint32_t lo = A32[q + qw];
    const uint32_t hi = A32[q + qw + 1];
    return gpu_compat::funnelshift_r(lo, hi, shift_bits);
}

/// Row pointer, row stride and first index of stream samples
/// [g0, g0 + len) of @p row when they lie in one segment; rb = nullptr
/// otherwise (per-sample two-segment reads).
__device__ __forceinline__ void window_source(const DDMTSegments& seg,
                                              SizeType row,
                                              int g0,
                                              int len,
                                              const uint8_t*& rb,
                                              SizeType& row_bytes,
                                              int& idx0) {
    if (g0 + len <= seg.a_len) {
        row_bytes = seg.a_row_bytes;
        rb        = seg.a + (row * row_bytes);
        idx0      = seg.a_off + g0;
    } else if (g0 >= seg.a_len && g0 + len <= seg.total) {
        row_bytes = seg.b_row_bytes;
        rb        = seg.b + (row * row_bytes);
        idx0      = seg.b_off + (g0 - seg.a_len);
    } else {
        rb        = nullptr;
        row_bytes = 0;
        idx0      = 0;
    }
}

/// Node-table ints prefetched per thread, and window samples prefetched
/// per window (the rest load synchronously).
inline constexpr int kNodePrefetch   = 2;
inline constexpr int kWindowPrefetch = 256;

/**
 * @brief SDMT kernel: a block computes 32 * SPW output samples of TY * DPT
 * consecutive DM trials; warp ty owns trials ty*DPT .. ty*DPT + DPT - 1,
 * lane tx the samples tx + 32*s.
 * @details
 * Per subband: stage the channel windows, compute the L1 nodes, then the
 * L2 nodes (a warp per node, lanes along time), and add every trial's L2
 * node into its registers. Consecutive trials of a warp that read the same
 * address reuse the loaded values.
 *
 * Software pipelined: the global loads of subband sb + 1 (its windows,
 * node records and trial addresses) are issued into registers before
 * subband sb is computed, and written to shared memory after it, so their
 * latency overlaps the computation. Launch bounds keep two blocks resident
 * per SM (128 registers per thread at 256 threads); the planner sizes the
 * shared memory for two blocks too.
 */
template <unsigned NBITS, int TY, int DPT, int SPW>
__global__ __launch_bounds__(32 * TY, 512 / (32 * TY)) void sdmt_kernel(
    DDMTSegments seg,
    DDMTAcc<NBITS>* __restrict__ d_out,
    SizeType out_dm_stride,
    SizeType out_beam_stride,
    const SubProg* __restrict__ subs,
    const Window* __restrict__ wins,
    const Node* __restrict__ nodes,
    const int* __restrict__ trials,
    const int* __restrict__ tile_sub,
    const int* __restrict__ dm_order,
    int max_nodes,
    int nchans,
    int ndm,
    int n_out) {
    using E                  = Elem<NBITS>;
    using AW                 = ArenaWord<NBITS>;
    using Acc                = DDMTAcc<NBITS>;
    constexpr int W          = kArenaW<NBITS>;
    constexpr int TDM        = TY * DPT;
    constexpr int NT         = 32 * TY;
    constexpr int BT         = 32 * SPW;
    constexpr int SPW_W      = SPW / W;
    constexpr bool kSwarAcc  = (W == 4 && SPW == 8);
    constexpr int kU16Flush  = NBITS == 1 ? 4095 : (NBITS == 2 ? 1365 : 256);
    constexpr int kPrefSamps = kWindowPrefetch;
    static_assert(TDM <= NT, "one trial address per thread");
    static_assert(SPW % W == 0, "SPW must be a multiple of arena SWAR width");
    static_assert(NT % kSubband == 0 && (kPrefSamps / W) % (NT / kSubband) == 0,
                  "whole threads per window");
    static_assert(sizeof(Node) == 8 * sizeof(int),
                  "Node layout must match int4 loads");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* taddr = reinterpret_cast<int*>(smem_raw);
    auto* ntab  = reinterpret_cast<int*>(smem_raw + trial_table_bytes(TDM));
    auto* A_w   = reinterpret_cast<AW*>(smem_raw + trial_table_bytes(TDM) +
                                        node_table_bytes(max_nodes));

    const int tx  = static_cast<int>(threadIdx.x);
    const int ty  = static_cast<int>(threadIdx.y);
    const int tid = (ty * 32) + tx;
    const int t0  = static_cast<int>(blockIdx.x) * BT;
    const auto row0 =
        static_cast<SizeType>(blockIdx.z) * static_cast<SizeType>(nchans);
    const auto* nints = reinterpret_cast<const int*>(nodes);
    const int ntiles  = (ndm + TDM - 1) / TDM;

    for (int tile = static_cast<int>(blockIdx.y); tile < ntiles;
         tile += static_cast<int>(gridDim.y)) {
        const int dm0     = tile * TDM;
        const int sub0    = tile_sub[tile];
        const int nsub    = tile_sub[tile + 1] - sub0;
        const SubProg* sp = subs + sub0;

        Acc acc[kSwarAcc ? 1 : DPT][kSwarAcc ? 1 : SPW];
        uint32_t lo[kSwarAcc ? DPT : 1][kSwarAcc ? SPW_W : 1];
        uint32_t hi[kSwarAcc ? DPT : 1][kSwarAcc ? SPW_W : 1];
        int u16_cnt    = 0;
        bool wrote_out = false;
        if constexpr (kSwarAcc) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
#pragma unroll
                for (int k = 0; k < SPW_W; ++k) {
                    lo[d][k] = 0;
                    hi[d][k] = 0;
                }
            }
        } else {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
#pragma unroll
                for (int s = 0; s < SPW; ++s) {
                    acc[d][s] = 0;
                }
            }
        }
        // Prefetch registers: kTPW threads per window, each prefetching kPW_W
        // arena words (= kPW_W * W samples).
        constexpr int kTPW   = NT / kSubband;
        constexpr int kPrefW = kPrefSamps / W;
        constexpr int kPW_W  = kPrefW / kTPW;
        const int wj         = tid / kTPW;
        const int wq         = tid % kTPW;
        AW pw[kPW_W];
        int pn[kNodePrefetch];
        int pt        = 0;
        auto prefetch = [&](const SubProg& p) {
#pragma unroll
            for (int k = 0; k < kPW_W; ++k) {
                pw[k] = 0;
            }
            const uint8_t* rb0;
            SizeType rbytes;
            int idx0;
            window_source(seg, row0, t0 + p.bmin, (p.bmax - p.bmin) + p.wlen,
                          rb0, rbytes, idx0);
            if (rb0 != nullptr && wj < p.nwin) {
                const Window wr = wins[p.win0 + wj];
                const uint8_t* rb =
                    rb0 + (static_cast<SizeType>(wr.chan) * rbytes);
                const int base_i = idx0 - p.bmin + wr.base;
#pragma unroll
                for (int k = 0; k < kPW_W; ++k) {
                    const int s_off = (wq + (kTPW * k)) * W;
                    if (s_off < p.wlen) {
                        pw[k] = load_arena_input_word<NBITS>(rb, base_i + s_off,
                                                             p.wlen - s_off);
                    }
                }
            }
            const int nn = (p.n1 + p.n2) * 8;
#pragma unroll
            for (int k = 0; k < kNodePrefetch; ++k) {
                const int e = tid + (k * NT);
                pn[k]       = e < nn ? nints[(p.n1_0 * 8) + e] : 0;
            }
            pt = tid < TDM ? trials[p.trial0 + tid] : 0;
        };

        SubProg cur = sp[0];
        SubProg nxt = nsub > 1 ? sp[1] : cur;
        prefetch(cur);

        for (int sb = 0; sb < nsub; ++sb) {
            __syncthreads(); // the previous subband is done with the arena
            {
                const int w_nwords  = (cur.wlen + W - 1) / W;
                const int wstride_w = W == 1 ? cur.wlen : (w_nwords + 1);
                const uint8_t* rb0;
                SizeType rbytes;
                int idx0;
                window_source(seg, row0, t0 + cur.bmin,
                              (cur.bmax - cur.bmin) + cur.wlen, rb0, rbytes,
                              idx0);
                const bool slow = rb0 == nullptr;
                if (!slow && wj < cur.nwin) {
                    AW* wa = A_w + (wj * wstride_w);
#pragma unroll
                    for (int k = 0; k < kPW_W; ++k) {
                        const int qw = wq + (kTPW * k);
                        if (qw < w_nwords) {
                            wa[qw] = pw[k];
                        }
                    }
                    if constexpr (W > 1) {
                        if (wq == 0) {
                            wa[w_nwords] = 0; // zero guard word
                        }
                    }
                }
                if (slow || w_nwords > kPrefW) {
                    const int qw0 = slow ? 0 : kPrefW;
                    for (int j = ty; j < cur.nwin; j += TY) {
                        const Window wr = wins[cur.win0 + j];
                        const auto row  = row0 + static_cast<SizeType>(wr.chan);
                        const int g0    = t0 + wr.base;
                        const uint8_t* rb;
                        SizeType rbytes;
                        int idx0;
                        window_source(seg, row, g0, cur.wlen, rb, rbytes, idx0);
                        AW* wa = A_w + (j * wstride_w);
                        for (int qw = qw0 + tx; qw < w_nwords; qw += 32) {
                            const int s_off = qw * W;
                            wa[qw] = window_arena_word<NBITS>(seg, row, rb,
                                                              idx0, g0, s_off,
                                                              cur.wlen - s_off);
                        }
                        if constexpr (W > 1) {
                            if (tx == 0) {
                                wa[w_nwords] = 0;
                            }
                        }
                    }
                }
                const int nn = (cur.n1 + cur.n2) * 8;
#pragma unroll
                for (int k = 0; k < kNodePrefetch; ++k) {
                    const int e = tid + (k * NT);
                    if (e < nn) {
                        ntab[e] = pn[k];
                    }
                }
                for (int e = tid + (kNodePrefetch * NT); e < nn; e += NT) {
                    ntab[e] = nints[(cur.n1_0 * 8) + e];
                }
                if (tid < TDM) {
                    taddr[tid] = pt;
                }
            }
            __syncthreads();
            const int n1 = cur.n1;
            const int n2 = cur.n2;
            if (sb + 1 < nsub) {
                cur = nxt;
                if (sb + 2 < nsub) {
                    nxt = sp[sb + 2];
                }
                prefetch(cur);
            }
            for (int level = 0; level < 2; ++level) {
                const int n0 = level == 0 ? 0 : n1;
                const int nn = level == 0 ? n1 : n2;
                if (nn == 0) {
                    continue; // skip empty level and its barrier
                }
                for (int n = ty; n < nn; n += TY) {
                    const int* rec = ntab + ((n0 + n) * 8);
                    const int4 h   = *reinterpret_cast<const int4*>(rec);
                    const int4 sr  = *reinterpret_cast<const int4*>(rec + 4);
                    if constexpr (W == 1) {
                        AW* dst      = A_w + h.x;
                        const AW* s0 = A_w + sr.x;
                        const AW* s1 = A_w + sr.y;
                        const AW* s2 = A_w + sr.z;
                        const AW* s3 = A_w + sr.w;
                        if (h.z == 4) {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = (s0[i] + s1[i]) + (s2[i] + s3[i]);
                            }
                        } else if (h.z == 3) {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = (s0[i] + s1[i]) + s2[i];
                            }
                        } else {
                            for (int i = tx; i < h.y; i += 32) {
                                dst[i] = s0[i] + s1[i];
                            }
                        }
                    } else {
                        const int nwords = static_cast<int>(
                            (static_cast<unsigned>(h.y) + 3U) >> 2U);
                        uint32_t* dst =
                            A_w + (static_cast<unsigned>(h.x) >> 2U);
                        const auto u0      = static_cast<unsigned>(sr.x);
                        const auto u1      = static_cast<unsigned>(sr.y);
                        const auto u2      = static_cast<unsigned>(sr.z);
                        const auto u3      = static_cast<unsigned>(sr.w);
                        const int q0       = static_cast<int>(u0 >> 2U);
                        const int q1       = static_cast<int>(u1 >> 2U);
                        const int q2       = static_cast<int>(u2 >> 2U);
                        const int q3       = static_cast<int>(u3 >> 2U);
                        const unsigned sb0 = (u0 & 3U) * 8U;
                        const unsigned sb1 = (u1 & 3U) * 8U;
                        const unsigned sb2 = (u2 & 3U) * 8U;
                        const unsigned sb3 = (u3 & 3U) * 8U;
                        if (h.z == 4) {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = (read_swar_word(A_w, q0, sb0, qw) +
                                           read_swar_word(A_w, q1, sb1, qw)) +
                                          (read_swar_word(A_w, q2, sb2, qw) +
                                           read_swar_word(A_w, q3, sb3, qw));
                            }
                        } else if (h.z == 3) {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = (read_swar_word(A_w, q0, sb0, qw) +
                                           read_swar_word(A_w, q1, sb1, qw)) +
                                          read_swar_word(A_w, q2, sb2, qw);
                            }
                        } else {
                            for (int qw = tx; qw < nwords; qw += 32) {
                                dst[qw] = read_swar_word(A_w, q0, sb0, qw) +
                                          read_swar_word(A_w, q1, sb1, qw);
                            }
                        }
                        if (tx == 0) {
                            dst[nwords] = 0; // zero guard word
                        }
                    }
                }
                __syncthreads();
            }
            if constexpr (kSwarAcc) {
                uint32_t vlo[SPW_W];
                uint32_t vhi[SPW_W];
                int prev = -1;
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
                    const int a = taddr[(ty * DPT) + d];
                    if (a != prev) {
                        const auto ua      = static_cast<unsigned>(a);
                        const int qa       = static_cast<int>(ua >> 2U);
                        const unsigned sba = (ua & 3U) * 8U;
#pragma unroll
                        for (int k = 0; k < SPW_W; ++k) {
                            const uint32_t v =
                                read_swar_word(A_w, qa, sba, tx + (k * 32));
                            vlo[k] = v & 0x00FF00FFU;
                            vhi[k] = (v >> 8U) & 0x00FF00FFU;
                        }
                        prev = a;
                    }
#pragma unroll
                    for (int k = 0; k < SPW_W; ++k) {
                        lo[d][k] += vlo[k];
                        hi[d][k] += vhi[k];
                    }
                }
                ++u16_cnt;
                // Flush uint16 SWAR accumulators before overflow
                // (4095*16 = 65520 for 1b, 1365*48 = 65520 for 2b,
                //  256*240 = 61440 for 4b; all <= 65535).
                if (u16_cnt == kU16Flush || sb + 1 == nsub) {
                    const bool accumulate = wrote_out;
                    auto* out_b = d_out + (static_cast<SizeType>(blockIdx.z) *
                                           out_beam_stride);
#pragma unroll
                    for (int d = 0; d < DPT; ++d) {
                        const int dm = dm0 + (ty * DPT) + d;
                        if (dm >= ndm) {
                            continue;
                        }
                        const int out_dm =
                            dm_order != nullptr ? dm_order[dm] : dm;
                        auto* orow = out_b + (static_cast<SizeType>(out_dm) *
                                              out_dm_stride);
#pragma unroll
                        for (int k = 0; k < SPW_W; ++k) {
                            const int t = t0 + (4 * (tx + (k * 32)));
                            const auto v0 =
                                static_cast<Acc>(lo[d][k] & 0xFFFFU);
                            const auto v1 =
                                static_cast<Acc>(hi[d][k] & 0xFFFFU);
                            const auto v2 = static_cast<Acc>(lo[d][k] >> 16U);
                            const auto v3 = static_cast<Acc>(hi[d][k] >> 16U);
                            if (!accumulate) {
                                if (t + 0 < n_out) {
                                    orow[t + 0] = v0;
                                }
                                if (t + 1 < n_out) {
                                    orow[t + 1] = v1;
                                }
                                if (t + 2 < n_out) {
                                    orow[t + 2] = v2;
                                }
                                if (t + 3 < n_out) {
                                    orow[t + 3] = v3;
                                }
                            } else {
                                if (t + 0 < n_out) {
                                    orow[t + 0] += v0;
                                }
                                if (t + 1 < n_out) {
                                    orow[t + 1] += v1;
                                }
                                if (t + 2 < n_out) {
                                    orow[t + 2] += v2;
                                }
                                if (t + 3 < n_out) {
                                    orow[t + 3] += v3;
                                }
                            }
                            lo[d][k] = 0;
                            hi[d][k] = 0;
                        }
                    }
                    u16_cnt   = 0;
                    wrote_out = true;
                }
            } else {
                Acc w[SPW];
                int prev = -1;
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
                    const int a = taddr[(ty * DPT) + d];
                    if (a != prev) {
                        if constexpr (W == 1) {
                            const AW* src = A_w + a + tx;
#pragma unroll
                            for (int s = 0; s < SPW; ++s) {
                                w[s] = static_cast<Acc>(src[s * 32]);
                            }
                        } else {
                            const auto ua      = static_cast<unsigned>(a);
                            const int qa       = static_cast<int>(ua >> 2U);
                            const unsigned sba = (ua & 3U) * 8U;
#pragma unroll
                            for (int k = 0; k < SPW_W; ++k) {
                                const uint32_t v =
                                    read_swar_word(A_w, qa, sba, tx + (k * 32));
                                w[(k * 4) + 0] = static_cast<Acc>(v & 0xFFU);
                                w[(k * 4) + 1] =
                                    static_cast<Acc>((v >> 8U) & 0xFFU);
                                w[(k * 4) + 2] =
                                    static_cast<Acc>((v >> 16U) & 0xFFU);
                                w[(k * 4) + 3] = static_cast<Acc>(v >> 24U);
                            }
                        }
                        prev = a;
                    }
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        acc[d][s] += w[s];
                    }
                }
            }
        }

        if constexpr (!kSwarAcc) {
            auto* out_b =
                d_out + (static_cast<SizeType>(blockIdx.z) * out_beam_stride);
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const int dm = dm0 + (ty * DPT) + d;
                if (dm >= ndm) {
                    continue;
                }
                const int out_dm = dm_order != nullptr ? dm_order[dm] : dm;
                auto* orow =
                    out_b + (static_cast<SizeType>(out_dm) * out_dm_stride);
#pragma unroll
                for (int s = 0; s < SPW; ++s) {
                    const int t = t0 + (W * (tx + ((s / W) * 32))) + (s % W);
                    if (t < n_out) {
                        orow[t] = acc[d][s];
                    }
                }
            }
        }
    }
}

} // namespace dmt::algorithms::sdmt_gpu
