#pragma once

#include <cstdint>

#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/bitslice_csa.hpp"
#include "dmt/device_macros.hpp"
#include "dmt/gpu_compat.cuh"

/**
 * @file ddmt_kernel.cuh
 * @brief DDMT (brute-force dedispersion) GPU kernels.
 *
 * Every kernel reads its input through a DDMTSegments view: a stream of
 * samples per (beam, channel) row made of two back-to-back pieces, A (the
 * retained history tail) followed by B (the new block). This lets a
 * streaming call dedisperse history + new data without first copying them
 * into one combined buffer.
 *
 * Samples are summed per output in ascending channel order starting from
 * zero: integer results are exact, and float results agree across backends
 * and kernels within floating-point rounding.
 */

namespace dmt::algorithms::ddmt_gpu {

/**
 * @brief Two-segment view of a beam-major (nbeams*nchans rows) input.
 *
 * Stream sample g of row r is A[r][a_off + g] for g < a_len and
 * B[r][b_off + g - a_len] otherwise; samples g >= total read as zero.
 * Rows are addressed in bytes (row r at ptr + r * row_bytes) so float and
 * packed inputs share the view. For packed NBITS < 8, a_off/b_off are sample
 * offsets inside the first byte-aligned row.
 */
struct DDMTSegments {
    const uint8_t* a{nullptr};
    SizeType a_row_bytes{0};
    int a_len{0};
    int a_off{0};
    const uint8_t* b{nullptr};
    SizeType b_row_bytes{0};
    int b_off{0};
    int total{0};
};

/// Kind of a DDMT input sample; NBITS == 32 means float32.
template <unsigned NBITS>
using DDMTAcc = std::conditional_t<NBITS == 32, float, int32_t>;

template <unsigned NBITS>
__device__ __forceinline__ DDMTAcc<NBITS>
fetch_sample(const DDMTSegments& seg, SizeType row, int g) {
    if (g >= seg.total) {
        return 0;
    }
    const uint8_t* base = nullptr;
    int idx             = 0;
    if (g < seg.a_len) {
        base = seg.a + (row * seg.a_row_bytes);
        idx  = seg.a_off + g;
    } else {
        base = seg.b + (row * seg.b_row_bytes);
        idx  = seg.b_off + (g - seg.a_len);
    }
    if constexpr (NBITS == 32) {
        return reinterpret_cast<const float*>(base)[idx];
    } else {
        return static_cast<int32_t>(
            bit_pack_utils::read_packed_sample<NBITS>(base, idx));
    }
}

/**
 * @brief Tiling of one tiled-kernel instantiation.
 *
 * A block computes BT = TX * SPW * V output samples for TDM = TY * DPT
 * consecutive DM trials. Thread (tx, ty) owns the sample words tx + k*TX
 * (k < SPW, V samples each) of the DMs ty*DPT .. ty*DPT + DPT-1.
 */
template <int TX_, int TY_, int SPW_, int DPT_, int CHUNK_, int MINB_ = 1>
struct TileCfg {
    static constexpr int kMinBlocks = MINB_;
    static constexpr int kTX        = TX_;
    static constexpr int kTY        = TY_;
    static constexpr int kSPW       = SPW_;
    static constexpr int kDPT       = DPT_;
    static constexpr int kChunk     = CHUNK_;
    static_assert(DPT_ % 4 == 0, "DPT must be a multiple of 4");
    static_assert(CHUNK_ <= 256, "CHUNK <= 256 keeps SWAR lanes exact");
};

/// Samples per shared-memory word: float reads 2 (float2, 64-bit LDS.64),
/// 16-bit reads 4 (one 64-bit word), byte-family reads 4 (one 32-bit word).
template <unsigned NBITS> constexpr int kWordSamples = NBITS == 32 ? 2 : 4;

template <unsigned NBITS>
using DDMTWord = std::conditional_t<
    NBITS == 32,
    float2,
    std::conditional_t<NBITS == 16, unsigned long long, uint32_t>>;

/// Tile parameters derived from a config, shared by host and device code.
template <unsigned NBITS, class Cfg> struct TileShape {
    static constexpr int kV   = kWordSamples<NBITS>;
    static constexpr int kBT  = Cfg::kTX * Cfg::kSPW * kV;
    static constexpr int kTDM = Cfg::kTY * Cfg::kDPT;
    static constexpr int kNT  = Cfg::kTX * Cfg::kTY;

    /// Words per copy of a channel window with @p spread.
    DMT_HD static constexpr int words(int spread) {
        return ((kBT + spread + kV - 1) / kV) + 1;
    }
    DMT_HD static constexpr SizeType offs_bytes(int ch_chunk = Cfg::kChunk) {
        return ((static_cast<SizeType>(ch_chunk * kTDM) * 2 + 15) / 16) * 16;
    }
    /// Dynamic shared memory for a window of @p spread samples and @p ch_chunk
    /// channels staged together (kV shifted copies).
    DMT_HD static constexpr SizeType smem_bytes(int spread,
                                                int ch_chunk = Cfg::kChunk) {
        return offs_bytes(ch_chunk) + (static_cast<SizeType>(ch_chunk) * kV *
                                       words(spread) * sizeof(DDMTWord<NBITS>));
    }
};

/**
 * @brief Pack V consecutive samples (starting at window sample g0) into a
 * word, V = kWordSamples<NBITS>.
 */
template <unsigned NBITS>
__device__ __forceinline__ DDMTWord<NBITS>
load_word(const DDMTSegments& seg, SizeType row, int g0) {
    if constexpr (NBITS == 32) {
        return make_float2(fetch_sample<32>(seg, row, g0),
                           fetch_sample<32>(seg, row, g0 + 1));
    } else if constexpr (NBITS == 16) {
        unsigned long long x = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            x |= static_cast<unsigned long long>(
                     fetch_sample<16>(seg, row, g0 + b))
                 << (16 * b);
        }
        return x;
    } else {
        uint32_t x = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            x |= static_cast<uint32_t>(fetch_sample<NBITS>(seg, row, g0 + b))
                 << (8 * b);
        }
        return x;
    }
}

/// Word shifted by r samples (0 < r < V) from consecutive words x, y.
template <unsigned NBITS>
__device__ __forceinline__ DDMTWord<NBITS>
shift_word(DDMTWord<NBITS> x, DDMTWord<NBITS> y, int r) {
    if constexpr (NBITS == 32) {
        (void)r; // only r == 1
        return make_float2(x.y, y.x);
    } else if constexpr (NBITS == 16) {
        return (x >> (16 * r)) | (y << (64 - (16 * r)));
    } else {
        return gpu_compat::funnelshift_r(x, y, static_cast<unsigned>(8 * r));
    }
}

/**
 * @brief DM-tiled brute-force dedispersion kernel.
 * @details
 * For each chunk of up to @p ch_chunk active channels the block stages, per
 * channel c, one unshifted copy of the input window
 * [t0 + base(c), t0 + base(c) + BT + spread) (plus one guard word) into
 * shared memory, and every DM of the tile reads it at offset
 * delay(dm, c) - base(c) (host-precomputed, int16, laid out
 * [tile][channel][TDM]). Sub-word offsets r = offset % V are assembled in
 * registers via warp-down shuffle + funnel shift (only lane TX-1 reads the
 * boundary word), keeping shared memory accesses stride-1 with zero bank
 * conflicts and cutting shared memory by V x.
 *
 * Byte-family inputs accumulate with SWAR: <=4-bit inputs use 4x uint8 lanes
 * in a single uint32 register (1 add per 4 samples, exact up to 16 channels
 * at 4-bit); 8-bit inputs use 2x uint16 lanes in two uint32 registers.
 */
template <unsigned NBITS, class Cfg>
__global__
__launch_bounds__(Cfg::kTX* Cfg::kTY, Cfg::kMinBlocks) void ddmt_tiled_kernel(
    DDMTSegments seg,
    DDMTAcc<NBITS>* __restrict__ d_out,
    SizeType out_dm_stride,
    SizeType out_beam_stride,
    const int16_t* __restrict__ offs_tab,
    const int* __restrict__ tile_base,
    const int* __restrict__ active,
    const int* __restrict__ dm_order,
    int nact,
    int nchans,
    int ndm,
    int n_out,
    int Q,
    int ch_chunk) {
    using Shape       = TileShape<NBITS, Cfg>;
    using Word        = DDMTWord<NBITS>;
    using Acc         = DDMTAcc<NBITS>;
    constexpr int V   = Shape::kV;
    constexpr int TX  = Cfg::kTX;
    constexpr int SPW = Cfg::kSPW;
    constexpr int DPT = Cfg::kDPT;
    constexpr int NT  = Shape::kNT;
    constexpr int BT  = Shape::kBT;
    constexpr int TDM = Shape::kTDM;
    constexpr int CH  = Cfg::kChunk;
    constexpr unsigned kMaxSample =
        NBITS <= 4 ? ((1U << (NBITS <= 4 ? NBITS : 0)) - 1U) : 255U;
    constexpr bool kSW8  = NBITS <= 4 && (CH * kMaxSample <= 255U);
    constexpr bool kSW16 = (NBITS <= 8) && !kSW8;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* offs = reinterpret_cast<int16_t*>(smem_raw);
    auto* win = reinterpret_cast<Word*>(smem_raw + Shape::offs_bytes(ch_chunk));

    const int tx  = static_cast<int>(threadIdx.x);
    const int ty  = static_cast<int>(threadIdx.y);
    const int tid = (ty * TX) + tx;
    const int t0  = static_cast<int>(blockIdx.x) * BT;
    const auto row0 =
        static_cast<SizeType>(blockIdx.z) * static_cast<SizeType>(nchans);
    const int ntiles = (ndm + TDM - 1) / TDM;

    for (int tile = static_cast<int>(blockIdx.y); tile < ntiles;
         tile += static_cast<int>(gridDim.y)) {
        const int dm0 = tile * TDM;
        const int* tb = tile_base + (static_cast<SizeType>(tile) * nact);
        const int16_t* ot =
            offs_tab + (static_cast<SizeType>(tile) * nact * TDM);

        // acc[d][s][v]: sample tx*V + s*TX*V + v of DM ty*DPT + d.
        Acc acc[DPT][SPW][V];
#pragma unroll
        for (int d = 0; d < DPT; ++d) {
#pragma unroll
            for (int s = 0; s < SPW; ++s) {
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    acc[d][s][v] = 0;
                }
            }
        }

        for (int cb = 0; cb < nact; cb += ch_chunk) {
            const int nc = min(ch_chunk, nact - cb);
            __syncthreads();
            for (int i = tid; i < nc * TDM; i += NT) {
                offs[i] = ot[(static_cast<SizeType>(cb) * TDM) + i];
            }
            // Stage copy 0 + shifted copies 1..V-1. When one channel window is
            // wide enough to saturate all NT threads (Q >= NT), stage channel
            // by channel up to each channel's exact active span qc <= Q;
            // otherwise flatten all nc * Q words so every warp stays busy.
            if (Q >= NT) {
                for (int cc = 0; cc < nc; ++cc) {
                    const auto c_off = (static_cast<SizeType>(cb) + cc) *
                                       static_cast<SizeType>(TDM);
                    const int o0     = ot[c_off];
                    const int o1     = ot[c_off + (TDM - 1)];
                    const int qc     = Shape::words(max(o0, o1));
                    const auto row   = row0 + active[cb + cc];
                    const int base   = t0 + tb[cb + cc];
                    Word* wr         = win + (cc * V * Q);
                    for (int q = tid; q < qc; q += NT) {
                        wr[q] = load_word<NBITS>(seg, row, base + (V * q));
                    }
                }
                __syncthreads();
                for (int cc = 0; cc < nc; ++cc) {
                    const int o0 = offs[cc * TDM];
                    const int o1 = offs[(cc * TDM) + (TDM - 1)];
                    const int qc = Shape::words(max(o0, o1));
                    Word* wr     = win + (cc * V * Q);
                    for (int q = tid; q < qc; q += NT) {
                        const Word x = wr[q];
                        const Word y = q + 1 < qc ? wr[q + 1] : Word{};
#pragma unroll
                        for (int r = 1; r < V; ++r) {
                            wr[(r * Q) + q] = shift_word<NBITS>(x, y, r);
                        }
                    }
                }
                __syncthreads();
            } else {
                {
                    int cc = tid / Q;
                    int q  = tid - (cc * Q);
                    while (cc < nc) {
                        const auto row        = row0 + active[cb + cc];
                        win[(cc * V * Q) + q] = load_word<NBITS>(
                            seg, row, t0 + tb[cb + cc] + (V * q));
                        q += NT;
                        while (q >= Q) {
                            q -= Q;
                            ++cc;
                        }
                    }
                }
                __syncthreads();
                {
                    int cc = tid / Q;
                    int q  = tid - (cc * Q);
                    while (cc < nc) {
                        Word* wr     = win + (cc * V * Q);
                        const Word x = wr[q];
                        const Word y = q + 1 < Q ? wr[q + 1] : Word{};
#pragma unroll
                        for (int r = 1; r < V; ++r) {
                            wr[(r * Q) + q] = shift_word<NBITS>(x, y, r);
                        }
                        q += NT;
                        while (q >= Q) {
                            q -= Q;
                            ++cc;
                        }
                    }
                }
                __syncthreads();
            }

            // SWAR accumulators:
            //  - kSW8  (<=4-bit, ch_chunk <= CH): 4x uint8 in one uint32 (1
            //  add)
            //  - kSW16 (8-bit): lo = bytes 0,2; hi = bytes 1,3 in uint16 lanes
            uint32_t sw[kSW8 ? DPT : 1][kSW8 ? SPW : 1];
            uint32_t lo[kSW16 ? DPT : 1][kSW16 ? SPW : 1];
            uint32_t hi[kSW16 ? DPT : 1][kSW16 ? SPW : 1];
            if constexpr (kSW8) {
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        sw[d][s] = 0;
                    }
                }
            } else if constexpr (kSW16) {
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        lo[d][s] = 0;
                        hi[d][s] = 0;
                    }
                }
            }
            for (int c2 = 0; c2 < nc; ++c2) {
                int o[DPT];
#pragma unroll
                for (int d = 0; d < DPT; d += 4) {
                    const auto v4 = *reinterpret_cast<const short4*>(
                        offs + (c2 * TDM) + (ty * DPT) + d);
                    o[d]     = v4.x;
                    o[d + 1] = v4.y;
                    o[d + 2] = v4.z;
                    o[d + 3] = v4.w;
                }
                const Word* wr = win + (c2 * V * Q) + tx;
                Word w[SPW];
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
                    if (d == 0 || o[d] != o[d - 1]) {
                        const auto od = static_cast<unsigned>(o[d]);
                        const Word* p = wr + (static_cast<int>(od % V) * Q) +
                                        static_cast<int>(od / V);
#pragma unroll
                        for (int s = 0; s < SPW; ++s) {
                            w[s] = p[s * TX];
                        }
                    }
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        if constexpr (NBITS == 32) {
                            acc[d][s][0] += w[s].x;
                            acc[d][s][1] += w[s].y;
                        } else if constexpr (NBITS == 16) {
#pragma unroll
                            for (int v = 0; v < 4; ++v) {
                                acc[d][s][v] += static_cast<int32_t>(
                                    (w[s] >> (16 * v)) & 0xFFFFU);
                            }
                        } else if constexpr (kSW8) {
                            sw[d][s] += w[s];
                        } else {
                            lo[d][s] += w[s] & 0x00FF00FFU;
                            hi[d][s] += (w[s] >> 8) & 0x00FF00FFU;
                        }
                    }
                }
            }
            if constexpr (kSW8) {
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        const uint32_t v = sw[d][s];
                        acc[d][s][0] += static_cast<int32_t>(v & 0xFFU);
                        acc[d][s][1] += static_cast<int32_t>((v >> 8) & 0xFFU);
                        acc[d][s][2] += static_cast<int32_t>((v >> 16) & 0xFFU);
                        acc[d][s][3] += static_cast<int32_t>(v >> 24);
                    }
                }
            } else if constexpr (kSW16) {
#pragma unroll
                for (int d = 0; d < DPT; ++d) {
#pragma unroll
                    for (int s = 0; s < SPW; ++s) {
                        acc[d][s][0] +=
                            static_cast<int32_t>(lo[d][s] & 0xFFFFU);
                        acc[d][s][1] +=
                            static_cast<int32_t>(hi[d][s] & 0xFFFFU);
                        acc[d][s][2] += static_cast<int32_t>(lo[d][s] >> 16);
                        acc[d][s][3] += static_cast<int32_t>(hi[d][s] >> 16);
                    }
                }
            }
        }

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
                const int t = t0 + (V * (tx + (s * TX)));
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    if (t + v < n_out) {
                        orow[t + v] = acc[d][s][v];
                    }
                }
            }
        }
    }
}

/**
 * @brief Direct (untiled) dedispersion kernel: the fallback for DM grids
 * whose per-tile delay spread does not fit the tiled kernel's shared
 * memory. One thread per (sample, DM), channels ascending.
 */
template <unsigned NBITS>
__global__ void ddmt_direct_kernel(DDMTSegments seg,
                                   DDMTAcc<NBITS>* __restrict__ d_out,
                                   SizeType out_dm_stride,
                                   SizeType out_beam_stride,
                                   const int* __restrict__ delay_table,
                                   const int* __restrict__ active,
                                   int nact,
                                   int nchans,
                                   int ndm,
                                   int n_out) {
    const int t = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (t >= n_out) {
        return;
    }
    const auto row0 =
        static_cast<SizeType>(blockIdx.z) * static_cast<SizeType>(nchans);
    auto* out_b = d_out + (static_cast<SizeType>(blockIdx.z) * out_beam_stride);
    for (auto idm = static_cast<int>(blockIdx.y); idm < ndm;
         idm += static_cast<int>(gridDim.y)) {
        const int* delays = delay_table + (static_cast<SizeType>(idm) * nchans);
        DDMTAcc<NBITS> sum = 0;
        for (int k = 0; k < nact; ++k) {
            const int c = active[k];
            sum += fetch_sample<NBITS>(seg, row0 + c, t + delays[c]);
        }
        out_b[(static_cast<SizeType>(idm) * out_dm_stride) + t] = sum;
    }
}

// ---------------------------------------------------------------------------
// Bit-sliced Harley-Seal CSA DDMT kernel (1-bit and 2-bit)
// ---------------------------------------------------------------------------

template <unsigned NBITS> struct BitSliceShape {
    static_assert(NBITS == 1 || NBITS == 2);
    static constexpr int kTDM = 256; // 8 logical warps, 1 DM per thread
    // 1-bit fits W=4 (64 acc regs, STACK:0); 2-bit uses W=2 (32 acc regs,
    // STACK:0) to avoid spilling under the dual-plane Harley-Seal reducer.
    static constexpr int kW        = (NBITS == 1) ? 4 : 2;
    static constexpr int kBT       = kW * 32;
    static constexpr int kMaxChunk = 128; // channels staged per SMEM pass
    // Coalesced end-of-tile output reorder buffer (8 warps x 32 DMs x 17 cols).
    static constexpr SizeType kOutSmemBytes =
        SizeType{8} * 32U * 17U * sizeof(int32_t);

    static constexpr int row_words(int spread) noexcept {
        return ((kBT + spread + 31) / 32) + 1; // +1 zeroed guard word
    }

    static constexpr SizeType smem_bytes(int spread, int ch) noexcept {
        const SizeType in_bytes =
            static_cast<SizeType>(ch) * static_cast<SizeType>(NBITS) *
            static_cast<SizeType>(row_words(spread)) * sizeof(uint32_t);
        return in_bytes > kOutSmemBytes ? in_bytes : kOutSmemBytes;
    }
};

/// Byte-safe bit reader: reads @p nbits_read (1..32) bits at logical bit offset
/// @p bit_off from a row of length @p row_bytes, masking unused high bits to 0.
__device__ __forceinline__ uint32_t read_row_bits32(const uint8_t* row,
                                                    SizeType row_bytes,
                                                    SizeType bit_off,
                                                    int nbits_read) {
    if (nbits_read <= 0) {
        return 0U;
    }
    const SizeType b0    = bit_off >> 3U;
    const unsigned sh    = static_cast<unsigned>(bit_off & 7U);
    const int need_bytes = (static_cast<int>(sh) + nbits_read + 7) >> 3;
    uint32_t w0          = 0U;
    uint32_t w1          = 0U;
    if (need_bytes > 0 && b0 + 0 < row_bytes) {
        w0 |= static_cast<uint32_t>(row[b0 + 0]);
    }
    if (need_bytes > 1 && b0 + 1 < row_bytes) {
        w0 |= static_cast<uint32_t>(row[b0 + 1]) << 8U;
    }
    if (need_bytes > 2 && b0 + 2 < row_bytes) {
        w0 |= static_cast<uint32_t>(row[b0 + 2]) << 16U;
    }
    if (need_bytes > 3 && b0 + 3 < row_bytes) {
        w0 |= static_cast<uint32_t>(row[b0 + 3]) << 24U;
    }
    if (need_bytes > 4 && b0 + 4 < row_bytes) {
        w1 = static_cast<uint32_t>(row[b0 + 4]);
    }
    uint32_t out = bitslice::funnel_r32(w0, w1, sh);
    if (nbits_read < 32) {
        out &= (1U << static_cast<unsigned>(nbits_read)) - 1U;
    }
    return out;
}

/// Seam-safe two-segment logical bit reader: reads up to @p nbits_read (1..32)
/// bits starting at logical stream bit @p bit_pos of row @p row.
template <unsigned NBITS>
__device__ __forceinline__ uint32_t read_seg_bits32(const DDMTSegments& seg,
                                                    SizeType row,
                                                    SizeType bit_pos,
                                                    int nbits_read) {
    const SizeType total_bits = static_cast<SizeType>(seg.total) * NBITS;
    if (nbits_read <= 0 || bit_pos >= total_bits) {
        return 0U;
    }
    const SizeType avail = total_bits - bit_pos;
    if (static_cast<SizeType>(nbits_read) > avail) {
        nbits_read = static_cast<int>(avail);
    }
    const SizeType a_bits = static_cast<SizeType>(seg.a_len) * NBITS;
    if (bit_pos + static_cast<SizeType>(nbits_read) <= a_bits) {
        const uint8_t* ra = seg.a + (row * seg.a_row_bytes);
        return read_row_bits32(
            ra, seg.a_row_bytes,
            (static_cast<SizeType>(seg.a_off) * NBITS) + bit_pos, nbits_read);
    }
    if (bit_pos >= a_bits) {
        const uint8_t* rb = seg.b + (row * seg.b_row_bytes);
        return read_row_bits32(rb, seg.b_row_bytes,
                               (static_cast<SizeType>(seg.b_off) * NBITS) +
                                   (bit_pos - a_bits),
                               nbits_read);
    }
    const int n_a     = static_cast<int>(a_bits - bit_pos);
    const int n_b     = nbits_read - n_a;
    const uint8_t* ra = seg.a + (row * seg.a_row_bytes);
    const uint8_t* rb = seg.b + (row * seg.b_row_bytes);
    const uint32_t lo = read_row_bits32(
        ra, seg.a_row_bytes,
        (static_cast<SizeType>(seg.a_off) * NBITS) + bit_pos, n_a);
    const uint32_t hi = read_row_bits32(
        rb, seg.b_row_bytes, static_cast<SizeType>(seg.b_off) * NBITS, n_b);
    return lo | (hi << static_cast<unsigned>(n_a));
}

/**
 * @brief Full-depth bit-sliced Harley-Seal CSA DDMT kernel for 1-bit and
 * 2-bit inputs (active channels with max_sum <= 65,535).
 *
 * Each of 256 threads owns 1 DM trial x 4 32-sample words (BT = 128 samples),
 * maintaining 16 bit-planes in registers across all active channels and
 * running one 16x16 in-register delta-swap transpose + coalesced SMEM store
 * at the end of the tile.
 */
template <unsigned NBITS>
__global__ void __launch_bounds__(256, 2)
    ddmt_bitslice_kernel(DDMTSegments seg,
                         int32_t* __restrict__ d_out,
                         SizeType out_dm_stride,
                         SizeType out_beam_stride,
                         const int16_t* __restrict__ tile_offs,
                         const int* __restrict__ tile_base,
                         const int* __restrict__ active,
                         const int* __restrict__ dm_order,
                         int nact,
                         int nchans,
                         int ndm,
                         int n_out,
                         int row_w,
                         int ch_chunk) {
    using Shape        = BitSliceShape<NBITS>;
    constexpr int kTDM = Shape::kTDM;
    constexpr int kW   = Shape::kW;
    constexpr int kBT  = Shape::kBT;
    const int tid      = static_cast<int>(threadIdx.x);
    const int ty       = tid >> 5;
    const int lane     = tid & 31;
    const int t0       = static_cast<int>(blockIdx.x) * kBT;
    const auto row0 =
        static_cast<SizeType>(blockIdx.z) * static_cast<SizeType>(nchans);
    const int ntiles = (ndm + kTDM - 1) / kTDM;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* smem_in = reinterpret_cast<uint32_t*>(smem_raw);
    auto* out_s   = reinterpret_cast<int32_t*>(smem_raw);

    for (int tile = static_cast<int>(blockIdx.y); tile < ntiles;
         tile += static_cast<int>(gridDim.y)) {
        const int dm0     = tile * kTDM;
        const int* base_t = tile_base + (static_cast<SizeType>(tile) * nact);
        const int16_t* offs_t =
            tile_offs +
            (static_cast<SizeType>(tile) * static_cast<SizeType>(nact) * kTDM);

        uint32_t p[kW][16];
#pragma unroll
        for (int w = 0; w < kW; ++w) {
#pragma unroll
            for (int pl = 0; pl < 16; ++pl) {
                p[w][pl] = 0U;
            }
        }

        for (int k0 = 0; k0 < nact; k0 += ch_chunk) {
            const int nc = (k0 + ch_chunk <= nact) ? ch_chunk : (nact - k0);
            const int16_t* offs_k = offs_t + (static_cast<SizeType>(k0) * kTDM);
            const int total_items = nc * row_w;
            for (int idx = tid; idx < total_items; idx += kTDM) {
                const int j  = idx / row_w;
                const int qw = idx - (j * row_w);
                const int o0 = static_cast<int>(offs_k[j * kTDM]);
                const int o1 = static_cast<int>(offs_k[(j * kTDM) + kTDM - 1]);
                const int ch_max = o0 > o1 ? o0 : o1;
                const int ch_w   = (kBT + ch_max + 31) >> 5;
                if (qw > ch_w) {
                    continue;
                }
                if (qw == ch_w) {
                    smem_in[(j * row_w) + qw] = 0U;
                    if constexpr (NBITS == 2) {
                        smem_in[((nc + j) * row_w) + qw] = 0U;
                    }
                } else {
                    const int k = k0 + j;
                    const SizeType row =
                        row0 + static_cast<SizeType>(active[k]);
                    const int g0 = t0 + base_t[k] + (qw * 32);
                    if constexpr (NBITS == 1) {
                        smem_in[(j * row_w) + qw] = read_seg_bits32<1>(
                            seg, row, static_cast<SizeType>(g0), 32);
                    } else {
                        const SizeType bp = static_cast<SizeType>(g0) * 2U;
                        const uint32_t lo =
                            read_seg_bits32<2>(seg, row, bp, 32);
                        const uint32_t hi =
                            read_seg_bits32<2>(seg, row, bp + 32U, 32);
                        uint32_t b0 = 0U;
                        uint32_t b1 = 0U;
                        bitslice::deinterleave_2bit_32(lo, hi, b0, b1);
                        smem_in[(j * row_w) + qw]        = b0;
                        smem_in[((nc + j) * row_w) + qw] = b1;
                    }
                }
            }
            __syncthreads();

            auto load_word = [&](int j, int pl, int w) -> uint32_t {
                const int off    = static_cast<int>(offs_k[(j * kTDM) + tid]);
                const int q      = (off >> 5) + w;
                const unsigned r = static_cast<unsigned>(off & 31);
                const uint32_t* rw =
                    smem_in + (static_cast<SizeType>((pl * nc) + j) * row_w);
                return bitslice::funnel_r32(rw[q], rw[q + 1], r);
            };

            if constexpr (NBITS == 1) {
                int j = 0;
                for (; j + 32 <= nc; j += 32) {
#pragma unroll
                    for (int w = 0; w < kW; ++w) {
                        bitslice::add_1bit_group32_fn<16, uint32_t>(
                            p[w],
                            [&](int i) { return load_word(j + i, 0, w); });
                    }
                }
                for (; j + 16 <= nc; j += 16) {
#pragma unroll
                    for (int w = 0; w < kW; ++w) {
                        bitslice::add_1bit_group16_fn<16, uint32_t>(
                            p[w],
                            [&](int i) { return load_word(j + i, 0, w); });
                    }
                }
                for (; j < nc; ++j) {
                    const int off = static_cast<int>(offs_k[(j * kTDM) + tid]);
                    const int q0  = off >> 5;
                    const unsigned r = static_cast<unsigned>(off & 31);
                    const uint32_t* rw =
                        smem_in + (static_cast<SizeType>(j) * row_w);
#pragma unroll
                    for (int w = 0; w < kW; ++w) {
                        bitslice::ripple_add<0, 16>(
                            p[w], bitslice::funnel_r32(rw[q0 + w],
                                                       rw[q0 + w + 1], r));
                    }
                }
            } else {
                int j = 0;
                for (; j + 16 <= nc; j += 16) {
#pragma unroll
                    for (int w = 0; w < kW; ++w) {
                        bitslice::add_2bit_group16_fn<16, uint32_t>(
                            p[w], [&](int i) { return load_word(j + i, 0, w); },
                            [&](int i) { return load_word(j + i, 1, w); });
                    }
                }
                for (; j < nc; ++j) {
                    const int off = static_cast<int>(offs_k[(j * kTDM) + tid]);
                    const int q0  = off >> 5;
                    const unsigned r = static_cast<unsigned>(off & 31);
                    const uint32_t* rw0 =
                        smem_in + (static_cast<SizeType>(j) * row_w);
                    const uint32_t* rw1 =
                        smem_in + (static_cast<SizeType>(nc + j) * row_w);
#pragma unroll
                    for (int w = 0; w < kW; ++w) {
                        bitslice::ripple_add<0, 16>(
                            p[w], bitslice::funnel_r32(rw0[q0 + w],
                                                       rw0[q0 + w + 1], r));
                        bitslice::ripple_add<1, 16>(
                            p[w], bitslice::funnel_r32(rw1[q0 + w],
                                                       rw1[q0 + w + 1], r));
                    }
                }
            }
            __syncthreads();
        }

        // End-of-tile 16x16 in-register delta-swap transpose + coalesced SMEM
        // output reorder (smem_raw is free after the final __syncthreads()).
        int32_t* out_b =
            d_out + (static_cast<SizeType>(blockIdx.z) * out_beam_stride);
        int32_t* ws      = out_s + (ty * 32 * 17);
        const int sub_dm = lane >> 4;
        const int col    = lane & 15;

#pragma unroll
        for (int w = 0; w < kW; ++w) {
            bitslice::transpose_16x16<uint32_t>(p[w]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    ws[(lane * 17) + i] = static_cast<int32_t>(
                        h == 0 ? (p[w][i] & 0xFFFFU) : (p[w][i] >> 16U));
                }
                __syncthreads();
                const int t_out = t0 + (w * 32) + (h * 16) + col;
                if (t_out < n_out) {
#pragma unroll
                    for (int pair = 0; pair < 16; ++pair) {
                        const int local_dm = (pair * 2) + sub_dm;
                        const int dm       = dm0 + (ty * 32) + local_dm;
                        if (dm < ndm) {
                            const int out_dm =
                                dm_order != nullptr ? dm_order[dm] : dm;
                            out_b[(static_cast<SizeType>(out_dm) *
                                   out_dm_stride) +
                                  static_cast<SizeType>(t_out)] =
                                ws[(local_dm * 17) + col];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

/**
 * @brief Copies stream samples [start, start + len) of every row of @p seg
 * into @p dst (row r at dst + r * dst_row_bytes, packed from sample 0).
 * One thread per destination byte (packed NBITS < 8) or sample.
 */
template <unsigned NBITS>
__global__ void ddmt_copy_tail_kernel(DDMTSegments seg,
                                      int start,
                                      int len,
                                      uint8_t* __restrict__ dst,
                                      SizeType dst_row_bytes,
                                      SizeType nrows) {
    constexpr int kPer = NBITS < 8 ? static_cast<int>(8 / NBITS) : 1;
    const int nunits   = (len + kPer - 1) / kPer;
    const auto unit =
        (static_cast<SizeType>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const auto row = static_cast<SizeType>(blockIdx.y) +
                     (static_cast<SizeType>(blockIdx.z) * gridDim.y);
    if (unit >= static_cast<SizeType>(nunits) || row >= nrows) {
        return;
    }
    uint8_t* drow = dst + (row * dst_row_bytes);
    const int u   = static_cast<int>(unit);
    if constexpr (NBITS == 32) {
        reinterpret_cast<float*>(drow)[u] =
            fetch_sample<32>(seg, row, start + u);
    } else if constexpr (NBITS == 16) {
        reinterpret_cast<uint16_t*>(drow)[u] =
            static_cast<uint16_t>(fetch_sample<16>(seg, row, start + u));
    } else if constexpr (NBITS == 8) {
        drow[u] = static_cast<uint8_t>(fetch_sample<8>(seg, row, start + u));
    } else {
        uint32_t byte = 0;
        for (int i = 0; i < kPer; ++i) {
            const int s = (u * kPer) + i;
            if (s < len) {
                byte |= static_cast<uint32_t>(
                            fetch_sample<NBITS>(seg, row, start + s))
                        << (i * NBITS);
            }
        }
        drow[u] = static_cast<uint8_t>(byte);
    }
}

/**
 * @brief In-place single-buffer history update for each row when start < a_len:
 * shifts retained samples [start, a_len) left to [0, a_len - start), appends
 * new samples from b, and zero-pads unused tail units up to hist_row_bytes.
 *
 * One block per row processes destination units in strictly ascending 256-unit
 * chunks. Within each chunk all threads read their source unit(s) into
 * registers (every read from drow is at unit index >= u >= u0) before
 * __syncthreads() and store into [u0, u0 + 256), making the in-place shift
 * race-free for every NBITS and every shift distance >= 0.
 */
template <unsigned NBITS>
__global__ void ddmt_shift_append_history_kernel(uint8_t* __restrict__ hist,
                                                 SizeType hist_row_bytes,
                                                 int a_len,
                                                 const uint8_t* __restrict__ b,
                                                 SizeType b_row_bytes,
                                                 int start,
                                                 int new_len,
                                                 SizeType nrows) {
    constexpr int kPer       = NBITS < 8 ? static_cast<int>(8 / NBITS) : 1;
    const SizeType row_units = (NBITS == 32) ? (hist_row_bytes / sizeof(float))
                               : (NBITS == 16)
                                   ? (hist_row_bytes / sizeof(uint16_t))
                                   : hist_row_bytes;
    const SizeType nunits = static_cast<SizeType>((new_len + kPer - 1) / kPer);
    const SizeType row0 =
        static_cast<SizeType>(blockIdx.x) +
        (static_cast<SizeType>(blockIdx.y) * static_cast<SizeType>(gridDim.x));
    const SizeType row_step =
        static_cast<SizeType>(gridDim.x) * static_cast<SizeType>(gridDim.y);
    for (SizeType row = row0; row < nrows; row += row_step) {
        uint8_t* drow       = hist + (row * hist_row_bytes);
        const uint8_t* brow = b + (row * b_row_bytes);
        for (SizeType u0 = 0; u0 < row_units; u0 += blockDim.x) {
            const SizeType u = u0 + static_cast<SizeType>(threadIdx.x);
            if constexpr (NBITS == 32) {
                float val = 0.0F;
                if (u < nunits) {
                    const int g = start + static_cast<int>(u);
                    val = (g < a_len)
                              ? reinterpret_cast<const float*>(drow)[g]
                              : reinterpret_cast<const float*>(brow)[g - a_len];
                }
                __syncthreads();
                if (u < row_units) {
                    reinterpret_cast<float*>(drow)[u] = val;
                }
            } else if constexpr (NBITS == 16) {
                uint16_t val = 0U;
                if (u < nunits) {
                    const int g = start + static_cast<int>(u);
                    val =
                        (g < a_len)
                            ? reinterpret_cast<const uint16_t*>(drow)[g]
                            : static_cast<uint16_t>(
                                  bit_pack_utils::read_packed_sample<16>(
                                      brow, static_cast<SizeType>(g - a_len)));
                }
                __syncthreads();
                if (u < row_units) {
                    reinterpret_cast<uint16_t*>(drow)[u] = val;
                }
            } else if constexpr (NBITS == 8) {
                uint8_t val = 0U;
                if (u < nunits) {
                    const int g = start + static_cast<int>(u);
                    val         = (g < a_len) ? drow[g] : brow[g - a_len];
                }
                __syncthreads();
                if (u < row_units) {
                    drow[u] = val;
                }
            } else {
                uint32_t byte = 0U;
                if (u < nunits) {
                    const int s0 = static_cast<int>(u) * kPer;
                    for (int i = 0; i < kPer; ++i) {
                        const int s = s0 + i;
                        if (s < new_len) {
                            const int g = start + s;
                            const uint32_t samp =
                                (g < a_len)
                                    ? bit_pack_utils::read_packed_sample<NBITS>(
                                          drow, static_cast<SizeType>(g))
                                    : bit_pack_utils::read_packed_sample<NBITS>(
                                          brow,
                                          static_cast<SizeType>(g - a_len));
                            byte |= samp << (i * static_cast<int>(NBITS));
                        }
                    }
                }
                __syncthreads();
                if (u < row_units) {
                    drow[u] = static_cast<uint8_t>(byte);
                }
            }
        }
    }
}

/**
 * @brief Transposes a time-major packed block (nsamps rows of samp_bytes,
 * channels packed LSB-first within a time sample) into channel-major packed
 * rows (row c at dst + (beam*nchans + c) * dst_row_bytes, sample 0 at bit
 * 0). blockIdx.z selects the beam.
 *
 * A block handles a 32-channel x (32 * kPer)-sample tile through shared
 * memory, so both the reads (consecutive channels of one sample) and the
 * writes (consecutive bytes of one channel row) are coalesced.
 */
template <unsigned NBITS>
__global__ void ddmt_transpose_kernel(const uint8_t* __restrict__ src,
                                      SizeType samp_bytes,
                                      SizeType src_beam_stride,
                                      int nsamps,
                                      int nchans,
                                      SizeType nbeams,
                                      uint8_t* __restrict__ dst,
                                      SizeType dst_row_bytes) {
    constexpr int kPer = NBITS < 8 ? static_cast<int>(8 / NBITS) : 1;
    constexpr int kTS  = 32 * kPer; // samples per tile
    using TileElem     = std::conditional_t<(NBITS <= 8), uint8_t, uint16_t>;
    __shared__ TileElem tile[32][kTS + 1];
    const int s0             = static_cast<int>(blockIdx.x) * kTS;
    const int tx             = static_cast<int>(threadIdx.x);
    const int ty             = static_cast<int>(threadIdx.y); // 0..7
    const int n_ctiles       = (nchans + 31) / 32;
    constexpr int kSampBytes = NBITS >= 8 ? static_cast<int>(NBITS / 8) : 1;
    constexpr int kUnits     = 32 * kSampBytes; // dst bytes per tile row

    for (SizeType beam = static_cast<SizeType>(blockIdx.z); beam < nbeams;
         beam += static_cast<SizeType>(gridDim.z)) {
        const uint8_t* src_b = src + (beam * src_beam_stride);
        for (int ct = static_cast<int>(blockIdx.y); ct < n_ctiles;
             ct += static_cast<int>(gridDim.y)) {
            const int c0 = ct * 32;
            for (int s = ty; s < kTS; s += 8) {
                const int gs = s0 + s;
                const int gc = c0 + tx;
                uint32_t v   = 0;
                if (gs < nsamps && gc < nchans) {
                    v = bit_pack_utils::read_packed_sample<NBITS>(
                        src_b + (static_cast<SizeType>(gs) * samp_bytes),
                        static_cast<SizeType>(gc));
                }
                tile[tx][s] = static_cast<TileElem>(v);
            }
            __syncthreads();
            for (int c = ty; c < 32; c += 8) {
                const int gc = c0 + c;
                if (gc >= nchans) {
                    continue;
                }
                uint8_t* drow = dst + ((beam * static_cast<SizeType>(nchans)) +
                                       static_cast<SizeType>(gc)) *
                                          dst_row_bytes;
                for (int u = tx; u < kUnits; u += 32) {
                    if constexpr (NBITS == 16) {
                        const int s = u / 2;
                        if (s0 + s < nsamps) {
                            drow[(static_cast<SizeType>(s0) * 2) + u] =
                                static_cast<uint8_t>(tile[c][s] >>
                                                     (8 * (u & 1)));
                        }
                    } else if constexpr (NBITS == 8) {
                        if (s0 + u < nsamps) {
                            drow[s0 + u] = tile[c][u];
                        }
                    } else {
                        const int first = u * kPer;
                        if (s0 + first < nsamps) {
                            uint32_t byte = 0;
                            for (int i = 0; i < kPer; ++i) {
                                if (s0 + first + i < nsamps) {
                                    byte |= static_cast<uint32_t>(
                                                tile[c][first + i])
                                            << (i * NBITS);
                                }
                            }
                            drow[(s0 / kPer) + u] = static_cast<uint8_t>(byte);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

} // namespace dmt::algorithms::ddmt_gpu
