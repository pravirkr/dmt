#pragma once

/**
 * @file time_major_transpose.hpp
 * @brief Cache-blocked CPU time-major -> channel-major transpose/unpackers.
 *
 * Uses L1-resident 64x64 tiles (both edges multiples of 8, hence byte-aligned
 * for every packed width NBITS in {1, 2, 4, 8, 16}) so:
 *  - power-of-two channel strides (e.g. 4096 B at 8-bit) never thrash L1/L2
 *    cache sets;
 *  - OpenMP parallelizes across disjoint channel-tile rows (zero RMW, zero
 *    false sharing, no full-buffer zero-fill required);
 *  - whole output bytes are written directly for packed sinks, and contiguous
 *    64-sample float stripes for float sinks.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"

namespace dmt::bit_pack_utils {

namespace detail {

constexpr SizeType kTmTileT = 64;
constexpr SizeType kTmTileC = 64;

template <unsigned NBITS>
inline void unpack_aligned_tile_row_u8(const uint8_t* src_row_c0,
                                       SizeType nc,
                                       uint8_t* dst) noexcept {
    if constexpr (NBITS == 8) {
        std::memcpy(dst, src_row_c0, nc);
    } else if constexpr (NBITS == 4) {
        const SizeType full_bytes = nc / 2;
        for (SizeType i = 0; i < full_bytes; ++i) {
            const uint8_t b  = src_row_c0[i];
            dst[2 * i]       = b & 0x0FU;
            dst[(2 * i) + 1] = b >> 4U;
        }
        if ((nc & 1U) != 0U) {
            dst[nc - 1] = src_row_c0[full_bytes] & 0x0FU;
        }
    } else if constexpr (NBITS == 2) {
        const SizeType full_bytes = nc / 4;
        for (SizeType i = 0; i < full_bytes; ++i) {
            const uint8_t b  = src_row_c0[i];
            dst[4 * i]       = b & 0x03U;
            dst[(4 * i) + 1] = (b >> 2U) & 0x03U;
            dst[(4 * i) + 2] = (b >> 4U) & 0x03U;
            dst[(4 * i) + 3] = (b >> 6U) & 0x03U;
        }
        const SizeType rem = nc & 3U;
        if (rem != 0U) {
            const uint8_t b = src_row_c0[full_bytes];
            for (SizeType r = 0; r < rem; ++r) {
                dst[(4 * full_bytes) + r] =
                    static_cast<uint8_t>((b >> (2U * r)) & 0x03U);
            }
        }
    } else if constexpr (NBITS == 1) {
        const SizeType full_bytes = nc / 8;
        for (SizeType i = 0; i < full_bytes; ++i) {
            const uint8_t b = src_row_c0[i];
            for (SizeType r = 0; r < 8; ++r) {
                dst[(8 * i) + r] = static_cast<uint8_t>((b >> r) & 0x01U);
            }
        }
        const SizeType rem = nc & 7U;
        if (rem != 0U) {
            const uint8_t b = src_row_c0[full_bytes];
            for (SizeType r = 0; r < rem; ++r) {
                dst[(8 * full_bytes) + r] =
                    static_cast<uint8_t>((b >> r) & 0x01U);
            }
        }
    }
}

template <unsigned NBITS>
inline void pack_aligned_tile_row_u8(const uint8_t* src,
                                     SizeType nt,
                                     uint8_t* dst_s0) noexcept {
    if constexpr (NBITS == 8) {
        std::memcpy(dst_s0, src, nt);
    } else if constexpr (NBITS == 4) {
        const SizeType full_bytes = nt / 2;
        for (SizeType i = 0; i < full_bytes; ++i) {
            dst_s0[i] =
                static_cast<uint8_t>(src[2 * i] | (src[(2 * i) + 1] << 4U));
        }
        if ((nt & 1U) != 0U) {
            dst_s0[full_bytes] = src[nt - 1] & 0x0FU;
        }
    } else if constexpr (NBITS == 2) {
        const SizeType full_bytes = nt / 4;
        for (SizeType i = 0; i < full_bytes; ++i) {
            dst_s0[i] = static_cast<uint8_t>(
                src[4 * i] | (src[(4 * i) + 1] << 2U) |
                (src[(4 * i) + 2] << 4U) | (src[(4 * i) + 3] << 6U));
        }
        const SizeType rem = nt & 3U;
        if (rem != 0U) {
            uint8_t b = 0;
            for (SizeType r = 0; r < rem; ++r) {
                b = static_cast<uint8_t>(
                    b | (src[(4 * full_bytes) + r] << (2U * r)));
            }
            dst_s0[full_bytes] = b;
        }
    } else if constexpr (NBITS == 1) {
        const SizeType full_bytes = nt / 8;
        for (SizeType i = 0; i < full_bytes; ++i) {
            const uint8_t* p = src + (8 * i);
            dst_s0[i]        = static_cast<uint8_t>(
                p[0] | (p[1] << 1U) | (p[2] << 2U) | (p[3] << 3U) |
                (p[4] << 4U) | (p[5] << 5U) | (p[6] << 6U) | (p[7] << 7U));
        }
        const SizeType rem = nt & 7U;
        if (rem != 0U) {
            uint8_t b = 0;
            for (SizeType r = 0; r < rem; ++r) {
                b = static_cast<uint8_t>(b | (src[(8 * full_bytes) + r] << r));
            }
            dst_s0[full_bytes] = b;
        }
    }
}

inline void transpose_64x64_u8(const uint8_t (&in)[kTmTileT][kTmTileC],
                               uint8_t (&out)[kTmTileC][kTmTileT],
                               SizeType nt,
                               SizeType nc) noexcept {
    constexpr SizeType kB = 8;
    for (SizeType c0 = 0; c0 < nc; c0 += kB) {
        const SizeType c1 = std::min(c0 + kB, nc);
        for (SizeType t0 = 0; t0 < nt; t0 += kB) {
            const SizeType t1 = std::min(t0 + kB, nt);
            for (SizeType c = c0; c < c1; ++c) {
                for (SizeType t = t0; t < t1; ++t) {
                    out[c][t] = in[t][c];
                }
            }
        }
    }
}

inline void transpose_64x64_u16(const uint16_t (&in)[kTmTileT][kTmTileC],
                                uint16_t (&out)[kTmTileC][kTmTileT],
                                SizeType nt,
                                SizeType nc) noexcept {
    constexpr SizeType kB = 8;
    for (SizeType c0 = 0; c0 < nc; c0 += kB) {
        const SizeType c1 = std::min(c0 + kB, nc);
        for (SizeType t0 = 0; t0 < nt; t0 += kB) {
            const SizeType t1 = std::min(t0 + kB, nt);
            for (SizeType c = c0; c < c1; ++c) {
                for (SizeType t = t0; t < t1; ++t) {
                    out[c][t] = in[t][c];
                }
            }
        }
    }
}

} // namespace detail

/**
 * @brief Cache-blocked transpose from time-major packed `(nbeams, nsamps,
 *        samp_bytes)` to channel-major packed `(nbeams, nchans, row_bytes)`.
 */
template <unsigned NBITS>
inline void transpose_time_major_packed(const uint8_t* src,
                                        SizeType nbeams,
                                        SizeType nchans,
                                        SizeType nsamps,
                                        SizeType samp_bytes,
                                        uint8_t* dst,
                                        SizeType row_bytes,
                                        int nthreads) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "transpose_time_major_packed: invalid NBITS");
    if (nbeams == 0 || nchans == 0 || nsamps == 0) {
        return;
    }
    constexpr SizeType kT  = detail::kTmTileT;
    constexpr SizeType kC  = detail::kTmTileC;
    const SizeType c_tiles = (nchans + kC - 1) / kC;
    const auto total_tasks = static_cast<std::int64_t>(nbeams * c_tiles);

#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && total_tasks > 1)
    {
        alignas(64) uint8_t in8[kT][kC];
        alignas(64) uint8_t out8[kC][kT];
        alignas(64) uint16_t in16[kT][kC];
        alignas(64) uint16_t out16[kC][kT];

#pragma omp for schedule(static)
        for (std::int64_t task = 0; task < total_tasks; ++task) {
            const auto b  = static_cast<SizeType>(task) / c_tiles;
            const auto c0 = (static_cast<SizeType>(task) % c_tiles) * kC;
            const auto nc = std::min(kC, nchans - c0);
            const SizeType src_c0_bytes = (c0 * NBITS) / 8;
            const uint8_t* src_b =
                src + (b * nsamps * samp_bytes) + src_c0_bytes;
            uint8_t* dst_b = dst + ((b * nchans) + c0) * row_bytes;

            for (SizeType s0 = 0; s0 < nsamps; s0 += kT) {
                const SizeType nt           = std::min(kT, nsamps - s0);
                const SizeType dst_s0_bytes = (s0 * NBITS) / 8;
                if constexpr (NBITS == 16) {
                    for (SizeType t = 0; t < nt; ++t) {
                        std::memcpy(in16[t], src_b + ((s0 + t) * samp_bytes),
                                    nc * sizeof(uint16_t));
                    }
                    detail::transpose_64x64_u16(in16, out16, nt, nc);
                    for (SizeType c = 0; c < nc; ++c) {
                        std::memcpy(dst_b + (c * row_bytes) + dst_s0_bytes,
                                    out16[c], nt * sizeof(uint16_t));
                    }
                } else {
                    for (SizeType t = 0; t < nt; ++t) {
                        detail::unpack_aligned_tile_row_u8<NBITS>(
                            src_b + ((s0 + t) * samp_bytes), nc, in8[t]);
                    }
                    detail::transpose_64x64_u8(in8, out8, nt, nc);
                    for (SizeType c = 0; c < nc; ++c) {
                        detail::pack_aligned_tile_row_u8<NBITS>(
                            out8[c], nt,
                            dst_b + (c * row_bytes) + dst_s0_bytes);
                    }
                }
            }
        }
    }
}

/**
 * @brief Cache-blocked unpack+transpose from time-major packed `(nbeams,
 *        nsamps, samp_bytes)` to channel-major float32 `(nbeams, nchans,
 *        nsamps)`.
 */
template <unsigned NBITS>
inline void transpose_time_major_to_float(const uint8_t* src,
                                          SizeType nbeams,
                                          SizeType nchans,
                                          SizeType nsamps,
                                          SizeType samp_bytes,
                                          float* dst,
                                          int nthreads) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "transpose_time_major_to_float: invalid NBITS");
    if (nbeams == 0 || nchans == 0 || nsamps == 0) {
        return;
    }
    constexpr SizeType kT  = detail::kTmTileT;
    constexpr SizeType kC  = detail::kTmTileC;
    const SizeType c_tiles = (nchans + kC - 1) / kC;
    const auto total_tasks = static_cast<std::int64_t>(nbeams * c_tiles);

#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && total_tasks > 1)
    {
        alignas(64) uint8_t in8[kT][kC];
        alignas(64) uint8_t out8[kC][kT];
        alignas(64) uint16_t in16[kT][kC];
        alignas(64) uint16_t out16[kC][kT];

#pragma omp for schedule(static)
        for (std::int64_t task = 0; task < total_tasks; ++task) {
            const auto b  = static_cast<SizeType>(task) / c_tiles;
            const auto c0 = (static_cast<SizeType>(task) % c_tiles) * kC;
            const auto nc = std::min(kC, nchans - c0);
            const SizeType src_c0_bytes = (c0 * NBITS) / 8;
            const uint8_t* src_b =
                src + (b * nsamps * samp_bytes) + src_c0_bytes;
            float* dst_b = dst + ((b * nchans) + c0) * nsamps;

            for (SizeType s0 = 0; s0 < nsamps; s0 += kT) {
                const SizeType nt = std::min(kT, nsamps - s0);
                if constexpr (NBITS == 16) {
                    for (SizeType t = 0; t < nt; ++t) {
                        std::memcpy(in16[t], src_b + ((s0 + t) * samp_bytes),
                                    nc * sizeof(uint16_t));
                    }
                    detail::transpose_64x64_u16(in16, out16, nt, nc);
                    for (SizeType c = 0; c < nc; ++c) {
                        float* row = dst_b + (c * nsamps) + s0;
                        for (SizeType t = 0; t < nt; ++t) {
                            row[t] = static_cast<float>(out16[c][t]);
                        }
                    }
                } else {
                    for (SizeType t = 0; t < nt; ++t) {
                        detail::unpack_aligned_tile_row_u8<NBITS>(
                            src_b + ((s0 + t) * samp_bytes), nc, in8[t]);
                    }
                    detail::transpose_64x64_u8(in8, out8, nt, nc);
                    for (SizeType c = 0; c < nc; ++c) {
                        float* row = dst_b + (c * nsamps) + s0;
                        for (SizeType t = 0; t < nt; ++t) {
                            row[t] = static_cast<float>(out8[c][t]);
                        }
                    }
                }
            }
        }
    }
}

inline void transpose_time_major_to_float(const uint8_t* src,
                                          SizeType nbits,
                                          SizeType nbeams,
                                          SizeType nchans,
                                          SizeType nsamps,
                                          SizeType samp_bytes,
                                          float* dst,
                                          int nthreads) noexcept {
    switch (nbits) {
    case 1:
        transpose_time_major_to_float<1>(src, nbeams, nchans, nsamps,
                                         samp_bytes, dst, nthreads);
        break;
    case 2:
        transpose_time_major_to_float<2>(src, nbeams, nchans, nsamps,
                                         samp_bytes, dst, nthreads);
        break;
    case 4:
        transpose_time_major_to_float<4>(src, nbeams, nchans, nsamps,
                                         samp_bytes, dst, nthreads);
        break;
    case 8:
        transpose_time_major_to_float<8>(src, nbeams, nchans, nsamps,
                                         samp_bytes, dst, nthreads);
        break;
    case 16:
        transpose_time_major_to_float<16>(src, nbeams, nchans, nsamps,
                                          samp_bytes, dst, nthreads);
        break;
    default:
        break;
    }
}

} // namespace dmt::bit_pack_utils
