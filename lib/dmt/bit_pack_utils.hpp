#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#if !defined(__CUDACC__) && !defined(__HIP__) &&                               \
    (defined(__AVX512BW__) || defined(__AVX2__))
#include <immintrin.h>
#endif

#include "dmt/common/types.hpp"

#include "dmt/device_macros.hpp"

namespace dmt::bit_pack_utils {

namespace detail {

/// Compile-time widths supported by the packed-sample helpers.
constexpr bool is_packed_nbits(unsigned nbits) noexcept {
    return nbits == 1 || nbits == 2 || nbits == 4 || nbits == 8 || nbits == 16;
}

/** @brief One LUT row: unpacked lanes for a single packed byte (LSB-first). */
template <unsigned NBITS> struct UnpackLane {
    static constexpr unsigned kPerByte = 8U / NBITS;
    std::array<uint8_t, kPerByte> v;
};

/**
 * @brief 256-entry unpack LUT for sub-byte @c NBITS.
 *
 * The table blob is cache-line aligned.
 */
template <unsigned NBITS> struct UnpackTable {
    static_assert(NBITS == 1 || NBITS == 2 || NBITS == 4);

    static constexpr unsigned kPerByte = 8U / NBITS;
    static constexpr unsigned kMask    = (1U << NBITS) - 1U;

    struct alignas(64) Table {
        std::array<UnpackLane<NBITS>, 256> rows{};
    };

    static constexpr Table kTable = []() constexpr {
        Table t{};
        for (uint32_t byte = 0; byte < 256; ++byte) {
            for (uint32_t lane = 0; lane < kPerByte; ++lane) {
                t.rows[byte].v[lane] =
                    static_cast<uint8_t>((byte >> (lane * NBITS)) & kMask);
            }
        }
        return t;
    }();
};

} // namespace detail

/**
 * @brief Read one @c NBITS-wide unsigned sample from a packed channel row.
 * @param row Base of the row (@c packed_row_bytes(nsamps, NBITS) bytes).
 * @param sample_idx Sample index along time (0 .. nsamps-1).
 */
template <unsigned NBITS>
DMT_HD inline uint32_t read_packed_sample(const uint8_t* row,
                                          SizeType sample_idx) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "read_packed_sample: NBITS must be 1, 2, 4, 8, or 16");
    if constexpr (NBITS == 16) {
        // Byte loads: a uint16_t load faults on the GPU when the row is not
        // 2-byte aligned (time-major samples are only byte-aligned).
        const SizeType byte = sample_idx * 2;
        return static_cast<uint32_t>(row[byte]) |
               (static_cast<uint32_t>(row[byte + 1]) << 8);
    } else if constexpr (NBITS == 8) {
        return row[sample_idx];
    } else {
        constexpr unsigned kPerByte = 8U / NBITS;
        constexpr uint32_t kMask    = (1U << NBITS) - 1U;
        const auto byte_idx = sample_idx / static_cast<SizeType>(kPerByte);
        const auto sub_idx  = sample_idx % static_cast<SizeType>(kPerByte);
        return (static_cast<uint32_t>(row[byte_idx]) >>
                (static_cast<unsigned>(sub_idx) * NBITS)) &
               kMask;
    }
}

/**
 * @brief Write one @c NBITS-wide sample into a packed channel row.
 * @param val Sample value; only the low @c NBITS bits are stored.
 */
template <unsigned NBITS>
DMT_HD inline void
write_packed_sample(uint8_t* row, SizeType sample_idx, uint32_t val) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "write_packed_sample: NBITS must be 1, 2, 4, 8, or 16");
    if constexpr (NBITS == 16) {
        const SizeType byte = sample_idx * 2;
        row[byte]           = static_cast<uint8_t>(val & 0xFFU);
        row[byte + 1]       = static_cast<uint8_t>((val >> 8) & 0xFFU);
    } else if constexpr (NBITS == 8) {
        row[sample_idx] = static_cast<uint8_t>(val);
    } else {
        constexpr unsigned kPerByte = 8U / NBITS;
        constexpr uint32_t kMask    = (1U << NBITS) - 1U;
        const auto byte_idx = sample_idx / static_cast<SizeType>(kPerByte);
        const auto sub_idx  = sample_idx % static_cast<SizeType>(kPerByte);
        const auto shift    = static_cast<unsigned>(sub_idx) * NBITS;
        row[byte_idx]       = static_cast<uint8_t>(
            (row[byte_idx] & ~(kMask << shift)) | ((val & kMask) << shift));
    }
}

/**
 * @brief Copy @p count packed samples from @p src to @p dst at given offsets.
 *
 * For sub-byte widths, uses a byte @c memcpy when both offsets and @p count are
 * aligned to whole bytes; otherwise falls back to per-sample read/write.
 */
template <unsigned NBITS>
inline void copy_packed_samples(const uint8_t* src,
                                SizeType src_offset,
                                uint8_t* dst,
                                SizeType dst_offset,
                                SizeType count) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "copy_packed_samples: NBITS must be 1, 2, 4, 8, or 16");
    if (count == 0) {
        return;
    }
    if constexpr (NBITS == 8) {
        std::copy_n(src + src_offset, count, dst + dst_offset);
    } else if constexpr (NBITS == 16) {
        std::copy_n(src + (src_offset * 2), count * 2, dst + (dst_offset * 2));
    } else {
        constexpr SizeType kPerByte = 8 / NBITS;
        if ((src_offset % kPerByte == 0) && (dst_offset % kPerByte == 0) &&
            (count % kPerByte == 0)) {
            std::copy_n(src + (src_offset / kPerByte), count / kPerByte,
                        dst + (dst_offset / kPerByte));
        } else {
            for (SizeType s = 0; s < count; ++s) {
                const auto val = read_packed_sample<NBITS>(src, src_offset + s);
                write_packed_sample<NBITS>(dst, dst_offset + s, val);
            }
        }
    }
}

/** @brief Byte length of one channel row holding @p nsamps samples at @p nbits.
 */
constexpr SizeType packed_row_bytes(SizeType nsamps, SizeType nbits) noexcept {
    if (nbits < 8) {
        return ((nsamps * nbits) + 7) / 8;
    }
    return nsamps * (nbits / 8);
}

/** @brief Largest unsigned value storable in @p nbits (@c (1&lt;&lt;nbits)-1).
 */
constexpr uint32_t max_sample_value(SizeType nbits) noexcept {
    return (1U << nbits) - 1U;
}

/** @brief True when @p nbits is one of the packed integer widths (1, 2, 4, 8,
 * 16). */
constexpr bool is_packed_width(SizeType nbits) noexcept {
    return nbits == 1 || nbits == 2 || nbits == 4 || nbits == 8 || nbits == 16;
}

/** @brief Byte length of one channel row holding @p nsamps samples (float when
 * 32). */
constexpr SizeType row_bytes_for(SizeType nsamps, SizeType nbits) noexcept {
    return nbits == 32 ? nsamps * sizeof(float)
                       : packed_row_bytes(nsamps, nbits);
}

/** @brief Calls `f.template operator()<NBITS>()` for runtime width 1, 2, 4, 8,
 * 16, or 32. */
template <typename F>
inline void dispatch_nbits(SizeType nbits, F&& f, const char* caller = "dmt") {
    switch (nbits) {
    case 1:
        f.template operator()<1>();
        break;
    case 2:
        f.template operator()<2>();
        break;
    case 4:
        f.template operator()<4>();
        break;
    case 8:
        f.template operator()<8>();
        break;
    case 16:
        f.template operator()<16>();
        break;
    case 32:
        f.template operator()<32>();
        break;
    default:
        throw std::invalid_argument(
            std::string(caller) +
            ": unsupported nbits=" + std::to_string(nbits));
    }
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
namespace detail {

template <unsigned NBITS>
DMT_H inline void unpack_bytes_u8(const uint8_t* __restrict__ in,
                                  SizeType nbytes,
                                  uint8_t* __restrict__ out) noexcept {
    static_assert(NBITS == 1 || NBITS == 2 || NBITS == 4);
    [[maybe_unused]] constexpr SizeType kPer = 8 / NBITS;
    SizeType b                               = 0;
#if !defined(__CUDACC__) && !defined(__HIP__) && defined(__AVX512BW__)
    if constexpr (NBITS == 4) {
        const __m512i lo = _mm512_set1_epi16(0x000F);
        const __m512i hi = _mm512_set1_epi16(0x00F0);
        for (; b + 32 <= nbytes; b += 32) {
            const __m512i x = _mm512_cvtepu8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + b)));
            const __m512i w =
                _mm512_or_si512(_mm512_and_si512(x, lo),
                                _mm512_slli_epi16(_mm512_and_si512(x, hi), 4));
            _mm512_storeu_si512(out + (b * kPer), w);
        }
    } else if constexpr (NBITS == 2) {
        const __m512i m0 = _mm512_set1_epi32(0x03);
        const __m512i m1 = _mm512_set1_epi32(0x0C);
        const __m512i m2 = _mm512_set1_epi32(0x30);
        const __m512i m3 = _mm512_set1_epi32(0xC0);
        for (; b + 16 <= nbytes; b += 16) {
            const __m512i x = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + b)));
            __m512i w =
                _mm512_or_si512(_mm512_and_si512(x, m0),
                                _mm512_slli_epi32(_mm512_and_si512(x, m1), 6));
            w = _mm512_or_si512(w,
                                _mm512_slli_epi32(_mm512_and_si512(x, m2), 12));
            w = _mm512_or_si512(w,
                                _mm512_slli_epi32(_mm512_and_si512(x, m3), 18));
            _mm512_storeu_si512(out + (b * kPer), w);
        }
    } else {
        const __m512i one = _mm512_set1_epi8(1);
        for (; b + 8 <= nbytes; b += 8) {
            uint64_t m = 0;
            std::memcpy(&m, in + b, sizeof(m));
            _mm512_storeu_si512(out + (b * kPer),
                                _mm512_maskz_mov_epi8(m, one));
        }
    }
#elif !defined(__CUDACC__) && !defined(__HIP__) && defined(__AVX2__)
    if constexpr (NBITS == 4) {
        const __m256i lo = _mm256_set1_epi16(0x000F);
        const __m256i hi = _mm256_set1_epi16(0x00F0);
        for (; b + 16 <= nbytes; b += 16) {
            const __m256i x = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + b)));
            const __m256i w =
                _mm256_or_si256(_mm256_and_si256(x, lo),
                                _mm256_slli_epi16(_mm256_and_si256(x, hi), 4));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (b * kPer)),
                                w);
        }
    } else if constexpr (NBITS == 2) {
        const __m256i m0 = _mm256_set1_epi32(0x03);
        const __m256i m1 = _mm256_set1_epi32(0x0C);
        const __m256i m2 = _mm256_set1_epi32(0x30);
        const __m256i m3 = _mm256_set1_epi32(0xC0);
        for (; b + 8 <= nbytes; b += 8) {
            const __m256i x = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + b)));
            __m256i w =
                _mm256_or_si256(_mm256_and_si256(x, m0),
                                _mm256_slli_epi32(_mm256_and_si256(x, m1), 6));
            w = _mm256_or_si256(w,
                                _mm256_slli_epi32(_mm256_and_si256(x, m2), 12));
            w = _mm256_or_si256(w,
                                _mm256_slli_epi32(_mm256_and_si256(x, m3), 18));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (b * kPer)),
                                w);
        }
    }
#endif
    // Portable 64-bit SWAR fallback (covers AVX2 1-bit, ARM NEON, scalar,
    // tails).
    if constexpr (NBITS == 4) {
        for (; b < nbytes; ++b) {
            const uint8_t v  = in[b];
            out[(b * 2) + 0] = static_cast<uint8_t>(v & 0x0FU);
            out[(b * 2) + 1] = static_cast<uint8_t>(v >> 4U);
        }
    } else if constexpr (NBITS == 2) {
        for (; b < nbytes; ++b) {
            const uint32_t v = in[b];
            const uint32_t u = (v & 0x03U) | ((v & 0x0CU) << 6U) |
                               ((v & 0x30U) << 12U) | ((v & 0xC0U) << 18U);
            std::memcpy(out + (b * 4), &u, sizeof(u));
        }
    } else {
        for (; b < nbytes; ++b) {
            const uint64_t x =
                (static_cast<uint64_t>(in[b]) * 0x0101010101010101ULL) &
                0x8040201008040201ULL;
            const uint64_t u =
                ((x + 0x7F7F7F7F7F7F7F7FULL) >> 7U) & 0x0101010101010101ULL;
            std::memcpy(out + (b * 8), &u, sizeof(u));
        }
    }
}

template <unsigned NBITS, typename T>
DMT_H void unpack_row_subbyte(const uint8_t* __restrict__ row,
                              SizeType nsamps,
                              T* __restrict__ out) noexcept {
    constexpr SizeType kPerByte = 8 / NBITS;
    const SizeType nfull        = nsamps / kPerByte;
    const SizeType tail_start   = nfull * kPerByte;

    if constexpr (std::is_same_v<T, uint8_t>) {
        unpack_bytes_u8<NBITS>(row, nfull, out);
    } else {
        constexpr SizeType kStripBytes = 64 / kPerByte;
        alignas(64) uint8_t tmp[64];
        SizeType b = 0;
        for (; b + kStripBytes <= nfull; b += kStripBytes) {
            unpack_bytes_u8<NBITS>(row + b, kStripBytes, tmp);
            T* dst = out + (b * kPerByte);
#if defined(_OPENMP) && !defined(__CUDACC__) && !defined(__HIP__)
#pragma omp simd
#endif
            for (SizeType k = 0; k < 64; ++k) {
                dst[k] = static_cast<T>(tmp[k]);
            }
        }
        if (b < nfull) {
            const SizeType rem_bytes =
                (nfull - b) < kStripBytes ? (nfull - b) : (kStripBytes - 1);
            const SizeType rem_samps = rem_bytes * kPerByte;
            unpack_bytes_u8<NBITS>(row + b, rem_bytes, tmp);
            T* dst = out + (b * kPerByte);
#if defined(_OPENMP) && !defined(__CUDACC__) && !defined(__HIP__)
#pragma omp simd
#endif
            for (SizeType k = 0; k < rem_samps; ++k) {
                dst[k] = static_cast<T>(tmp[k]);
            }
        }
    }
    for (SizeType i = tail_start; i < nsamps; ++i) {
        out[i] = static_cast<T>(read_packed_sample<NBITS>(row, i));
    }
}

} // namespace detail

/**
 * @brief Unpack the first @p nsamps samples of a packed row into @p out.
 *
 * Serial host implementation: FDMT level-0 already parallelizes over subbands
 * (@c omp for), so each thread unpacks its own row without nested parallelism.
 */
template <unsigned NBITS, typename T>
DMT_H inline void unpack_row(const uint8_t* __restrict__ row,
                             SizeType nsamps,
                             T* __restrict__ out) noexcept {
    static_assert(detail::is_packed_nbits(NBITS),
                  "unpack_row: NBITS must be 1, 2, 4, 8, or 16");
    // NOLINTNEXTLINE(bugprone-branch-clone): if-constexpr discards two branches
    if constexpr (NBITS == 8) {
#if defined(_OPENMP) && !defined(__CUDACC__) && !defined(__HIP__)
#pragma omp simd
#endif
        for (SizeType i = 0; i < nsamps; ++i) {
            out[i] = static_cast<T>(row[i]);
        }
    } else if constexpr (NBITS == 16) {
#if defined(_OPENMP) && !defined(__CUDACC__) && !defined(__HIP__)
#pragma omp simd
#endif
        for (SizeType i = 0; i < nsamps; ++i) {
            uint16_t word = 0;
            std::memcpy(&word, row + (i * 2), sizeof(word));
            out[i] = static_cast<T>(word);
        }
    } else {
        detail::unpack_row_subbyte<NBITS, T>(row, nsamps, out);
    }
}

/** @brief Runtime @p nbits dispatch for unpack_row (caller validates @p nbits).
 */
template <typename T>
DMT_H inline void unpack_row(const uint8_t* __restrict__ row,
                             SizeType nbits,
                             SizeType nsamps,
                             T* __restrict__ out) noexcept {
    switch (nbits) {
    case 1:
        unpack_row<1>(row, nsamps, out);
        break;
    case 2:
        unpack_row<2>(row, nsamps, out);
        break;
    case 4:
        unpack_row<4>(row, nsamps, out);
        break;
    case 8:
        unpack_row<8>(row, nsamps, out);
        break;
    case 16:
        unpack_row<16>(row, nsamps, out);
        break;
    default:
        std::abort();
    }
}

#endif // host only

} // namespace dmt::bit_pack_utils
