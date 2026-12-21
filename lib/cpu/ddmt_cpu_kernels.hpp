#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__AVX512F__) || defined(__AVX2__)
#include "dmt/x86_intrinsics.hpp"
#endif

/**
 * @file ddmt_cpu_kernels.hpp
 * @brief Delayed-sum kernels of the DDMT CPU engine.
 *
 * One kernel family, `dst[s] = (ACC ? dst[s] : 0) + p_0[s] + ... +
 * p_{K-1}[s]` for s in [0, n), K in 1..16, over float, uint16_t or uint32_t
 * lanes. Explicit AVX-512 (float, uint32_t; uint16_t needs AVX-512BW) and AVX2
 * paths are chosen at compile time, with an `omp simd` fallback.
 *
 * unpack_bytes_u16() widens whole bytes of 1/2/4-bit samples (LSB first) to
 * uint16_t lanes for the staged windows.
 *
 * Every buffer the engine passes has at least kPad elements of readable (and,
 * for @p dst, writable) slack past @p n: the vector paths round n up to whole
 * vectors instead of handling a tail. Lanes past n hold unspecified values.
 */

namespace dmt::algorithms::ddmt_cpu {

/// Slack (elements) the caller guarantees past n on every buffer.
inline constexpr int kPad = 64;

namespace detail {

#if defined(__AVX512F__)
template <typename T> struct Vec;
template <> struct Vec<float> {
    using R                  = __m512;
    static constexpr int kLn = 16;
    static R zero() { return _mm512_setzero_ps(); }
    static R load(const float* p) { return _mm512_loadu_ps(p); }
    static void store(float* p, R v) { _mm512_storeu_ps(p, v); }
    static R add(R a, R b) { return _mm512_add_ps(a, b); }
};
template <> struct Vec<uint32_t> {
    using R                  = __m512i;
    static constexpr int kLn = 16;
    static R zero() { return _mm512_setzero_si512(); }
    static R load(const uint32_t* p) { return _mm512_loadu_si512(p); }
    static void store(uint32_t* p, R v) { _mm512_storeu_si512(p, v); }
    static R add(R a, R b) { return _mm512_add_epi32(a, b); }
};
#if defined(__AVX512BW__)
template <> struct Vec<uint16_t> {
    using R                  = __m512i;
    static constexpr int kLn = 32;
    static R zero() { return _mm512_setzero_si512(); }
    static R load(const uint16_t* p) { return _mm512_loadu_si512(p); }
    static void store(uint16_t* p, R v) { _mm512_storeu_si512(p, v); }
    static R add(R a, R b) { return _mm512_add_epi16(a, b); }
};
template <> struct Vec<uint8_t> {
    using R                  = __m512i;
    static constexpr int kLn = 64;
    static R zero() { return _mm512_setzero_si512(); }
    static R load(const uint8_t* p) { return _mm512_loadu_si512(p); }
    static void store(uint8_t* p, R v) { _mm512_storeu_si512(p, v); }
    static R add(R a, R b) { return _mm512_add_epi8(a, b); }
};
#endif
#elif defined(__AVX2__)
template <typename T> struct Vec;
template <> struct Vec<float> {
    using R                  = __m256;
    static constexpr int kLn = 8;
    static R zero() { return _mm256_setzero_ps(); }
    static R load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, R v) { _mm256_storeu_ps(p, v); }
    static R add(R a, R b) { return _mm256_add_ps(a, b); }
};
template <> struct Vec<uint32_t> {
    using R                  = __m256i;
    static constexpr int kLn = 8;
    static R zero() { return _mm256_setzero_si256(); }
    static R load(const uint32_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store(uint32_t* p, R v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    }
    static R add(R a, R b) { return _mm256_add_epi32(a, b); }
};
template <> struct Vec<uint16_t> {
    using R                  = __m256i;
    static constexpr int kLn = 16;
    static R zero() { return _mm256_setzero_si256(); }
    static R load(const uint16_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store(uint16_t* p, R v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    }
    static R add(R a, R b) { return _mm256_add_epi16(a, b); }
};
template <> struct Vec<uint8_t> {
    using R                  = __m256i;
    static constexpr int kLn = 32;
    static R zero() { return _mm256_setzero_si256(); }
    static R load(const uint8_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store(uint8_t* p, R v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    }
    static R add(R a, R b) { return _mm256_add_epi8(a, b); }
};
#endif

template <typename T, typename = void> struct HasVec : std::false_type {};
#if defined(__AVX512F__) || defined(__AVX2__)
template <typename T>
struct HasVec<T, std::void_t<decltype(Vec<T>::kLn)>> : std::true_type {};
#endif

template <typename T, int K, bool ACC>
inline void sum_k(T* __restrict__ dst, const T* const* p, int n) {
#if defined(__AVX512F__) || defined(__AVX2__)
    if constexpr (HasVec<T>::value) {
        using V           = Vec<T>;
        constexpr int kLn = V::kLn;
        const T* __restrict__ q[K];
        for (int k = 0; k < K; ++k) {
            q[k] = p[k];
        }
        for (int s = 0; s < n; s += kLn) {
            typename V::R x0 = V::load(q[0] + s);
            typename V::R x1 = K > 1 ? V::load(q[1] + s) : V::zero();
#pragma GCC unroll 16
            for (int k = 2; k < K; ++k) {
                if (k % 2 == 0) {
                    x0 = V::add(x0, V::load(q[k] + s));
                } else {
                    x1 = V::add(x1, V::load(q[k] + s));
                }
            }
            if constexpr (K > 1) {
                x0 = V::add(x0, x1);
            }
            if constexpr (ACC) {
                x0 = V::add(V::load(dst + s), x0);
            }
            V::store(dst + s, x0);
        }
        return;
    }
#endif
    const T* __restrict__ q[K];
    for (int k = 0; k < K; ++k) {
        q[k] = p[k];
    }
#pragma omp simd
    for (int s = 0; s < n; ++s) {
        T v = ACC ? dst[s] : T{0};
        for (int k = 0; k < K; ++k) {
            v = static_cast<T>(v + q[k][s]);
        }
        dst[s] = v;
    }
}

/// Jump table over K = 1..16; only K <= KMax is instantiated.
template <typename T, bool ACC, int KMax>
inline void sum_dispatch(T* dst, const T* const* p, int k, int n) {
    switch (k) {
    case 1:
        if constexpr (1 <= KMax) {
            sum_k<T, 1, ACC>(dst, p, n);
        }
        break;
    case 2:
        if constexpr (2 <= KMax) {
            sum_k<T, 2, ACC>(dst, p, n);
        }
        break;
    case 3:
        if constexpr (3 <= KMax) {
            sum_k<T, 3, ACC>(dst, p, n);
        }
        break;
    case 4:
        if constexpr (4 <= KMax) {
            sum_k<T, 4, ACC>(dst, p, n);
        }
        break;
    case 5:
        if constexpr (5 <= KMax) {
            sum_k<T, 5, ACC>(dst, p, n);
        }
        break;
    case 6:
        if constexpr (6 <= KMax) {
            sum_k<T, 6, ACC>(dst, p, n);
        }
        break;
    case 7:
        if constexpr (7 <= KMax) {
            sum_k<T, 7, ACC>(dst, p, n);
        }
        break;
    case 8:
        if constexpr (8 <= KMax) {
            sum_k<T, 8, ACC>(dst, p, n);
        }
        break;
    case 9:
        if constexpr (9 <= KMax) {
            sum_k<T, 9, ACC>(dst, p, n);
        }
        break;
    case 10:
        if constexpr (10 <= KMax) {
            sum_k<T, 10, ACC>(dst, p, n);
        }
        break;
    case 11:
        if constexpr (11 <= KMax) {
            sum_k<T, 11, ACC>(dst, p, n);
        }
        break;
    case 12:
        if constexpr (12 <= KMax) {
            sum_k<T, 12, ACC>(dst, p, n);
        }
        break;
    case 13:
        if constexpr (13 <= KMax) {
            sum_k<T, 13, ACC>(dst, p, n);
        }
        break;
    case 14:
        if constexpr (14 <= KMax) {
            sum_k<T, 14, ACC>(dst, p, n);
        }
        break;
    case 15:
        if constexpr (15 <= KMax) {
            sum_k<T, 15, ACC>(dst, p, n);
        }
        break;
    case 16:
        if constexpr (16 <= KMax) {
            sum_k<T, 16, ACC>(dst, p, n);
        }
        break;
    default:
        break;
    }
}

template <int K, bool ACC>
inline void
sum_k_widen_u8_u16(uint16_t* __restrict__ dst, const uint8_t* const* p, int n) {
    const uint8_t* __restrict__ q[K];
    for (int k = 0; k < K; ++k) {
        q[k] = p[k];
    }
#if defined(__AVX512BW__)
    auto ld = [](const uint8_t* ptr) {
        return _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
    };
    for (int s = 0; s < n; s += 32) {
        __m512i x0 = ld(q[0] + s);
        __m512i x1 = K > 1 ? ld(q[1] + s) : _mm512_setzero_si512();
#pragma GCC unroll 16
        for (int k = 2; k < K; ++k) {
            if (k % 2 == 0) {
                x0 = _mm512_add_epi16(x0, ld(q[k] + s));
            } else {
                x1 = _mm512_add_epi16(x1, ld(q[k] + s));
            }
        }
        if constexpr (K > 1) {
            x0 = _mm512_add_epi16(x0, x1);
        }
        if constexpr (ACC) {
            x0 = _mm512_add_epi16(_mm512_loadu_si512(dst + s), x0);
        }
        _mm512_storeu_si512(dst + s, x0);
    }
#elif defined(__AVX2__)
    auto ld = [](const uint8_t* ptr) {
        return _mm256_cvtepu8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
    };
    for (int s = 0; s < n; s += 16) {
        __m256i x0 = ld(q[0] + s);
        __m256i x1 = K > 1 ? ld(q[1] + s) : _mm256_setzero_si256();
#pragma GCC unroll 16
        for (int k = 2; k < K; ++k) {
            if (k % 2 == 0) {
                x0 = _mm256_add_epi16(x0, ld(q[k] + s));
            } else {
                x1 = _mm256_add_epi16(x1, ld(q[k] + s));
            }
        }
        if constexpr (K > 1) {
            x0 = _mm256_add_epi16(x0, x1);
        }
        if constexpr (ACC) {
            x0 = _mm256_add_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + s)),
                x0);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + s), x0);
    }
#else
#pragma omp simd
    for (int s = 0; s < n; ++s) {
        uint16_t v = ACC ? dst[s] : uint16_t{0};
        for (int k = 0; k < K; ++k) {
            v = static_cast<uint16_t>(v + static_cast<uint16_t>(q[k][s]));
        }
        dst[s] = v;
    }
#endif
}

template <bool ACC, int KMax>
inline void
sum_widen_dispatch(uint16_t* dst, const uint8_t* const* p, int k, int n) {
    switch (k) {
    case 1:
        if constexpr (1 <= KMax) {
            sum_k_widen_u8_u16<1, ACC>(dst, p, n);
        }
        break;
    case 2:
        if constexpr (2 <= KMax) {
            sum_k_widen_u8_u16<2, ACC>(dst, p, n);
        }
        break;
    case 3:
        if constexpr (3 <= KMax) {
            sum_k_widen_u8_u16<3, ACC>(dst, p, n);
        }
        break;
    case 4:
        if constexpr (4 <= KMax) {
            sum_k_widen_u8_u16<4, ACC>(dst, p, n);
        }
        break;
    case 5:
        if constexpr (5 <= KMax) {
            sum_k_widen_u8_u16<5, ACC>(dst, p, n);
        }
        break;
    case 6:
        if constexpr (6 <= KMax) {
            sum_k_widen_u8_u16<6, ACC>(dst, p, n);
        }
        break;
    case 7:
        if constexpr (7 <= KMax) {
            sum_k_widen_u8_u16<7, ACC>(dst, p, n);
        }
        break;
    case 8:
        if constexpr (8 <= KMax) {
            sum_k_widen_u8_u16<8, ACC>(dst, p, n);
        }
        break;
    default:
        break;
    }
}

template <int K>
inline void
sum_k_u8_into_u16(uint16_t* __restrict__ dst, const uint8_t* const* p, int n) {
    const uint8_t* __restrict__ q[K];
    for (int k = 0; k < K; ++k) {
        q[k] = p[k];
    }
#if defined(__AVX512BW__)
    for (int s = 0; s < n; s += 64) {
        __m512i x0 = _mm512_loadu_si512(q[0] + s);
        __m512i x1 =
            K > 1 ? _mm512_loadu_si512(q[1] + s) : _mm512_setzero_si512();
#pragma GCC unroll 16
        for (int k = 2; k < K; ++k) {
            if (k % 2 == 0) {
                x0 = _mm512_add_epi8(x0, _mm512_loadu_si512(q[k] + s));
            } else {
                x1 = _mm512_add_epi8(x1, _mm512_loadu_si512(q[k] + s));
            }
        }
        if constexpr (K > 1) {
            x0 = _mm512_add_epi8(x0, x1);
        }
        const __m512i lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(x0));
        const __m512i hi =
            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(x0, 1));
        _mm512_storeu_si512(dst + s,
                            _mm512_add_epi16(_mm512_loadu_si512(dst + s), lo));
        _mm512_storeu_si512(
            dst + s + 32,
            _mm512_add_epi16(_mm512_loadu_si512(dst + s + 32), hi));
    }
#elif defined(__AVX2__)
    for (int s = 0; s < n; s += 32) {
        __m256i x0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[0] + s));
        __m256i x1 =
            K > 1
                ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[1] + s))
                : _mm256_setzero_si256();
#pragma GCC unroll 16
        for (int k = 2; k < K; ++k) {
            const __m256i v =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[k] + s));
            if (k % 2 == 0) {
                x0 = _mm256_add_epi8(x0, v);
            } else {
                x1 = _mm256_add_epi8(x1, v);
            }
        }
        if constexpr (K > 1) {
            x0 = _mm256_add_epi8(x0, x1);
        }
        const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(x0));
        const __m256i hi =
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(x0, 1));
        auto* d0 = reinterpret_cast<__m256i*>(dst + s);
        auto* d1 = reinterpret_cast<__m256i*>(dst + s + 16);
        _mm256_storeu_si256(d0, _mm256_add_epi16(_mm256_loadu_si256(d0), lo));
        _mm256_storeu_si256(d1, _mm256_add_epi16(_mm256_loadu_si256(d1), hi));
    }
#else
#pragma omp simd
    for (int s = 0; s < n; ++s) {
        uint8_t acc8 = q[0][s];
        for (int k = 1; k < K; ++k) {
            acc8 = static_cast<uint8_t>(acc8 + q[k][s]);
        }
        dst[s] = static_cast<uint16_t>(dst[s] + static_cast<uint16_t>(acc8));
    }
#endif
}

template <int KMax>
inline void
sum_u8_into_u16_dispatch(uint16_t* dst, const uint8_t* const* p, int k, int n) {
    switch (k) {
    case 1:
        if constexpr (1 <= KMax) {
            sum_k_u8_into_u16<1>(dst, p, n);
        }
        break;
    case 2:
        if constexpr (2 <= KMax) {
            sum_k_u8_into_u16<2>(dst, p, n);
        }
        break;
    case 3:
        if constexpr (3 <= KMax) {
            sum_k_u8_into_u16<3>(dst, p, n);
        }
        break;
    case 4:
        if constexpr (4 <= KMax) {
            sum_k_u8_into_u16<4>(dst, p, n);
        }
        break;
    case 5:
        if constexpr (5 <= KMax) {
            sum_k_u8_into_u16<5>(dst, p, n);
        }
        break;
    case 6:
        if constexpr (6 <= KMax) {
            sum_k_u8_into_u16<6>(dst, p, n);
        }
        break;
    case 7:
        if constexpr (7 <= KMax) {
            sum_k_u8_into_u16<7>(dst, p, n);
        }
        break;
    case 8:
        if constexpr (8 <= KMax) {
            sum_k_u8_into_u16<8>(dst, p, n);
        }
        break;
    case 9:
        if constexpr (9 <= KMax) {
            sum_k_u8_into_u16<9>(dst, p, n);
        }
        break;
    case 10:
        if constexpr (10 <= KMax) {
            sum_k_u8_into_u16<10>(dst, p, n);
        }
        break;
    case 11:
        if constexpr (11 <= KMax) {
            sum_k_u8_into_u16<11>(dst, p, n);
        }
        break;
    case 12:
        if constexpr (12 <= KMax) {
            sum_k_u8_into_u16<12>(dst, p, n);
        }
        break;
    case 13:
        if constexpr (13 <= KMax) {
            sum_k_u8_into_u16<13>(dst, p, n);
        }
        break;
    case 14:
        if constexpr (14 <= KMax) {
            sum_k_u8_into_u16<14>(dst, p, n);
        }
        break;
    case 15:
        if constexpr (15 <= KMax) {
            sum_k_u8_into_u16<15>(dst, p, n);
        }
        break;
    case 16:
        if constexpr (16 <= KMax) {
            sum_k_u8_into_u16<16>(dst, p, n);
        }
        break;
    default:
        break;
    }
}

} // namespace detail

/// Maximum number of sources summed by one sum_into() call.
inline constexpr int kMaxSources = 16;

/**
 * @brief dst[s] = (accumulate ? dst[s] : 0) + sum_k p[k][s] for s < n, with
 * 1 <= k <= KMax sources (KMax <= kMaxSources: the size of the caller's
 * pointer array).
 */
template <int KMax, typename T>
inline void sum_into(T* dst, const T* const* p, int k, int n, bool accumulate) {
    static_assert(KMax >= 1 && KMax <= kMaxSources);
    if (accumulate) {
        detail::sum_dispatch<T, true, KMax>(dst, p, k, n);
    } else {
        detail::sum_dispatch<T, false, KMax>(dst, p, k, n);
    }
}

/**
 * @brief Widening uint8 -> uint16 variant of sum_into() for SDMT group
 * combines (each uint8 leaf holds <= 240, so up to 8 leaves sum carry-free
 * into uint16).
 */
template <int KMax>
inline void sum_into_widen(
    uint16_t* dst, const uint8_t* const* p, int k, int n, bool accumulate) {
    static_assert(KMax >= 1 && KMax <= 8);
    if (accumulate) {
        detail::sum_widen_dispatch<true, KMax>(dst, p, k, n);
    } else {
        detail::sum_widen_dispatch<false, KMax>(dst, p, k, n);
    }
}

/**
 * @brief Sums 1 <= k <= KMax uint8 sources (each <= 15, so sum <= 240 fits
 * in uint8) using full-width 8-bit SIMD adds and widens the group sum into
 * uint16 @p dst.
 */
template <int KMax>
inline void
sum_u8_into_u16(uint16_t* dst, const uint8_t* const* p, int k, int n) {
    static_assert(KMax >= 1 && KMax <= kMaxSources);
    detail::sum_u8_into_u16_dispatch<KMax>(dst, p, k, n);
}

namespace detail {

template <unsigned NBITS> struct ByteLut {
    static constexpr unsigned kPer = 8 / NBITS;
    static constexpr auto kTable   = [] {
        std::array<std::array<uint16_t, kPer>, 256> t{};
        for (unsigned b = 0; b < 256; ++b) {
            for (unsigned k = 0; k < kPer; ++k) {
                t[b][k] = static_cast<uint16_t>((b >> (k * NBITS)) &
                                                ((1U << NBITS) - 1U));
            }
        }
        return t;
    }();
};

} // namespace detail

/**
 * @brief Unpacks @p nbytes whole bytes of NBITS-bit samples (NBITS = 1, 2
 * or 4, LSB first) into 8 / NBITS * nbytes uint16_t samples at @p out.
 */
template <unsigned NBITS>
inline void
unpack_bytes_u16(const uint8_t* in, std::size_t nbytes, uint16_t* out) {
    static_assert(NBITS == 1 || NBITS == 2 || NBITS == 4);
    constexpr std::size_t kPer = 8 / NBITS;
    std::size_t b              = 0;
#if defined(__AVX512BW__)
    if constexpr (NBITS == 4) {
        const __m512i lo = _mm512_set1_epi32(0x0F);
        for (; b + 16 <= nbytes; b += 16) {
            const __m512i x = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + b)));
            const __m512i w =
                _mm512_or_si512(_mm512_and_si512(x, lo),
                                _mm512_slli_epi32(_mm512_srli_epi32(x, 4), 16));
            _mm512_storeu_si512(out + (b * kPer), w);
        }
    } else if constexpr (NBITS == 2) {
        const __m512i m = _mm512_set1_epi64(3);
        for (; b + 8 <= nbytes; b += 8) {
            const __m512i x = _mm512_cvtepu8_epi64(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + b)));
            __m512i w = _mm512_and_si512(x, m);
            w         = _mm512_or_si512(
                w, _mm512_slli_epi64(
                       _mm512_and_si512(_mm512_srli_epi64(x, 2), m), 16));
            w = _mm512_or_si512(
                w, _mm512_slli_epi64(
                       _mm512_and_si512(_mm512_srli_epi64(x, 4), m), 32));
            w = _mm512_or_si512(w,
                                _mm512_slli_epi64(_mm512_srli_epi64(x, 6), 48));
            _mm512_storeu_si512(out + (b * kPer), w);
        }
    } else {
        const __m512i one = _mm512_set1_epi16(1);
        for (; b + 4 <= nbytes; b += 4) {
            uint32_t m = 0;
            std::memcpy(&m, in + b, sizeof(m));
            _mm512_storeu_si512(out + (b * kPer),
                                _mm512_maskz_mov_epi16(m, one));
        }
    }
#elif defined(__AVX2__)
    if constexpr (NBITS == 4) {
        const __m256i lo = _mm256_set1_epi32(0x0F);
        for (; b + 8 <= nbytes; b += 8) {
            const __m256i x = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in + b)));
            const __m256i w =
                _mm256_or_si256(_mm256_and_si256(x, lo),
                                _mm256_slli_epi32(_mm256_srli_epi32(x, 4), 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (b * kPer)),
                                w);
        }
    } else if constexpr (NBITS == 2) {
        const __m256i m = _mm256_set1_epi64x(3);
        for (; b + 4 <= nbytes; b += 4) {
            int32_t v = 0;
            std::memcpy(&v, in + b, sizeof(v));
            const __m256i x = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(v));
            __m256i w       = _mm256_and_si256(x, m);
            w               = _mm256_or_si256(
                w, _mm256_slli_epi64(
                       _mm256_and_si256(_mm256_srli_epi64(x, 2), m), 16));
            w = _mm256_or_si256(
                w, _mm256_slli_epi64(
                       _mm256_and_si256(_mm256_srli_epi64(x, 4), m), 32));
            w = _mm256_or_si256(w,
                                _mm256_slli_epi64(_mm256_srli_epi64(x, 6), 48));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (b * kPer)),
                                w);
        }
    }
#endif
    const auto& lut = detail::ByteLut<NBITS>::kTable;
    for (; b < nbytes; ++b) {
        std::memcpy(out + (b * kPer), lut[in[b]].data(),
                    kPer * sizeof(uint16_t));
    }
}

/**
 * @brief Unpacks @p nbytes whole bytes of NBITS-bit samples (NBITS = 1, 2
 * or 4, LSB first) directly into 8 / NBITS * nbytes uint8_t samples at @p out.
 * Uses AVX-512BW / AVX2 where available and portable 64-bit SWAR fallback
 * (covering AVX2 1-bit, ARM NEON, and scalar targets).
 */
template <unsigned NBITS>
inline void
unpack_bytes_u8(const uint8_t* in, std::size_t nbytes, uint8_t* out) {
    static_assert(NBITS == 1 || NBITS == 2 || NBITS == 4);
    [[maybe_unused]] constexpr std::size_t kPer = 8 / NBITS;
    std::size_t b                               = 0;
#if defined(__AVX512BW__)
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
#elif defined(__AVX2__)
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
    // Portable SWAR fallback (covers AVX2 1-bit, ARM NEON, and all tails).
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

} // namespace dmt::algorithms::ddmt_cpu
