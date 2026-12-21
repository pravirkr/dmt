#pragma once

/**
 * @file bitslice_csa.hpp
 * @brief Shared bit-sliced carry-save adder (Harley-Seal) counters, UB-free
 * funnel shifts, 2-bit plane de-interleavers, and 16x16 delta-swap bit-matrix
 * transposes for 1-bit and 2-bit DDMT on GPU (CUDA/HIP) and CPU (AVX-512,
 * AVX2, portable uint64_t).
 *
 * All counter primitives are exact (--tol 0):
 *  - reduce16(p0..p3, x[0..15]) uses 15 CSAs and returns the mandatory
 *    weight-16 carry out q in {0, 1} (r' + 16*q = r + s <= 31).
 *  - reduce8(p1..p3, y[0..7]) uses 7 CSAs for weight-2 (2-bit MSB) inputs and
 *    returns the mandatory weight-16 carry out.
 *  - 2-bit 16-channel groups emit 3 independent weight-16 carries (q0, q1, q2)
 *    combined via CSA(q0, q1, q2) -> (s4, c5) before rippling into planes 4+.
 *  - transpose_16x16() transposes two 16x16 halves of every 32-bit lane in
 *    place (32 swaps per 32 samples).
 */

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "dmt/gpu_compat.cuh"
#endif

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) &&             \
    (defined(__AVX512F__) || defined(__AVX2__))
#include "dmt/x86_intrinsics.hpp"
#endif

#ifndef DMT_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define DMT_HD __host__ __device__
#else
#define DMT_HD
#endif
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define DMT_BS_UNROLL _Pragma("unroll")
#else
#define DMT_BS_UNROLL
#endif

namespace dmt::algorithms::bitslice {

/// Maximum plane count handled directly by the 16x16 delta-swap transpose.
/// Covers up to 65,535 active channels for 1-bit and 21,845 for 2-bit.
inline constexpr int kMaxPlanes = 16;

/// Exact bit-plane count needed for sums in [0, max_sample * nactive].
constexpr int plane_count(std::uint64_t max_sum) noexcept {
    int p = 0;
    while (max_sum > 0) {
        max_sum >>= 1U;
        ++p;
    }
    return p;
}

/// UB-free 32-bit funnel right shift: bits [r, r + 32) of (hi:lo), 0 <= r < 32.
DMT_HD inline std::uint32_t
funnel_r32(std::uint32_t lo, std::uint32_t hi, unsigned r) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return gpu_compat::funnelshift_r(lo, hi, r);
#else
    return (lo >> r) | ((hi << 1U) << (31U - r));
#endif
}

/// UB-free 64-bit funnel right shift: bits [r, r + 64) of (hi:lo), 0 <= r < 64.
DMT_HD inline std::uint64_t
funnel_r64(std::uint64_t lo, std::uint64_t hi, unsigned r) noexcept {
    return (lo >> r) | ((hi << 1ULL) << (63U - r));
}

/// Compacts the 32 even-indexed bits of a 64-bit word into a uint32_t.
DMT_HD inline std::uint32_t compact_even_bits64(std::uint64_t x) noexcept {
    x &= 0x5555555555555555ULL;
    x = (x | (x >> 1U)) & 0x3333333333333333ULL;
    x = (x | (x >> 2U)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x >> 4U)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x >> 8U)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x >> 16U)) & 0x00000000FFFFFFFFULL;
    return static_cast<std::uint32_t>(x);
}

/// De-interleaves 32 LSB-first 2-bit samples packed in 64 bits (lo:hi) into
/// two 32-sample 1-bit planes: b0 (LSBs) and b1 (MSBs).
DMT_HD inline void deinterleave_2bit_32(std::uint32_t lo,
                                        std::uint32_t hi,
                                        std::uint32_t& b0,
                                        std::uint32_t& b1) noexcept {
    const std::uint64_t w = static_cast<std::uint64_t>(lo) |
                            (static_cast<std::uint64_t>(hi) << 32U);
    b0                    = compact_even_bits64(w);
    b1                    = compact_even_bits64(w >> 1U);
}

/// De-interleaves 64 LSB-first 2-bit samples packed in two 64-bit words
/// (lo = samples 0..31, hi = samples 32..63) into two 64-sample 1-bit planes.
inline void deinterleave_2bit_64(std::uint64_t lo,
                                 std::uint64_t hi,
                                 std::uint64_t& b0,
                                 std::uint64_t& b1) noexcept {
    b0 = static_cast<std::uint64_t>(compact_even_bits64(lo)) |
         (static_cast<std::uint64_t>(compact_even_bits64(hi)) << 32U);
    b1 = static_cast<std::uint64_t>(compact_even_bits64(lo >> 1U)) |
         (static_cast<std::uint64_t>(compact_even_bits64(hi >> 1U)) << 32U);
}

// ---------------------------------------------------------------------------
// WordOps specializations
// ---------------------------------------------------------------------------

template <typename Word> struct WordOps;

template <> struct WordOps<std::uint32_t> {
    DMT_HD static std::uint32_t zero() noexcept { return 0U; }
    DMT_HD static std::uint32_t splat32(std::uint32_t v) noexcept { return v; }
    DMT_HD static std::uint32_t bit_xor(std::uint32_t a,
                                        std::uint32_t b) noexcept {
        return a ^ b;
    }
    DMT_HD static std::uint32_t bit_and(std::uint32_t a,
                                        std::uint32_t b) noexcept {
        return a & b;
    }
    DMT_HD static std::uint32_t shr32(std::uint32_t a, int s) noexcept {
        return a >> static_cast<unsigned>(s);
    }
    DMT_HD static std::uint32_t shl32(std::uint32_t a, int s) noexcept {
        return a << static_cast<unsigned>(s);
    }
    DMT_HD static void csa(std::uint32_t a,
                           std::uint32_t b,
                           std::uint32_t c,
                           std::uint32_t& sum,
                           std::uint32_t& carry) noexcept {
        // Plain bitwise ops: nvcc fuses each into 1 LOP3 instruction; HIP
        // lowers portably without inline PTX.
        const std::uint32_t ab = a ^ b;
        sum                    = ab ^ c;
        carry                  = (a & b) | (c & ab);
    }
};

template <> struct WordOps<std::uint64_t> {
    static std::uint64_t zero() noexcept { return 0ULL; }
    static std::uint64_t splat32(std::uint32_t v) noexcept {
        return static_cast<std::uint64_t>(v) |
               (static_cast<std::uint64_t>(v) << 32U);
    }
    static std::uint64_t bit_xor(std::uint64_t a, std::uint64_t b) noexcept {
        return a ^ b;
    }
    static std::uint64_t bit_and(std::uint64_t a, std::uint64_t b) noexcept {
        return a & b;
    }
    static std::uint64_t shr32(std::uint64_t a, int s) noexcept {
        const std::uint32_t m = ~0U >> static_cast<unsigned>(s);
        return (a >> static_cast<unsigned>(s)) & splat32(m);
    }
    static std::uint64_t shl32(std::uint64_t a, int s) noexcept {
        const std::uint32_t m = ~0U >> static_cast<unsigned>(s);
        return (a & splat32(m)) << static_cast<unsigned>(s);
    }
    static void csa(std::uint64_t a,
                    std::uint64_t b,
                    std::uint64_t c,
                    std::uint64_t& sum,
                    std::uint64_t& carry) noexcept {
        const std::uint64_t ab = a ^ b;
        sum                    = ab ^ c;
        carry                  = (a & b) | (c & ab);
    }
};

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#if defined(__AVX512F__)
/// Attribute-free wrapper around __m512i so template specializations do not
/// trigger GCC's -Wignored-attributes warning.
struct Vec512 {
    __m512i v;
};

template <> struct WordOps<Vec512> {
    static Vec512 zero() noexcept { return Vec512{_mm512_setzero_si512()}; }
    static Vec512 splat32(std::uint32_t v) noexcept {
        return Vec512{_mm512_set1_epi32(static_cast<int>(v))};
    }
    static Vec512 bit_xor(Vec512 a, Vec512 b) noexcept {
        return Vec512{_mm512_xor_si512(a.v, b.v)};
    }
    static Vec512 bit_and(Vec512 a, Vec512 b) noexcept {
        return Vec512{_mm512_and_si512(a.v, b.v)};
    }
    static Vec512 shr32(Vec512 a, int s) noexcept {
        return Vec512{_mm512_srli_epi32(a.v, static_cast<unsigned>(s))};
    }
    static Vec512 shl32(Vec512 a, int s) noexcept {
        return Vec512{_mm512_slli_epi32(a.v, static_cast<unsigned>(s))};
    }
    static void
    csa(Vec512 a, Vec512 b, Vec512 c, Vec512& sum, Vec512& carry) noexcept {
        // Truth table (A<<2 | B<<1 | C):
        //   A^B^C      = 0b10010110 = 0x96
        //   maj(A,B,C) = 0b11101000 = 0xE8
        sum.v   = _mm512_ternarylogic_epi32(a.v, b.v, c.v, 0x96);
        carry.v = _mm512_ternarylogic_epi32(a.v, b.v, c.v, 0xE8);
    }
};
#endif

#if defined(__AVX2__)
/// Attribute-free wrapper around __m256i.
struct Vec256 {
    __m256i v;
};

template <> struct WordOps<Vec256> {
    static Vec256 zero() noexcept { return Vec256{_mm256_setzero_si256()}; }
    static Vec256 splat32(std::uint32_t v) noexcept {
        return Vec256{_mm256_set1_epi32(static_cast<int>(v))};
    }
    static Vec256 bit_xor(Vec256 a, Vec256 b) noexcept {
        return Vec256{_mm256_xor_si256(a.v, b.v)};
    }
    static Vec256 bit_and(Vec256 a, Vec256 b) noexcept {
        return Vec256{_mm256_and_si256(a.v, b.v)};
    }
    static Vec256 shr32(Vec256 a, int s) noexcept {
        return Vec256{_mm256_srli_epi32(a.v, s)};
    }
    static Vec256 shl32(Vec256 a, int s) noexcept {
        return Vec256{_mm256_slli_epi32(a.v, s)};
    }
    static void
    csa(Vec256 a, Vec256 b, Vec256 c, Vec256& sum, Vec256& carry) noexcept {
        const __m256i ab = _mm256_xor_si256(a.v, b.v);
        sum.v            = _mm256_xor_si256(ab, c.v);
        carry.v          = _mm256_or_si256(_mm256_and_si256(a.v, b.v),
                                           _mm256_and_si256(c.v, ab));
    }
};
#endif
#endif // !device

// ---------------------------------------------------------------------------
// Depth-first Harley-Seal CSA reducers
// ---------------------------------------------------------------------------

/// Depth-first 16-input Harley-Seal reducer taking a lazy loader `load(i)`
/// (`0 <= i < 16`) so callers never materialize a 16-word input array on stack.
template <typename Word, typename Ops = WordOps<Word>, typename LoadFn>
DMT_HD inline Word reduce16_fn(
    Word& p0, Word& p1, Word& p2, Word& p3, const LoadFn& load) noexcept {
    auto step4 = [&](int base) -> Word {
        Word a0, a1, b;
        Ops::csa(p0, load(base + 0), load(base + 1), p0, a0);
        Ops::csa(p0, load(base + 2), load(base + 3), p0, a1);
        Ops::csa(p1, a0, a1, p1, b);
        return b;
    };
    const Word b0 = step4(0);
    const Word b1 = step4(4);
    Word c0;
    Ops::csa(p2, b0, b1, p2, c0);
    const Word b2 = step4(8);
    const Word b3 = step4(12);
    Word c1;
    Ops::csa(p2, b2, b3, p2, c1);
    Word out;
    Ops::csa(p3, c0, c1, p3, out);
    return out;
}

/// Depth-first 8-input weight-2 Harley-Seal reducer taking a lazy loader
/// `load(i)` (`0 <= i < 8`).
template <typename Word, typename Ops = WordOps<Word>, typename LoadFn>
DMT_HD inline Word
reduce8_fn(Word& p1, Word& p2, Word& p3, const LoadFn& load) noexcept {
    Word a0, a1, c0;
    Ops::csa(p1, load(0), load(1), p1, a0);
    Ops::csa(p1, load(2), load(3), p1, a1);
    Ops::csa(p2, a0, a1, p2, c0);
    Word a2, a3, c1;
    Ops::csa(p1, load(4), load(5), p1, a2);
    Ops::csa(p1, load(6), load(7), p1, a3);
    Ops::csa(p2, a2, a3, p2, c1);
    Word out;
    Ops::csa(p3, c0, c1, p3, out);
    return out;
}

/// Reduces 16 1-bit input words x[0..15] into 4-bit counter (p0..p3) using
/// exactly 15 CSAs, returning the mandatory weight-16 carry word.
template <typename Word, typename Ops = WordOps<Word>>
DMT_HD inline Word
reduce16(Word& p0, Word& p1, Word& p2, Word& p3, const Word* x) noexcept {
    return reduce16_fn<Word, Ops>(p0, p1, p2, p3, [x](int i) { return x[i]; });
}

/// Reduces 8 weight-2 input words y[0..7] into (p1..p3) using 7 CSAs,
/// returning the mandatory weight-16 carry word.
template <typename Word, typename Ops = WordOps<Word>>
DMT_HD inline Word
reduce8(Word& p1, Word& p2, Word& p3, const Word* y) noexcept {
    return reduce8_fn<Word, Ops>(p1, p2, p3, [y](int i) { return y[i]; });
}

/// Ripples a single bit-plane carry into planes [Start, P).
template <int Start, int P, typename Word, typename Ops = WordOps<Word>>
DMT_HD inline void ripple_add(Word* p, Word carry) noexcept {
    DMT_BS_UNROLL
    for (int j = Start; j < P; ++j) {
        const Word next = Ops::bit_and(p[j], carry);
        p[j]            = Ops::bit_xor(p[j], carry);
        carry           = next;
    }
}

/// Lazy-loader variants avoiding stack materialization of 16- or 32-word
/// input arrays.
template <int P, typename Word, typename Ops = WordOps<Word>, typename LoadFn>
DMT_HD inline void add_1bit_group16_fn(Word* p, const LoadFn& load) noexcept {
    static_assert(P >= 4);
    const Word q = reduce16_fn<Word, Ops>(p[0], p[1], p[2], p[3], load);
    ripple_add<4, P, Word, Ops>(p, q);
}

template <int P, typename Word, typename Ops = WordOps<Word>, typename LoadFn>
DMT_HD inline void add_1bit_group32_fn(Word* p, const LoadFn& load) noexcept {
    static_assert(P >= 5);
    const Word q0 = reduce16_fn<Word, Ops>(p[0], p[1], p[2], p[3], load);
    const Word q1 = reduce16_fn<Word, Ops>(
        p[0], p[1], p[2], p[3], [&load](int i) { return load(i + 16); });
    Word c5;
    Ops::csa(p[4], q0, q1, p[4], c5);
    ripple_add<5, P, Word, Ops>(p, c5);
}

template <int P,
          typename Word,
          typename Ops = WordOps<Word>,
          typename LoadB0,
          typename LoadB1>
DMT_HD inline void add_2bit_group16_fn(Word* p,
                                       const LoadB0& load0,
                                       const LoadB1& load1) noexcept {
    static_assert(P >= 6);
    const Word q0 = reduce16_fn<Word, Ops>(p[0], p[1], p[2], p[3], load0);
    const Word q1 = reduce8_fn<Word, Ops>(p[1], p[2], p[3], load1);
    const Word q2 = reduce8_fn<Word, Ops>(
        p[1], p[2], p[3], [&load1](int i) { return load1(i + 8); });
    Word s4, c5;
    Ops::csa(q0, q1, q2, s4, c5);
    ripple_add<4, P, Word, Ops>(p, s4);
    ripple_add<5, P, Word, Ops>(p, c5);
}

/// Adds 16 1-bit input words into planes p[0..P-1].
template <int P, typename Word, typename Ops = WordOps<Word>>
DMT_HD inline void add_1bit_group16(Word* p, const Word* x) noexcept {
    static_assert(P >= 4);
    const Word q = reduce16<Word, Ops>(p[0], p[1], p[2], p[3], x);
    ripple_add<4, P, Word, Ops>(p, q);
}

/// Adds 32 1-bit input words into planes p[0..P-1], pairing the two weight-16
/// carries via one CSA before rippling into p[5..P-1].
template <int P, typename Word, typename Ops = WordOps<Word>>
DMT_HD inline void add_1bit_group32(Word* p, const Word* x) noexcept {
    static_assert(P >= 5);
    const Word q0 = reduce16<Word, Ops>(p[0], p[1], p[2], p[3], x);
    const Word q1 = reduce16<Word, Ops>(p[0], p[1], p[2], p[3], x + 16);
    Word c5;
    Ops::csa(p[4], q0, q1, p[4], c5);
    ripple_add<5, P, Word, Ops>(p, c5);
}

/// Adds 16 2-bit channels (de-interleaved into b0[0..15] weight 1 and
/// b1[0..15] weight 2) into planes p[0..P-1]. Exact for all combinations of the
/// 3 weight-16 carries (q0, q1, q2).
template <int P, typename Word, typename Ops = WordOps<Word>>
DMT_HD inline void
add_2bit_group16(Word* p, const Word* b0, const Word* b1) noexcept {
    static_assert(P >= 6);
    const Word q0 = reduce16<Word, Ops>(p[0], p[1], p[2], p[3], b0);
    const Word q1 = reduce8<Word, Ops>(p[1], p[2], p[3], b1);
    const Word q2 = reduce8<Word, Ops>(p[1], p[2], p[3], b1 + 8);
    Word s4, c5;
    Ops::csa(q0, q1, q2, s4, c5);
    ripple_add<4, P, Word, Ops>(p, s4);
    ripple_add<5, P, Word, Ops>(p, c5);
}

// ---------------------------------------------------------------------------
// 16x16 in-register delta-swap transpose (both 16-bit halves per 32-bit lane)
// ---------------------------------------------------------------------------

/// Transposes p[0..15] in place: after return, within every 32-bit lane,
/// lower 16 bits of p[i] hold sample i and upper 16 bits hold sample i + 16.
template <typename Word, typename Ops = WordOps<Word>>
DMT_HD inline void transpose_16x16(Word p[16]) noexcept {
    auto stage = [&](int s, std::uint32_t mask_u32) {
        const Word M = Ops::splat32(mask_u32);
        DMT_BS_UNROLL
        for (int i = 0; i < 16; ++i) {
            if ((i & s) == 0) {
                const Word a = p[i];
                const Word b = p[i + s];
                const Word t =
                    Ops::bit_and(Ops::bit_xor(Ops::shr32(a, s), b), M);
                p[i]     = Ops::bit_xor(a, Ops::shl32(t, s));
                p[i + s] = Ops::bit_xor(b, t);
            }
        }
    };
    stage(1, 0x55555555U);
    stage(2, 0x33333333U);
    stage(4, 0x0F0F0F0FU);
    stage(8, 0x00FF00FFU);
}

/// Unpacks a transposed 16-plane uint32_t block into 32 int32_t samples.
DMT_HD inline void extract_transposed_32(const std::uint32_t tp[16],
                                         std::int32_t out[32]) noexcept {
    DMT_BS_UNROLL
    for (int i = 0; i < 16; ++i) {
        out[i]      = static_cast<std::int32_t>(tp[i] & 0xFFFFU);
        out[i + 16] = static_cast<std::int32_t>(tp[i] >> 16U);
    }
}

/// Unpacks a transposed 16-plane uint64_t block into 64 int32_t samples.
inline void extract_transposed_64(const std::uint64_t tp[16],
                                  std::int32_t out[64]) noexcept {
    for (int i = 0; i < 16; ++i) {
        const auto lo = static_cast<std::uint32_t>(tp[i]);
        const auto hi = static_cast<std::uint32_t>(tp[i] >> 32U);
        out[i]        = static_cast<std::int32_t>(lo & 0xFFFFU);
        out[i + 16]   = static_cast<std::int32_t>(lo >> 16U);
        out[i + 32]   = static_cast<std::int32_t>(hi & 0xFFFFU);
        out[i + 48]   = static_cast<std::int32_t>(hi >> 16U);
    }
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#if defined(__AVX512F__)
/// Unpacks a transposed 16-plane Vec512 block (16 independent 32-sample
/// lanes) into 512 int32_t samples at @p out (which must hold at least 512
/// int32_t elements).
inline void extract_transposed_512(const Vec512 tp[16],
                                   std::int32_t* out) noexcept {
    alignas(64) std::uint32_t tmp[16][16];
    for (int i = 0; i < 16; ++i) {
        _mm512_store_si512(tmp[i], tp[i].v);
    }
    for (int lane = 0; lane < 16; ++lane) {
        std::int32_t* dst = out + (lane * 32);
        for (int i = 0; i < 16; ++i) {
            const std::uint32_t w = tmp[i][lane];
            dst[i]                = static_cast<std::int32_t>(w & 0xFFFFU);
            dst[i + 16]           = static_cast<std::int32_t>(w >> 16U);
        }
    }
}
#endif
#endif

} // namespace dmt::algorithms::bitslice
