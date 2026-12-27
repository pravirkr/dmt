#pragma once

// Shared CPU baseband block decoders for BasebandUnpackerCPU,
// BasebandDechirp (CPU) and BasebandFilterbank (CPU).
//
// Bit-exact fast paths for contiguous (ri == 1, pol == 2, time == 4) layouts
// across 2/4/8/32-bit encodings (L1-resident 4-float row lookups for 2/4-bit,
// SIMD arithmetic for 8-bit, strict-aliasing-safe memcpy load for float32)
// and shift/mask generic fallback for arbitrary axis orders.

#include <cstdint>
#include <cstring>

#include "dmt/common/types.hpp"

#include "lib/internal/baseband_layout.hpp"

namespace dmt::utils {

template <bool Signed>
[[nodiscard]] inline float decode8_cpu(uint8_t b) noexcept {
    if constexpr (Signed) {
        return static_cast<float>(static_cast<int8_t>(b));
    } else {
        return static_cast<float>(b) - 128.0F;
    }
}

template <bool Signed>
inline void decode8_interleaved_cpu(const uint8_t* __restrict__ src,
                                    float* __restrict__ d0,
                                    float* __restrict__ d1,
                                    SizeType n,
                                    float im_sign) noexcept {
#pragma omp simd
    for (SizeType i = 0; i < n; ++i) {
        d0[2 * i]       = decode8_cpu<Signed>(src[4 * i]);
        d0[(2 * i) + 1] = im_sign * decode8_cpu<Signed>(src[(4 * i) + 1]);
        d1[2 * i]       = decode8_cpu<Signed>(src[(4 * i) + 2]);
        d1[(2 * i) + 1] = im_sign * decode8_cpu<Signed>(src[(4 * i) + 3]);
    }
}

[[nodiscard]] inline float load_f32_elem(const uint8_t* data,
                                         SizeType elem) noexcept {
    float v = 0.0F;
    std::memcpy(&v, data + (elem * sizeof(float)), sizeof(float));
    return v;
}

/// Decode `n` consecutive dual-pol complex samples starting at element offset
/// `base` into `pol0[0..n)` and `pol1[0..n)`, optionally conjugating imag by
/// `im_sign` (+1.0F or -1.0F). Bit-exact across all formats and axis orders.
inline void decode_baseband_block(const BasebandFormat& fmt,
                                  const BasebandDecodeTable& table,
                                  const uint8_t* __restrict__ data,
                                  SizeType base,
                                  const BasebandStrides& st,
                                  SizeType n,
                                  float im_sign,
                                  ComplexType* __restrict__ pol0,
                                  ComplexType* __restrict__ pol1) noexcept {
    const bool interleaved = (st.ri == 1 && st.pol == 2 && st.time == 4);
    if (fmt.nbits == 32) {
        if (interleaved) {
            const uint8_t* src = data + (base * sizeof(float));
            if (im_sign == 1.0F) {
                for (SizeType i = 0; i < n; ++i) {
                    std::memcpy(pol0 + i, src + (16 * i), sizeof(ComplexType));
                    std::memcpy(pol1 + i, src + (16 * i) + 8,
                                sizeof(ComplexType));
                }
            } else {
                for (SizeType i = 0; i < n; ++i) {
                    ComplexType c0{};
                    ComplexType c1{};
                    std::memcpy(&c0, src + (16 * i), sizeof(ComplexType));
                    std::memcpy(&c1, src + (16 * i) + 8, sizeof(ComplexType));
                    pol0[i] = {c0.real(), -c0.imag()};
                    pol1[i] = {c1.real(), -c1.imag()};
                }
            }
            return;
        }
        const SizeType ts = st.time;
        if (im_sign == 1.0F) {
            // Whole samples (RI is innermost at 32 bits), copied as bytes: the
            // caller has yet to replace NaN, undefined under -ffast-math.
            const uint8_t* src = data + (base * sizeof(float));
            for (SizeType i = 0; i < n; ++i) {
                const uint8_t* s0 = src + (i * ts * sizeof(float));
                std::memcpy(pol0 + i, s0, sizeof(ComplexType));
                std::memcpy(pol1 + i, s0 + (st.pol * sizeof(float)),
                            sizeof(ComplexType));
            }
            return;
        }
        for (SizeType i = 0; i < n; ++i) {
            const SizeType e0 = base + (i * ts);
            const SizeType e1 = e0 + st.pol;
            pol0[i]           = {load_f32_elem(data, e0),
                                 im_sign * load_f32_elem(data, e0 + st.ri)};
            pol1[i]           = {load_f32_elem(data, e1),
                                 im_sign * load_f32_elem(data, e1 + st.ri)};
        }
        return;
    }

    if (fmt.nbits == 8) {
        auto* d0 = reinterpret_cast<float*>(pol0);
        auto* d1 = reinterpret_cast<float*>(pol1);
        if (interleaved) {
            const uint8_t* __restrict__ src = data + base;
            if (fmt.is_signed) {
                decode8_interleaved_cpu<true>(src, d0, d1, n, im_sign);
            } else {
                decode8_interleaved_cpu<false>(src, d0, d1, n, im_sign);
            }
            return;
        }
        const uint8_t* p0 = data + base;
        const uint8_t* p1 = data + base + st.pol;
        const SizeType ts = st.time;
        const SizeType ri = st.ri;
        if (fmt.is_signed) {
            for (SizeType i = 0; i < n; ++i) {
                d0[2 * i] = decode8_cpu<true>(p0[i * ts]);
                d0[(2 * i) + 1] =
                    im_sign * decode8_cpu<true>(p0[(i * ts) + ri]);
                d1[2 * i] = decode8_cpu<true>(p1[i * ts]);
                d1[(2 * i) + 1] =
                    im_sign * decode8_cpu<true>(p1[(i * ts) + ri]);
            }
        } else {
            for (SizeType i = 0; i < n; ++i) {
                d0[2 * i] = decode8_cpu<false>(p0[i * ts]);
                d0[(2 * i) + 1] =
                    im_sign * decode8_cpu<false>(p0[(i * ts) + ri]);
                d1[2 * i] = decode8_cpu<false>(p1[i * ts]);
                d1[(2 * i) + 1] =
                    im_sign * decode8_cpu<false>(p1[(i * ts) + ri]);
            }
        }
        return;
    }

    const auto& v = table.value;
    if (fmt.nbits == 2) {
        if (interleaved && (base & 3U) == 0U) {
            // 1 byte holds all 4 values {re0, im0, re1, im1} in L1-resident LUT
            // row.
            const uint8_t* __restrict__ src = data + (base >> 2U);
            auto* d0                        = reinterpret_cast<float*>(pol0);
            auto* d1                        = reinterpret_cast<float*>(pol1);
            if (im_sign == 1.0F) {
                for (SizeType i = 0; i < n; ++i) {
                    const auto& row = v[src[i]];
                    d0[2 * i]       = row[0];
                    d0[(2 * i) + 1] = row[1];
                    d1[2 * i]       = row[2];
                    d1[(2 * i) + 1] = row[3];
                }
            } else {
                for (SizeType i = 0; i < n; ++i) {
                    const auto& row = v[src[i]];
                    d0[2 * i]       = row[0];
                    d0[(2 * i) + 1] = -row[1];
                    d1[2 * i]       = row[2];
                    d1[(2 * i) + 1] = -row[3];
                }
            }
            return;
        }
        for (SizeType i = 0; i < n; ++i) {
            const SizeType e0  = base + (i * st.time);
            const SizeType e0i = e0 + st.ri;
            const SizeType e1  = e0 + st.pol;
            const SizeType e1i = e1 + st.ri;
            pol0[i]            = {v[data[e0 >> 2U]][e0 & 3U],
                                  im_sign * v[data[e0i >> 2U]][e0i & 3U]};
            pol1[i]            = {v[data[e1 >> 2U]][e1 & 3U],
                                  im_sign * v[data[e1i >> 2U]][e1i & 3U]};
        }
        return;
    }

    // nbits == 4 (per_byte == 2)
    if (interleaved && (base & 1U) == 0U) {
        const uint8_t* __restrict__ src = data + (base >> 1U);
        auto* d0                        = reinterpret_cast<float*>(pol0);
        auto* d1                        = reinterpret_cast<float*>(pol1);
        if (im_sign == 1.0F) {
            for (SizeType i = 0; i < n; ++i) {
                const auto& r0  = v[src[2 * i]];
                const auto& r1  = v[src[(2 * i) + 1]];
                d0[2 * i]       = r0[0];
                d0[(2 * i) + 1] = r0[1];
                d1[2 * i]       = r1[0];
                d1[(2 * i) + 1] = r1[1];
            }
        } else {
            for (SizeType i = 0; i < n; ++i) {
                const auto& r0  = v[src[2 * i]];
                const auto& r1  = v[src[(2 * i) + 1]];
                d0[2 * i]       = r0[0];
                d0[(2 * i) + 1] = -r0[1];
                d1[2 * i]       = r1[0];
                d1[(2 * i) + 1] = -r1[1];
            }
        }
        return;
    }
    for (SizeType i = 0; i < n; ++i) {
        const SizeType e0  = base + (i * st.time);
        const SizeType e0i = e0 + st.ri;
        const SizeType e1  = e0 + st.pol;
        const SizeType e1i = e1 + st.ri;
        pol0[i]            = {v[data[e0 >> 1U]][e0 & 1U],
                              im_sign * v[data[e0i >> 1U]][e0i & 1U]};
        pol1[i]            = {v[data[e1 >> 1U]][e1 & 1U],
                              im_sign * v[data[e1i >> 1U]][e1i & 1U]};
    }
}

} // namespace dmt::utils
