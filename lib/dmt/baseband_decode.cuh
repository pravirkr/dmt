#pragma once

// Shared GPU baseband sample decoders for BasebandUnpackerCUDA,
// BasebandDechirp (GPU) and BasebandFilterbank (GPU).
//
// Register-only decoding for all supported bit widths (2, 4, 8, 32): zero
// global LUT buffers, coalesced uint32_t (8-bit) / 1-byte (2-bit) / 2-byte
// (4-bit) / float4 (32-bit) fast paths for contiguous (ri == 1, pol == 2)
// layouts, and shift/mask generic fallback for arbitrary axis orders.

#include <cstdint>

#include "dmt/common/baseband.hpp"

#include "dmt/baseband_layout.hpp"
#include "dmt/gpu_compat.cuh"

namespace dmt::utils {

enum class BasebandDec : uint8_t {
    kS8,
    kU8,
    kB2,
    kB4,
    kF32,
    kGeneric,
};

struct BasebandDecodeParams {
    float4 levels_2bit{};
    unsigned nbits{8};
    bool is_signed{true};
    bool msb_first{true};
};

[[nodiscard]] inline BasebandDecodeParams
make_decode_params(const BasebandFormat& fmt) noexcept {
    return {.levels_2bit = {fmt.levels_2bit[0], fmt.levels_2bit[1],
                            fmt.levels_2bit[2], fmt.levels_2bit[3]},
            .nbits       = static_cast<unsigned>(fmt.nbits),
            .is_signed   = fmt.is_signed,
            .msb_first   = fmt.msb_first};
}

[[nodiscard]] inline BasebandDec
classify_baseband_dec(const BasebandFormat& fmt,
                      const BasebandStrides& st) noexcept {
    if (st.ri == 1 && st.pol == 2) {
        if (fmt.nbits == 8) {
            return fmt.is_signed ? BasebandDec::kS8 : BasebandDec::kU8;
        }
        if (fmt.nbits == 2 && (st.time & 3U) == 0U && (st.freq & 3U) == 0U) {
            return BasebandDec::kB2;
        }
        if (fmt.nbits == 4 && (st.time & 1U) == 0U && (st.freq & 1U) == 0U) {
            return BasebandDec::kB4;
        }
        if (fmt.nbits == 32) {
            return BasebandDec::kF32;
        }
    }
    return BasebandDec::kGeneric;
}

__device__ __forceinline__ float select_2bit(float4 lv, unsigned c) noexcept {
    const float lo = (c & 1U) != 0U ? lv.y : lv.x;
    const float hi = (c & 1U) != 0U ? lv.w : lv.z;
    return (c & 2U) != 0U ? hi : lo;
}

__device__ __forceinline__ float decode4_code(unsigned c,
                                              bool is_signed) noexcept {
    if (is_signed) {
        const int s =
            (c >= 8U) ? static_cast<int>(c) - 16 : static_cast<int>(c);
        return static_cast<float>(s);
    }
    return static_cast<float>(static_cast<int>(c) - 8);
}

__device__ __forceinline__ float decode8_byte(uint8_t b,
                                              bool is_signed) noexcept {
    return is_signed ? static_cast<float>(static_cast<int8_t>(b))
                     : static_cast<float>(b) - 128.0F;
}

__device__ __forceinline__ float
decode_baseband_elem(const uint8_t* __restrict__ data,
                     uint64_t e,
                     const BasebandDecodeParams& p) noexcept {
    if (p.nbits == 32U) {
        return __ldg(reinterpret_cast<const float*>(data) + e);
    }
    if (p.nbits == 8U) {
        return decode8_byte(data[e], p.is_signed);
    }
    if (p.nbits == 4U) {
        const uint8_t byte = data[e >> 1U];
        const unsigned k   = static_cast<unsigned>(e & 1U);
        const unsigned sh  = p.msb_first ? (4U - (4U * k)) : (4U * k);
        return decode4_code((byte >> sh) & 15U, p.is_signed);
    }
    // nbits == 2
    const uint8_t byte = data[e >> 2U];
    const unsigned k   = static_cast<unsigned>(e & 3U);
    const unsigned sh  = p.msb_first ? (6U - (2U * k)) : (2U * k);
    return select_2bit(p.levels_2bit, (byte >> sh) & 3U);
}

__device__ __forceinline__ void
decode_baseband_sample_slow(const uint8_t* __restrict__ data,
                            uint64_t e0,
                            uint64_t pol_stride,
                            uint64_t ri_stride,
                            const BasebandDecodeParams& p,
                            float& a0,
                            float& b0,
                            float& a1,
                            float& b1) noexcept {
    if (ri_stride == 1U && pol_stride == 2U) {
        if (p.nbits == 2U && (e0 & 3U) == 0U) {
            const uint8_t byte = data[e0 >> 2U];
            if (p.msb_first) {
                a0 = select_2bit(p.levels_2bit, (byte >> 6U) & 3U);
                b0 = select_2bit(p.levels_2bit, (byte >> 4U) & 3U);
                a1 = select_2bit(p.levels_2bit, (byte >> 2U) & 3U);
                b1 = select_2bit(p.levels_2bit, byte & 3U);
            } else {
                a0 = select_2bit(p.levels_2bit, byte & 3U);
                b0 = select_2bit(p.levels_2bit, (byte >> 2U) & 3U);
                a1 = select_2bit(p.levels_2bit, (byte >> 4U) & 3U);
                b1 = select_2bit(p.levels_2bit, (byte >> 6U) & 3U);
            }
            return;
        }
        if (p.nbits == 4U && (e0 & 1U) == 0U) {
            const uint8_t* ptr = data + (e0 >> 1U);
            const uint8_t x0   = ptr[0];
            const uint8_t x1   = ptr[1];
            if (p.msb_first) {
                a0 = decode4_code(x0 >> 4U, p.is_signed);
                b0 = decode4_code(x0 & 15U, p.is_signed);
                a1 = decode4_code(x1 >> 4U, p.is_signed);
                b1 = decode4_code(x1 & 15U, p.is_signed);
            } else {
                a0 = decode4_code(x0 & 15U, p.is_signed);
                b0 = decode4_code(x0 >> 4U, p.is_signed);
                a1 = decode4_code(x1 & 15U, p.is_signed);
                b1 = decode4_code(x1 >> 4U, p.is_signed);
            }
            return;
        }
        if (p.nbits == 32U) {
            const auto* fp = reinterpret_cast<const float*>(data) + e0;
            if ((reinterpret_cast<uintptr_t>(fp) & 15U) == 0U) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(fp));
                a0             = v.x;
                b0             = v.y;
                a1             = v.z;
                b1             = v.w;
            } else {
                a0 = __ldg(fp);
                b0 = __ldg(fp + 1);
                a1 = __ldg(fp + 2);
                b1 = __ldg(fp + 3);
            }
            return;
        }
    }
    const uint64_t e1 = e0 + pol_stride;
    a0                = decode_baseband_elem(data, e0, p);
    b0                = decode_baseband_elem(data, e0 + ri_stride, p);
    a1                = decode_baseband_elem(data, e1, p);
    b1                = decode_baseband_elem(data, e1 + ri_stride, p);
}

// Compile-time specialized fast decoder for single-kernel launch dispatch
// (BasebandUnpackerCUDA): zero runtime nbits/layout branches and zero
// unused registers.
template <BasebandDec D>
__device__ __forceinline__ void
decode_baseband_sample_t(const uint8_t* __restrict__ data,
                         uint64_t e0,
                         uint64_t pol_stride,
                         uint64_t ri_stride,
                         const BasebandDecodeParams& p,
                         float& a0,
                         float& b0,
                         float& a1,
                         float& b1) noexcept {
    if constexpr (D == BasebandDec::kS8) {
        const uint8_t* ptr = data + e0;
        if ((reinterpret_cast<uintptr_t>(ptr) & 3U) == 0U) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(ptr);
            a0 = static_cast<float>(static_cast<int8_t>(w & 0xFFU));
            b0 = static_cast<float>(static_cast<int8_t>((w >> 8U) & 0xFFU));
            a1 = static_cast<float>(static_cast<int8_t>((w >> 16U) & 0xFFU));
            b1 = static_cast<float>(static_cast<int8_t>(w >> 24U));
        } else {
            a0 = static_cast<float>(static_cast<int8_t>(ptr[0]));
            b0 = static_cast<float>(static_cast<int8_t>(ptr[1]));
            a1 = static_cast<float>(static_cast<int8_t>(ptr[2]));
            b1 = static_cast<float>(static_cast<int8_t>(ptr[3]));
        }
    } else if constexpr (D == BasebandDec::kU8) {
        const uint8_t* ptr = data + e0;
        if ((reinterpret_cast<uintptr_t>(ptr) & 3U) == 0U) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(ptr);
            a0               = static_cast<float>(w & 0xFFU) - 128.0F;
            b0               = static_cast<float>((w >> 8U) & 0xFFU) - 128.0F;
            a1               = static_cast<float>((w >> 16U) & 0xFFU) - 128.0F;
            b1               = static_cast<float>(w >> 24U) - 128.0F;
        } else {
            a0 = static_cast<float>(ptr[0]) - 128.0F;
            b0 = static_cast<float>(ptr[1]) - 128.0F;
            a1 = static_cast<float>(ptr[2]) - 128.0F;
            b1 = static_cast<float>(ptr[3]) - 128.0F;
        }
    } else if constexpr (D == BasebandDec::kB2) {
        const uint8_t byte = data[e0 >> 2U];
        if (p.msb_first) {
            a0 = select_2bit(p.levels_2bit, (byte >> 6U) & 3U);
            b0 = select_2bit(p.levels_2bit, (byte >> 4U) & 3U);
            a1 = select_2bit(p.levels_2bit, (byte >> 2U) & 3U);
            b1 = select_2bit(p.levels_2bit, byte & 3U);
        } else {
            a0 = select_2bit(p.levels_2bit, byte & 3U);
            b0 = select_2bit(p.levels_2bit, (byte >> 2U) & 3U);
            a1 = select_2bit(p.levels_2bit, (byte >> 4U) & 3U);
            b1 = select_2bit(p.levels_2bit, (byte >> 6U) & 3U);
        }
    } else if constexpr (D == BasebandDec::kB4) {
        const uint8_t* ptr = data + (e0 >> 1U);
        const uint8_t x0   = ptr[0];
        const uint8_t x1   = ptr[1];
        if (p.msb_first) {
            a0 = decode4_code(x0 >> 4U, p.is_signed);
            b0 = decode4_code(x0 & 15U, p.is_signed);
            a1 = decode4_code(x1 >> 4U, p.is_signed);
            b1 = decode4_code(x1 & 15U, p.is_signed);
        } else {
            a0 = decode4_code(x0 & 15U, p.is_signed);
            b0 = decode4_code(x0 >> 4U, p.is_signed);
            a1 = decode4_code(x1 & 15U, p.is_signed);
            b1 = decode4_code(x1 >> 4U, p.is_signed);
        }
    } else if constexpr (D == BasebandDec::kF32) {
        const auto* fp = reinterpret_cast<const float*>(data) + e0;
        if ((reinterpret_cast<uintptr_t>(fp) & 15U) == 0U) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(fp));
            a0             = v.x;
            b0             = v.y;
            a1             = v.z;
            b1             = v.w;
        } else {
            a0 = __ldg(fp);
            b0 = __ldg(fp + 1);
            a1 = __ldg(fp + 2);
            b1 = __ldg(fp + 3);
        }
    } else {
        const uint64_t e1 = e0 + pol_stride;
        a0                = decode_baseband_elem(data, e0, p);
        b0                = decode_baseband_elem(data, e0 + ri_stride, p);
        a1                = decode_baseband_elem(data, e1, p);
        b1                = decode_baseband_elem(data, e1 + ri_stride, p);
    }
}

// Inline 8-bit fast path + out-of-line slow path for multi-instantiation
// fused kernels (e.g. BasebandFilterbank pow2 templates) so 8-bit kernels
// keep minimal register pressure without multiplying template instantiations.
__device__ __forceinline__ void
decode_baseband_sample(const uint8_t* __restrict__ data,
                       uint64_t e0,
                       uint64_t pol_stride,
                       uint64_t ri_stride,
                       const BasebandDecodeParams& p,
                       float& a0,
                       float& b0,
                       float& a1,
                       float& b1) noexcept {
    if (p.nbits == 8U && ri_stride == 1U && pol_stride == 2U) {
        const uint8_t* ptr = data + e0;
        if (p.is_signed) {
            a0 = static_cast<float>(static_cast<int8_t>(ptr[0]));
            b0 = static_cast<float>(static_cast<int8_t>(ptr[1]));
            a1 = static_cast<float>(static_cast<int8_t>(ptr[2]));
            b1 = static_cast<float>(static_cast<int8_t>(ptr[3]));
        } else {
            a0 = static_cast<float>(ptr[0]) - 128.0F;
            b0 = static_cast<float>(ptr[1]) - 128.0F;
            a1 = static_cast<float>(ptr[2]) - 128.0F;
            b1 = static_cast<float>(ptr[3]) - 128.0F;
        }
        return;
    }
    decode_baseband_sample_slow(data, e0, pol_stride, ri_stride, p, a0, b0, a1,
                                b1);
}

} // namespace dmt::utils
