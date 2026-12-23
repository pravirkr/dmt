#pragma once

// Baseband block layout (dmt::BasebandFormat) -> element strides and sample
// decoding, shared by the CPU and GPU unpackers.

#include <array>
#include <bit>
#include <complex>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

namespace dmt::utils {

template <typename DataType>
[[nodiscard]] inline std::span<const uint8_t>
as_baseband_bytes(std::span<const DataType> s) noexcept {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size_bytes()};
}

template <typename DataType>
[[nodiscard]] inline DeviceSpan<const uint8_t>
as_baseband_bytes(DeviceSpan<const DataType> s, std::string_view who) {
    if (s.count > std::numeric_limits<SizeType>::max() / sizeof(DataType)) {
        throw std::invalid_argument(
            fmt::format("{}: device span byte length overflows SizeType", who));
    }
    DeviceSpan<const uint8_t> out;
    out.handle      = s.handle;
    out.byte_offset = s.byte_offset;
    out.count       = s.count * sizeof(DataType);
    out.device      = s.device;
    return out;
}

template <typename DataType>
inline void check_baseband_input_type(const BasebandFormat& format,
                                      std::string_view who) {
    constexpr bool kIsFloat = std::is_same_v<DataType, std::complex<float>>;
    const bool want_float   = format.nbits == 32;
    if (kIsFloat != want_float) {
        throw std::invalid_argument(fmt::format(
            "{}: BasebandFormat nbits={} takes {} input", who, format.nbits,
            want_float ? "std::complex<float>" : "byte (char, int8, uint8)"));
    }
}

/// Axes of a baseband block.
enum class BasebandAxis : uint8_t { kPol = 0, kRI = 1, kTime = 2, kFreq = 3 };

/// Parsed axis order, outermost first.
using BasebandAxisOrder = std::array<BasebandAxis, 4>;

[[nodiscard]] inline BasebandAxisOrder
parse_baseband_order(std::string_view order) {
    BasebandAxisOrder axes{};
    SizeType n    = 0;
    unsigned seen = 0;
    for (SizeType i = 0; i < order.size();) {
        BasebandAxis ax{};
        if (order.substr(i, 2) == "RI") {
            ax = BasebandAxis::kRI;
            i += 2;
        } else if (order[i] == 'P') {
            ax = BasebandAxis::kPol;
            ++i;
        } else if (order[i] == 'T') {
            ax = BasebandAxis::kTime;
            ++i;
        } else if (order[i] == 'F') {
            ax = BasebandAxis::kFreq;
            ++i;
        } else {
            n = 5; // invalid token
            break;
        }
        const unsigned bit = 1U << static_cast<unsigned>(ax);
        if (n >= 4 || (seen & bit) != 0) {
            n = 5;
            break;
        }
        seen |= bit;
        axes[n++] = ax;
    }
    if (n != 4) {
        throw std::invalid_argument(fmt::format(
            "BasebandFormat: invalid order '{}'; expected a permutation of "
            "the tokens P, RI, T and F (e.g. 'FTPRI', 'PRITF', 'TFPRI')",
            order));
    }
    return axes;
}

inline void validate_baseband_format(const BasebandFormat& format) {
    const auto axes = parse_baseband_order(format.order);
    if (format.nbits != 2 && format.nbits != 4 && format.nbits != 8 &&
        format.nbits != 32) {
        throw std::invalid_argument(
            fmt::format("BasebandFormat: nbits={} unsupported (2, 4, 8 or 32)",
                        format.nbits));
    }
    if (format.nbits == 32 && axes[3] != BasebandAxis::kRI) {
        // Each (re, im) pair is one std::complex<float>.
        throw std::invalid_argument(fmt::format(
            "BasebandFormat: nbits=32 (complex float) needs RI innermost, "
            "got order '{}' (e.g. 'FTPRI', 'TFPRI')",
            format.order));
    }
    if (format.nbits == 2) {
        for (const float level : format.levels_2bit) {
            // Bit test: -ffast-math folds std::isfinite.
            const volatile auto bits = std::bit_cast<std::uint32_t>(level);
            if ((bits & 0x7F800000U) == 0x7F800000U) {
                throw std::invalid_argument(
                    "BasebandFormat: levels_2bit must be finite");
            }
        }
    }
}

/// Bytes of one block of @p nsamps samples and @p nsub subbands.
/// @throws std::invalid_argument if the bit count overflows SizeType.
[[nodiscard]] inline SizeType baseband_block_bytes(const BasebandFormat& format,
                                                   SizeType nsamps,
                                                   SizeType nsub) {
    // 2 pols x (re, im) of nbits per sample and subband.
    const auto bits = SizeType{4} * static_cast<SizeType>(format.nbits);
    if (bits != 0 && nsub != 0 &&
        nsamps > std::numeric_limits<SizeType>::max() / bits / nsub) {
        throw std::invalid_argument(fmt::format(
            "Baseband block of {} samples x {} subbands is too large", nsamps,
            nsub));
    }
    return (bits * nsamps * nsub) / 8;
}

/// Element strides (in elements, not bytes) of each axis for a block of
/// @p nsamps samples and @p nsub subbands.
struct BasebandStrides {
    SizeType pol;
    SizeType ri;
    SizeType time;
    SizeType freq;
};

[[nodiscard]] inline BasebandStrides
baseband_strides(const BasebandFormat& format, SizeType nsamps, SizeType nsub) {
    const auto axes = parse_baseband_order(format.order);
    std::array<SizeType, 4> size{};
    size[static_cast<unsigned>(BasebandAxis::kPol)]  = 2;
    size[static_cast<unsigned>(BasebandAxis::kRI)]   = 2;
    size[static_cast<unsigned>(BasebandAxis::kTime)] = nsamps;
    size[static_cast<unsigned>(BasebandAxis::kFreq)] = nsub;
    std::array<SizeType, 4> stride{};
    SizeType s = 1;
    for (SizeType i = 4; i-- > 0;) {
        stride[static_cast<unsigned>(axes[i])] = s;
        s *= size[static_cast<unsigned>(axes[i])];
    }
    return {.pol  = stride[0],
            .ri   = stride[1],
            .time = stride[2],
            .freq = stride[3]};
}

/// Byte -> decoded element values. A byte holds 8 / nbits elements; entry
/// [byte][k] is the k-th element (in memory order) of that byte.
struct BasebandDecodeTable {
    SizeType per_byte{1};
    std::array<std::array<float, 4>, 256> value{};
};

[[nodiscard]] inline BasebandDecodeTable
make_decode_table(const BasebandFormat& format) {
    validate_baseband_format(format);
    BasebandDecodeTable table;
    if (format.nbits == 32) {
        return table; // float32 elements: no codes to decode
    }
    table.per_byte       = 8 / format.nbits;
    const unsigned nbits = static_cast<unsigned>(format.nbits);
    const unsigned mask  = (1U << nbits) - 1U;
    for (unsigned byte = 0; byte < 256; ++byte) {
        for (unsigned k = 0; k < table.per_byte; ++k) {
            const unsigned shift =
                format.msb_first ? 8U - (nbits * (k + 1U)) : nbits * k;
            const unsigned code = (byte >> shift) & mask;
            float v             = 0.0F;
            if (nbits == 2) {
                v = format.levels_2bit[code];
            } else if (format.is_signed) {
                // Two's complement of nbits bits.
                const int half = 1 << (nbits - 1U);
                v = static_cast<float>(std::cmp_greater_equal(code, half)
                                           ? static_cast<int>(code) - (2 * half)
                                           : static_cast<int>(code));
            } else {
                v = static_cast<float>(static_cast<int>(code) -
                                       (1 << (nbits - 1U)));
            }
            table.value[byte][k] = v;
        }
    }
    return table;
}

} // namespace dmt::utils
