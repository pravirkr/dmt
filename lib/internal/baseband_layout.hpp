#pragma once

// Baseband block layout (dmt::BasebandFormat) -> element strides and sample
// decoding, shared by the CPU and GPU unpackers.

#include <algorithm>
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
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/dm_utils.hpp"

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

/// The byte spans of one block's host groups.
template <typename DataType>
[[nodiscard]] inline std::vector<std::span<const uint8_t>>
as_baseband_byte_groups(std::span<const std::span<const DataType>> groups) {
    std::vector<std::span<const uint8_t>> bytes;
    bytes.reserve(groups.size());
    for (const auto& g : groups) {
        bytes.push_back(as_baseband_bytes(g));
    }
    return bytes;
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
            if (!utils::is_finite_bits(level)) {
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

/// a * b and a + b, rejecting a result SizeType cannot hold; `who` names the
/// class and `what` the quantity.
[[nodiscard]] inline SizeType checked_mul(std::string_view who,
                                          SizeType a,
                                          SizeType b,
                                          std::string_view what) {
    if (a != 0 && b > std::numeric_limits<SizeType>::max() / a) {
        throw std::invalid_argument(fmt::format(
            "{}: {} ({} x {}) overflows the index type", who, what, a, b));
    }
    return a * b;
}
[[nodiscard]] inline SizeType checked_add(std::string_view who,
                                          SizeType a,
                                          SizeType b,
                                          std::string_view what) {
    if (b > std::numeric_limits<SizeType>::max() - a) {
        throw std::invalid_argument(fmt::format(
            "{}: {} ({} + {}) overflows the index type", who, what, a, b));
    }
    return a + b;
}

/// Band edges in MHz.
struct BasebandBand {
    double f_min;
    double f_max;
};

/// Checks nsub, bw_sub and f_center and returns the band edges. The floats are
/// taken by reference: a NaN passed by value may be folded away under
/// -ffast-math.
[[nodiscard]] inline BasebandBand checked_band(std::string_view who,
                                               const float& f_center,
                                               const float& bw_sub,
                                               SizeType nsub) {
    if (nsub == 0) {
        throw std::invalid_argument(fmt::format("{}: nsub must be > 0", who));
    }
    if (!is_finite_bits(bw_sub) || bw_sub <= 0.0F) {
        throw std::invalid_argument(fmt::format("{}: bw_sub must be > 0", who));
    }
    const double bw = static_cast<double>(bw_sub) * static_cast<double>(nsub);
    const double f_min = static_cast<double>(f_center) - (bw / 2.0);
    const double f_max = static_cast<double>(f_center) + (bw / 2.0);
    if (!is_finite_bits(f_center) ||
        f_min < static_cast<double>(std::numeric_limits<float>::min())) {
        throw std::invalid_argument(fmt::format(
            "{}: f_center={} MHz leaves the band below 0 MHz (total bandwidth "
            "{} MHz)",
            who, f_center, bw));
    }
    if (!is_finite_bits(f_max) ||
        f_max > static_cast<double>(std::numeric_limits<float>::max()) ||
        !is_finite_bits(static_cast<float>(f_max))) {
        throw std::invalid_argument(fmt::format(
            "{}: upper band edge ({} MHz) exceeds float range", who, f_max));
    }
    return {.f_min = f_min, .f_max = f_max};
}

/// The subbands of each input group: `groups`, or one group of all `nsub`.
[[nodiscard]] inline std::vector<SizeType> resolve_subband_groups(
    std::string_view who, const std::vector<SizeType>& groups, SizeType nsub) {
    if (groups.empty()) {
        return {nsub};
    }
    SizeType sum = 0;
    for (const SizeType g : groups) {
        if (g == 0 || g > nsub - sum) {
            sum = 0;
            break;
        }
        sum += g;
    }
    if (sum != nsub) {
        throw std::invalid_argument(fmt::format(
            "{}: subband_groups must be positive and sum to nsub", who));
    }
    return groups;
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

/// Input groups of one baseband block.
struct BasebandGroups {
    std::vector<SizeType> groups;       ///< subbands per group
    std::vector<SizeType> group_offset; ///< input-order first subband
    std::vector<SizeType> sub_group;    ///< input-order subband -> group index
    std::vector<BasebandStrides> strides;
    std::vector<SizeType> input_bytes; ///< bytes per group
};

/// Layout of a block of @p nsamps samples in resolve_subband_groups() groups.
/// @throws std::invalid_argument if the block's bits overflow SizeType.
[[nodiscard]] inline BasebandGroups
make_baseband_groups(std::string_view who,
                     const BasebandFormat& format,
                     SizeType nsamps,
                     SizeType nsub,
                     const std::vector<SizeType>& groups) {
    BasebandGroups out;
    out.groups      = resolve_subband_groups(who, groups, nsub);
    SizeType offset = 0;
    for (const SizeType g : out.groups) {
        out.sub_group.insert(out.sub_group.end(), g, out.group_offset.size());
        out.group_offset.push_back(offset);
        out.strides.push_back(baseband_strides(format, nsamps, g));
        out.input_bytes.push_back(baseband_block_bytes(format, nsamps, g));
        offset += g;
    }
    static_cast<void>(baseband_block_bytes(format, nsamps, nsub));
    return out;
}

/// The elements of one subband of a host block.
struct BasebandSubbandRow {
    const uint8_t* data; ///< its group's bytes
    SizeType base;       ///< its first element
    const BasebandStrides* st;
};

/// Subband @p isub (ascending frequency) of a block with geometry @p geom
/// (a BasebandGroups with its `config`).
template <typename GeomT>
[[nodiscard]] BasebandSubbandRow
subband_row(const GeomT& geom,
            std::span<const std::span<const uint8_t>> groups,
            SizeType isub) noexcept {
    // Its place in the input's order.
    const SizeType m =
        geom.config.format.descending ? geom.config.nsub - 1 - isub : isub;
    const SizeType g = geom.sub_group[m];
    const auto& st   = geom.strides[g];
    return {.data = groups[g].data(),
            .base = (m - geom.group_offset[g]) * st.freq,
            .st   = &st};
}

/// @throws std::invalid_argument unless `groups` (host or device spans) are
/// one span of input_bytes[g] bytes per group.
template <typename SpanT>
void validate_input_groups(std::string_view who,
                           std::span<const SizeType> input_bytes,
                           std::span<const SpanT> groups) {
    if (groups.size() != input_bytes.size()) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} input group(s), got {}", who,
                        input_bytes.size(), groups.size()));
    }
    for (SizeType g = 0; g < groups.size(); ++g) {
        if (groups[g].size() != input_bytes[g]) {
            throw std::invalid_argument(
                fmt::format("{}: input group {} has {} bytes, expected {}", who,
                            g, groups[g].size(), input_bytes[g]));
        }
    }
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

/// Lowest and highest value of the encoding, which count as clips (float32
/// has none: the whole float range).
/// @throws std::invalid_argument as validate_baseband_format().
[[nodiscard]] inline std::pair<float, float>
baseband_level_range(const BasebandFormat& format) {
    validate_baseband_format(format);
    if (format.nbits == 32) {
        return {std::numeric_limits<float>::lowest(),
                std::numeric_limits<float>::max()};
    }
    if (format.nbits == 2) {
        const auto [lo, hi] = std::ranges::minmax(format.levels_2bit);
        return {lo, hi};
    }
    // Two's complement and offset binary cover the same values.
    const auto half = static_cast<float>(1U << (format.nbits - 1));
    return {-half, half - 1.0F};
}

} // namespace dmt::utils
