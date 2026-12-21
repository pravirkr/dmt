#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/dm_utils.hpp"

namespace dmt::algorithms::detail {

/**
 * @brief Validated binary header for saved DDMT / SDMT streaming histories.
 *
 * Layout: 16 words (64 bytes total), identical between CPU and GPU and
 * interchangeable between DDMT and SDMT for the same plan geometry:
 *  - Float plans (`nbits == 32`): 16 float32 words, each encoding an exact
 *    16-bit unsigned integer in [0, 65535] (safe under -ffast-math).
 *  - Packed plans (`nbits < 32`): 64 bytes = 16 little-endian uint32_t words
 *    carrying the exact same 16 16-bit fields (keeps 64-byte payload
 *    alignment).
 *
 * Word map:
 *  - [0]     magic ("DM" = 0x444D)
 *  - [1]     version (1)
 *  - [2..5]  64-bit layout hash (geometry + time_offset + max_delay + nbeams)
 *  - [6..9]  64-bit hist_len (0 <= hist_len <= max_delay; supports cold &
 *            partial-warmup snapshots)
 *  - [10..11] 32-bit row_bytes (padded row stride in bytes, 4-byte aligned)
 *  - [12..15] reserved (0)
 */
inline constexpr SizeType kDDMTHistHeaderFloats = 16;
inline constexpr SizeType kDDMTHistHeaderBytes  = 64;
inline constexpr uint16_t kDDMTHistMagic        = 0x444DU; // "DM"
inline constexpr uint16_t kDDMTHistVersion      = 1U;

/// Row stride in bytes for DDMT/SDMT history storage and snapshots.
/// Padded to a 4-byte (32-bit word) boundary so packed sub-byte junctions
/// never misalign across builds or vectorised copies.
[[nodiscard]] inline SizeType ddmt_history_row_bytes(SizeType max_delay,
                                                     SizeType nbits) noexcept {
    if (max_delay == 0) {
        return 0;
    }
    const SizeType raw = bit_pack_utils::row_bytes_for(max_delay, nbits);
    return ((raw + 3U) / 4U) * 4U;
}

[[nodiscard]] inline uint64_t ddmt_history_hash(const plans::DDMTPlan& plan,
                                                SizeType nbeams) noexcept {
    auto mix = [](uint64_t x) noexcept {
        x ^= x >> 30U;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27U;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31U;
        return x;
    };
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    auto add   = [&](uint64_t v) noexcept {
        h = mix(h ^ (v + 0x9E3779B97F4A7C15ULL));
    };
    const auto max_delay = plan.get_max_delay();
    const auto nbits     = plan.get_nbits();
    add(nbeams);
    add(plan.get_nchans());
    add(nbits);
    add(max_delay);
    add(plan.get_time_offset());
    add(ddmt_history_row_bytes(max_delay, nbits));
    add(std::bit_cast<uint32_t>(plan.get_f_min()));
    add(std::bit_cast<uint32_t>(plan.get_f_max()));
    add(std::bit_cast<uint32_t>(plan.get_f_ref()));
    add(std::bit_cast<uint32_t>(plan.get_tsamp()));
    return h;
}

inline std::array<uint16_t, kDDMTHistHeaderFloats> pack_ddmt_history_words(
    uint64_t layout_hash, uint64_t hist_len, SizeType row_bytes) noexcept {
    std::array<uint16_t, kDDMTHistHeaderFloats> w{};
    w[0] = kDDMTHistMagic;
    w[1] = kDDMTHistVersion;
    for (SizeType i = 0; i < 4; ++i) {
        w[2 + i] = static_cast<uint16_t>((layout_hash >> (16U * i)) & 0xFFFFU);
        w[6 + i] = static_cast<uint16_t>((hist_len >> (16U * i)) & 0xFFFFU);
    }
    const auto rb = static_cast<uint32_t>(row_bytes);
    w[10]         = static_cast<uint16_t>(rb & 0xFFFFU);
    w[11]         = static_cast<uint16_t>((rb >> 16U) & 0xFFFFU);
    return w;
}

inline void write_ddmt_history_header(std::span<float> header,
                                      uint64_t layout_hash,
                                      uint64_t hist_len,
                                      SizeType row_bytes) noexcept {
    const auto w = pack_ddmt_history_words(layout_hash, hist_len, row_bytes);
    for (SizeType i = 0; i < kDDMTHistHeaderFloats; ++i) {
        header[i] = static_cast<float>(w[i]);
    }
}

inline void write_ddmt_history_header(std::span<uint8_t> header,
                                      uint64_t layout_hash,
                                      uint64_t hist_len,
                                      SizeType row_bytes) noexcept {
    const auto w = pack_ddmt_history_words(layout_hash, hist_len, row_bytes);
    for (SizeType i = 0; i < kDDMTHistHeaderFloats; ++i) {
        const auto v = static_cast<uint32_t>(w[i]);
        // Little-endian encoding
        header[(4 * i) + 0] = static_cast<uint8_t>(v & 0xFFU);
        header[(4 * i) + 1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        header[(4 * i) + 2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
        header[(4 * i) + 3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
    }
}

[[nodiscard]] inline SizeType validate_ddmt_history_words(
    const std::array<uint16_t, kDDMTHistHeaderFloats>& w,
    uint64_t expected_hash,
    SizeType max_delay,
    SizeType expected_row_bytes,
    std::string_view name) {
    if (w[0] == 0U) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: buffer has no history header (a zeroed buffer "
            "is not a saved history; start cold with reset_history())",
            name));
    }
    if (w[0] != kDDMTHistMagic) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: not a valid DDMT/SDMT history buffer (bad "
            "header magic)",
            name));
    }
    if (w[1] != kDDMTHistVersion) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: unsupported history version {} (expected {})",
            name, w[1], kDDMTHistVersion));
    }
    uint64_t got_hash = 0;
    uint64_t hist_len = 0;
    for (SizeType i = 0; i < 4; ++i) {
        got_hash |= static_cast<uint64_t>(w[2 + i]) << (16U * i);
        hist_len |= static_cast<uint64_t>(w[6 + i]) << (16U * i);
    }
    const auto got_rb = static_cast<SizeType>(
        static_cast<uint32_t>(w[10]) | (static_cast<uint32_t>(w[11]) << 16U));
    if (got_hash != expected_hash || got_rb != expected_row_bytes) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history was saved for a different configuration "
            "(plan band, nchans, nbits, max_delay, f_ref, or nbeams)",
            name));
    }
    for (SizeType i = 12; i < kDDMTHistHeaderFloats; ++i) {
        if (w[i] != 0U) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: corrupted history header (nonzero reserved "
                "field)",
                name));
        }
    }
    if (hist_len > max_delay) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history length {} exceeds plan max_delay {}",
            name, hist_len, max_delay));
    }
    return static_cast<SizeType>(hist_len);
}

[[nodiscard]] inline SizeType
check_ddmt_history_header(std::span<const float> header,
                          uint64_t expected_hash,
                          SizeType max_delay,
                          SizeType expected_row_bytes,
                          std::string_view name) {
    std::array<uint16_t, kDDMTHistHeaderFloats> w{};
    for (SizeType i = 0; i < kDDMTHistHeaderFloats; ++i) {
        const float x = header[i];
        if (!utils::is_finite_bits(x) || x < 0.0F || x > 65535.0F ||
            x != std::floor(x)) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: not a valid DDMT/SDMT history buffer "
                "(invalid float header word)",
                name));
        }
        w[i] = static_cast<uint16_t>(x);
    }
    return validate_ddmt_history_words(w, expected_hash, max_delay,
                                       expected_row_bytes, name);
}

[[nodiscard]] inline SizeType
check_ddmt_history_header(std::span<const uint8_t> header,
                          uint64_t expected_hash,
                          SizeType max_delay,
                          SizeType expected_row_bytes,
                          std::string_view name) {
    std::array<uint16_t, kDDMTHistHeaderFloats> w{};
    for (SizeType i = 0; i < kDDMTHistHeaderFloats; ++i) {
        const uint32_t v = static_cast<uint32_t>(header[(4 * i) + 0]) |
                           (static_cast<uint32_t>(header[(4 * i) + 1]) << 8U) |
                           (static_cast<uint32_t>(header[(4 * i) + 2]) << 16U) |
                           (static_cast<uint32_t>(header[(4 * i) + 3]) << 24U);
        if (v > 0xFFFFU) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: not a valid DDMT/SDMT history buffer "
                "(invalid packed header word)",
                name));
        }
        w[i] = static_cast<uint16_t>(v);
    }
    return validate_ddmt_history_words(w, expected_hash, max_delay,
                                       expected_row_bytes, name);
}

} // namespace dmt::algorithms::detail
