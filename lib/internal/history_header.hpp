#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "dmt/common/types.hpp"

#include "lib/internal/dm_utils.hpp"

// The 16-word header of saved delay-table (ddmt_history.hpp) and Fourier
// (fourier_history.hpp) histories: magic, version, a 64-bit layout hash, a
// 64-bit length, then words of the format's own (0 when unused).

namespace dmt::algorithms::detail {

using HistHeaderWords = std::array<uint16_t, 16>;

[[nodiscard]] inline HistHeaderWords pack_history_words(
    uint16_t magic, uint16_t version, uint64_t hash, uint64_t length) noexcept {
    HistHeaderWords w{magic, version};
    for (SizeType i = 0; i < 4; ++i) {
        w[2 + i] = static_cast<uint16_t>((hash >> (16U * i)) & 0xFFFFU);
        w[6 + i] = static_cast<uint16_t>((length >> (16U * i)) & 0xFFFFU);
    }
    return w;
}

/// The 64-bit field stored in words at .. at + 3.
[[nodiscard]] inline uint64_t history_u64(const HistHeaderWords& w,
                                          SizeType at) noexcept {
    uint64_t v = 0;
    for (SizeType i = 0; i < 4; ++i) {
        v |= static_cast<uint64_t>(w[at + i]) << (16U * i);
    }
    return v;
}

/// Stores each word as an exact float (safe under -ffast-math).
inline void store_history_words(std::span<float> header,
                                const HistHeaderWords& w) noexcept {
    for (SizeType i = 0; i < w.size(); ++i) {
        header[i] = static_cast<float>(w[i]);
    }
}

/// Words of a float header. `name`: the class; `label`: the history kind.
[[nodiscard]] inline HistHeaderWords
load_history_words(std::span<const float> header,
                   std::string_view name,
                   std::string_view label) {
    HistHeaderWords w{};
    for (SizeType i = 0; i < w.size(); ++i) {
        const float x = header[i];
        if (!utils::is_finite_bits(x) || x < 0.0F || x > 65535.0F ||
            x != std::floor(x)) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: not a valid {} history buffer (invalid "
                "float header word)",
                name, label));
        }
        w[i] = static_cast<uint16_t>(x);
    }
    return w;
}

inline void check_history_prologue(const HistHeaderWords& w,
                                   uint16_t magic,
                                   uint16_t version,
                                   std::string_view name,
                                   std::string_view label) {
    if (w[0] == 0U) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: buffer has no history header (a zeroed buffer "
            "is not a saved history; start cold with reset_history())",
            name));
    }
    if (w[0] != magic) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: not a valid {} history buffer (bad header "
            "magic)",
            name, label));
    }
    if (w[1] != version) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: unsupported history version {} (expected {})",
            name, w[1], version));
    }
}

inline void check_history_reserved(const HistHeaderWords& w,
                                   SizeType from,
                                   std::string_view name) {
    for (SizeType i = from; i < w.size(); ++i) {
        if (w[i] != 0U) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: corrupted history header (nonzero reserved "
                "field)",
                name));
        }
    }
}

} // namespace dmt::algorithms::detail
