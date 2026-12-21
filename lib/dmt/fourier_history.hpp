#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/dm_utils.hpp"

namespace dmt::algorithms::detail {

/**
 * @brief Unified 16-word (64-byte) validated header for saved Fourier-domain
 * streaming histories (FDMTFFT and DDMTFFT), identical on CPU and GPU.
 *
 * Each word is stored as an exact float32 integer in [0, 65535] (safe under
 * -ffast-math, matching DDMT/SDMT and FDMT history headers):
 *  - [0]      magic ("FF" = 0x4646 for FDMTFFT, "DF" = 0x4446 for DDMTFFT)
 *  - [1]      version (1)
 *  - [2..5]   64-bit layout hash (band, geometry, overlap/context, mode/flags)
 *  - [6..9]   64-bit valid_len (DDMTFFT: 0 <= hist_len <= ctx; FDMTFFT: stream
 *             position / 0 on cold start)
 *  - [10]     flags (0 = float32 chronological payload)
 *  - [11..15] reserved (0)
 */
inline constexpr SizeType kFourierHistHeaderFloats = 16;
inline constexpr uint16_t kFDMTFFTHistMagic        = 0x4646U; // "FF"
inline constexpr uint16_t kDDMTFFTHistMagic        = 0x4446U; // "DF"
inline constexpr uint16_t kFourierHistVersion      = 1U;

[[nodiscard]] inline uint64_t fourier_hash_mix(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return x;
}

[[nodiscard]] inline uint64_t fdmt_fft_history_hash(const plans::FDMTPlan& plan,
                                                    SizeType nbeams,
                                                    bool use_box_smearing,
                                                    bool fractional_delays,
                                                    SizeType overlap,
                                                    SizeType guard,
                                                    SizeType latency) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    auto add   = [&](uint64_t v) noexcept {
        h = fourier_hash_mix(h ^ (v + 0x9E3779B97F4A7C15ULL));
    };
    add(kFDMTFFTHistMagic);
    add(nbeams);
    add(plan.get_nchans());
    add(overlap);
    add(guard);
    add(latency);
    add(use_box_smearing ? 1ULL : 0ULL);
    add(fractional_delays ? 1ULL : 0ULL);
    add(std::bit_cast<uint32_t>(plan.get_f_min()));
    add(std::bit_cast<uint32_t>(plan.get_f_max()));
    add(std::bit_cast<uint32_t>(plan.get_tsamp()));
    add(std::bit_cast<uint64_t>(plan.get_container().chan_dm));
    return h;
}

[[nodiscard]] inline uint64_t ddmt_fft_history_hash(const plans::DDMTPlan& plan,
                                                    SizeType nbeams,
                                                    SizeType guard,
                                                    SizeType offset,
                                                    SizeType max_delay,
                                                    SizeType ctx) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    auto add   = [&](uint64_t v) noexcept {
        h = fourier_hash_mix(h ^ (v + 0x9E3779B97F4A7C15ULL));
    };
    add(kDDMTFFTHistMagic);
    add(nbeams);
    add(plan.get_nchans());
    add(plan.get_nbits());
    add(guard);
    add(offset);
    add(max_delay);
    add(ctx);
    add(std::bit_cast<uint32_t>(plan.get_f_min()));
    add(std::bit_cast<uint32_t>(plan.get_f_max()));
    add(std::bit_cast<uint32_t>(plan.get_f_ref()));
    add(std::bit_cast<uint32_t>(plan.get_tsamp()));
    return h;
}

inline void write_fourier_history_header(std::span<float> header,
                                         uint16_t magic,
                                         uint64_t layout_hash,
                                         uint64_t valid_len,
                                         uint16_t flags = 0U) noexcept {
    std::array<uint16_t, kFourierHistHeaderFloats> w{};
    w[0] = magic;
    w[1] = kFourierHistVersion;
    for (SizeType i = 0; i < 4; ++i) {
        w[2 + i] = static_cast<uint16_t>((layout_hash >> (16U * i)) & 0xFFFFU);
        w[6 + i] = static_cast<uint16_t>((valid_len >> (16U * i)) & 0xFFFFU);
    }
    w[10] = flags;
    for (SizeType i = 0; i < kFourierHistHeaderFloats; ++i) {
        header[i] = static_cast<float>(w[i]);
    }
}

[[nodiscard]] inline uint64_t
check_fourier_history_header(std::span<const float> header,
                             uint16_t expected_magic,
                             uint64_t expected_hash,
                             SizeType max_valid_len,
                             bool check_valid_bound,
                             std::string_view name) {
    std::array<uint16_t, kFourierHistHeaderFloats> w{};
    for (SizeType i = 0; i < kFourierHistHeaderFloats; ++i) {
        const float x = header[i];
        if (!utils::is_finite_bits(x) || x < 0.0F || x > 65535.0F ||
            x != std::floor(x)) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: not a valid {} history buffer (invalid "
                "float header word)",
                name, name));
        }
        w[i] = static_cast<uint16_t>(x);
    }
    if (w[0] == 0U) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: buffer has no history header (a zeroed buffer "
            "is not a saved history; start cold with reset_history())",
            name));
    }
    if (w[0] != expected_magic) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: not a valid {} history buffer (bad header "
            "magic)",
            name, name));
    }
    if (w[1] != kFourierHistVersion) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: unsupported history version {} (expected {})",
            name, w[1], kFourierHistVersion));
    }
    uint64_t got_hash  = 0;
    uint64_t valid_len = 0;
    for (SizeType i = 0; i < 4; ++i) {
        got_hash |= static_cast<uint64_t>(w[2 + i]) << (16U * i);
        valid_len |= static_cast<uint64_t>(w[6 + i]) << (16U * i);
    }
    if (got_hash != expected_hash) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history was saved for a different configuration",
            name));
    }
    if (w[10] != 0U) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: unsupported history flags {}", name, w[10]));
    }
    for (SizeType i = 11; i < kFourierHistHeaderFloats; ++i) {
        if (w[i] != 0U) {
            throw std::invalid_argument(fmt::format(
                "{}::load_history: corrupted history header (nonzero reserved "
                "field)",
                name));
        }
    }
    if (check_valid_bound && valid_len > max_valid_len) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history length {} exceeds context {}", name,
            valid_len, max_valid_len));
    }
    return valid_len;
}

} // namespace dmt::algorithms::detail
