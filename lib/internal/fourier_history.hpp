#pragma once

#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/history_header.hpp"
#include "lib/internal/plan_hasher.hpp"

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
 *  - [6..9]   64-bit valid_len (DDMTFFT: 0 <= hist_len <= ctx; FDMTFFT:
 *             reserved, 0)
 *  - [10]     flags (0 = float32 chronological payload)
 *  - [11..15] reserved (0)
 */
inline constexpr SizeType kFourierHistHeaderFloats = 16;
inline constexpr uint16_t kFDMTFFTHistMagic        = 0x4646U; // "FF"
inline constexpr uint16_t kDDMTFFTHistMagic        = 0x4446U; // "DF"
inline constexpr uint16_t kFourierHistVersion      = 1U;

[[nodiscard]] inline uint64_t fdmt_fft_history_hash(const plans::FDMTPlan& plan,
                                                    SizeType nbeams,
                                                    bool use_box_smearing,
                                                    bool fractional_delays,
                                                    SizeType overlap,
                                                    SizeType guard,
                                                    SizeType latency) noexcept {
    PlanHasher h;
    h.add(kFDMTFFTHistMagic);
    h.add(nbeams);
    h.add(plan.get_nchans());
    h.add(overlap);
    h.add(guard);
    h.add(latency);
    h.add(use_box_smearing ? 1ULL : 0ULL);
    h.add(fractional_delays ? 1ULL : 0ULL);
    h.add(std::bit_cast<uint32_t>(plan.get_f_min()));
    h.add(std::bit_cast<uint32_t>(plan.get_f_max()));
    h.add(std::bit_cast<uint32_t>(plan.get_tsamp()));
    h.add(std::bit_cast<uint64_t>(plan.get_container().chan_dm));
    return h.h;
}

[[nodiscard]] inline uint64_t ddmt_fft_history_hash(const plans::DDMTPlan& plan,
                                                    SizeType nbeams,
                                                    SizeType guard,
                                                    SizeType offset,
                                                    SizeType max_delay,
                                                    SizeType ctx) noexcept {
    PlanHasher h;
    h.add(kDDMTFFTHistMagic);
    h.add(nbeams);
    h.add(plan.get_nchans());
    h.add(plan.get_nbits());
    h.add(guard);
    h.add(offset);
    h.add(max_delay);
    h.add(ctx);
    h.add(std::bit_cast<uint32_t>(plan.get_f_min()));
    h.add(std::bit_cast<uint32_t>(plan.get_f_max()));
    h.add(std::bit_cast<uint32_t>(plan.get_f_ref()));
    h.add(std::bit_cast<uint32_t>(plan.get_tsamp()));
    return h.h;
}

inline void write_fourier_history_header(std::span<float> header,
                                         uint16_t magic,
                                         uint64_t layout_hash,
                                         uint64_t valid_len) noexcept {
    store_history_words(header, pack_history_words(magic, kFourierHistVersion,
                                                   layout_hash, valid_len));
}

[[nodiscard]] inline uint64_t
check_fourier_history_header(std::span<const float> header,
                             uint16_t expected_magic,
                             uint64_t expected_hash,
                             SizeType max_valid_len,
                             bool check_valid_bound,
                             std::string_view name) {
    const auto w = load_history_words(header, name, name);
    check_history_prologue(w, expected_magic, kFourierHistVersion, name, name);
    const uint64_t got_hash  = history_u64(w, 2);
    const uint64_t valid_len = history_u64(w, 6);
    if (got_hash != expected_hash) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history was saved for a different configuration",
            name));
    }
    if (w[10] != 0U) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: unsupported history flags {}", name, w[10]));
    }
    check_history_reserved(w, 11, name);
    if (check_valid_bound && valid_len > max_valid_len) {
        throw std::invalid_argument(fmt::format(
            "{}::load_history: history length {} exceeds context {}", name,
            valid_len, max_valid_len));
    }
    return valid_len;
}

} // namespace dmt::algorithms::detail
