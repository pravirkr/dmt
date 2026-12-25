#pragma once

// Shared geometry validation, Hann window and helpers for BasebandFilterbank
// (facade, CPU engine and GPU engine).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/common/types.hpp"

#include "dmt/baseband_layout.hpp"
#include "dmt/dm_utils.hpp"

namespace dmt::algorithms::detail {

inline constexpr SizeType kFilterbankMinNv = 1;
inline constexpr SizeType kFilterbankMaxNv = 4096;

/// Validated geometry shared by the BasebandFilterbank facade and engines.
struct BasebandFilterbankGeometry : utils::BasebandGroups {
    BasebandFilterbankConfig config;
    float f_min{};
    float f_max{};
    double f_min_d{};
    double tbin{};
    double df{};
    double tsamp{};
    double output_time_offset{};
    SizeType n_v{};
    SizeType hop{};
    SizeType nframes{};
    SizeType tscrunch{};
    SizeType nout{};
    SizeType nchans{};
    SizeType npol{};
    SizeType output_size{};
    SizeType stride_nsamps{};
};

inline constexpr std::string_view kFilterbankName = "BasebandFilterbank";

[[nodiscard]] inline BasebandFilterbankGeometry
make_filterbank_geometry(const BasebandFilterbankConfig& config) {
    const auto [f_min, f_max] = utils::checked_band(
        kFilterbankName, config.f_center, config.bw_sub, config.nsub);
    if (config.n_v < kFilterbankMinNv || config.n_v > kFilterbankMaxNv) {
        throw std::invalid_argument(fmt::format(
            "BasebandFilterbank: n_v={} must be an integer in [{}, {}]",
            config.n_v, kFilterbankMinNv, kFilterbankMaxNv));
    }
    if (config.block_nsamps < config.n_v) {
        throw std::invalid_argument(
            fmt::format("BasebandFilterbank: block_nsamps={} must be >= n_v={}",
                        config.block_nsamps, config.n_v));
    }
    utils::validate_baseband_format(config.format);

    BasebandFilterbankGeometry g;
    static_cast<utils::BasebandGroups&>(g) = utils::make_baseband_groups(
        kFilterbankName, config.format, config.block_nsamps, config.nsub,
        config.subband_groups);
    g.config = config;

    g.f_min   = static_cast<float>(f_min);
    g.f_max   = static_cast<float>(f_max);
    g.f_min_d = f_min;
    g.tbin    = 1.0 / (static_cast<double>(config.bw_sub) * 1.0E6);
    g.n_v     = config.n_v;
    g.hop     = std::max<SizeType>(1, config.n_v / 2);
    g.df = static_cast<double>(config.bw_sub) / static_cast<double>(config.n_v);
    g.nframes  = ((config.block_nsamps - g.n_v) / g.hop) + 1;
    g.tscrunch = config.tscrunch == 0 ? g.nframes : config.tscrunch;
    if (g.tscrunch > g.nframes) {
        throw std::invalid_argument(fmt::format(
            "BasebandFilterbank: tscrunch={} exceeds available frames {} "
            "(block_nsamps={}, n_v={})",
            config.tscrunch, g.nframes, config.block_nsamps, g.n_v));
    }
    g.nout         = g.nframes / g.tscrunch;
    const auto mul = [](SizeType a, SizeType b, std::string_view what) {
        return utils::checked_mul(kFilterbankName, a, b, what);
    };
    g.nchans      = mul(config.nsub, g.n_v, "nsub * n_v channels");
    g.npol        = config.per_pol ? 2 : 1;
    g.output_size = mul(mul(g.npol, g.nout, "npol * output_nsamps"), g.nchans,
                        "output size");
    static_cast<void>(mul(g.output_size, sizeof(float), "output bytes"));
    g.stride_nsamps =
        mul(mul(g.nout, g.tscrunch, "frames used"), g.hop, "stride_nsamps");
    g.tsamp =
        static_cast<double>(g.tscrunch) * static_cast<double>(g.hop) * g.tbin;
    g.output_time_offset = 0.5 *
                           (static_cast<double>((g.tscrunch - 1) * g.hop) +
                            static_cast<double>(g.n_v - 1)) *
                           g.tbin;
    return g;
}

/// Power-normalised midpoint-sampled Hann window of length `n_v`, multiplied
/// by the half-bin frequency shift `exp(-i * pi * idx / n_v)` when `n_v` is
/// even so that fftshifted channels tile each subband edge-to-edge at centres
/// `f_min + (c + 0.5) * df` (odd `n_v` is already edge-aligned with no shift):
///   w_raw[idx] = 0.5 * (1 - cos(2*pi*(idx + 0.5) / n_v))
///   w[idx]     = w_raw[idx] / sqrt(n_v * sum_j w_raw[j]^2).
/// By Parseval's theorem, sum_k |FFT(w_c * x)[k]|^2 =
/// (sum_idx w_raw[idx]^2 |x[idx]|^2) / sum_j w_raw[j]^2.
[[nodiscard]] inline std::vector<ComplexType>
make_channel_window(SizeType n_v) {
    std::vector<double> raw(n_v);
    double sum_w2 = 0.0;
    for (SizeType i = 0; i < n_v; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * std::numbers::pi *
                                               (static_cast<double>(i) + 0.5) /
                                               static_cast<double>(n_v)));
        raw[i]         = w;
        sum_w2 += w * w;
    }
    const double scale    = 1.0 / std::sqrt(static_cast<double>(n_v) * sum_w2);
    const bool shift_half = (n_v % 2) == 0;
    std::vector<ComplexType> out(n_v);
    for (SizeType i = 0; i < n_v; ++i) {
        const double mag = raw[i] * scale;
        if (shift_half) {
            const double ang = -std::numbers::pi * static_cast<double>(i) /
                               static_cast<double>(n_v);
            out[i]           = {static_cast<float>(mag * std::cos(ang)),
                                static_cast<float>(mag * std::sin(ang))};
        } else {
            out[i] = {static_cast<float>(mag), 0.0F};
        }
    }
    return out;
}

template <typename SpanT>
inline void validate_filterbank_groups(const BasebandFilterbankGeometry& geom,
                                       std::span<const SpanT> groups) {
    utils::validate_input_groups(kFilterbankName, geom.input_bytes, groups);
}

inline void validate_filterbank_output(const BasebandFilterbankGeometry& geom,
                                       SizeType out_size) {
    if (out_size < geom.output_size) {
        throw std::invalid_argument(fmt::format(
            "BasebandFilterbank: output buffer too small. Expected at least {} "
            "(get_output_size()), got {}",
            geom.output_size, out_size));
    }
}

} // namespace dmt::algorithms::detail
