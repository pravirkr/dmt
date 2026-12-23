#pragma once

// Shared geometry validation, overlap-save planning, read offsets and helpers
// for BasebandDechirp (facade, CPU engine and GPU engine).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/common/types.hpp"

#include "dmt/baseband_layout.hpp"
#include "dmt/dm_utils.hpp"

namespace dmt::algorithms::detail {

/// Minimum automatic overlap-save FFT length when dm_ref is small or zero.
inline constexpr SizeType kDechirpMinAutoNbin = 1024;

/// Validated geometry shared by the BasebandDechirp facade and engines.
struct BasebandDechirpGeometry {
    BasebandDechirpConfig config;
    std::vector<SizeType> groups;
    std::vector<SizeType> group_offset; // input-order first subband of group g
    std::vector<SizeType> sub_group;    // input-order subband m -> group index
    std::vector<utils::BasebandStrides> strides;
    std::vector<SizeType> input_bytes;  // bytes per group
    std::vector<SizeType> read_offsets; // input subband order, raw samples
    std::vector<double> f_sub;          // ascending subband centres, MHz
    std::vector<double> chirp_coeff;    // -1e6 * K * dm_ref / f_sub^2 (asc)
    std::vector<double> r_sub;          // fractional alignment shift (asc)
    float f_min{};
    float f_max{};
    double f_min_d{};
    double tbin{};
    double output_time_offset{};
    SizeType noverlap{};
    SizeType nbin{};
    SizeType step{};
    SizeType block_nsamps{};
    SizeType output_nsamps{};
    SizeType stride_nsamps{};
    SizeType nfft{};
    SizeType output_size{}; // nsub * output_nsamps * 2 (ComplexType count)
};

inline SizeType dc_checked_mul(SizeType a, SizeType b, std::string_view what) {
    if (a != 0 && b > std::numeric_limits<SizeType>::max() / a) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: {} ({} x {}) overflows the index type", what, a,
            b));
    }
    return a * b;
}

inline SizeType dc_checked_add(SizeType a, SizeType b, std::string_view what) {
    if (b > std::numeric_limits<SizeType>::max() - a) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: {} ({} + {}) overflows the index type", what, a,
            b));
    }
    return a + b;
}

/// Worst-case intra-subband half-spread plus Fresnel guard (raw samples).
[[nodiscard]] inline SizeType compute_dechirp_noverlap(float f_center,
                                                       float bw_sub,
                                                       SizeType nsub,
                                                       float dm_ref) {
    const auto finite = [](double v) { return utils::is_finite_bits(v); };
    if (nsub == 0) {
        throw std::invalid_argument("BasebandDechirp: nsub must be > 0");
    }
    if (!finite(bw_sub) || bw_sub <= 0.0F) {
        throw std::invalid_argument("BasebandDechirp: bw_sub must be > 0");
    }
    if (!finite(dm_ref) || dm_ref < 0.0F) {
        throw std::invalid_argument("BasebandDechirp: dm_ref must be >= 0");
    }
    const double bw = static_cast<double>(bw_sub) * static_cast<double>(nsub);
    const double f_min = static_cast<double>(f_center) - (bw / 2.0);
    const double f_max = static_cast<double>(f_center) + (bw / 2.0);
    if (!finite(f_center) ||
        f_min < static_cast<double>(std::numeric_limits<float>::min())) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: f_center={} MHz leaves the band below 0 MHz "
            "(total bandwidth {} MHz)",
            f_center, bw));
    }
    if (!finite(f_max) ||
        f_max > static_cast<double>(std::numeric_limits<float>::max()) ||
        !utils::is_finite_bits(static_cast<float>(f_max))) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: upper band edge ({} MHz) exceeds float range",
            f_max));
    }
    if (dm_ref == 0.0F) {
        return 0;
    }
    const double tbin   = 1.0 / (static_cast<double>(bw_sub) * 1.0E6);
    const double f_sub0 = f_min + (0.5 * static_cast<double>(bw_sub));
    const double tau_lo =
        kDispConst * static_cast<double>(dm_ref) *
        ((1.0 / (f_min * f_min)) - (1.0 / (f_sub0 * f_sub0))) / tbin;
    const double guard = std::max(
        64.0, std::ceil(4.0 * std::sqrt(std::max(tau_lo, 1.0))) + 64.0);
    const double total = std::ceil(tau_lo) + guard;
    if (!finite(total) ||
        total >
            static_cast<double>(std::numeric_limits<SizeType>::max()) / 8.0) {
        throw std::invalid_argument(
            "BasebandDechirp: dispersion spread overflows the index type");
    }
    return static_cast<SizeType>(total);
}

[[nodiscard]] inline SizeType next_pow2_at_least(SizeType n) {
    SizeType p = 1;
    while (p < n) {
        if (p > std::numeric_limits<SizeType>::max() / 2) {
            throw std::invalid_argument(
                "BasebandDechirp: automatic nbin overflows the index type");
        }
        p *= 2;
    }
    return p;
}

[[nodiscard]] inline SizeType largest_smooth7_le(SizeType limit,
                                                 SizeType min_val) {
    for (SizeType v = limit; v >= min_val; --v) {
        if (utils::is_smooth7(v)) {
            return v;
        }
        if (v == 0) {
            break;
        }
    }
    return limit;
}

[[nodiscard]] inline BasebandDechirpGeometry
make_dechirp_geometry(const BasebandDechirpConfig& config) {
    const SizeType noverlap = compute_dechirp_noverlap(
        config.f_center, config.bw_sub, config.nsub, config.dm_ref);
    utils::validate_baseband_format(config.format);

    const SizeType two_ov         = dc_checked_mul(2, noverlap, "2 * noverlap");
    const SizeType min_valid_nbin = dc_checked_add(two_ov, 1, "min valid nbin");

    SizeType nbin         = 0;
    SizeType block_nsamps = 0;
    if (config.nbin != 0) {
        if (config.nbin <= two_ov) {
            throw std::invalid_argument(fmt::format(
                "BasebandDechirp: nbin={} must exceed 2 * noverlap={}",
                config.nbin, two_ov));
        }
        nbin = config.nbin;
        if (config.block_nsamps == 0) {
            block_nsamps = nbin;
        } else {
            if (config.block_nsamps < nbin) {
                throw std::invalid_argument(fmt::format(
                    "BasebandDechirp: block_nsamps={} must be >= nbin={}",
                    config.block_nsamps, nbin));
            }
            block_nsamps = config.block_nsamps;
        }
    } else {
        const SizeType auto_target = std::max(
            kDechirpMinAutoNbin, dc_checked_mul(4, noverlap, "4 * noverlap"));
        const SizeType auto_nbin = next_pow2_at_least(auto_target);
        if (config.block_nsamps == 0) {
            nbin         = auto_nbin;
            block_nsamps = auto_nbin;
        } else {
            if (config.block_nsamps <= two_ov) {
                throw std::invalid_argument(
                    fmt::format("BasebandDechirp: block_nsamps={} must exceed "
                                "2 * noverlap={}",
                                config.block_nsamps, two_ov));
            }
            block_nsamps = config.block_nsamps;
            nbin = block_nsamps >= auto_nbin
                       ? auto_nbin
                       : largest_smooth7_le(block_nsamps, min_valid_nbin);
        }
    }

    const SizeType step          = nbin - two_ov;
    const SizeType output_nsamps = block_nsamps - two_ov;
    const SizeType nfft          = (output_nsamps + step - 1) / step;

    BasebandDechirpGeometry g;
    g.config              = config;
    g.config.block_nsamps = block_nsamps;
    g.config.nbin         = nbin;
    g.groups              = config.subband_groups.empty()
                                ? std::vector<SizeType>{config.nsub}
                                : config.subband_groups;
    SizeType sum          = 0;
    SizeType total_in     = 0;
    for (const SizeType cnt : g.groups) {
        if (cnt == 0 || cnt > config.nsub - sum) {
            throw std::invalid_argument(
                "BasebandDechirp: subband_groups must be positive and sum "
                "to nsub");
        }
        for (SizeType s = 0; s < cnt; ++s) {
            g.sub_group.push_back(g.group_offset.size());
        }
        g.group_offset.push_back(sum);
        g.strides.push_back(
            utils::baseband_strides(config.format, block_nsamps, cnt));
        const SizeType grp_bytes =
            utils::baseband_block_bytes(config.format, block_nsamps, cnt);
        if (grp_bytes > std::numeric_limits<SizeType>::max() - total_in) {
            throw std::invalid_argument(
                "BasebandDechirp: total input bytes overflow SizeType");
        }
        total_in += grp_bytes;
        g.input_bytes.push_back(grp_bytes);
        sum += cnt;
    }
    if (sum != config.nsub) {
        throw std::invalid_argument(
            fmt::format("BasebandDechirp: subband_groups sum ({}) != nsub ({})",
                        sum, config.nsub));
    }

    const double bw =
        static_cast<double>(config.bw_sub) * static_cast<double>(config.nsub);
    const double f_min = static_cast<double>(config.f_center) - (bw / 2.0);
    const double f_max = static_cast<double>(config.f_center) + (bw / 2.0);
    const double tbin  = 1.0 / (static_cast<double>(config.bw_sub) * 1.0E6);

    g.f_min         = static_cast<float>(f_min);
    g.f_max         = static_cast<float>(f_max);
    g.f_min_d       = f_min;
    g.tbin          = tbin;
    g.noverlap      = noverlap;
    g.nbin          = nbin;
    g.step          = step;
    g.block_nsamps  = block_nsamps;
    g.output_nsamps = output_nsamps;
    g.stride_nsamps = output_nsamps;
    g.nfft          = nfft;
    g.output_size   = dc_checked_mul(
        dc_checked_mul(config.nsub, output_nsamps, "output samples"), 2,
        "output polarisations");
    static_cast<void>(
        dc_checked_mul(g.output_size, sizeof(ComplexType), "output bytes"));

    // Per-subband centres (ascending), chirp coefficients, integer read offsets
    // and sub-sample alignment remainders r_s in [-0.5, 0.5] raw samples.
    g.f_sub.resize(config.nsub);
    g.chirp_coeff.resize(config.nsub);
    g.r_sub.resize(config.nsub);
    std::vector<double> d_raw(config.nsub, 0.0);
    const double dm_d = static_cast<double>(config.dm_ref);
    for (SizeType s = 0; s < config.nsub; ++s) {
        const double fc  = f_min + ((static_cast<double>(s) + 0.5) *
                                    static_cast<double>(config.bw_sub));
        g.f_sub[s]       = fc;
        g.chirp_coeff[s] = -1.0E6 * kDispConst * dm_d / (fc * fc);
        if (config.dm_ref > 0.0F) {
            d_raw[s] = kDispConst * dm_d *
                       ((1.0 / (f_min * f_min)) - (1.0 / (fc * fc))) / tbin;
        }
    }

    const double d_top_d = d_raw.back();
    if (!utils::is_finite_bits(d_top_d) ||
        d_top_d >
            static_cast<double>(std::numeric_limits<SizeType>::max()) / 4.0) {
        throw std::invalid_argument(
            "BasebandDechirp: subband read offset overflows the index type");
    }
    const auto d_top_int = static_cast<SizeType>(std::llround(d_top_d));
    g.output_time_offset = static_cast<double>(dc_checked_add(
                               d_top_int, noverlap, "output_time_offset")) *
                           tbin;

    std::vector<SizeType> offsets_asc(config.nsub, 0);
    for (SizeType s = 0; s < config.nsub; ++s) {
        const double raw_off = static_cast<double>(d_top_int) - d_raw[s];
        const int64_t off_i = (s + 1 == config.nsub)
                                  ? 0
                                  : std::max<int64_t>(0, std::llround(raw_off));
        offsets_asc[s]      = static_cast<SizeType>(off_i);
        g.r_sub[s]          = static_cast<double>(off_i) - raw_off;
    }

    g.read_offsets.resize(config.nsub);
    for (SizeType m = 0; m < config.nsub; ++m) {
        const SizeType s = config.format.descending ? (config.nsub - 1 - m) : m;
        g.read_offsets[m] = offsets_asc[s];
    }

    return g;
}

template <typename SpanType>
inline void validate_dechirp_groups(const BasebandDechirpGeometry& geom,
                                    std::span<const SpanType> groups) {
    if (groups.size() != geom.groups.size()) {
        throw std::invalid_argument(
            fmt::format("BasebandDechirp: expected {} input group(s), got {}",
                        geom.groups.size(), groups.size()));
    }
    for (SizeType g = 0; g < groups.size(); ++g) {
        if (groups[g].size() != geom.input_bytes[g]) {
            throw std::invalid_argument(fmt::format(
                "BasebandDechirp: input group {} has {} bytes. Expected {} "
                "(get_input_size({}))",
                g, groups[g].size(), geom.input_bytes[g], g));
        }
    }
}

inline void validate_dechirp_output(const BasebandDechirpGeometry& geom,
                                    SizeType out_elems) {
    if (out_elems < geom.output_size) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: output buffer too small. Expected at least {} "
            "complex floats (get_output_size()), got {}",
            geom.output_size, out_elems));
    }
}

} // namespace dmt::algorithms::detail
