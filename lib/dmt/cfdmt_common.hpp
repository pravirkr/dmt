#pragma once

// Host-side tables shared by the CohFDMT CPU and GPU engines.
//
// Chirp phases are exact 0.64 fixed-point turns (as in fourier_gpu.cuh): the
// in-channel dedispersion phase of coarse trial k at bin b of channel c is
//   frac(phi(c, b) * d_k) = base[c, b] + k * inc[c, b]  (mod 2^64),
// with d_k = d_0 + k * step, so every backend evaluates bit-identical phases
// with integer arithmetic only.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/device_macros.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/unpacker.hpp"

namespace dmt::plans::detail {

/**
 * Internal CohFDMT plans with a search lead-in (CohFDMTBoxcar). Every block
 * returns get_output_nsamps() = core + lead_nsamps output samples: the first
 * lead_nsamps repeat the previous block's last ones, so a stateless boxcar
 * of up to lead_nsamps + 1 samples sees every window ending in the core.
 * The stride stays core * n_p. An automatic block adds ceil(lead_nsamps /
 * lc) FFT blocks to the block chosen without a lead-in and keeps its stride
 * (min_useful_fraction and the mbin preference compare the block without
 * them); an explicit block_nsamps keeps its length and gives up stride.
 * Output sample 0 keeps its time (get_output_time_offset()).
 */
struct CohFDMTPlanAccess {
    static CohFDMTPlan
    make(const CohFDMTConfig& config,
         SizeType lead_nsamps,
         SizeType max_base_nfft  = std::numeric_limits<SizeType>::max(),
         bool allow_prefer_short = true);
    [[nodiscard]] static SizeType lead_nsamps(const CohFDMTPlan& plan) noexcept;
    [[nodiscard]] static SizeType base_nfft(const CohFDMTPlan& plan) noexcept;
    [[nodiscard]] static SizeType
    min_base_nfft(const CohFDMTPlan& plan) noexcept;
    [[nodiscard]] static SizeType
    floor_base_nfft(const CohFDMTPlan& plan) noexcept;
    [[nodiscard]] static bool
    used_mbin_preference(const CohFDMTPlan& plan) noexcept;
    /// Fine-row variance for every (row_indices[d], widths[f]) pair, laid out
    /// as out[d * widths.size() + f], from one tree-histogram pass over live.
    static void fine_variance_matrix(const CohFDMTPlan& plan,
                                     std::span<const uint32_t> widths,
                                     std::span<const uint32_t> row_indices,
                                     std::span<const uint8_t> live,
                                     std::span<double> out);
};

} // namespace dmt::plans::detail

namespace dmt::cfdmt {

/// frac(x) as a 0.64 fixed-point number of turns.
inline uint64_t fixed_turns(double x) noexcept {
    const double f  = x - std::floor(x); // [0, 1)
    const double hi = std::floor(std::ldexp(f, 32));
    const double lo = std::floor(std::ldexp(std::ldexp(f, 32) - hi, 32));
    return (static_cast<uint64_t>(hi) << 32U) + static_cast<uint64_t>(lo);
}

/// Signed turn in [-1/2, 1/2) of a 0.64 fixed-point phase.
DMT_HD inline float turn_of(uint64_t s) noexcept {
    return static_cast<float>(static_cast<int64_t>(s)) *
           5.42101086242752217e-20F;
}

struct ChirpPhases {
    std::vector<uint64_t> base; // (nchans, mbin)
    std::vector<uint64_t> inc;  // (nchans, mbin)
    // (ndm_coh, nchans): phase slope per bin of the trial's fractional-delay
    // ramp; bin b adds (b - mbin / 2) * ramp (mod 2^64).
    std::vector<uint64_t> ramp;
};

/// Phase of bin b of a channel at coarse trial k (0.64 fixed-point turns):
/// dedispersion chirp plus the fractional-delay ramp.
DMT_HD inline uint64_t chirp_turns(uint64_t base,
                                   uint64_t inc,
                                   uint64_t ramp,
                                   uint64_t k,
                                   uint64_t b,
                                   uint64_t mbin) noexcept {
    return base + (k * inc) + ((b - (mbin / 2)) * ramp);
}

/**
 * Fractional-delay ramps, (ndm_coh, nchans). The plan shifts channel c at
 * coarse trial k by the integer nearest its delay behind f_min,
 * D = delay(d_k, f_min, f_c) / tsamp (CohFDMTPlan::get_channel_shifts(),
 * less one integer per subband with skewed input), which leaves the channel
 * r = D - round(D) samples early, |r| <= 1/2. Delaying it by r samples is
 * the linear phase -f' r tsamp = -(b - mbin / 2) r / mbin turns across its
 * bins (f' = (b - mbin / 2) bw_sub / nbin, tsamp = n_p / bw_sub).
 */
inline std::vector<uint64_t> make_delay_ramps(const plans::CohFDMTPlan& plan) {
    const auto& cfg   = plan.get_config();
    const auto nsub   = plan.get_nsub();
    const auto nchans = plan.get_nchans();
    const auto n_p    = plan.get_n_p();
    const auto ncoh   = plan.get_ndm_coh();
    const auto mbin   = static_cast<double>(plan.get_mbin());
    // The plan's own doubles (lib/cfdmt_plan.cpp, configure()).
    const double bw_sub  = static_cast<double>(cfg.bw_sub);
    const double bw      = bw_sub * static_cast<double>(nsub);
    const double f_min   = static_cast<double>(cfg.f_center) - (bw / 2.0);
    const double bw_chan = bw_sub / static_cast<double>(n_p);
    const double tsamp   = static_cast<double>(n_p) * plan.get_tbin();
    const double step =
        (static_cast<double>(cfg.dm_max) - static_cast<double>(cfg.dm_min)) /
        static_cast<double>(ncoh);
    // Exact per-subband integer skew removed by skewed_input (in channel
    // samples): subband 0 always has d[0] = 0, so read_offsets[bot] = d_top *
    // n_p and d[s] = (read_offsets[bot] - read_offsets[input_idx(s)]) / n_p.
    const auto& read_off     = plan.get_subband_read_offsets();
    const bool descending    = cfg.format.descending;
    const SizeType bot_in    = descending ? (nsub - 1) : SizeType{0};
    const SizeType d_top_raw = (cfg.skewed_input && !read_off.empty())
                                   ? read_off[bot_in]
                                   : SizeType{0};
    std::vector<uint64_t> ramp(ncoh * nchans);
    for (SizeType k = 0; k < ncoh; ++k) {
        const auto shifts = plan.get_channel_shifts(k);
        const double dm   = static_cast<double>(cfg.dm_min) +
                            ((static_cast<double>(k) + 0.5) * step);
        for (SizeType c = 0; c < nchans; ++c) {
            const SizeType s = c / n_p;
            const SizeType m = descending ? (nsub - 1 - s) : s;
            const double skew =
                (cfg.skewed_input && !read_off.empty())
                    ? static_cast<double>(d_top_raw - read_off[m]) /
                          static_cast<double>(n_p)
                    : 0.0;
            const double f_c =
                f_min + ((static_cast<double>(c) + 0.5) * bw_chan);
            const double delay =
                kDispConst * dm *
                ((1.0 / (f_min * f_min)) - (1.0 / (f_c * f_c)));
            const double r =
                (delay / tsamp) - static_cast<double>(shifts[c]) - skew;
            ramp[(k * nchans) + c] = fixed_turns(-r / mbin);
        }
    }
    return ramp;
}

/**
 * Dedispersion phase (turns) of every channel bin at the first coarse trial
 * and its increment per trial. Bin b of a channel is the frequency offset
 * f' = (b - mbin / 2) * bw_sub / nbin from the channel centre f_c; the
 * coherent dedispersion filter (Hankins & Rickett) is
 *   H(f') = exp(-2 pi i * 1e6 * K * d * f'^2 / (f_c^2 (f_c + f'))).
 */
inline ChirpPhases make_chirp_phases(const plans::CohFDMTPlan& plan) {
    const auto& cfg      = plan.get_config();
    const auto nchans    = plan.get_nchans();
    const auto mbin      = plan.get_mbin();
    const auto ncoh      = plan.get_ndm_coh();
    const double bw_sub  = static_cast<double>(cfg.bw_sub);
    const double bw      = bw_sub * static_cast<double>(cfg.nsub);
    const double f_min   = static_cast<double>(cfg.f_center) - (bw / 2.0);
    const double bw_chan = bw_sub / static_cast<double>(plan.get_n_p());
    const double bw_bin  = bw_sub / static_cast<double>(plan.get_nbin());
    const double step =
        (static_cast<double>(cfg.dm_max) - static_cast<double>(cfg.dm_min)) /
        static_cast<double>(ncoh);
    const double d0 = static_cast<double>(cfg.dm_min) + (0.5 * step);
    ChirpPhases ph;
    ph.base.resize(nchans * mbin);
    ph.inc.resize(nchans * mbin);
    for (SizeType c = 0; c < nchans; ++c) {
        const double f_c = f_min + ((static_cast<double>(c) + 0.5) * bw_chan);
        for (SizeType b = 0; b < mbin; ++b) {
            const double fp =
                (static_cast<double>(b) - (static_cast<double>(mbin) / 2.0)) *
                bw_bin;
            const double phi =
                -1.0E6 * kDispConst * fp * fp / (f_c * f_c * (f_c + fp));
            ph.base[(c * mbin) + b] = fixed_turns(phi * d0);
            ph.inc[(c * mbin) + b]  = fixed_turns(phi * step);
        }
    }
    ph.ramp = make_delay_ramps(plan);
    return ph;
}

/**
 * Per-channel normalisation of detected intensity: out = w0 |y0|^2 +
 * w1 |y1|^2 - off. Each polarisation is divided by its mean power m_p, so
 * I = |y0|^2 / m0 + |y1|^2 / m1 has mean n (live polarisations) and, for
 * circular Gaussian noise, variance n + 2 |c|^2 / (m0 m1) with c =
 * E[y0 conj(y1)] (the cross term); out has zero mean and unit variance.
 * A polarisation with zero power is left out; a channel with neither, or
 * killed (keep false), is dead: all zero.
 */
struct ChannelNorm {
    float w0;
    float w1;
    float off;
    bool live;
};

DMT_HD inline ChannelNorm
channel_norm(double m0, double m1, double c_re, double c_im, bool keep) {
    const bool l0 = keep && m0 > 0.0;
    const bool l1 = keep && m1 > 0.0;
    if (!l0 && !l1) {
        return {0.0F, 0.0F, 0.0F, false};
    }
    const double n = (l0 ? 1.0 : 0.0) + (l1 ? 1.0 : 0.0);
    const double rho2 =
        (l0 && l1) ? ((c_re * c_re) + (c_im * c_im)) / (m0 * m1) : 0.0;
    const double inv_sigma = 1.0 / sqrt(n + (2.0 * rho2));
    return {l0 ? static_cast<float>(inv_sigma / m0) : 0.0F,
            l1 ? static_cast<float>(inv_sigma / m1) : 0.0F,
            static_cast<float>(n * inv_sigma), true};
}

/// FFT blocks' worth of data in a subband of which only the first @p valid
/// raw samples are data: the sum over its nfft FFT blocks (block j holds
/// samples [j step, j step + nbin)) of the share of each that is data.
/// Exactly nfft for a whole block; the channel powers are averaged over it.
inline double valid_fft_blocks(SizeType valid,
                               SizeType nfft,
                               SizeType step,
                               SizeType nbin) noexcept {
    double n = 0.0;
    for (SizeType j = 0; j < nfft; ++j) {
        const SizeType start = j * step;
        const SizeType have  = valid > start ? valid - start : 0;
        n += have >= nbin
                 ? 1.0
                 : static_cast<double>(have) / static_cast<double>(nbin);
    }
    return n;
}

/// Kept channels: the constructor mask AND the per-call mask (each empty
/// or nchans entries, nonzero = keep).
inline std::vector<uint8_t> combine_masks(SizeType nchans,
                                          std::span<const uint8_t> ctor,
                                          std::span<const uint8_t> call) {
    if (!call.empty() && call.size() != nchans) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: channel mask has {} entries, expected {} (nchans)",
            call.size(), nchans));
    }
    std::vector<uint8_t> keep(nchans, 1);
    for (SizeType c = 0; c < nchans; ++c) {
        const bool a = ctor.empty() || ctor[c] != 0;
        const bool b = call.empty() || call[c] != 0;
        keep[c]      = (a && b) ? 1 : 0;
    }
    return keep;
}

/// Bins [lo, hi) of subband isub's unshifted forward spectrum (ascending
/// frequency subbands, upper sideband) to zero.
struct NotchInterval {
    uint64_t isub;
    uint64_t lo;
    uint64_t hi;
    friend bool operator==(const NotchInterval&,
                           const NotchInterval&) = default;
};

/**
 * The notch ranges as spectrum intervals: every bin whose extent overlaps
 * a range. Bin u of the fftshifted spectrum of subband s is centred at
 * f_min + s bw_sub + u bw_sub / nbin (u = 0 at the subband's lower edge);
 * its unshifted index is (u + nbin / 2) mod nbin. Sorted by (isub, lo),
 * merged, and never wrapping.
 */
inline std::vector<NotchInterval>
make_notch_intervals(const plans::CohFDMTPlan& plan,
                     std::span<const FreqRange> ranges) {
    const auto& cfg     = plan.get_config();
    const auto nsub     = plan.get_nsub();
    const auto nbin     = plan.get_nbin();
    const double bw_sub = static_cast<double>(cfg.bw_sub);
    const double bw     = bw_sub * static_cast<double>(nsub);
    const double f_min  = static_cast<double>(cfg.f_center) - (bw / 2.0);
    const double df     = bw_sub / static_cast<double>(nbin);
    // Shifted-bin intervals per subband, then merged.
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> per(nsub);
    for (const auto& r : ranges) {
        // Bit tests first: -ffast-math folds std::isfinite and NaN compares.
        if (!utils::is_finite_bits(r.f_lo) || !utils::is_finite_bits(r.f_hi) ||
            r.f_lo > r.f_hi) {
            throw std::invalid_argument(fmt::format(
                "CohFDMT: notch range [{}, {}] MHz must be finite with "
                "f_lo <= f_hi",
                r.f_lo, r.f_hi));
        }
        for (SizeType s = 0; s < nsub; ++s) {
            const double f0 = f_min + (static_cast<double>(s) * bw_sub);
            // Bin u spans [f0 + (u - 1/2) df, f0 + (u + 1/2) df).
            const double a  = std::floor(((r.f_lo - f0) / df) + 0.5);
            const double b  = std::floor(((r.f_hi - f0) / df) + 0.5);
            const double lo = std::max(a, 0.0);
            const double hi = std::min(b + 1.0, static_cast<double>(nbin));
            if (lo < hi) {
                per[s].emplace_back(static_cast<uint64_t>(lo),
                                    static_cast<uint64_t>(hi));
            }
        }
    }
    std::vector<NotchInterval> out;
    const auto push = [&](SizeType s, uint64_t lo, uint64_t hi) {
        // Shifted [lo, hi) -> unshifted, split at the wrap.
        const uint64_t h = nbin / 2;
        const uint64_t a = (lo + h) % nbin;
        const uint64_t n = hi - lo;
        if (a + n <= nbin) {
            out.push_back({s, a, a + n});
        } else {
            out.push_back({s, a, nbin});
            out.push_back({s, 0, a + n - nbin});
        }
    };
    for (SizeType s = 0; s < nsub; ++s) {
        auto& v = per[s];
        std::sort(v.begin(), v.end());
        SizeType i = 0;
        while (i < v.size()) {
            uint64_t lo = v[i].first;
            uint64_t hi = v[i].second;
            for (++i; i < v.size() && v[i].first <= hi; ++i) {
                hi = std::max(hi, v[i].second);
            }
            push(s, lo, hi);
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& x, const auto& y) {
        return x.isub != y.isub ? x.isub < y.isub : x.lo < y.lo;
    });
    if (out.size() > kCohFDMTMaxNotchIntervals) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: the notch makes {} spectrum intervals, more than {}",
            out.size(), kCohFDMTMaxNotchIntervals));
    }
    return out;
}

/// Auto-kills fine channels whose surviving unnotched filter-power fraction
/// drops strictly below `plan.get_config().min_notch_bw_frac`, mutating
/// `keep` in place so sliver channels do not inflate wide-boxcar variance.
inline void apply_notch_bw_frac(const plans::CohFDMTPlan& plan,
                                std::span<const NotchInterval> notch,
                                std::span<uint8_t> keep) {
    const double min_frac =
        static_cast<double>(plan.get_config().min_notch_bw_frac);
    if (notch.empty() || min_frac <= 0.0) {
        return;
    }
    const auto nchans = plan.get_nchans();
    const auto n_p    = plan.get_n_p();
    const auto nbin   = plan.get_nbin();
    const auto mbin   = plan.get_mbin();
    const auto half   = nbin / 2;
    const auto& taper = plan.get_channel_taper();
    std::vector<double> taper_ps(mbin + 1, 0.0);
    for (SizeType b = 0; b < mbin; ++b) {
        const double w  = static_cast<double>(taper[b]);
        taper_ps[b + 1] = taper_ps[b] + (w * w);
    }
    const double total_pow = taper_ps[mbin];
    if (total_pow <= 0.0) {
        return;
    }
    std::vector<double> notched_pow(nchans, 0.0);
    const auto add_shifted = [&](SizeType isub, uint64_t s_lo, uint64_t s_hi) {
        if (s_lo >= s_hi) {
            return;
        }
        const SizeType c_lo = static_cast<SizeType>(s_lo / mbin);
        const SizeType c_hi = static_cast<SizeType>((s_hi - 1) / mbin);
        for (SizeType ichan = c_lo; ichan <= c_hi; ++ichan) {
            const uint64_t base = static_cast<uint64_t>(ichan) * mbin;
            const auto b_lo =
                static_cast<SizeType>(std::max(s_lo, base) - base);
            const auto b_hi =
                static_cast<SizeType>(std::min(s_hi, base + mbin) - base);
            notched_pow[(isub * n_p) + ichan] +=
                taper_ps[b_hi] - taper_ps[b_lo];
        }
    };
    for (const auto& iv : notch) {
        const auto isub = static_cast<SizeType>(iv.isub);
        if (iv.lo < half) {
            const uint64_t hi1 = std::min<uint64_t>(iv.hi, half);
            add_shifted(isub, iv.lo + half, hi1 + half);
        }
        if (iv.hi > half) {
            const uint64_t lo2 = std::max<uint64_t>(iv.lo, half);
            add_shifted(isub, lo2 - half, iv.hi - half);
        }
    }
    for (SizeType c = 0; c < nchans; ++c) {
        if (keep[c] == 0 || notched_pow[c] <= 0.0) {
            continue;
        }
        const double surviving =
            std::max(0.0, total_pow - notched_pow[c]) / total_pow;
        if (surviving < min_frac) {
            keep[c] = 0;
        }
    }
}

/// Zero-filled block statistics returned before the first execute() call.
[[nodiscard]] inline CohFDMTBlockStats
empty_block_stats(const plans::CohFDMTPlan& plan) {
    const auto nchans = plan.get_nchans();
    const auto nsub   = plan.get_nsub();
    CohFDMTBlockStats st;
    if (plan.get_config().normalize) {
        st.channel_power.assign(nchans * 2, 0.0F);
    }
    st.live.assign(nchans, 0);
    st.nlive = 0;
    st.clip_count.assign(nsub * 2, 0);
    st.dc_mean.assign(nsub * 2, std::complex<float>{0.0F, 0.0F});
    st.power.assign(nsub * 2, 0.0F);
    return st;
}

/// The block statistics from per-subband raw sums (ascending frequency),
/// the channel powers (nchans, 2; empty unless normalising), the live
/// channels and the raw samples per subband the sums cover (empty: the
/// whole block; see execute_tail()).
inline CohFDMTBlockStats
make_block_stats(const plans::CohFDMTPlan& plan,
                 std::span<const utils::BasebandRawStats> sub,
                 std::span<const float> channel_power,
                 std::span<const uint8_t> live,
                 std::span<const SizeType> valid) {
    CohFDMTBlockStats st;
    st.channel_power.assign(channel_power.begin(), channel_power.end());
    st.live.assign(live.begin(), live.end());
    st.nlive = static_cast<SizeType>(
        std::count_if(live.begin(), live.end(), [](uint8_t v) { return v; }));
    st.clip_count.resize(sub.size() * 2);
    st.dc_mean.resize(sub.size() * 2);
    st.power.resize(sub.size() * 2);
    for (SizeType s = 0; s < sub.size(); ++s) {
        const auto n = static_cast<double>(
            valid.empty() ? plan.get_block_nsamps() : valid[s]);
        if (n == 0.0) {
            continue; // no data: zero means
        }
        for (SizeType p = 0; p < 2; ++p) {
            st.clip_count[(2 * s) + p] = sub[s].clips[p];
            st.dc_mean[(2 * s) + p]    = {
                static_cast<float>(sub[s].sum_re[p] / n),
                static_cast<float>(sub[s].sum_im[p] / n)};
            st.power[(2 * s) + p] = static_cast<float>(sub[s].power[p] / n);
        }
    }
    return st;
}

// The largest subband read offset (0 without skewed_input).
[[nodiscard]] inline SizeType max_read_offset(const plans::CohFDMTPlan& plan) {
    const auto& off = plan.get_subband_read_offsets();
    return off.empty() ? 0 : *std::ranges::max_element(off);
}

// execute_tail(): raw samples of each subband's block that are data, in
// ascending frequency (subband s starts at its read offset). `what` names
// the caller in the error.
[[nodiscard]] inline std::vector<SizeType>
tail_valid(const plans::CohFDMTPlan& plan, SizeType n_valid, const char* what) {
    const SizeType block = plan.get_block_nsamps();
    const SizeType limit = block + max_read_offset(plan);
    if (n_valid == 0 || n_valid > limit) {
        throw std::invalid_argument(
            fmt::format("{}: execute_tail() n_valid={} must be in [1, {}] "
                        "(block_nsamps {} + largest subband read offset {})",
                        what, n_valid, limit, block, limit - block));
    }
    const auto& off = plan.get_subband_read_offsets();
    const auto nsub = plan.get_nsub();
    const bool desc = plan.get_format().descending;
    std::vector<SizeType> valid(nsub);
    for (SizeType isub = 0; isub < nsub; ++isub) {
        const SizeType m = desc ? nsub - 1 - isub : isub;
        valid[isub] = n_valid > off[m] ? std::min(block, n_valid - off[m]) : 0;
    }
    return valid;
}

// Leading outputs of a tail block that depend on data only: output j
// needs at most block_nsamps - (nout - 1 - j) n_p samples of each
// subband's block (consecutive outputs are n_p raw samples apart and a
// whole block holds every output), so every n_p samples missing from
// the subband with the largest read offset costs one output.
[[nodiscard]] inline SizeType tail_outputs(const plans::CohFDMTPlan& plan,
                                           SizeType n_valid) {
    const SizeType missing =
        plan.get_block_nsamps() + max_read_offset(plan) - n_valid;
    const SizeType n_p  = plan.get_n_p();
    const SizeType lost = (missing + n_p - 1) / n_p;
    const SizeType nout = plan.get_output_nsamps();
    return lost >= nout ? 0 : nout - lost;
}

/**
 * Fits an automatic block (`config.block_nsamps == 0`) within
 * `config.max_memory_bytes` against an engine's real deferred `budgeted()`
 * bytes (not only CohFDMTPlan's lower-bound estimate).
 *
 * `build(plan, reuse_from)` returns a deferred state built on `plan`; when
 * `reuse_from != nullptr`, `plan` shares its `mbin` so per-mbin tables (such
 * as CohFDMTBoxcar's search planes) can be reused. `budgeted(state)` gives
 * the bytes counted against `max_memory_bytes` and `plan_of(state)` gives
 * `const plans::CohFDMTPlan&`.
 *
 * Returns immediately with zero extra builds when `max_memory_bytes == 0` or
 * the initial plan's engine already fits. An explicit `block_nsamps` over
 * budget throws; an automatic block binary-searches base FFT blocks in
 * `[floor_base_nfft, base_nfft)` for the largest block clearing
 * `min_useful_fraction` that fits, falling back to the non-preferred mbin if
 * the mbin preference was active and cannot fit.
 */
template <typename Build, typename Budgeted, typename PlanOf>
auto fit_auto_block(const CohFDMTConfig& config,
                    SizeType lead_nsamps,
                    Backend backend,
                    const char* what,
                    Build&& build,
                    Budgeted&& budgeted,
                    PlanOf&& plan_of) {
    using Access          = plans::detail::CohFDMTPlanAccess;
    const SizeType budget = config.max_memory_bytes;
    const auto gib        = [](SizeType bytes) {
        return static_cast<double>(bytes) / static_cast<double>(1ULL << 30U);
    };

    auto first        = build(Access::make(config, lead_nsamps), nullptr);
    using State       = decltype(first);
    const auto needed = budgeted(first);
    if (budget == 0 || needed <= budget) {
        return first;
    }
    if (config.block_nsamps != 0) {
        throw MemoryBudgetError(
            fmt::format("{}: this configuration needs {:.3f} GiB on {}, over "
                        "max_memory_bytes ({:.3f} GiB)",
                        what, gib(needed), to_string(backend), gib(budget)),
            needed, budget);
    }

    SizeType best_fail_bytes = needed;
    SizeType best_fail_block = plan_of(first).get_block_nsamps();
    bool held_by_floor       = Access::floor_base_nfft(plan_of(first)) >
                               Access::min_base_nfft(plan_of(first));
    const auto note_fail     = [&](const State& s, SizeType bytes) {
        if (bytes < best_fail_bytes) {
            best_fail_bytes = bytes;
            best_fail_block = plan_of(s).get_block_nsamps();
            held_by_floor   = Access::floor_base_nfft(plan_of(s)) >
                              Access::min_base_nfft(plan_of(s));
        }
    };

    const auto search_mbin =
        [&](const State& initial,
            bool allow_prefer_short) -> std::optional<State> {
        const auto& p0 = plan_of(initial);
        SizeType lo    = Access::floor_base_nfft(p0);
        SizeType hi    = Access::base_nfft(p0);
        if (lo >= hi) {
            return std::nullopt;
        }
        auto best =
            build(Access::make(config, lead_nsamps, lo, allow_prefer_short),
                  &initial);
        const SizeType need_lo = budgeted(best);
        if (need_lo > budget) {
            note_fail(best, need_lo);
            return std::nullopt;
        }
        while (lo + 1 < hi) {
            const SizeType mid = lo + ((hi - lo) / 2);
            auto cand          = build(
                Access::make(config, lead_nsamps, mid, allow_prefer_short),
                &best);
            if (budgeted(cand) <= budget) {
                lo   = mid;
                best = std::move(cand);
            } else {
                hi = mid;
            }
        }
        return best;
    };

    if (auto fitted = search_mbin(first, true)) {
        return std::move(*fitted);
    }
    if (Access::used_mbin_preference(plan_of(first))) {
        try {
            auto alt =
                build(Access::make(config, lead_nsamps,
                                   std::numeric_limits<SizeType>::max(), false),
                      nullptr);
            const SizeType alt_need = budgeted(alt);
            if (alt_need <= budget) {
                return alt;
            }
            note_fail(alt, alt_need);
            if (auto fitted = search_mbin(alt, false)) {
                return std::move(*fitted);
            }
        } catch (const std::invalid_argument& e) {
            // The non-preferred mbin cannot meet the plan-level budget or
            // min_useful_fraction either; report the best bound below.
            static_cast<void>(e);
        }
    }
    if (held_by_floor) {
        throw MemoryBudgetError(
            fmt::format("{}: min_useful_fraction={} needs block_nsamps={} and "
                        "{:.3f} GiB on {}, over max_memory_bytes ({:.3f} GiB); "
                        "raise the budget, lower min_useful_fraction or narrow "
                        "the DM range",
                        what, config.min_useful_fraction, best_fail_block,
                        gib(best_fail_bytes), to_string(backend), gib(budget)),
            best_fail_bytes, budget);
    }
    throw MemoryBudgetError(
        fmt::format("{}: the shortest valid block (block_nsamps={}) needs "
                    "{:.3f} GiB on {}, over max_memory_bytes ({:.3f} GiB); "
                    "raise the budget or narrow the DM range",
                    what, best_fail_block, gib(best_fail_bytes),
                    to_string(backend), gib(budget)),
        best_fail_bytes, budget);
}

} // namespace dmt::cfdmt
