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
#include <span>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/device_macros.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/unpacker.hpp"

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
    const auto nchans = plan.get_nchans();
    const auto n_p    = plan.get_n_p();
    const auto ncoh   = plan.get_ndm_coh();
    const auto mbin   = static_cast<double>(plan.get_mbin());
    // The plan's own doubles (lib/cfdmt_plan.cpp, configure()).
    const double bw =
        static_cast<double>(cfg.bw_sub) * static_cast<double>(cfg.nsub);
    const double f_min = static_cast<double>(cfg.f_center) - (bw / 2.0);
    const double bw_chan =
        static_cast<double>(cfg.bw_sub) / static_cast<double>(n_p);
    const double tsamp = static_cast<double>(n_p) * plan.get_tbin();
    const auto& dms    = plan.get_dm_grid_coh();
    // D - applied shift = r + the subband's integer skew.
    std::vector<double> excess(ncoh * nchans);
    for (SizeType k = 0; k < ncoh; ++k) {
        const auto shifts = plan.get_channel_shifts(k);
        const auto dm     = static_cast<double>(dms[k]);
        for (SizeType c = 0; c < nchans; ++c) {
            const double f_c =
                f_min + ((static_cast<double>(c) + 0.5) * bw_chan);
            const double delay =
                kDispConst * dm *
                ((1.0 / (f_min * f_min)) - (1.0 / (f_c * f_c)));
            excess[(k * nchans) + c] =
                (delay / tsamp) - static_cast<double>(shifts[c]);
        }
    }
    std::vector<uint64_t> ramp(ncoh * nchans);
    for (SizeType s = 0; s < nchans / n_p; ++s) {
        // The skew: the mean of r over the subband's channels and trials
        // lies well inside (-1/2, 1/2), so it rounds to the integer.
        double sum = 0.0;
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType c = s * n_p; c < (s + 1) * n_p; ++c) {
                sum += excess[(k * nchans) + c];
            }
        }
        const double skew =
            std::nearbyint(sum / static_cast<double>(ncoh * n_p));
        for (SizeType k = 0; k < ncoh; ++k) {
            for (SizeType c = s * n_p; c < (s + 1) * n_p; ++c) {
                const double r         = excess[(k * nchans) + c] - skew;
                ramp[(k * nchans) + c] = fixed_turns(-r / mbin);
            }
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
    const auto nchans    = plan.get_nchans();
    const auto mbin      = plan.get_mbin();
    const double f_min   = plan.get_f_min();
    const double bw_chan = static_cast<double>(plan.get_bw_sub()) /
                           static_cast<double>(plan.get_n_p());
    const double bw_bin  = static_cast<double>(plan.get_bw_sub()) /
                           static_cast<double>(plan.get_nbin());
    const double step    = plan.get_dm_step_coh();
    const double d0 = static_cast<double>(plan.get_dm_min()) + (0.5 * step);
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
    const auto nsub     = plan.get_nsub();
    const auto nbin     = plan.get_nbin();
    const double bw_sub = plan.get_bw_sub();
    const double f_min  = plan.get_f_min();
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

} // namespace dmt::cfdmt
