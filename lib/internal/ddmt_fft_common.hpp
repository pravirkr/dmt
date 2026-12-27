#pragma once

// Backend-neutral model of DDMTFFT, shared by the CPU and GPU engines: the
// exact delay model (double precision), the streaming geometry and the
// overlap-save segment length. No runtime headers: nvcc includes it too.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/bit_pack_utils.hpp"
#include "lib/internal/dm_utils.hpp"
#include "lib/internal/fourier_history.hpp"

namespace dmt::algorithms::ddmt_fft {

/// @brief Shortest uniformly spaced run of DM trials the NUFFT is used for
/// (kAuto): below it one NUFFT costs about as much as the brute-force sum.
inline constexpr SizeType kMinNufftRun = 32;

/// @brief Trials [begin, begin + count) spaced exactly dm0 + i * ddm.
struct UniformRun {
    SizeType begin{};
    SizeType count{};
    double dm0{};
    double ddm{};
};

/**
 * @brief Exact fractional-delay model of one plan.
 *
 * Delay of trial d in channel c, in samples: offset + tau with tau = dm[d] *
 * rate[c] and rate[c] = K (f_c^-2 - f_ref^-2) / tsamp (negative above
 * f_ref), the same dispersion law, channel centres (f_min + (c + 1/2) df)
 * and reference DDMTPlan::get_f_ref() as DDMTPlan's tables, evaluated in
 * double. The engines sum with the linear part tau (what the NUFFT needs)
 * and apply the constant offset (DDMTPlan::get_time_offset(), >= -min tau)
 * by reading their output that many samples later in each transform
 * (out_start()).
 *
 * The DM grid is split into maximal uniformly spaced runs (a linear grid is
 * one run; a DDplan-style piecewise-uniform grid, e.g. from
 * DDMTPlan::generate_levin_dm_grid_piecewise(), a few). Trials of a run are
 * stored exactly as dm0 + i * ddm (the plan's float values rounded to that
 * form), which is what the NUFFT path needs and what both methods then use,
 * so they agree.
 */
struct DelayModel {
    std::vector<double> dm;            // per trial, pc/cm^3
    std::vector<double> rate;          // per channel, samples per pc/cm^3
    std::vector<std::uint32_t> active; // unmasked channel indices
    std::vector<UniformRun> runs;      // cover dm in order
    double max_tau{0.0};               // samples: largest |tau|
    SizeType offset{0};                // DDMTPlan::get_time_offset()
    SizeType guard{0};
    SizeType max_delay{0}; // offset + ceil(max tau, >= 0) + guard

    [[nodiscard]] double tau(SizeType d, SizeType c) const noexcept {
        return dm[d] * rate[c];
    }
    /// Look-behind + look-ahead a transformed segment spends on context.
    [[nodiscard]] SizeType context() const noexcept {
        return guard + max_delay;
    }
    /// Transform sample of a segment's first output: the guard plus the
    /// constant delay offset.
    [[nodiscard]] SizeType out_start() const noexcept { return guard + offset; }

    DelayModel(const plans::DDMTPlan& plan,
               SizeType guard_samples,
               DDMTFFTMethod method = DDMTFFTMethod::kBrute)
        : guard(guard_samples) {
        const auto& pc     = plan.get_container();
        const auto nchans  = plan.get_nchans();
        const double f_min = plan.get_f_min();
        const double df    = (static_cast<double>(plan.get_f_max()) - f_min) /
                             static_cast<double>(nchans);
        // Channel centres, relative to the plan's reference frequency: the
        // DDMTPlan delay tables' convention (DDMTPlan::get_f_ref()).
        const double f_ref   = plan.get_f_ref();
        const double inv_ref = 1.0 / (f_ref * f_ref);
        const double k = kDispConst / static_cast<double>(plan.get_tsamp());
        rate.resize(nchans);
        for (SizeType c = 0; c < nchans; ++c) {
            const double f = f_min + (df * (static_cast<double>(c) + 0.5));
            rate[c]        = k * ((1.0 / (f * f)) - inv_ref);
        }
        for (SizeType c = 0; c < nchans; ++c) {
            if (pc.kill_mask.empty() || pc.kill_mask[c] != 0) {
                active.push_back(static_cast<std::uint32_t>(c));
            }
        }
        dm.assign(pc.dm_arr.begin(), pc.dm_arr.end());
        for (const auto v : dm) {
            if (!utils::is_finite_bits(v) || v < 0.0) {
                throw std::invalid_argument(
                    "DDMTFFT: DM trials must be finite and >= 0");
            }
        }
        detect_runs();
        if (method == DDMTFFTMethod::kNUFFT && !active.empty()) {
            // Only snap runs that actually execute through the NUFFT; brute-
            // force trials keep their exact requested DMs.
            for (const auto& r : runs) {
                if (r.count > 1 && nufft_run(r, /*explicit_nufft=*/true)) {
                    for (SizeType q = 0; q < r.count; ++q) {
                        dm[r.begin + q] =
                            r.dm0 + (r.ddm * static_cast<double>(q));
                    }
                }
            }
        }
        double max_dm = 0.0;
        for (const auto v : dm) {
            max_dm = std::max(max_dm, v);
        }
        double max_pos = 0.0; // largest delay (look-ahead)
        double max_neg = 0.0; // largest advance (covered by offset)
        for (const auto c : active) {
            max_pos = std::max(max_pos, rate[c]);
            max_neg = std::max(max_neg, -rate[c]);
        }
        max_tau = max_dm * std::max(max_pos, max_neg);
        offset  = std::max(pc.time_offset,
                           static_cast<SizeType>(std::ceil(max_dm * max_neg)));
        max_delay =
            offset + static_cast<SizeType>(std::ceil(max_dm * max_pos)) + guard;
    }

    /// @brief Runs summed by the NUFFT: at least kMinNufftRun trials, or the
    /// whole grid when the NUFFT was asked for explicitly.
    [[nodiscard]] bool nufft_run(const UniformRun& r,
                                 bool explicit_nufft) const noexcept {
        return r.count >= kMinNufftRun ||
               (explicit_nufft && r.count == dm.size() && r.count > 0);
    }

private:
    // Float plan grids are dm0 + i * step rounded to float: allow that
    // rounding (a few ulp of the largest DM) plus 1e-3 of the spacing,
    // capped at 5% of the spacing so a fine non-uniform grid at high DM is
    // never collapsed into a single uniform run.
    [[nodiscard]] static double run_tol(double step, double a, double b) {
        const double ulp_tol =
            8.0 * static_cast<double>(std::numeric_limits<float>::epsilon()) *
            std::max(std::abs(a), std::abs(b));
        return std::min(5.0E-2 * step, std::max(1.0E-3 * step, ulp_tol));
    }

    // True if dm[i..j] lies within tolerance of its endpoint line.
    [[nodiscard]] bool fits(SizeType i, SizeType j) const {
        const double step = (dm[j] - dm[i]) / static_cast<double>(j - i);
        if (!(step > 0.0)) {
            return false;
        }
        const double tol = run_tol(step, dm[i], dm[j]);
        for (SizeType q = i; q <= j; ++q) {
            const double ideal = dm[i] + (step * static_cast<double>(q - i));
            if (std::abs(dm[q] - ideal) > tol) {
                return false;
            }
        }
        return true;
    }

    // Greedy maximal runs: extend while the spacing stays within tolerance
    // of the run's first spacing, then shrink to the longest prefix that
    // fits the endpoint line (a slowly varying spacing, as in a continuous
    // Levin grid, chains many near-equal steps without being uniform).
    void detect_runs() {
        const auto n = dm.size();
        runs.clear();
        SizeType i = 0;
        while (i < n) {
            SizeType j = i;
            if (i + 1 < n && dm[i + 1] > dm[i]) {
                const double s0 = dm[i + 1] - dm[i];
                j               = i + 1;
                while (j + 1 < n) {
                    const double s = dm[j + 1] - dm[j];
                    if (std::abs(s - s0) >
                        2.0 * run_tol(s0, dm[i], dm[j + 1])) {
                        break;
                    }
                    ++j;
                }
                // Backward scan from j because fits() is not monotone.
                while (j > i + 1 && !fits(i, j)) {
                    --j;
                }
            }
            UniformRun r{.begin = i, .count = j - i + 1, .dm0 = dm[i]};
            if (r.count > 1) {
                r.ddm = (dm[j] - dm[i]) / static_cast<double>(j - i);
            }
            runs.push_back(r);
            i = j + 1;
        }
    }
};

/**
 * @brief kAuto -> NUFFT when at least one run qualifies (nufft_run()), the
 * remaining trials by brute force; else, or with every channel killed, brute
 * force. An explicit kNUFFT needs at least one qualifying run.
 */
inline DDMTFFTMethod resolve_method(DDMTFFTMethod requested,
                                    const DelayModel& model) {
    const bool explicit_nufft = requested == DDMTFFTMethod::kNUFFT;
    bool any                  = false;
    for (const auto& r : model.runs) {
        any = any || model.nufft_run(r, explicit_nufft);
    }
    if (explicit_nufft && !any) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT: method 'nufft' needs a uniformly spaced DM grid or "
            "uniform runs of at least {} trials (see "
            "DDMTPlan::generate_levin_dm_grid_piecewise)",
            kMinNufftRun));
    }
    if (requested != DDMTFFTMethod::kAuto) {
        return requested;
    }
    return any && !model.active.empty() ? DDMTFFTMethod::kNUFFT
                                        : DDMTFFTMethod::kBrute;
}

/// @brief Block length whose transforms keep >= 80% of their samples as
/// output: at least 4 * context, rounded so that block + context is an
/// FFT-friendly length.
inline SizeType suggested_nsamps(SizeType context) {
    const auto c = std::max<SizeType>(context, 1);
    return utils::next_fft_size(5 * c) - c;
}

/// @brief Longest transform whose channel spectra (nchans * (N/2 + 1)
/// complex floats) fit in `max_spectra_bytes`, but at least 8 * context.
inline SizeType max_segment_length(SizeType context,
                                   SizeType nchans,
                                   SizeType max_spectra_bytes) {
    const SizeType cap =
        (max_spectra_bytes / (std::max<SizeType>(nchans, 1) * 8)) * 2;
    return std::max(cap, 8 * std::max<SizeType>(context, 512));
}

/**
 * @brief Overlap-save plan of one call: n_out output samples with `context`
 * samples of look-behind + look-ahead per transform. The channel-sum cost is
 * proportional to the transformed samples, so one transform is used when it
 * fits `max_len`, else the fewest balanced segments that do.
 */
struct Segmentation {
    SizeType n_fft{};
    SizeType hop{}; // output samples per segment (last may be shorter)
    SizeType nseg{};
};

inline Segmentation
plan_segments(SizeType n_out, SizeType context, SizeType max_len) {
    Segmentation s;
    s.nseg = 1;
    while (true) {
        const SizeType per = (n_out + s.nseg - 1) / s.nseg;
        s.n_fft            = utils::next_fft_size(per + context);
        if (s.n_fft <= max_len || per <= 1) {
            s.hop  = s.n_fft - context;
            s.nseg = (n_out + s.hop - 1) / s.hop;
            return s;
        }
        ++s.nseg;
    }
}

inline void check_float(SizeType nbits, std::string_view what) {
    if (nbits != 32) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::{}: plan nbits={} != 32; use the packed overload", what,
            nbits));
    }
}

inline void check_packed(SizeType nbits, std::string_view what) {
    if (!bit_pack_utils::is_packed_width(nbits)) {
        throw std::invalid_argument(
            fmt::format("DDMTFFT::{}: plan nbits={} is not a packed width "
                        "(1,2,4,8,16); use the float overload",
                        what, nbits));
    }
}

inline void check_size(SizeType got, SizeType expected, std::string_view what) {
    if (got != expected) {
        throw std::invalid_argument(
            fmt::format("DDMTFFT: {} buffer size mismatch: expected {}, "
                        "got {}",
                        what, expected, got));
    }
}

/// @brief Bytes of one history sample at the plan's bit width.
constexpr SizeType history_elem_bytes(SizeType nbits) noexcept {
    return nbits <= 8 ? 1 : (nbits == 16 ? 2 : 4);
}

/// @brief Checks a saved history's header and returns its valid length, in
/// [guard, context].
inline SizeType check_history(std::span<const float> header,
                              std::uint64_t layout_hash,
                              SizeType guard,
                              SizeType context) {
    const auto len = static_cast<SizeType>(detail::check_fourier_history_header(
        header, detail::kDDMTFFTHistMagic, layout_hash, context, true,
        "DDMTFFT"));
    if (len < guard) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::load_history: history length {} is less than guard {}",
            len, guard));
    }
    return len;
}

/// @brief Checks the ring head and length of a loaded beam state.
inline void check_beam_ring(std::uint64_t head,
                            std::uint64_t len,
                            SizeType guard,
                            SizeType context) {
    if (head >= std::max<SizeType>(context, 1) || len < guard ||
        len > context) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::load_beam_state: invalid history scalars (head={}, "
            "len={}, guard={}, ctx={})",
            head, len, guard, context));
    }
}

/// @brief Moves the history ring's head and length past n_new samples.
inline void advance_ring(SizeType& head,
                         SizeType& len,
                         SizeType context,
                         SizeType n_new) noexcept {
    if (context == 0 || n_new == 0) {
        return;
    }
    if (n_new >= context) {
        head = 0;
        len  = context;
    } else if (len + n_new <= context) {
        len += n_new;
    } else {
        head = (head + len + n_new - context) % context;
        len  = context;
    }
}

/// @brief Calls prepare(history length, nsamps) for a cold stream
/// (reset_history()) of calls of nsamps samples, up to and including its
/// first warm call: later calls repeat that one. The calls are at history
/// lengths guard + i * nsamps (capped at the context); those that output
/// nothing prepare the same transforms, so one stands for all: at most three
/// distinct calls.
template <typename F>
void replay_cold_stream(SizeType nsamps,
                        SizeType guard,
                        SizeType context,
                        const F& prepare) {
    if (nsamps == 0) {
        prepare(guard, 0);
        return;
    }
    const SizeType silent = (context - guard) / nsamps;
    if (silent > 0) {
        prepare(guard, nsamps); // the calls with no output
    }
    const SizeType first = guard + (silent * nsamps); // first output
    prepare(first, nsamps);
    if (first < context) {
        prepare(context, nsamps); // the first warm call
    }
}

} // namespace dmt::algorithms::ddmt_fft
