#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <fmt/format.h>

#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/algorithms/fdmt_fft_boxcar.hpp"

#include "test_helpers.hpp"
#include "test_random.hpp"

namespace boxcar_test {
using namespace dmt;
using algorithms::FDMT;
using algorithms::FDMTBoxcar;

inline auto key(const RawCandidate& c) {
    return std::tuple(c.beam_idx, c.subband_level, c.subband_idx, c.dm_idx,
                      c.filter_idx, c.begin_sample, c.end_sample,
                      c.peak_sample);
}
/// Total order matching OverflowPolicy::kKeepBrightest (brightest first,
/// deterministic tie-breaking).
inline bool brighter(const RawCandidate& a, const RawCandidate& b) noexcept {
    if (a.snr != b.snr) {
        return a.snr > b.snr;
    }
    if (a.peak_sample != b.peak_sample) {
        return a.peak_sample < b.peak_sample;
    }
    if (a.beam_idx != b.beam_idx) {
        return a.beam_idx < b.beam_idx;
    }
    if (a.subband_level != b.subband_level) {
        return a.subband_level < b.subband_level;
    }
    if (a.subband_idx != b.subband_idx) {
        return a.subband_idx < b.subband_idx;
    }
    const uint32_t a_stag = a.flags & kCandidateFlagStaggered;
    const uint32_t b_stag = b.flags & kCandidateFlagStaggered;
    if (a_stag != b_stag) {
        return a_stag < b_stag;
    }
    if (a.dm_idx != b.dm_idx) {
        return a.dm_idx < b.dm_idx;
    }
    if (a.filter_idx != b.filter_idx) {
        return a.filter_idx < b.filter_idx;
    }
    return a.begin_sample < b.begin_sample;
}
inline void sort(std::vector<RawCandidate>& candidates) {
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return key(a) < key(b); });
}
/// Every field of a candidate; fmt prints floats with the digits that tell
/// neighbouring values apart.
inline std::string show(const RawCandidate& c) {
    return fmt::format("beam {} level {} band {} dm {} ({}) filter {} width {} "
                       "[{}, {}] peak {} snr {} channels [{}, {}) MHz [{}, {}] "
                       "flags {}",
                       c.beam_idx, c.subband_level, c.subband_idx, c.dm_idx,
                       c.dm, c.filter_idx, c.width, c.begin_sample,
                       c.end_sample, c.peak_sample, c.snr, c.chan_begin,
                       c.chan_end, c.f_low_mhz, c.f_high_mhz, c.flags);
}

/// Requires equal sets of candidates under `same`. The loop runs without
/// Catch2: these lists hold up to ~10^5 candidates, and an INFO plus nine
/// assertions per candidate dominated the slow (Debug, coverage, sanitizer)
/// CI jobs. Only the first few mismatches are printed.
template <typename Same>
void compare_with(std::vector<RawCandidate> actual,
                  std::vector<RawCandidate> expected,
                  const Same& same) {
    sort(actual);
    sort(expected);
    REQUIRE(actual.size() == expected.size());
    constexpr SizeType kMaxReported = 10;
    SizeType reported               = 0;
    for (SizeType i = 0; i < actual.size() && reported < kMaxReported; ++i) {
        if (same(actual[i], expected[i])) {
            continue;
        }
        ++reported;
        FAIL_CHECK("candidate " << i << "\n  actual   " << show(actual[i])
                                << "\n  expected " << show(expected[i]));
    }
    REQUIRE(reported == 0);
}

/// Equal in every field, the S/N within 2e-5 (relative).
inline void compare(std::vector<RawCandidate> actual,
                    std::vector<RawCandidate> expected) {
    compare_with(
        std::move(actual), std::move(expected),
        [](const RawCandidate& a, const RawCandidate& e) {
            return key(a) == key(e) && a.width == e.width &&
                   a.chan_begin == e.chan_begin && a.chan_end == e.chan_end &&
                   a.flags == e.flags && a.dm == e.dm &&
                   a.f_low_mhz == e.f_low_mhz && a.f_high_mhz == e.f_high_mhz &&
                   Catch::Matchers::WithinRel(e.snr, 2e-5F).match(a.snr);
        });
}

inline bool same_candidate_exact(const RawCandidate& a,
                                 const RawCandidate& b) noexcept {
    return key(a) == key(b) && a.width == b.width &&
           a.chan_begin == b.chan_begin && a.chan_end == b.chan_end &&
           a.flags == b.flags &&
           std::bit_cast<uint32_t>(a.dm) == std::bit_cast<uint32_t>(b.dm) &&
           std::bit_cast<uint32_t>(a.f_low_mhz) ==
               std::bit_cast<uint32_t>(b.f_low_mhz) &&
           std::bit_cast<uint32_t>(a.f_high_mhz) ==
               std::bit_cast<uint32_t>(b.f_high_mhz) &&
           std::bit_cast<uint32_t>(a.snr) == std::bit_cast<uint32_t>(b.snr);
}

// Bit-exact equality of two candidate sets (every field, S/N and floats bit
// for bit).
inline void compare_exact(std::vector<RawCandidate> actual,
                          std::vector<RawCandidate> expected) {
    compare_with(std::move(actual), std::move(expected), same_candidate_exact);
}

// For rows that are not exact in float (FDMT-FFT): float rounding may move
// a point across the threshold, so run edges may differ and whole runs may
// appear or vanish, but only at S/N within `rtol` of the threshold; and
// plateau ties (equal S/N at several samples) may pick another peak sample.
// Runs are matched by (beam, plane, DM, filter) and overlapping extents.
inline void compare_near_threshold(std::vector<RawCandidate> actual,
                                   std::vector<RawCandidate> expected,
                                   float threshold,
                                   float rtol = 1e-4F) {
    const auto row = [](const RawCandidate& c) {
        return std::tuple(c.beam_idx, c.subband_level, c.subband_idx, c.dm_idx,
                          c.filter_idx);
    };
    // Total order on (row, begin_sample, end_sample, peak_sample).
    const auto order = [&](const auto& a, const auto& b) {
        return std::tuple(row(a), a.begin_sample, a.end_sample, a.peak_sample) <
               std::tuple(row(b), b.begin_sample, b.end_sample, b.peak_sample);
    };
    std::sort(actual.begin(), actual.end(), order);
    std::sort(expected.begin(), expected.end(), order);
    const auto marginal = [&](const RawCandidate& c) {
        return std::abs(c.snr / threshold - 1.0F) < rtol;
    };
    const auto overlap = [&](const RawCandidate& a, const RawCandidate& b) {
        return row(a) == row(b) && a.begin_sample <= b.end_sample &&
               b.begin_sample <= a.end_sample;
    };
    SizeType i = 0, j = 0, moved = 0;
    while (i < actual.size() || j < expected.size()) {
        if (i < actual.size() && j < expected.size() &&
            overlap(actual[i], expected[j])) {
            INFO("run " << actual[i].begin_sample << ".."
                        << actual[i].end_sample << " vs "
                        << expected[j].begin_sample << ".."
                        << expected[j].end_sample);
            CHECK_THAT(actual[i].snr,
                       Catch::Matchers::WithinRel(expected[j].snr, 2e-5F));
            moved += actual[i].begin_sample != expected[j].begin_sample ||
                     actual[i].end_sample != expected[j].end_sample ||
                     actual[i].peak_sample != expected[j].peak_sample;
            ++i;
            ++j;
        } else if (j == expected.size() ||
                   (i < actual.size() && order(actual[i], expected[j]))) {
            INFO("extra run at " << actual[i].peak_sample << " snr "
                                 << actual[i].snr);
            CHECK(marginal(actual[i]));
            ++i;
        } else {
            INFO("missing run at " << expected[j].peak_sample << " snr "
                                   << expected[j].snr);
            CHECK(marginal(expected[j]));
            ++j;
        }
    }
    // Rounding moves are rare: at most one run in a hundred.
    CHECK(moved * 100 <= expected.size() + 100);
}

// For FDMT-FFT rows whose values differ by a bound relative to each row's
// peak (overlap-save segments of other lengths with fractional delays: the
// kernel truncation, below 0.5% of the peak). Per (beam, plane, DM,
// filter) row, overlapping runs of both sets form clusters (a point near
// the threshold may split or join runs); matched clusters' peak S/N agree
// within frac * the row's peak + abs_tol (S/N units: noise rows differ by
// a fraction of sigma), and a cluster on one side only peaks within that of
// the threshold.
inline void compare_clusters(const std::vector<RawCandidate>& actual,
                             const std::vector<RawCandidate>& expected,
                             float threshold,
                             double frac,
                             double abs_tol) {
    using Row =
        std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    struct Tagged {
        Row row;
        const RawCandidate* c;
        int side;
    };
    std::vector<Tagged> all;
    for (int side = 0; side < 2; ++side) {
        for (const auto& c : side == 0 ? actual : expected) {
            all.push_back(
                {{c.beam_idx, c.subband_level, c.subband_idx,
                  c.flags & kCandidateFlagStaggered, c.dm_idx, c.filter_idx},
                 &c,
                 side});
        }
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
        return std::tie(a.row, a.c->begin_sample) <
               std::tie(b.row, b.c->begin_sample);
    });
    SizeType i        = 0;
    SizeType clusters = 0;
    while (i < all.size()) {
        // One row at a time: its peak sets the tolerance.
        SizeType end    = i;
        double row_peak = 0;
        while (end < all.size() && all[end].row == all[i].row) {
            row_peak = std::max(row_peak, static_cast<double>(all[end].c->snr));
            ++end;
        }
        const double tol = (frac * row_peak) + abs_tol;
        for (SizeType k = i; k < end;) {
            uint64_t last  = all[k].c->end_sample;
            double peak[2] = {0, 0};
            for (; k < end && all[k].c->begin_sample <= last; ++k) {
                last              = std::max(last, all[k].c->end_sample);
                peak[all[k].side] = std::max(
                    peak[all[k].side], static_cast<double>(all[k].c->snr));
            }
            ++clusters;
            INFO("cluster ending at " << last << ": " << peak[0] << " vs "
                                      << peak[1] << ", row peak " << row_peak);
            if (peak[0] > 0 && peak[1] > 0) {
                CHECK(std::abs(peak[0] - peak[1]) <= tol);
            } else {
                CHECK(std::max(peak[0], peak[1]) <= threshold + tol);
            }
        }
        i = end;
    }
    CHECK(clusters > 0);
}

inline void append(std::vector<RawCandidate>& to, CandidateResultView view) {
    REQUIRE_FALSE(view.overflowed());
    REQUIRE(view.candidates.size() == view.emitted_count);
    to.insert(to.end(), view.candidates.begin(), view.candidates.end());
}

/// The candidates of host `blocks` through `search`, ended by flush() or, with
/// `drain`, by drain().
template <typename Search, typename T>
std::vector<RawCandidate> run_blocks(Search& search,
                                     const std::vector<std::vector<T>>& blocks,
                                     bool drain = false) {
    std::vector<RawCandidate> out;
    for (const auto& block : blocks) {
        append(out, search.execute(std::span<const T>(block)));
    }
    append(out, drain ? search.drain() : search.flush());
    return out;
}

/// `nblocks` packed blocks of `beams` beams of uniform random `nbits`-wide
/// codes: one mt19937(seed) draw per byte.
inline std::vector<std::vector<uint8_t>>
random_packed_blocks(const plans::FDMTPlan& plan,
                     SizeType beams,
                     SizeType nblocks,
                     SizeType nbits,
                     uint32_t seed) {
    std::mt19937 random(seed);
    const SizeType bytes = beams * plan.get_nchans() *
                           test::packed_row_bytes(plan.get_nsamps(), nbits);
    std::vector<std::vector<uint8_t>> out(nblocks, std::vector<uint8_t>(bytes));
    for (auto& block : out) {
        for (auto& x : block) {
            x = static_cast<uint8_t>(random());
        }
    }
    return out;
}

/// Packed input of uniform `nbits`-wide codes: its depth, mean and sigma.
inline void set_uniform_codes(BoxcarConfig& cfg, SizeType nbits) {
    const auto maximum = static_cast<float>(test::max_sample_value(nbits));
    cfg.input_nbits    = nbits;
    cfg.input_mean     = maximum * 0.5F;
    cfg.noise_sigma    = std::sqrt(maximum * (maximum + 2.0F) / 12.0F);
}

inline std::vector<std::vector<float>>
waterfalls(const plans::FDMTPlan& plan, SizeType beams, SizeType blocks) {
    const SizeType per_block = beams * plan.get_nchans() * plan.get_nsamps();
    std::vector<std::vector<float>> input(
        blocks,
        std::vector<float>(beams * plan.get_nchans() * plan.get_nsamps()));
    for (SizeType k = 0; k < blocks; ++k) {
        const auto noise = test_random::normal<float>(per_block, 42 + k);
        for (SizeType b = 0; b < beams; ++b) {
            for (SizeType c = 0; c < plan.get_nchans(); ++c) {
                for (SizeType t = 0; t < plan.get_nsamps(); ++t) {
                    const SizeType time = k * plan.get_nsamps() + t;
                    // A pulse across each block boundary, stronger in the
                    // first input channels to exercise subband selection.
                    const float pulse =
                        time % plan.get_nsamps() < 6 ||
                                time % plan.get_nsamps() > plan.get_nsamps() - 9
                            ? (c < 3 ? 3.0F : 1.0F)
                            : 0.0F;
                    const SizeType i =
                        (b * plan.get_nchans() + c) * plan.get_nsamps() + t;
                    input[k][i] = std::round(noise[i] * 16.0F) / 16.0F + pulse;
                }
            }
        }
    }
    return input;
}

// Direct float64 windows over each plane row's stream (rows in plane, then
// DM order), with the same peak bookkeeping as the engines. `table(row, t,
// f)` gives the threshold and inverse sigma of endpoint t (default: the
// planes' tables).
template <typename Table>
inline std::vector<RawCandidate>
direct_windows(std::span<const plans::BoxcarPlanePlan> planes,
               const std::vector<std::vector<float>>& rows,
               const BoxcarConfig& config,
               Table&& table) {
    std::vector<RawCandidate> expected;
    SizeType row_idx = 0;
    for (const auto& p : planes) {
        for (SizeType d = 0; d < p.dm_grid.size(); ++d, ++row_idx) {
            const auto& values = rows[row_idx];
            std::vector<RawCandidate> open(p.widths.size());
            std::vector<bool> active(p.widths.size());
            const auto point = [&](SizeType t, SizeType f, float snr,
                                   bool is_trap, bool is_tr) {
                RawCandidate c;
                c.peak_sample = c.begin_sample = c.end_sample = t;
                c.snr                                         = snr;
                c.dm                                          = p.dm_grid[d];
                c.dm_idx        = static_cast<uint32_t>(d);
                c.filter_idx    = static_cast<uint32_t>(f);
                c.width         = p.widths[f];
                c.subband_level = p.subband_level;
                c.subband_idx   = p.subband_idx;
                c.chan_begin    = p.chan_begin;
                c.chan_end      = p.chan_end;
                c.flags         = (p.staggered ? kCandidateFlagStaggered : 0U) |
                                  (is_tr ? kCandidateFlagMaskTransition : 0U) |
                                  (is_trap ? kCandidateFlagTrapezoid : 0U);
                c.f_low_mhz     = p.f_low_mhz;
                c.f_high_mhz    = p.f_high_mhz;
                return c;
            };
            const auto feed = [&](SizeType state, bool above, RawCandidate c) {
                if (!above) {
                    if (active[state]) {
                        expected.push_back(open[state]);
                        active[state] = false;
                    }
                } else if (!active[state]) {
                    open[state]   = c;
                    active[state] = true;
                } else {
                    auto& old        = open[state];
                    const auto begin = old.begin_sample;
                    if (c.snr > old.snr) {
                        old              = c;
                        old.begin_sample = begin;
                    }
                    old.end_sample = c.end_sample;
                }
            };
            // Per-width constants and raw pointers: this loop is
            // O(nsamps * sum of widths) per row and runs unoptimized in the
            // coverage job, where every vector access is a call. The sums
            // keep their order (bit-identical to a plain loop).
            const SizeType nwidths = p.widths.size();
            std::vector<SizeType> box_w(nwidths);
            std::vector<SizeType> edge_w(nwidths);
            for (SizeType f = 0; f < nwidths; ++f) {
                box_w[f] = p.widths[f];
                // Trapezoid {1, 2, 1}: the box plus its core (edge width
                // floor((w + 1) / 4) for w >= 3).
                edge_w[f] = (config.use_trapezoid && box_w[f] >= 3)
                                ? ((box_w[f] + 1) / 4)
                                : 0;
            }
            const float* const v   = values.data();
            const SizeType nvalues = values.size();
            for (SizeType t = 0; t < nvalues; ++t) {
                bool any = false;
                RawCandidate best;
                for (SizeType f = 0; f < nwidths; ++f) {
                    const SizeType w      = box_w[f];
                    const SizeType w_edge = edge_w[f];
                    double sum            = 0;
                    const SizeType nbox   = w <= t ? w : t + 1;
                    const float* x        = v + t;
                    for (SizeType k = 0; k < nbox; ++k) {
                        sum += *(x - k);
                    }
                    const SizeType core_end =
                        w_edge > 0 ? (w - w_edge <= t ? w - w_edge : t + 1) : 0;
                    for (SizeType k = w_edge; k < core_end; ++k) {
                        sum += *(x - k);
                    }
                    const bool valid = !config.skip_cold_prefix ||
                                       t >= p.warmup_samples[d] + w - 1;
                    const auto [thr, inv, is_tr] = table(row_idx, t, f);
                    const bool above             = valid && sum >= thr;
                    const auto c = point(t, f, static_cast<float>(sum * inv),
                                         w_edge > 0, is_tr);
                    if (config.peak_mode ==
                        PeakFindingMode::kAllAboveThreshold) {
                        if (above) {
                            expected.push_back(c);
                        }
                    } else if (config.peak_mode ==
                               PeakFindingMode::kContiguousPeakPerWidth) {
                        feed(f, above, c);
                    } else if (above && (!any || c.snr > best.snr)) {
                        best = c;
                        any  = true;
                    }
                }
                if (config.peak_mode ==
                    PeakFindingMode::kContiguousPeakAcrossWidths) {
                    feed(0, any, best);
                }
            }
            for (SizeType f = 0; f < active.size(); ++f) {
                if (active[f]) {
                    expected.push_back(open[f]);
                }
            }
        }
    }
    return expected;
}

inline std::vector<RawCandidate>
direct_windows(std::span<const plans::BoxcarPlanePlan> planes,
               const std::vector<std::vector<float>>& rows,
               const BoxcarConfig& config) {
    // Flat row index -> (plane, DM) for the planes' own tables.
    std::vector<std::pair<SizeType, SizeType>> where;
    for (SizeType ip = 0; ip < planes.size(); ++ip) {
        for (SizeType d = 0; d < planes[ip].dm_grid.size(); ++d) {
            where.emplace_back(ip, d);
        }
    }
    return direct_windows(
        planes, rows, config, [&](SizeType row, SizeType, SizeType f) {
            const auto& p    = planes[where[row].first];
            const SizeType i = (where[row].second * p.widths.size()) + f;
            return std::tuple{p.raw_thresh_lut[i], p.inv_sigma_lut[i], false};
        });
}

// The rows of `planes` over the stream from the materialized FDMT (one
// beam); block k's channels with block_kill[k][c] == 0 read as zero (an
// empty entry: none).
inline std::vector<std::vector<float>>
reference_rows(const plans::FDMTPlan& plan,
               bool smear,
               SizeType beams,
               std::span<const plans::BoxcarPlanePlan> planes,
               const std::vector<std::vector<float>>& input,
               const std::vector<std::vector<uint8_t>>& block_kill) {
    std::vector<std::vector<float>> rows;
    SizeType nrows = 0;
    for (const auto& p : planes) {
        nrows += beams * p.dm_grid.size();
    }
    rows.resize(nrows);
    FDMT fdmt(plan, smear, Exec::cpu(), beams, 0, false, plan.get_nsamps());
    std::vector<float> output(beams * plan.get_dmt_size());
    for (SizeType k = 0; k < input.size(); ++k) {
        auto block       = input[k];
        const auto& kill = block_kill[k];
        for (SizeType c = 0; c < kill.size(); ++c) {
            for (SizeType b = 0; b < beams && kill[c] == 0; ++b) {
                std::fill_n(block.begin() + static_cast<std::ptrdiff_t>(
                                                ((b * plan.get_nchans()) + c) *
                                                plan.get_nsamps()),
                            plan.get_nsamps(), 0.0F);
            }
        }
        fdmt.reset(block, output);
        SizeType index = 0;
        for (const auto& p : planes) {
            fdmt.advance_until_remaining(p.subband_level);
            const auto level = fdmt.view_level_data();
            const auto& pc   = plan.get_container();
            // Public level view is the first beam; the stepper's internal
            // halves include padding. Run separate references per beam.
            REQUIRE(beams == 1);
            for (SizeType d = 0; d < p.dm_grid.size(); ++d) {
                const SizeType offset = (p.coord_offset + p.coord_indices[d]) *
                                        pc.state_shape[p.level].nsamps;
                rows[index].insert(rows[index].end(), level.begin() + offset,
                                   level.begin() + offset + plan.get_nsamps());
                ++index;
            }
        }
        fdmt.finalize();
    }
    return rows;
}

// Candidate times from FDMT row times: less the plan's level-0 causal delay
// (chan_dm plans), saturating at 0, as the engines report them.
inline std::vector<RawCandidate> to_arrival(const plans::FDMTPlan& plan,
                                            std::vector<RawCandidate> cands) {
    const uint64_t lag = plan.get_level0_causal_delay();
    for (auto& c : cands) {
        c.peak_sample  = c.peak_sample > lag ? c.peak_sample - lag : 0;
        c.begin_sample = c.begin_sample > lag ? c.begin_sample - lag : 0;
        c.end_sample   = c.end_sample > lag ? c.end_sample - lag : 0;
    }
    return cands;
}

// The expected candidates: windows summed directly in float64 over the FDMT's
// own planes. With a kill mask the FDMT sees the killed channels as zero and
// the windows use the masked search planes.
inline std::vector<RawCandidate>
reference(const plans::FDMTPlan& plan,
          const BoxcarConfig& config,
          bool smear,
          SizeType beams,
          const std::vector<std::vector<float>>& input,
          std::span<const uint8_t> kill = {}) {
    FDMTBoxcar metadata(plan, config, smear, Exec::cpu(), beams,
                        algorithms::kFDMTAutoFuse, 0,
                        algorithms::kFDMTDefaultMaxMemory, kill);
    const auto planes = metadata.get_search_plans();
    const std::vector<std::vector<uint8_t>> block_kill(
        input.size(), std::vector<uint8_t>(kill.begin(), kill.end()));
    return to_arrival(plan,
                      direct_windows(planes,
                                     reference_rows(plan, smear, beams, planes,
                                                    input, block_kill),
                                     config));
}

/**
 * Per-call kill masks (FDMTBoxcar::execute(waterfall, kill_mask)): block k
 * runs with effective mask ctor AND masks[k] (an empty masks[k]: ctor
 * alone). Killed input reads as zero per block. Endpoint t of block k uses
 * the tables of that mask, except the first S_r + W - 1 endpoints of each
 * row (S_r its support with every channel active) when block k > 0 has a
 * transition: they use the history mask, block k's channels OR every
 * channel live in the R samples before it (R = max S_r + max W - 1; for
 * blocks of at least R samples, the OR of blocks k - 1 and k). Block k has
 * a transition when its mask changed from block k - 1 or its history mask
 * differs from its own. Tables come from constructor-masked instances
 * (independent of the engines' noise model); the warm-up from the
 * constructor mask. One beam.
 *
 * Catch-all (`lags`: each row's search lag, `ring` > 0 entries kept of
 * `needed`): endpoint t of a row with lag L is searched in call
 * q = (t + L) / ns. Once call q has evicted an entry (q >= ring - 1), the
 * blocks up to q - ring + 1 use the catch-all of call min(q, last block):
 * that block's channels OR every channel live from
 * max(0, (q - needed + 1) ns) - R on.
 */
struct MaskedReference {
    std::vector<std::vector<uint8_t>> effective;
    std::vector<RawCandidate> candidates;
};
inline MaskedReference
masked_reference(const plans::FDMTPlan& plan,
                 const BoxcarConfig& config,
                 bool smear,
                 const std::vector<std::vector<float>>& input,
                 std::span<const uint8_t> ctor,
                 const std::vector<std::vector<uint8_t>>& masks,
                 std::span<const uint64_t> lags = {},
                 SizeType ring                  = 0,
                 SizeType needed                = 0) {
    const SizeType nchans = plan.get_nchans();
    const SizeType ns     = plan.get_nsamps();
    const auto metadata   = [&](std::span<const uint8_t> kill) {
        return FDMTBoxcar(plan, config, smear, Exec::cpu(), 1,
                          algorithms::kFDMTAutoFuse, 0,
                          algorithms::kFDMTDefaultMaxMemory, kill);
    };
    MaskedReference out;
    for (SizeType k = 0; k < input.size(); ++k) {
        std::vector<uint8_t> e(nchans, 1);
        for (SizeType c = 0; c < nchans; ++c) {
            const bool on = (ctor.empty() || ctor[c] != 0) &&
                            (masks[k].empty() || masks[k][c] != 0);
            e[c]          = on ? 1 : 0;
        }
        out.effective.push_back(e);
    }
    // Flat row tables of a mask, cached.
    struct Tables {
        std::vector<float> thr, inv;
    };
    std::map<std::vector<uint8_t>, Tables> cache;
    const auto tables = [&](const std::vector<uint8_t>& mask) -> const Tables& {
        auto it = cache.find(mask);
        if (it == cache.end()) {
            Tables t;
            const auto m = metadata(mask);
            for (const auto& p : m.get_search_plans()) {
                t.thr.insert(t.thr.end(), p.raw_thresh_lut.begin(),
                             p.raw_thresh_lut.end());
                t.inv.insert(t.inv.end(), p.inv_sigma_lut.begin(),
                             p.inv_sigma_lut.end());
            }
            it = cache.emplace(mask, std::move(t)).first;
        }
        return it->second;
    };
    std::vector<uint64_t> support;
    {
        const auto all = metadata({});
        for (const auto& p : all.get_search_plans()) {
            support.insert(support.end(), p.warmup_samples.begin(),
                           p.warmup_samples.end());
        }
    }
    const auto ctor_meta = metadata(ctor);
    const auto planes    = ctor_meta.get_search_plans();
    const SizeType nf    = planes.front().widths.size();
    const uint64_t reach = *std::max_element(support.begin(), support.end()) +
                           planes.front().widths.back() - 1;
    std::vector<const Tables*> steady;
    std::vector<const Tables*> transition;
    for (SizeType k = 0; k < input.size(); ++k) {
        steady.push_back(&tables(out.effective[k]));
        const Tables* tr = nullptr;
        if (k > 0) {
            // Blocks j < k with a sample in [k ns - reach, k ns).
            std::vector<uint8_t> h = out.effective[k];
            for (SizeType j = 0; j < k; ++j) {
                if ((j + 1) * ns + reach > k * ns) {
                    for (SizeType c = 0; c < nchans; ++c) {
                        h[c] = h[c] | out.effective[j][c];
                    }
                }
            }
            if (out.effective[k] != out.effective[k - 1] ||
                h != out.effective[k]) {
                tr = &tables(h);
            }
        }
        transition.push_back(tr);
    }
    // The catch-all of call q: block q OR every block live from its
    // oldest searched block's reach on.
    std::vector<const Tables*> catch_all;
    const bool use_catch = !lags.empty() && needed > ring;
    for (SizeType q = 0; use_catch && q < input.size(); ++q) {
        const uint64_t oldest =
            q + 1 >= needed ? (q + 1 - needed) * ns : uint64_t{0};
        const uint64_t from    = oldest > reach ? oldest - reach : 0;
        std::vector<uint8_t> h = out.effective[q];
        for (SizeType j = 0; j < q; ++j) {
            if ((j + 1) * ns > from) {
                for (SizeType c = 0; c < nchans; ++c) {
                    h[c] = h[c] | out.effective[j][c];
                }
            }
        }
        catch_all.push_back(&tables(h));
    }
    const auto rows =
        reference_rows(plan, smear, 1, planes, input, out.effective);
    out.candidates = direct_windows(
        planes, rows, config, [&](SizeType row, SizeType t, SizeType f) {
            const SizeType k  = t / ns;
            const Tables* tab = steady[k];
            bool is_tr =
                transition[k] != nullptr &&
                t < (k * ns) + support[row] + planes.front().widths[f] - 1;
            if (is_tr) {
                tab = transition[k];
            }
            if (use_catch) {
                const SizeType q = (t + lags[row]) / ns;
                if (q + 1 >= ring && k + ring <= q + 1) {
                    tab = catch_all[std::min(q, input.size() - 1)];
                    const SizeType front_k     = q + 1 - ring;
                    const Tables* front_steady = front_k < input.size()
                                                     ? steady[front_k]
                                                     : steady.back();
                    const bool front_had_tr    = front_k < input.size() &&
                                                 transition[front_k] != nullptr;
                    const bool front_tr = (tab != front_steady) || front_had_tr;
                    is_tr = front_tr && (t < (front_k * ns) + support[row] +
                                                 planes.front().widths[f] - 1);
                }
            }
            return std::tuple{tab->thr[(row * nf) + f],
                              tab->inv[(row * nf) + f], is_tr};
        });
    out.candidates = to_arrival(plan, std::move(out.candidates));
    return out;
}

inline std::vector<RawCandidate>
batched_reference(const plans::FDMTPlan& plan,
                  const BoxcarConfig& config,
                  bool smear,
                  SizeType beams,
                  const std::vector<std::vector<float>>& input,
                  std::span<const uint8_t> kill = {}) {
    std::vector<RawCandidate> expected;
    const SizeType size = plan.get_nchans() * plan.get_nsamps();
    for (SizeType b = 0; b < beams; ++b) {
        auto beam = input;
        for (SizeType k = 0; k < input.size(); ++k) {
            beam[k].assign(input[k].begin() + b * size,
                           input[k].begin() + (b + 1) * size);
        }
        auto candidates = reference(plan, config, smear, 1, beam, kill);
        for (auto& c : candidates) {
            c.beam_idx = static_cast<uint32_t>(b);
        }
        expected.insert(expected.end(), candidates.begin(), candidates.end());
    }
    return expected;
}

/// FDMTBoxcar::estimate_memory() cases: screens, packed input, keep stores,
/// kill mask, beams, an explicit chunk, a budget-chosen chunk, subbands.
struct EstimateCase {
    const char* name;
    plans::FDMTPlan plan;
    BoxcarConfig config;
    SizeType beams  = 1;
    SizeType chunk  = 0;
    SizeType budget = algorithms::kFDMTDefaultMaxMemory;
    std::vector<uint8_t> kill{};
};
inline std::vector<EstimateCase> estimate_cases(Exec exec = Exec::cpu()) {
    const plans::FDMTPlan plan(1000.0F, 1500.0F, 128, 2048, 0.001F, 200);
    std::vector<EstimateCase> cases;
    BoxcarConfig cfg;
    cfg.max_boxcar = 64;
    cases.push_back({"auto screen", plan, cfg, 1});
    for (const auto mode :
         {BoxcarScreenMode::kPrefix, BoxcarScreenMode::kKadane,
          BoxcarScreenMode::kNone}) {
        BoxcarConfig c = cfg;
        c.screen_mode  = mode;
        cases.push_back({"screen mode", plan, c, 2});
    }
    // Trapezoids: the Kadane gate's edge-lag windows.
    BoxcarConfig trap  = cfg;
    trap.screen_mode   = BoxcarScreenMode::kKadane;
    trap.use_trapezoid = true;
    cases.push_back({"kadane trapezoid", plan, trap, 2});
    BoxcarConfig packed = cfg;
    packed.input_nbits  = 8;
    packed.input_mean   = 127;
    packed.noise_sigma  = 3;
    cases.push_back({"packed 8-bit", plan, packed, 2});
    BoxcarConfig keep     = cfg;
    keep.overflow_policy  = OverflowPolicy::kKeepBrightest;
    keep.max_cands_per_dm = 4;
    cases.push_back({"keep brightest", plan, keep, 2});
    std::vector<uint8_t> kill(plan.get_nchans(), 1);
    std::fill(kill.begin() + 10, kill.begin() + 20, 0);
    cases.push_back({"kill mask", plan, cfg, 2, 0,
                     algorithms::kFDMTDefaultMaxMemory, kill});
    cases.push_back({"explicit chunk", plan, cfg, 1, 256});
    // A budget the whole block does not fit: a shorter chunk, derived from the
    // engine's own minimum-memory estimate.
    const plans::FDMTPlan budget_plan(1100.0F, 1714.0F, 1152, 4096, 455.6e-6F,
                                      2700);
    const SizeType min_budget =
        FDMTBoxcar::estimate_minimum_memory(budget_plan, cfg, true, exec)
            .max_memory_bytes;
    cases.push_back({"budget chunk", budget_plan, cfg, 1, 0, min_budget});
    cases.push_back({"subbands",
                     plans::FDMTPlan(1000.0F, 1500.0F, 128, 2048, 0.001F, 200,
                                     0, 1, "valid", 1),
                     cfg, 1});
    return cases;
}
/// Every field of two memory usages.
inline void check_same_usage(const algorithms::FDMTBoxcarMemoryUsage& a,
                             const algorithms::FDMTBoxcarMemoryUsage& b) {
    CHECK(a.plan == b.plan);
    CHECK(a.state == b.state);
    CHECK(a.history == b.history);
    CHECK(a.peaks == b.peaks);
    CHECK(a.workspace == b.workspace);
    CHECK(a.candidates == b.candidates);
    CHECK(a.staging == b.staging);
    CHECK(a.host == b.host);
}

/// The estimate of a built FDMTBoxcar or FDMTFFTBoxcar: its usage and chunk.
template <typename Search>
void check_estimate(const algorithms::FDMTBoxcarMemoryEstimate& e,
                    const Search& search) {
    check_same_usage(e.usage, search.get_memory_usage());
    CHECK(e.chunk_nsamps == search.get_chunk_nsamps());
}

/// FDMTBoxcar::estimate_memory() equals the built instance in every
/// estimate_cases() case; then per_case(instance, case).
template <typename PerCase>
void check_estimates(const Exec& exec, const PerCase& per_case) {
    for (const auto& c : estimate_cases(exec)) {
        INFO(c.name << " beams " << c.beams);
        const auto e = FDMTBoxcar::estimate_memory(
            c.plan, c.config, true, exec, c.beams, algorithms::kFDMTAutoFuse,
            c.chunk, c.budget, c.kill);
        FDMTBoxcar f(c.plan, c.config, true, exec, c.beams,
                     algorithms::kFDMTAutoFuse, c.chunk, c.budget, c.kill);
        check_estimate(e, f);
        CHECK(e.usage.budgeted() <= c.budget);
        if (c.chunk != 0) {
            CHECK(e.chunk_nsamps == c.chunk);
        }
        if (c.budget < algorithms::kFDMTDefaultMaxMemory) {
            CHECK(e.chunk_nsamps < c.plan.get_nsamps());
        }
        per_case(f, c);
    }
}

/// A 2^40-candidate store (tens of TB, on the device and the host): sized,
/// never allocated (an allocation would throw).
inline void check_estimate_allocates_nothing(const Exec& exec) {
    const auto c       = estimate_cases().front();
    BoxcarConfig cfg   = c.config;
    cfg.max_candidates = SizeType{1} << 40;
    const auto e       = FDMTBoxcar::estimate_memory(
        c.plan, cfg, true, exec, 1, algorithms::kFDMTAutoFuse, 0, SIZE_MAX / 2);
    CHECK(e.usage.candidates >= cfg.max_candidates * sizeof(RawCandidate));
}
} // namespace boxcar_test
