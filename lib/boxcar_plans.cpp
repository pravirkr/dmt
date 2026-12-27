#include "dmt/common/boxcar_plans.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "lib/internal/boxcar.hpp"
#include "lib/internal/dm_utils.hpp"
#include "lib/internal/fdmt_box_weights.hpp"
#include "lib/internal/fdmt_int_tree.hpp"
#include "lib/internal/fdmt_variance.hpp"

namespace dmt::plans {

std::vector<uint32_t> generate_box_width_trials(SizeType max_width,
                                                float wtsp) {
    // Up to 4096 the search is tuned (GPU: prefix ring in shared memory);
    // wider boxes run correctly with no speed promise. The cap only guards
    // against a mistyped width (2^20 samples is over a minute at 64 us).
    constexpr SizeType kMaxWidth = SizeType{1} << 20;
    if (max_width == 0 || max_width > kMaxWidth ||
        !utils::is_finite_bits(wtsp) || wtsp < 1.0F) {
        throw std::invalid_argument(
            "Boxcar: max_width must be 1..1048576 and wtsp finite >= 1");
    }
    // Per-row tables grow with the number of widths and are built before
    // the memory budget is checked: at most 4096 widths. Checked while
    // building, so a bad width fails before a long list is made.
    constexpr SizeType kMaxTrials = 4096;
    const auto too_many           = [&] {
        return std::invalid_argument(fmt::format(
            "Boxcar: max_width {} at wtsp {} gives more than {} widths; raise "
            "wtsp",
            max_width, wtsp, kMaxTrials));
    };
    std::vector<uint32_t> widths;
    for (SizeType w = 1; w <= max_width;) {
        if (widths.size() == kMaxTrials) {
            throw too_many();
        }
        widths.push_back(static_cast<uint32_t>(w));
        const double next = static_cast<double>(w) * wtsp;
        if (next > static_cast<double>(max_width)) {
            break;
        }
        w = std::max(w + 1, static_cast<SizeType>(std::ceil(next)));
    }
    // The bank ends on max_width: the widest box searched is the one asked
    // for, even when the geometric steps stop below it.
    if (widths.back() < max_width) {
        if (widths.size() == kMaxTrials) {
            throw too_many();
        }
        widths.push_back(static_cast<uint32_t>(max_width));
    }
    return widths;
}

} // namespace dmt::plans

namespace dmt::algorithms::detail {

namespace {
/// Every node of one FDMT level: the box lengths of the level-0 leaves it
/// sums (killed channels excluded) as an ascending (length, count)
/// histogram, and the largest shift + reach over those leaves (0 when it
/// has none). A row's noise terms and support depend on its node's only.
struct LeafLevel {
    std::vector<SizeType> first{0}; ///< node i: entries [first[i], first[i+1])
    std::vector<BoxcarLengthBin> entries;
    std::vector<uint64_t> reach;

    void clear() {
        first.assign(1, 0);
        entries.clear();
        reach.clear();
    }
    [[nodiscard]] std::span<const BoxcarLengthBin> hist(SizeType i) const {
        return {entries.data() + first[i], entries.data() + first[i + 1]};
    }
};

/// Level 0: one leaf per coordinate.
void leaf_level(const plans::FDMTPlanContainer& pc,
                bool smear,
                std::span<const uint8_t> kill_mask,
                LeafLevel& out) {
    out.clear();
    const auto& coords = pc.coordinates[0];
    out.reach.resize(coords.size(), 0);
    for (SizeType idx = 0; idx < coords.size(); ++idx) {
        const auto& c  = coords[idx];
        const auto dt  = pc.grids[0][c.i_sub].dt_grid[c.i_dt];
        SizeType s     = static_cast<SizeType>(std::abs(dt));
        SizeType reach = s;
        if (!pc.level0_boxes.empty()) {
            // chan_dm plan: the box of s + 1 samples ends `lag` samples
            // back; without smearing the row reads one sample at `point`.
            const auto& box = pc.level0_boxes[idx];
            s               = static_cast<SizeType>(box.s);
            reach           = smear ? static_cast<SizeType>(box.lag) + s
                                    : static_cast<SizeType>(box.point);
        }
        // A killed channel adds no noise or signal (it reads as zero).
        if (kill_mask.empty() || kill_mask[c.i_sub] != 0) {
            const SizeType len = smear ? s + 1 : 1;
            if (len > UINT32_MAX) {
                throw std::invalid_argument(
                    "FDMTBoxcar: level-0 box is too long");
            }
            out.entries.push_back({static_cast<uint32_t>(len), 1U});
            out.reach[idx] = reach;
        }
        out.first.push_back(out.entries.size());
    }
}

/// Level `level` from level - 1: each node merges its tail and (shifted
/// by its delay) head.
void sum_level(const plans::FDMTPlanContainer& pc,
               SizeType level,
               const LeafLevel& prev,
               LeafLevel& out) {
    out.clear();
    const auto& coords = pc.coordinates[level];
    const auto nsamps  = pc.state_shape[level - 1].nsamps;
    out.reach.resize(coords.size(), 0);
    out.first.reserve(coords.size() + 1);
    out.entries.reserve(std::max(prev.entries.size(), coords.size() * 2));
    for (SizeType idx = 0; idx < coords.size(); ++idx) {
        const auto& c  = coords[idx];
        const auto a   = prev.hist(c.tail_buf_offset / nsamps);
        uint64_t reach = a.empty() ? 0 : prev.reach[c.tail_buf_offset / nsamps];
        std::span<const BoxcarLengthBin> b;
        if (c.i_coord_head != SIZE_MAX) {
            const SizeType h = c.head_buf_offset / nsamps;
            b                = prev.hist(h);
            if (!b.empty()) {
                reach = std::max<uint64_t>(reach, c.delay + prev.reach[h]);
            }
        }
        const SizeType base   = out.entries.size();
        const SizeType merged = merge_length_bins(a, b, nullptr);
        out.entries.resize(base + merged);
        (void)merge_length_bins(a, b, out.entries.data() + base);
        out.reach[idx] = reach;
        out.first.push_back(out.entries.size());
    }
}
} // namespace

std::vector<plans::BoxcarPlanePlan>
make_boxcar_plans(const plans::FDMTPlan& plan,
                  const BoxcarConfig& config,
                  bool smear,
                  std::span<const uint8_t> kill_mask,
                  uint64_t extra_warmup,
                  int nthreads) {
    if (plan.get_mode() != "valid" ||
        !utils::is_finite_bits(config.detect_thresh) ||
        config.detect_thresh <= 0 ||
        !utils::is_finite_bits(config.noise_sigma) || config.noise_sigma <= 0 ||
        config.max_candidates == 0 ||
        static_cast<unsigned>(config.peak_mode) >
            static_cast<unsigned>(PeakFindingMode::kAllAboveThreshold) ||
        static_cast<unsigned>(config.overflow_policy) >
            static_cast<unsigned>(OverflowPolicy::kKeepBrightestByWidth) ||
        static_cast<unsigned>(config.screen_mode) >
            static_cast<unsigned>(BoxcarScreenMode::kAuto) ||
        plan.get_nchans() > UINT32_MAX ||
        (!kill_mask.empty() && kill_mask.size() != plan.get_nchans())) {
        throw std::invalid_argument(
            "FDMTBoxcar: invalid configuration (requires valid mode, positive "
            "finite threshold/sigma and capacity, kill mask of nchans "
            "entries)");
    }
    // kKeepBrightest / kKeepBrightestByWidth keep a store per row:
    // the default 4096 (meant for kDropNew) would cost GBs on a large search.
    constexpr SizeType kMaxKeepPerDM = 1024;
    if (algorithms::detail::is_keep_brightest(config.overflow_policy) &&
        (config.max_cands_per_dm == 0 ||
         config.max_cands_per_dm > kMaxKeepPerDM)) {
        const char* policy_name =
            config.overflow_policy == OverflowPolicy::kKeepBrightestByWidth
                ? "kKeepBrightestByWidth"
                : "kKeepBrightest";
        throw std::invalid_argument(
            fmt::format("FDMTBoxcar: {} needs max_cands_per_dm in 1..{} (a "
                        "per-row store; e.g. 16), got {}",
                        policy_name, kMaxKeepPerDM, config.max_cands_per_dm));
    }
    const bool packed = config.input_nbits != 32;
    if ((!packed && config.input_mean != 0) ||
        !utils::is_finite_bits(config.input_mean) ||
        (packed && config.input_nbits != 1 && config.input_nbits != 2 &&
         config.input_nbits != 4 && config.input_nbits != 8 &&
         config.input_nbits != 16) ||
        config.input_mean < 0 ||
        (packed && config.input_mean >
                       static_cast<float>((1U << config.input_nbits) - 1))) {
        throw std::invalid_argument(
            "FDMTBoxcar: input_nbits must be 32 or 1/2/4/8/16; packed mean "
            "must be finite and within code range; float mean must be zero");
    }
    // Bound every intermediate and the rebased boxcar prefix, not just an
    // emitted window. The common dyadic scale is exact; there is no extra
    // level-0 mean rounding in the search path.
    if (packed) {
        const uint64_t maxval = (uint64_t{1} << config.input_nbits) - 1;
        uint64_t leaf         = 1;
        if (smear) {
            const auto weights = plan.get_box_weights();
            for (SizeType len = 1; len <= weights.size(); ++len) {
                leaf = std::max(leaf,
                                static_cast<uint64_t>(len) * weights[len - 1]);
            }
        }
        const uint64_t prefix_span =
            static_cast<uint64_t>(config.use_trapezoid ? 2 : 1) *
            (static_cast<uint64_t>(config.max_boxcar) + 4096U);
        if (leaf > UINT64_MAX / maxval / plan.get_nchans() / prefix_span) {
            throw std::invalid_argument(
                "FDMTBoxcar: dyadic integer prefix would overflow uint64");
        }
    }
    const auto widths =
        plans::generate_box_width_trials(config.max_boxcar, config.wtsp);
    const auto& pc       = plan.get_container();
    const SizeType root  = plan.get_niters();
    const SizeType depth = plan.get_subband_depth();
    const auto root_dm   = plan.get_dm_grid_final();
    const double unit =
        std::ldexp(1.0, -static_cast<int>(plan.get_box_fraction_bits()));
    std::vector<plans::BoxcarPlanePlan> planes;
    // The leaves of every node, a level at a time (each row's trace over
    // its subtree, shared by the rows that share nodes).
    LeafLevel prev;
    LeafLevel cur;
    leaf_level(pc, smear, kill_mask, cur);
    // Every subband of the searched levels: the tree subbands and, below
    // the root, the staggered ones that straddle their boundaries.
    for (SizeType l = 0; l <= root; ++l) {
        if (l > 0) {
            std::swap(prev, cur);
            sum_level(pc, l, prev, cur);
        }
        if (l < root - depth) {
            continue;
        }
        for (SizeType band = 0; band < pc.grids[l].size(); ++band) {
            const auto& grid = pc.grids[l][band];
            const auto begin = grid.chan_begin;
            const auto end   = grid.chan_end;
            plans::BoxcarPlanePlan out;
            out.level         = l;
            out.subband_level = static_cast<uint32_t>(root - l);
            out.subband_idx   = static_cast<uint32_t>(band);
            out.staggered     = grid.staggered;
            out.chan_begin    = static_cast<uint32_t>(begin);
            out.chan_end      = static_cast<uint32_t>(end);
            out.f_low_mhz =
                plan.get_f_min() + static_cast<float>(begin) * plan.get_df();
            out.f_high_mhz =
                plan.get_f_min() + static_cast<float>(end) * plan.get_df();
            out.coord_offset = grid.coord_offset;
            out.widths       = widths;
            // The rows the search scores: the plan's selection (subband
            // DM grids), else every trial of the subband.
            if (grid.search_rows.empty()) {
                out.coord_indices.resize(grid.ndt);
                for (SizeType d = 0; d < grid.ndt; ++d) {
                    out.coord_indices[d] = static_cast<uint32_t>(d);
                }
            } else {
                out.coord_indices = grid.search_rows;
            }
            const SizeType nsel = out.coord_indices.size();
            if (grid.ndt > UINT32_MAX || grid.ndt > SIZE_MAX / widths.size()) {
                throw std::invalid_argument(
                    "FDMTBoxcar: trial table is too large");
            }
            out.dm_grid.resize(nsel);
            out.warmup_samples.resize(nsel);
            out.inv_sigma_lut.resize(nsel * widths.size());
            out.raw_thresh_lut.resize(nsel * widths.size());
            if (packed) {
                out.integer_mean_lut.resize(nsel * widths.size());
                out.integer_thresh_lut.resize(nsel * widths.size());
            }
            const double f0 = out.f_low_mhz;
            const double f1 = out.f_high_mhz;
            const double delay_per_dm =
                kDispConst * (1.0 / (f0 * f0) - 1.0 / (f1 * f1));
            const auto box_bits   = plan.get_box_fraction_bits();
            bool err_float        = false;
            bool err_int          = false;
            const int omp_threads = std::max(1, nthreads);
#pragma omp parallel for num_threads(omp_threads)                              \
    schedule(static) if (omp_threads > 1 && nsel >= 512)                       \
    reduction(|| : err_float, err_int)
            for (SizeType k = 0; k < nsel; ++k) {
                const SizeType d = out.coord_indices[k];
                // Leaf lengths of the row, as a histogram: a row has one
                // leaf per channel but only a few distinct box lengths, and
                // the noise terms below depend on the length alone.
                const SizeType node      = grid.coord_offset + d;
                const auto length_counts = cur.hist(node);
                uint64_t support         = cur.reach[node];
                support = std::max<uint64_t>(support, pc.level0_causal_delay);
                out.warmup_samples[k] = support + extra_warmup;
                out.dm_grid[k] = (l == root)
                                     ? root_dm[d]
                                     : static_cast<float>(
                                           static_cast<float>(grid.dt_grid[d]) *
                                           plan.get_tsamp() / delay_per_dm);
                const double mw = packed ? row_mean_weight(length_counts, smear,
                                                           box_bits, unit)
                                         : 0.0;
                for (SizeType f = 0; f < widths.size(); ++f) {
                    const auto r =
                        row_width_noise(length_counts, widths[f], config, smear,
                                        box_bits, unit, packed, mw);
                    if (!r.ok_float) {
                        err_float = true;
                        continue;
                    }
                    if (!r.ok_int) {
                        err_int = true;
                        continue;
                    }
                    out.inv_sigma_lut[(k * widths.size()) + f]  = r.inv_sigma;
                    out.raw_thresh_lut[(k * widths.size()) + f] = r.thresh;
                    if (packed) {
                        out.integer_mean_lut[(k * widths.size()) + f] =
                            r.integer_mean;
                        out.integer_thresh_lut[(k * widths.size()) + f] =
                            r.integer_thresh;
                    }
                }
            }
            if (err_float) {
                throw std::invalid_argument(
                    "FDMTBoxcar: sigma/threshold is outside float32 range");
            }
            if (err_int) {
                throw std::invalid_argument(
                    "FDMTBoxcar: integer threshold exceeds uint64");
            }
            planes.push_back(std::move(out));
        }
    }
    return planes;
}

kadane::KadaneGatePlan
make_engine_gate_plan(const plans::FDMTPlan& plan,
                      const BoxcarConfig& config,
                      std::span<const plans::BoxcarPlanePlan> planes,
                      std::span<const double> means,
                      double integer_unit,
                      bool use_box_smearing,
                      bool carry32,
                      int nthreads) {
    const auto& widths = planes.front().widths;
    std::vector<float> thresholds;
    std::vector<uint64_t> cutoffs;
    for (const auto& p : planes) {
        thresholds.insert(thresholds.end(), p.raw_thresh_lut.begin(),
                          p.raw_thresh_lut.end());
        cutoffs.insert(cutoffs.end(), p.integer_thresh_lut.begin(),
                       p.integer_thresh_lut.end());
    }
    const SizeType n_rows = thresholds.size() / widths.size();
    if (config.input_nbits == 32) {
        return {
            widths,  config.use_trapezoid, n_rows, thresholds, {}, {}, false, 0,
            nthreads};
    }
    for (SizeType i = 0; i < thresholds.size(); ++i) {
        if (cutoffs[i] != UINT64_MAX) {
            const double centered =
                (static_cast<double>(cutoffs[i]) - means[i]) * integer_unit;
            if (centered > 0.0) {
                thresholds[i] =
                    std::min(thresholds[i], static_cast<float>(centered));
            }
        }
    }
    return {widths,
            config.use_trapezoid,
            n_rows,
            thresholds,
            means,
            cutoffs,
            carry32,
            max_int_search_sample(plan, use_box_smearing, config.input_nbits),
            nthreads};
}

std::vector<double> kadane_row_m1(const BoxcarConfig& config,
                                  std::span<const uint32_t> widths,
                                  std::span<const double> means) {
    const uint32_t w0  = widths[0];
    const uint32_t we0 = config.use_trapezoid ? trapezoid_edge_width(w0) : 0U;
    const double g0    = we0 == 0U ? static_cast<double>(w0)
                                   : static_cast<double>(2U * (w0 - we0));
    std::vector<double> row_m1(means.size() / widths.size());
    for (SizeType r = 0; r < row_m1.size(); ++r) {
        row_m1[r] = means[r * widths.size()] / g0;
    }
    return row_m1;
}

std::vector<BoxcarRow>
make_boxcar_rows(const plans::FDMTPlan& plan,
                 std::span<const plans::BoxcarPlanePlan> planes) {
    std::vector<BoxcarRow> rows;
    const auto& pc      = plan.get_container();
    const SizeType root = plan.get_niters();
    std::vector<std::vector<SizeType>> level_history(root + 1);
    for (SizeType l = 1; l <= root; ++l) {
        level_history[l].resize(pc.coordinates[l].size(), 0);
        for (const auto& c : pc.coordinates_sum[l]) {
            level_history[l][c.buf_offset / pc.state_shape[l].nsamps] =
                c.hist_offset;
        }
    }
    for (SizeType pi = 0; pi < planes.size(); ++pi) {
        const auto& plane = planes[pi];
        const bool unmat  = (plane.level == root) || plane.staggered;
        for (SizeType d = 0; d < plane.dm_grid.size(); ++d) {
            BoxcarRow row;
            row.plane            = static_cast<uint32_t>(pi);
            row.row              = plane.coord_offset + plane.coord_indices[d];
            row.warmup           = plane.warmup_samples[d];
            row.unmaterialized   = unmat;
            row.candidate.dm     = plane.dm_grid[d];
            row.candidate.dm_idx = static_cast<uint32_t>(d);
            row.candidate.subband_level = plane.subband_level;
            row.candidate.subband_idx   = plane.subband_idx;
            row.candidate.flags =
                plane.staggered ? kCandidateFlagStaggered : 0U;
            row.candidate.chan_begin = plane.chan_begin;
            row.candidate.chan_end   = plane.chan_end;
            row.candidate.f_low_mhz  = plane.f_low_mhz;
            row.candidate.f_high_mhz = plane.f_high_mhz;
            if (unmat) {
                const SizeType lvl  = plane.level;
                const SizeType prev = pc.state_shape[lvl - 1].nsamps;
                const auto& c       = pc.coordinates[lvl][row.row];
                row.tail            = c.tail_buf_offset / prev;
                row.head            = c.i_coord_head == SIZE_MAX
                                          ? SIZE_MAX
                                          : c.head_buf_offset / prev;
                row.delay           = row.head == SIZE_MAX ? 0 : c.delay;
                // Only coordinates_sum stores the allocated history slot.
                if (row.head != SIZE_MAX) {
                    row.hist = level_history[lvl][row.row];
                }
            }
            rows.push_back(row);
        }
    }
    return rows;
}

} // namespace dmt::algorithms::detail
