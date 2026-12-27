#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dmt/algorithms/fdmt_boxcar.hpp"

#include "lib/internal/boxcar_noise.hpp"
#include "lib/internal/device_macros.hpp"
#include "lib/internal/engines.hpp"
#include "lib/internal/fdmt_variance.hpp"
#include "lib/internal/kadane_plan.hpp"

namespace dmt::algorithms::detail {

/// Device memory cap for GPU wide-boxcar (> 4096) prefix rings: blocks are
/// launched in batches whose rings fit within this budget (at least one block).
inline constexpr SizeType kGlobalRingBytes = SizeType{256} << 20;

/// Search planes of `plan`. Channels with kill_mask[c] == 0 are excluded
/// from the noise model (empty: keep all); `extra_warmup` is added to every
/// row's cold support (FDMT-FFT's interpolation guard).
[[nodiscard]] std::vector<plans::BoxcarPlanePlan>
make_boxcar_plans(const plans::FDMTPlan& plan,
                  const BoxcarConfig& config,
                  bool smear,
                  std::span<const uint8_t> kill_mask = {},
                  uint64_t extra_warmup              = 0,
                  int nthreads                       = 1);

/// Channels whose input FDMTBoxcar zeroes (kill_mask[c] == 0), as runs
/// [begin, end) of consecutive channels; none for an empty mask.
[[nodiscard]] inline std::vector<std::pair<SizeType, SizeType>>
boxcar_kill_runs(std::span<const uint8_t> kill_mask) {
    std::vector<std::pair<SizeType, SizeType>> runs;
    for (SizeType c = 0; c < kill_mask.size(); ++c) {
        if (kill_mask[c] != 0) {
            continue;
        }
        if (!runs.empty() && runs.back().second == c) {
            ++runs.back().second;
        } else {
            runs.emplace_back(c, c + 1);
        }
    }
    return runs;
}

/**
 * @brief A group of the width screen: consecutive widths [w_lo, w_hi] with
 * w_hi < 2 w_lo. For each width w of the group the boxcar sum
 * P(t) - P(t - w) is at most P(t) - min(P[t - w_hi .. t - w_lo]), with the
 * same rounding (it is monotonic), so a tile whose bound stays under the
 * group's smallest threshold has no hit for any of its widths. The range
 * minimum is two overlapping runs of 2^level entries.
 */
struct BoxcarScreenGroup {
    uint32_t f_lo;  ///< first filter index
    uint32_t f_hi;  ///< one past the last filter index
    uint32_t w_lo;  ///< smallest width
    uint32_t w_hi;  ///< largest width
    uint32_t level; ///< floor(log2(w_hi - w_lo + 1))
};

/**
 * @brief Width groups of the screen for `widths` (ascending), or none when
 * grouping would not pay: each group check and each range-minimum level
 * costs about one width check, so the screen is used only when groups plus
 * levels are under half the widths (163 widths form 8 groups; 12 widths at
 * spacing 1.5 form 7 and run faster ungrouped). Trapezoid widths are not
 * bounded by the range minimum and stay single.
 */
[[nodiscard]] inline std::vector<BoxcarScreenGroup>
boxcar_screen_groups(std::span<const uint32_t> widths, bool use_trapezoid) {
    std::vector<BoxcarScreenGroup> groups;
    uint32_t levels      = 0;
    const auto trapezoid = [&](uint32_t w) {
        return use_trapezoid && trapezoid_edge_width(w) > 0;
    };
    for (SizeType f = 0; f < widths.size();) {
        const uint32_t w_lo = widths[f];
        SizeType g          = f + 1;
        while (!trapezoid(w_lo) && g < widths.size() && widths[g] < 2 * w_lo &&
               !trapezoid(widths[g])) {
            ++g;
        }
        const uint32_t w_hi = widths[g - 1];
        const auto level =
            static_cast<uint32_t>(std::bit_width(w_hi - w_lo + 1U) - 1);
        groups.push_back({static_cast<uint32_t>(f), static_cast<uint32_t>(g),
                          w_lo, w_hi, level});
        levels = std::max(levels, level);
        f      = g;
    }
    if (2 * (groups.size() + levels) >= widths.size()) {
        groups.clear();
    }
    // Ascending levels, so a range-minimum table raised in place serves
    // every group (the last group, cut short by max_width, can have a lower
    // level than the one before). Order does not change the result.
    std::ranges::stable_sort(groups, {}, &BoxcarScreenGroup::level);
    return groups;
}

/// Per-plane row description, shared by CPU and device root sample readers.
struct BoxcarRow {
    SizeType row        = 0;
    SizeType tail       = 0;
    SizeType head       = SIZE_MAX;
    SizeType delay      = 0;
    SizeType hist       = 0;
    uint64_t warmup     = 0;
    bool unmaterialized = false;
    uint32_t plane      = 0; ///< index of the row's search plane
    RawCandidate candidate{};
};

/// BoxcarConfig::max_candidates_per_plane: the planes' shares must fit
/// max_candidates.
inline void check_plane_share(const BoxcarConfig& config, SizeType nplanes) {
    const SizeType cap = config.max_candidates_per_plane;
    if (cap != 0 && (nplanes > config.max_candidates / cap)) {
        throw std::invalid_argument(
            "FDMTBoxcar: max_candidates_per_plane times the number of "
            "searched planes (" +
            std::to_string(nplanes) + ") must not exceed max_candidates");
    }
}

/// Per-plane counts: the first plane of each subband_level, so that a
/// candidate's plane is offsets[subband_level] + subband_idx. Planes come
/// grouped by subband_level with subband_idx 0, 1, ... (make_boxcar_plans);
/// anything else is a logic error.
[[nodiscard]] inline std::vector<uint32_t>
boxcar_level_offsets(std::span<const plans::BoxcarPlanePlan> planes) {
    std::vector<uint32_t> offsets;
    for (SizeType i = 0; i < planes.size(); ++i) {
        const auto& p = planes[i];
        if (p.subband_level >= offsets.size()) {
            offsets.resize(p.subband_level + 1, UINT32_MAX);
        }
        if (offsets[p.subband_level] == UINT32_MAX) {
            offsets[p.subband_level] = static_cast<uint32_t>(i);
        }
        if (offsets[p.subband_level] + p.subband_idx != i) {
            throw std::logic_error(
                "FDMTBoxcar: search planes out of (level, subband) order");
        }
    }
    return offsets;
}

/// Bytes of the planes and their tables.
[[nodiscard]] inline SizeType
boxcar_plane_bytes(std::span<const plans::BoxcarPlanePlan> planes) noexcept {
    SizeType bytes = 0;
    for (const auto& p : planes) {
        bytes +=
            sizeof(p) +
            ((p.widths.size() + p.coord_indices.size()) * sizeof(uint32_t)) +
            (p.dm_grid.size() * sizeof(float)) +
            ((p.warmup_samples.size() + p.integer_thresh_lut.size()) *
             sizeof(uint64_t)) +
            (p.integer_mean_lut.size() * sizeof(double)) +
            ((p.inv_sigma_lut.size() + p.raw_thresh_lut.size()) *
             sizeof(float));
    }
    return bytes;
}

/// Block entries of the per-call mask ring.
struct NoiseRingSizes {
    /// Blocks a call's endpoints lie in: 1 + ceil(latency / nsamps).
    SizeType needed;
    /// Entries kept: at most the blocks of `reach` samples (the largest row
    /// support plus the widest box, less one) a call needs, or 2 on a GPU.
    /// The oldest entry stands for older blocks (BlockNoise::catch_all).
    SizeType kept;
};
[[nodiscard]] inline NoiseRingSizes noise_ring_sizes(uint64_t latency,
                                                     uint64_t nsamps,
                                                     uint64_t reach,
                                                     bool is_gpu) noexcept {
    const auto blocks = [&](uint64_t n) {
        return 1 + static_cast<SizeType>((latency + n - 1) / n);
    };
    const SizeType needed = blocks(nsamps);
    const SizeType cap =
        is_gpu ? SizeType{2} : blocks(std::max<uint64_t>(reach, 1));
    return {.needed = needed, .kept = std::min(needed, cap)};
}

/// Kill flags of `nbeams` x `nchans` input rows: 1 live, 0 killed (reads
/// zero). `call_fill` (packed per-call masks): a channel of `runs` that the
/// constructor's runs keep is 2 (reads the mean code).
inline void fill_boxcar_keep_flags(
    std::vector<uint8_t>& flags,
    SizeType nbeams,
    SizeType nchans,
    const std::vector<std::pair<SizeType, SizeType>>& runs,
    const std::vector<std::pair<SizeType, SizeType>>& ctor_runs,
    bool call_fill) {
    flags.assign(nbeams * nchans, 1);
    const auto fill = [&](const auto& killed, uint8_t flag) {
        for (SizeType b = 0; b < nbeams; ++b) {
            for (const auto& [c0, c1] : killed) {
                std::fill_n(flags.data() + (b * nchans) + c0, c1 - c0, flag);
            }
        }
    };
    fill(runs, call_fill ? 2 : 0);
    if (call_fill) {
        fill(ctor_runs, 0);
    }
}

[[nodiscard]] std::vector<BoxcarRow>
make_boxcar_rows(const plans::FDMTPlan& plan,
                 std::span<const plans::BoxcarPlanePlan> planes);

/// The kKadane gate plan of an engine's rows. Packed rows (`means`: every
/// plane's integer_mean_lut in row order) take each width's threshold down to
/// its centred integer cutoff in units of `integer_unit`; `carry32` also asks
/// for the exact int32 gate.
[[nodiscard]] kadane::KadaneGatePlan
make_engine_gate_plan(const plans::FDMTPlan& plan,
                      const BoxcarConfig& config,
                      std::span<const plans::BoxcarPlanePlan> planes,
                      std::span<const double> means,
                      double integer_unit,
                      bool use_box_smearing,
                      bool carry32,
                      int nthreads);

/// Each packed row's mean per sample, from the mean of its narrowest width.
[[nodiscard]] std::vector<double>
kadane_row_m1(const BoxcarConfig& config,
              std::span<const uint32_t> widths,
              std::span<const double> means);

/// Ring slot of the call's first sample in an unmaterialized row's tree
/// history (sample_begin mod delay), so readers of many samples take one
/// 64-bit remainder per row instead of one per sample. SIZE_MAX when the
/// row reads no ring.
DMT_HD inline SizeType boxcar_ring0(const FDMTSearchInput& input,
                                    const BoxcarRow& row) noexcept {
    return input.history_ring && row.head != SIZE_MAX && row.delay > 0
               ? input.sample_begin % row.delay
               : SIZE_MAX;
}

/// History slot of sample t < row.delay: (sample_begin + t) mod delay from
/// ring0 = boxcar_ring0() (SIZE_MAX: compute it), or t for a FIFO history.
DMT_HD inline SizeType boxcar_history_slot(const FDMTSearchInput& input,
                                           const BoxcarRow& row,
                                           SizeType t,
                                           SizeType ring0) noexcept {
    if (!input.history_ring) {
        return t;
    }
    if (ring0 == SIZE_MAX) {
        return (input.sample_begin + t) % row.delay;
    }
    const SizeType slot = ring0 + t;
    return slot >= row.delay ? slot - row.delay : slot;
}

/// The same merge addition as FDMT for unmaterialized rows (root and staggered
/// subbands); history is not mutated by the reader. `ring0`: see
/// boxcar_history_slot().
DMT_HD inline float boxcar_sample(const FDMTSearchInput& input,
                                  const BoxcarRow& row,
                                  SizeType beam,
                                  SizeType t,
                                  bool root      = false,
                                  SizeType ring0 = SIZE_MAX) noexcept {
    if (!(row.unmaterialized || root) || input.materialized_root) {
        const float* state = input.state + beam * input.beam_stride;
        return state[(row.row - input.row_begin) * input.row_stride + t];
    }
    const float* prev =
        (input.prev_state != nullptr ? input.prev_state : input.state) +
        beam * input.beam_stride;
    const float tail = prev[row.tail * input.row_stride + t];
    if (row.head == SIZE_MAX) {
        return tail;
    }
    float head;
    if (t >= row.delay) {
        head = prev[row.head * input.row_stride + t - row.delay];
    } else {
        const SizeType slot = boxcar_history_slot(input, row, t, ring0);
        head = input.history[beam * input.history_stride + row.hist -
                             input.history_base + slot];
    }
    return tail + head;
}

struct BoxcarPeak {
    uint64_t begin       = 0;
    uint64_t end         = 0;
    uint64_t peak        = 0;
    float snr            = 0.0F;
    uint32_t filter      = 0;
    bool open            = false;
    bool mask_transition = false;
    uint64_t raw_sum     = 0;
};

DMT_HD inline bool boxcar_better(float snr,
                                 uint64_t sample,
                                 uint32_t filter,
                                 const BoxcarPeak& peak) noexcept {
    return !peak.open || snr > peak.snr ||
           (snr == peak.snr && (sample < peak.peak ||
                                (sample == peak.peak && filter < peak.filter)));
}

/// Feed one point; emission is supplied by the CPU/GPU buffer owner.
template <typename Emit>
DMT_HD void boxcar_peak_step(BoxcarPeak& peak,
                             bool above,
                             float snr,
                             uint64_t sample,
                             uint32_t filter,
                             Emit emit,
                             bool mask_transition = false) {
    if (!above) {
        if (peak.open) {
            emit(peak);
            peak.open = false;
        }
        return;
    }
    const bool better = boxcar_better(snr, sample, filter, peak);
    if (!peak.open) {
        peak.begin = sample;
    }
    peak.end = sample;
    if (better) {
        peak.snr             = snr;
        peak.peak            = sample;
        peak.filter          = filter;
        peak.mask_transition = mask_transition;
    }
    peak.open = true;
}

template <typename TInt>
DMT_HD inline uint64_t
boxcar_integer_sample_typed(const TInt* state_base,
                            const TInt* prev_base,
                            const TInt* hist_base,
                            const FDMTSearchInput& input,
                            const BoxcarRow& row,
                            SizeType beam,
                            SizeType t,
                            bool root      = false,
                            SizeType ring0 = SIZE_MAX) noexcept {
    if (!(row.unmaterialized || root) || input.materialized_root) {
        const TInt* state = state_base + beam * input.beam_stride;
        return static_cast<uint64_t>(
            state[(row.row - input.row_begin) * input.row_stride + t]);
    }
    const TInt* prev = (prev_base != nullptr ? prev_base : state_base) +
                       beam * input.beam_stride;
    const uint64_t tail =
        static_cast<uint64_t>(prev[row.tail * input.row_stride + t]);
    if (row.head == SIZE_MAX) {
        return tail;
    }
    const SizeType slot =
        t < row.delay ? boxcar_history_slot(input, row, t, ring0) : t;
    const uint64_t head = static_cast<uint64_t>(
        t >= row.delay ? prev[row.head * input.row_stride + t - row.delay]
                       : hist_base[beam * input.history_stride + row.hist -
                                   input.history_base + slot]);
    return tail + head;
}

DMT_HD inline uint64_t
boxcar_integer_sample(const FDMTSearchInput& input,
                      const BoxcarRow& row,
                      SizeType beam,
                      SizeType t,
                      bool root      = false,
                      SizeType ring0 = SIZE_MAX) noexcept {
    if (input.integer32_state != nullptr) {
        return boxcar_integer_sample_typed<uint32_t>(
            input.integer32_state, input.integer32_prev_state,
            input.integer32_history, input, row, beam, t, root, ring0);
    }
    return boxcar_integer_sample_typed<uint64_t>(
        input.integer_state, input.integer_prev_state, input.integer_history,
        input, row, beam, t, root, ring0);
}

DMT_HD inline bool boxcar_integer_better(uint64_t sum,
                                         uint64_t sample,
                                         uint32_t filter,
                                         const BoxcarPeak& peak) noexcept {
    return !peak.open || sum > peak.raw_sum ||
           (sum == peak.raw_sum &&
            (sample < peak.peak ||
             (sample == peak.peak && filter < peak.filter)));
}

template <typename Emit>
DMT_HD void boxcar_integer_peak_step(BoxcarPeak& peak,
                                     bool above,
                                     uint64_t sum,
                                     uint64_t sample,
                                     uint32_t filter,
                                     Emit emit,
                                     bool mask_transition = false) {
    if (!above) {
        if (peak.open) {
            emit(peak);
            peak.open = false;
        }
        return;
    }
    const bool better = boxcar_integer_better(sum, sample, filter, peak);
    if (!peak.open) {
        peak.begin = sample;
    }
    peak.end = sample;
    if (better) {
        peak.raw_sum         = sum;
        peak.peak            = sample;
        peak.filter          = filter;
        peak.mask_transition = mask_transition;
    }
    peak.open = true;
}

/// Packed input under per-call masks: S/N first (its sum's own table), then
/// the raw-sum order. Within one table the S/N is monotone in the sum,
/// so the order equals boxcar_integer_better()'s.
DMT_HD inline bool boxcar_integer_snr_better(float snr,
                                             uint64_t sum,
                                             uint64_t sample,
                                             uint32_t filter,
                                             const BoxcarPeak& peak) noexcept {
    return !peak.open || snr > peak.snr ||
           (snr == peak.snr &&
            (sum > peak.raw_sum ||
             (sum == peak.raw_sum &&
              (sample < peak.peak ||
               (sample == peak.peak && filter < peak.filter)))));
}

template <typename Emit>
DMT_HD void boxcar_integer_snr_peak_step(BoxcarPeak& peak,
                                         bool above,
                                         float snr,
                                         uint64_t sum,
                                         uint64_t sample,
                                         uint32_t filter,
                                         Emit emit,
                                         bool mask_transition = false) {
    if (!above) {
        if (peak.open) {
            emit(peak);
            peak.open = false;
        }
        return;
    }
    const bool better =
        boxcar_integer_snr_better(snr, sum, sample, filter, peak);
    if (!peak.open) {
        peak.begin = sample;
    }
    peak.end = sample;
    if (better) {
        peak.snr             = snr;
        peak.raw_sum         = sum;
        peak.peak            = sample;
        peak.filter          = filter;
        peak.mask_transition = mask_transition;
    }
    peak.open = true;
}

/// One kept candidate of a row's kKeepBrightest store on a GPU (the row
/// supplies the rest of its RawCandidate).
struct BoxcarKeepEntry {
    uint64_t peak   = 0;
    uint64_t begin  = 0;
    uint64_t end    = 0;
    float snr       = 0.0F;
    uint16_t filter = 0;
    uint16_t flags  = 0;
};

/// OverflowPolicy::kKeepBrightest order: higher S/N first; ties to the
/// earlier peak, then beam, subband, DM row, width and begin sample. A
/// strict total order on the candidates of one call (a row emits at most
/// one candidate per peak sample and width).
DMT_HD inline bool brighter(const RawCandidate& a, const RawCandidate& b) {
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

/// True for any keep-brightest overflow policy (single-band or width-split).
[[nodiscard]] constexpr bool is_keep_brightest(OverflowPolicy policy) noexcept {
    return policy == OverflowPolicy::kKeepBrightest ||
           policy == OverflowPolicy::kKeepBrightestByWidth;
}

/// First filter index in `widths` whose width lies in the wide band
/// (width * width > max_boxcar), or `widths.size()` when all widths are narrow.
[[nodiscard]] inline SizeType
keep_width_split_filter(std::span<const uint32_t> widths,
                        SizeType max_boxcar) noexcept {
    const auto limit = static_cast<uint64_t>(max_boxcar);
    SizeType split   = 0;
    while (split < widths.size()) {
        const auto w = static_cast<uint64_t>(widths[split]);
        if (w * w > limit) {
            break;
        }
        ++split;
    }
    return split;
}

/// First filter index of the wide band when kKeepBrightestByWidth splits a
/// stage's quota into narrow/wide bands, or 0 when the policy degenerates to
/// single-band kKeepBrightest (cap < 2 or all widths on one side of the split).
[[nodiscard]] inline uint32_t
keep_width_split_point(OverflowPolicy policy,
                       SizeType cap,
                       std::span<const uint32_t> widths,
                       SizeType max_boxcar) noexcept {
    if (policy != OverflowPolicy::kKeepBrightestByWidth || cap < 2) {
        return 0;
    }
    const SizeType split = keep_width_split_filter(widths, max_boxcar);
    return (split > 0 && split < widths.size()) ? static_cast<uint32_t>(split)
                                                : 0U;
}

/// Soft-floor two-band allocation of `cap` slots between `n_narrow` narrow
/// and `n_wide` wide candidates: guarantees at least ceil(cap / 2) narrow and
/// floor(cap / 2) wide slots, lending unused slots in either band to the other.
struct SoftFloorSplit {
    uint64_t keep_narrow = 0;
    uint64_t keep_wide   = 0;
};

[[nodiscard]] DMT_HD inline SoftFloorSplit
soft_floor_split(uint64_t n_narrow, uint64_t n_wide, uint64_t cap) noexcept {
    const uint64_t avail_n = n_narrow < cap ? n_narrow : cap;
    const uint64_t avail_w = n_wide < cap ? n_wide : cap;
    const uint64_t floor_n = (cap + 1) / 2;
    const uint64_t rem_n   = cap - avail_w;
    const uint64_t cap_n   = floor_n > rem_n ? floor_n : rem_n;
    const uint64_t keep_n  = avail_n < cap_n ? avail_n : cap_n;
    const uint64_t rem_w   = cap - keep_n;
    const uint64_t keep_w  = avail_w < rem_w ? avail_w : rem_w;
    return {keep_n, keep_w};
}

/// Partitions `[first, last)` so the `min(last - first, cap)` surviving
/// elements under kKeepBrightest (`split_filter == 0`) or
/// kKeepBrightestByWidth (`split_filter > 0`) occupy `[first, first + kept)`,
/// and the dropped elements occupy `[first + kept, last)`. Returns `kept`.
template <typename It, typename Proj = std::identity>
[[nodiscard]] inline SizeType select_keep_brightest(
    It first, It last, SizeType cap, uint32_t split_filter, Proj proj = {}) {
    const auto n = static_cast<SizeType>(last - first);
    if (n <= cap) {
        return n;
    }
    const auto cmp = [&](const auto& a, const auto& b) {
        return brighter(proj(a), proj(b));
    };
    if (split_filter == 0 || cap < 2) {
        std::nth_element(first, first + static_cast<std::ptrdiff_t>(cap), last,
                         cmp);
        return cap;
    }
    const auto mid      = std::partition(first, last, [&](const auto& x) {
        return proj(x).filter_idx < split_filter;
    });
    const auto n_narrow = static_cast<SizeType>(mid - first);
    const auto n_wide   = static_cast<SizeType>(last - mid);
    const auto [keep_n, keep_w] = soft_floor_split(n_narrow, n_wide, cap);
    if (keep_n < n_narrow) {
        std::nth_element(first, first + static_cast<std::ptrdiff_t>(keep_n),
                         mid, cmp);
    }
    if (keep_w < n_wide) {
        std::nth_element(mid, mid + static_cast<std::ptrdiff_t>(keep_w), last,
                         cmp);
    }
    if (keep_n < n_narrow && keep_w > 0) {
        std::rotate(first + static_cast<std::ptrdiff_t>(keep_n), mid,
                    mid + static_cast<std::ptrdiff_t>(keep_w));
    }
    return static_cast<SizeType>(keep_n + keep_w);
}

/// The transform feeding a boxcar engine: FDMT (merged root rows) or
/// FDMT-FFT (materialized root rows per overlap-save segment).
class BoxcarDriver : public BeamStateEngine {
public:
    virtual void search(std::span<const float>, FDMTSearchSink&)          = 0;
    virtual void search(DeviceSpan<const float>, FDMTSearchSink&, Stream) = 0;
    virtual void search(std::span<const uint8_t> /*unused*/,
                        SizeType /*unused*/,
                        FDMTSearchSink& /*unused*/) {
        throw std::invalid_argument("boxcar search: packed input unsupported");
    }
    virtual void search(DeviceSpan<const uint8_t> /*unused*/,
                        SizeType /*unused*/,
                        FDMTSearchSink& /*unused*/,
                        Stream /*unused*/) {
        throw std::invalid_argument("boxcar search: packed input unsupported");
    }
    /// FDMTBoxcarEngine::execute_driven(): the driver produces the block's
    /// rows itself (no input block) and hands them to `sink`, with
    /// FDMTSearchInput::sample_begin the block's first stream sample.
    virtual void search_driven(FDMTSearchSink& /*unused*/, Stream /*unused*/) {
        throw std::invalid_argument("boxcar search: driven search unsupported");
    }
    virtual void reset(Stream) = 0;
    /// FDMTEngine::allocate(): the transform's deferred buffers.
    virtual void allocate() = 0;
    /// GPU: the host-memory search() overloads stage the input inside the
    /// transform's own (budgeted) memory, chunk by chunk.
    [[nodiscard]] virtual bool stages_host_input() const noexcept {
        return false;
    }
    /// GPU: pre-reserved host-input staging bytes held inside the transform
    /// (counted in FDMTBoxcarMemoryUsage::staging rather than workspace).
    [[nodiscard]] virtual SizeType host_staging_bytes() const noexcept {
        return 0;
    }
    /// True when the driver accepts packed uint8 input directly for a float
    /// search (FDMTFFTBoxcar fusing `code - input_mean` into FFT fill).
    [[nodiscard]] virtual bool packed_float_search() const noexcept {
        return false;
    }
    [[nodiscard]] virtual SizeType search_nbits() const noexcept { return 32; }
    /// FDMTEngine::set_search_keep(): kill-mask rows read as zero by the
    /// transform itself, without a staging copy. False where unsupported.
    virtual bool set_search_keep(const uint8_t* /*keep*/, float /*fill*/) {
        return false;
    }
    /// FDMTEngine::execute_search_zero(): host search of one all-zero block.
    [[nodiscard]] virtual bool search_zero_supported() const noexcept {
        return false;
    }
    virtual void search_zero(FDMTSearchSink& /*unused*/) {
        throw std::logic_error("boxcar search: no zero-block search here");
    }
    /// FDMTEngine::set_valid_nsamps(): valid samples per channel row.
    virtual void set_valid_nsamps(SizeType /*n_valid*/) noexcept {}
    [[nodiscard]] virtual FDMTMemoryUsage memory() const noexcept = 0;
    [[nodiscard]] virtual SizeType chunk_nsamps() const noexcept  = 0;
    [[nodiscard]] virtual SizeType fuse_levels() const noexcept   = 0;
    [[nodiscard]] virtual FDMTPath path() const noexcept {
        return FDMTPath::kTree;
    }
    [[nodiscard]] virtual std::string search_path() const { return {}; }
    [[nodiscard]] virtual std::string selected_path() const {
        auto p = search_path();
        if (!p.empty()) {
            return p;
        }
        const SizeType f = fuse_levels();
        return f > 0 ? ("fused 0-" + std::to_string(f)) : std::string("tree");
    }
    [[nodiscard]] virtual SizeType direct_levels() const noexcept { return 0; }
    /// Input samples a searched sample waits for (FDMTEngine::search_latency).
    [[nodiscard]] virtual uint64_t search_latency() const noexcept { return 0; }
};

[[nodiscard]] std::unique_ptr<BoxcarDriver>
make_boxcar_driver(std::unique_ptr<FDMTEngine> fdmt);
[[nodiscard]] std::unique_ptr<BoxcarDriver>
make_boxcar_driver(std::unique_ptr<FDMTFFTEngine> fft);

/// Test seam (internal tests only; null otherwise): when set,
/// make_boxcar_driver() hands every driver it builds to this function and
/// returns its result, so a test can wrap the transform of a public
/// FDMTBoxcar (fail a call after the engine committed its block noise,
/// record the skewed path's row lags). Read once per construction.
using BoxcarDriverWrap =
    std::unique_ptr<BoxcarDriver> (*)(std::unique_ptr<BoxcarDriver>);
inline BoxcarDriverWrap g_boxcar_driver_wrap = nullptr; // NOLINT

class FDMTBoxcarEngine : public FDMTSearchSink, public BeamStateEngine {
public:
    // The device overloads throw unless the engine has device memory.
    virtual CandidateResultView execute(std::span<const float>) = 0;
    virtual CandidateDeviceResultView execute(DeviceSpan<const float> /*wf*/,
                                              Stream /*stream*/) {
        throw_no_device_memory("FDMTBoxcar::execute", Backend::kCPU);
    }
    virtual CandidateResultView execute(std::span<const uint8_t>) = 0;
    virtual CandidateDeviceResultView execute(DeviceSpan<const uint8_t> /*wf*/,
                                              Stream /*stream*/) {
        throw_no_device_memory("FDMTBoxcar::execute", Backend::kCPU);
    }
    virtual CandidateResultView flush() = 0;
    virtual CandidateDeviceResultView flush_device(Stream /*stream*/) {
        throw_no_device_memory("FDMTBoxcar::flush_device", Backend::kCPU);
    }
    virtual CandidateResultView copy_result(Stream) = 0;
    /// Batched async result collector (GPU stateless_scorer): stash up to
    /// result_batch_slots() consecutive trials on-device and drain them with a
    /// single host sync. Returns 0 when batching is not enabled.
    [[nodiscard]] virtual SizeType result_batch_slots() const noexcept {
        return 0;
    }
    virtual void begin_result_batch(SizeType /*nslots*/, Stream /*stream*/) {}
    virtual void stash_result(SizeType /*slot*/, Stream /*stream*/) {}
    virtual bool drain_result_batch(SizeType /*nslots*/,
                                    Stream /*stream*/,
                                    std::vector<CandidateCounts>& /*counts*/,
                                    std::vector<uint32_t>& /*offsets*/,
                                    std::vector<RawCandidate>& /*cands*/) {
        return false;
    }
    virtual void reset_history(Stream)                          = 0;
    virtual FDMTBoxcarMemoryUsage memory_usage() const noexcept = 0;
    /// Allocates what a construction with
    /// FDMTEngineConfig::defer_allocation planned (the transform's too);
    /// `extra_budgeted` adds companion budgeted bytes
    /// to the pre-allocation device-memory check. memory_usage() is
    /// unchanged. A no-op once allocated.
    void allocate() { allocate(0); }
    virtual void allocate(SizeType extra_budgeted) = 0;
    /// drain() padding: one block of zero input, searched without reading,
    /// staging or allocating an input block (a host call; candidates as
    /// execute() on zeros), where zero_blocks(). Otherwise drain() pushes a
    /// zero block through the host execute().
    [[nodiscard]] virtual bool zero_blocks() const noexcept { return false; }
    virtual CandidateResultView execute_zero() {
        throw std::logic_error("FDMTBoxcar: no zero-block execute here");
    }
    /// A block the driver produces itself (BoxcarDriver::search_driven):
    /// `n` (at most the plan's nsamps) searched samples from stream sample
    /// `first_sample`, which becomes the stream position (then advanced by
    /// `n`). No input block and no input kill; noise tables, peaks and
    /// results as execute(). When `flush_end` is true, open excursions at the
    /// end of the block are flushed into the same per-DM/block quotas before
    /// final selection (skipped for kAllAboveThreshold). Candidates with
    /// `peak_sample < emit_from` are dropped before quotas and counts.
    /// The device overload's candidates stay on the device; the host one
    /// returns them on the host.
    CandidateResultView execute_driven(uint64_t first_sample, SizeType n) {
        return execute_driven(first_sample, n, false, 0);
    }
    CandidateDeviceResultView
    execute_driven(uint64_t first_sample, SizeType n, Stream stream) {
        return execute_driven(first_sample, n, false, 0, stream);
    }
    virtual CandidateResultView execute_driven(uint64_t first_sample,
                                               SizeType n,
                                               bool flush_end,
                                               uint64_t emit_from) = 0;
    virtual CandidateDeviceResultView execute_driven(uint64_t /*first_sample*/,
                                                     SizeType /*n*/,
                                                     bool /*flush_end*/,
                                                     uint64_t /*emit_from*/,
                                                     Stream /*stream*/) {
        throw_no_device_memory("FDMTBoxcar::execute_driven", Backend::kCPU);
    }

    [[nodiscard]] SizeType chunk_nsamps() const noexcept {
        return m_driver->chunk_nsamps();
    }
    [[nodiscard]] SizeType fuse_levels() const noexcept {
        return m_driver->fuse_levels();
    }
    [[nodiscard]] SizeType direct_levels() const noexcept {
        return m_driver->direct_levels();
    }
    [[nodiscard]] FDMTPath path() const noexcept { return m_driver->path(); }
    [[nodiscard]] virtual std::string search_path() const {
        return m_driver->search_path();
    }
    [[nodiscard]] virtual std::string selected_path() const {
        return m_driver->selected_path();
    }
    /// drain(): endpoints at or after `stop` are not searched (UINT64_MAX:
    /// none); reset_history() clears it.
    void set_search_stop(uint64_t stop) noexcept { m_search_stop = stop; }
    /// drain(tail, n_tail): valid samples per channel row of `tail`
    /// (SIZE_MAX: all nsamps). The FDMT-FFT reads the padding after them as
    /// zero; the causal FDMT ignores it.
    void set_valid_nsamps(SizeType n_valid) noexcept {
        m_driver->set_valid_nsamps(n_valid);
    }
    /// Stream samples consumed so far (the next block's first sample).
    [[nodiscard]] uint64_t stream_position() const noexcept {
        return m_position;
    }
    /// Input samples a sample waits for before every row has searched it.
    [[nodiscard]] uint64_t search_latency() const noexcept {
        return m_driver->search_latency();
    }
    /// Smallest begin sample of the excursions still open after the last
    /// call (UINT64_MAX: none). GPU: valid once the last call's stream has
    /// completed.
    [[nodiscard]] virtual uint64_t open_begin_min() const noexcept = 0;

    // Per-call kill masks (FDMTBoxcar, float or packed input). Until
    // enabled, every
    // block uses the constructor tables and kill runs.
    /// Bytes that enable_block_noise() would add to memory_usage().
    [[nodiscard]] virtual SizeType block_noise_bytes() const noexcept = 0;
    /// Host bytes enable_block_noise() would add to memory_usage().total()
    /// besides block_noise_bytes() (and to its `host`): a GPU's pinned
    /// halves of the table slots; 0 on the CPU.
    [[nodiscard]] virtual SizeType block_noise_host_bytes() const noexcept {
        return 0;
    }
    /// Starts per-block noise: `support` holds each row's support with
    /// every channel active. The ring starts with the constructor entry.
    virtual void enable_block_noise(
        std::shared_ptr<const std::vector<uint64_t>> support) = 0;
    /// The next execute()'s block; the entry is committed only once that
    /// call passes its checks. An execute() without one (drain() padding)
    /// repeats the last block's steady tables, with no transition and the
    /// constructor kill runs.
    void push_block_noise(BlockNoise entry) {
        m_noise_ring.push(std::move(entry));
    }
    /// Drops an entry pushed for an execute() that threw.
    virtual void drop_block_noise() noexcept {
        static_cast<void>(m_noise_ring.drop());
    }
    /// With blocks too short for the engine's ring: the first stream sample
    /// the catch-all of the next block must cover (the oldest endpoint
    /// still searched once that block is in); UINT64_MAX when the ring
    /// holds every block it needs.
    [[nodiscard]] uint64_t noise_catch_all_begin() const noexcept {
        return m_noise_ring.catch_all_begin(m_position, m_plan.get_nsamps());
    }
    [[nodiscard]] const BlockNoiseRing* noise_ring() const noexcept {
        return &m_noise_ring;
    }
    /// Packed per-width peaks loaded from a state saved before any per-call
    /// mask: fill S/N from the constructor tables on `stream`.
    virtual void rescore_open_peaks(Stream stream) = 0;
    virtual void
    restore_noise_ring(std::vector<BlockNoise> entries,
                       bool has_catch_all,
                       std::shared_ptr<const NoiseTables> catch_all) {
        m_noise_ring.restore(std::move(entries), has_catch_all,
                             std::move(catch_all));
    }
    void validate_beam_scalars(const BeamScalars& sc) const override {
        m_driver->validate_beam_scalars(sc);
    }

protected:
    FDMTBoxcarEngine(const plans::FDMTPlan& plan,
                     const BoxcarConfig& config,
                     SizeType beams,
                     std::unique_ptr<BoxcarDriver> driver,
                     std::vector<std::pair<SizeType, SizeType>> kill_runs)
        : m_plan(plan),
          m_config(config),
          m_beams(beams),
          m_driver(std::move(driver)),
          m_kill_runs(std::move(kill_runs)),
          m_rows_kept(m_driver->set_search_keep(nullptr, 0.0F)) {}

    /// Throws std::overflow_error where samples first + n overflow.
    static void check_position(uint64_t first, SizeType n) {
        if (first > UINT64_MAX - n) {
            throw std::overflow_error(
                "FDMTBoxcar: stream sample index overflow");
        }
    }
    /// The block's kill runs: the constructor's, or its per-call mask's.
    [[nodiscard]] const std::vector<std::pair<SizeType, SizeType>>&
    active_kill_runs() const noexcept {
        return m_noise_ring.enabled() ? m_noise_ring.current_kill_runs()
                                      : m_kill_runs;
    }
    /// Bit depth of packed input (32: the search takes none).
    [[nodiscard]] SizeType packed_nbits() const noexcept {
        return m_driver->packed_float_search() ? m_driver->search_nbits()
                                               : m_config.input_nbits;
    }

    const plans::FDMTPlan& m_plan;
    BoxcarConfig m_config;
    SizeType m_beams;
    std::unique_ptr<BoxcarDriver> m_driver;
    /// Killed channel runs of the constructor.
    std::vector<std::pair<SizeType, SizeType>> m_kill_runs;
    /// The driver reads killed rows as zero itself (set_search_keep()); kill
    /// masks need it.
    bool m_rows_kept;
    uint64_t m_position    = 0;
    uint64_t m_search_stop = UINT64_MAX; ///< drain(): end of stream
    /// Per-call kill masks: off until the first one.
    BlockNoiseRing m_noise_ring;
};

/// Hashes the boxcar configuration inputs that determine carries, thresholds,
/// peak indices, and mask rings (computed tables are omitted so fast-math
/// rounding differences never invalidate checkpoints).
inline void mix_boxcar_config(BeamLayoutHasher& h,
                              const plans::FDMTPlan& plan,
                              const BoxcarConfig& c,
                              std::span<const plans::BoxcarPlanePlan> planes,
                              std::span<const uint8_t> mask01) {
    h.mix_u64(std::bit_cast<uint32_t>(c.detect_thresh));
    h.mix_u64(std::bit_cast<uint32_t>(c.noise_sigma));
    h.mix_u64(std::bit_cast<uint32_t>(c.input_mean));
    h.mix_u64(c.input_nbits);
    h.mix_u64(static_cast<uint64_t>(c.peak_mode));
    h.mix_u64(c.use_trapezoid ? 1ULL : 0ULL);
    h.mix_u64(c.skip_cold_prefix ? 1ULL : 0ULL);
    h.mix_u64(plan.get_nchans());
    h.mix_u64(plan.get_nsamps());
    h.mix_u64(plan.get_subband_depth());
    h.mix_u64(std::bit_cast<uint32_t>(plan.get_f_min()));
    h.mix_u64(std::bit_cast<uint32_t>(plan.get_f_max()));
    h.mix_u64(std::bit_cast<uint32_t>(plan.get_tsamp()));
    if (!planes.empty()) {
        h.mix_u64(planes.front().widths.size());
        for (const SizeType w : planes.front().widths) {
            h.mix_u64(static_cast<uint32_t>(w));
        }
    } else {
        h.mix_u64(0ULL);
    }
    const auto grid = plan.get_dt_grid_final();
    h.mix_u64(grid.size());
    for (const IndexType dt : grid) {
        h.mix_u64(static_cast<uint64_t>(static_cast<int64_t>(dt)));
    }
    const SizeType nchans = plan.get_nchans();
    h.mix_u64(nchans);
    if (mask01.empty()) {
        for (SizeType i = 0; i < nchans; ++i) {
            h.mix_u64(1ULL);
        }
    } else {
        for (const uint8_t m : mask01) {
            h.mix_u64(m != 0 ? 1ULL : 0ULL);
        }
    }
}

/// BoxcarScreenMode::kAuto resolved for a backend: kKadane on the CPU (its
/// gate beats the prefix screen there), kPrefix on a GPU (where the gate's
/// Stage 2 latency outweighs the saved screen). Other modes pass through.
[[nodiscard]] constexpr BoxcarScreenMode
resolve_screen_mode(BoxcarScreenMode mode, bool gpu) noexcept {
    if (mode != BoxcarScreenMode::kAuto) {
        return mode;
    }
    return gpu ? BoxcarScreenMode::kPrefix : BoxcarScreenMode::kKadane;
}

/// `config` with its screen mode resolved (resolve_screen_mode).
[[nodiscard]] constexpr BoxcarConfig resolve_screen_mode(BoxcarConfig config,
                                                         bool gpu) noexcept {
    config.screen_mode = resolve_screen_mode(config.screen_mode, gpu);
    return config;
}

/// The boxcar engines own `driver`, which calls them back per chunk.
/// Drivers read `kill_runs` channels as zero directly inside the transform
/// without making a staging copy of the block (FDMT-FFT drivers mask inside
/// the transform and pass none).
std::unique_ptr<FDMTBoxcarEngine>
make_fdmt_boxcar_cpu(const plans::FDMTPlan& /*plan*/,
                     const BoxcarConfig& /*config*/,
                     const std::vector<plans::BoxcarPlanePlan>& /*planes*/,
                     const FDMTEngineConfig& /*cfg*/,
                     std::unique_ptr<BoxcarDriver> driver,
                     std::vector<std::pair<SizeType, SizeType>> kill_runs = {});
std::unique_ptr<FDMTBoxcarEngine>
make_fdmt_boxcar_gpu(const plans::FDMTPlan&,
                     const BoxcarConfig&,
                     const std::vector<plans::BoxcarPlanePlan>&,
                     const FDMTEngineConfig&,
                     std::unique_ptr<BoxcarDriver> driver,
                     std::vector<std::pair<SizeType, SizeType>> kill_runs = {});
/// The engine of cfg.exec's backend (`who` as in try_make_fdmt()).
std::unique_ptr<FDMTBoxcarEngine>
make_fdmt_boxcar(std::string_view who,
                 const plans::FDMTPlan& plan,
                 const BoxcarConfig& config,
                 const std::vector<plans::BoxcarPlanePlan>& planes,
                 const FDMTEngineConfig& cfg,
                 std::unique_ptr<BoxcarDriver> driver,
                 std::vector<std::pair<SizeType, SizeType>> kill_runs = {});

} // namespace dmt::algorithms::detail
