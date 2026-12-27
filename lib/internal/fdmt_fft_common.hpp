#pragma once

// Backend-neutral transform geometry of FDMTFFT, shared by the CPU and GPU
// engines (nvcc includes it: no runtime headers).
//
// Fractional delays (the default): each merge shifts its head by a real-valued
// delay as a phase ramp, which is band-limited (periodic sinc) interpolation.
// The delay is not simply the unrounded dt * phi of the merge: the children are
// still built on integer delay grids, and in the integer tree their rounding is
// complementary to the merge's (a child's trial and the merge shift use the
// same rounded value), which keeps every channel's total shift consistent.
// Rounding only the merge shift away breaks that and loses sensitivity.
// Instead every node tracks the mean timing error of its channels (path
// shift minus true delay, at the node's own DM) and the merge shift aligns
// the head group's mean error with the tail group's: a least-squares
// alignment that the integer tree approximates by rounding
// (fractional_delays()).
//
// Kernel tails need context on both sides of every sample: an output needs
// the inputs from `support` (the longest total shift plus `guard`) samples
// before it to `guard` samples after it. In valid mode the output therefore
// lags the input by `guard` samples (output_latency()): output sample o of
// a block is stream time block_start - guard + o, and the newest `guard`
// input samples are its look-ahead. Every output then sees the complete
// interpolation kernel, so streaming equals one long call. Full mode sees
// zeros outside the block (as integer full mode does) and roll wraps.
//
// Integer delays (fractional_delays = false, FDMT-equivalence tests only):
// the plan's FFT length and overlap. Every tree shift is a whole number of
// samples, i.e. an exact circular shift, and the output equals FDMT's.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/dm_utils.hpp"
#include "lib/internal/modes.hpp"

namespace dmt::algorithms::detail {
struct FDMTFFTEngineConfig;
} // namespace dmt::algorithms::detail

namespace dmt::algorithms::fdmt_fft {

/// Guard samples of fractional-delay FDMTFFT (see file comment).
inline constexpr SizeType kFractionalGuard = 64;

[[nodiscard]] inline std::uint32_t to_u32(SizeType v) {
    if (v >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("FDMTFFT: tree index exceeds 32 bits");
    }
    return static_cast<std::uint32_t>(v);
}

/// @brief Real-valued merge shifts of the fractional tree, indexed like
/// FDMTPlanContainer::coordinates_sum, and the resulting support.
struct FractionalDelays {
    std::vector<std::vector<double>> shift; // [level][sum coord]
    double support{0.0}; // longest total shift of any channel path
};

/**
 * @brief Least-squares merge shifts (see the file comment).
 *
 * With g(f) = 1/f^2 the dispersion delay between two frequencies is DM
 * times a difference of g. A node over [f_start, f_end) with trial dt
 * stands for DMg = dt / (g(f_start) - g(f_end)); for each node we keep, over
 * its channels, the mean path shift S and the mean g-distance K from the
 * channel's reference frequency to f_start, so its mean timing error at a
 * DMg is S - K * DMg. Level 0 (channel c, trial dt0) without box smearing
 * places the channel's samples at its upper edge and shifts by dt0 (S = dt0,
 * K = g(f_c) - g(f_c+1)); with box smearing the box spans shifts 0..dt0 and
 * the smeared pulse the whole channel, both counted by their centroids
 * (S = dt0/2, K half the channel's g-width). A merge of tail T and head H
 * (boundary f_mid) at the parent's DMg shifts the head by
 *   s = (g(f_start) - g(f_mid)) DMg + E_T - E_H,
 * the true delay across the tail band corrected for the children's mean
 * errors. Negative-DM merges (whose subtrees never feed positive ones) keep
 * their integer shifts.
 */
inline FractionalDelays fractional_delays(const plans::FDMTPlan& plan,
                                          bool box) {
    const auto& pc    = plan.get_container();
    const auto g      = [](double f) { return 1.0 / (f * f); };
    const double k_ts = kDispConst / static_cast<double>(plan.get_tsamp());
    struct Stat {
        double n{0.0};
        double s{0.0}; // mean path shift
        double k{0.0}; // mean g-distance to the node's lower edge
        double span{0.0};
    };
    std::vector<Stat> prev(pc.state_shape[0].ncoords);
    for (const auto& gr : pc.grids[0]) {
        const double f0    = static_cast<double>(gr.f_start);
        const double f1    = static_cast<double>(gr.f_end);
        const double fc    = 0.5 * (f0 + f1);
        const double g_bar = 0.5 * (g(f0) + g(f1));
        const double w     = g(f0) - g(f1);
        const double delta = k_ts * pc.chan_dm * (g_bar - g(fc));
        for (SizeType i = 0; i < gr.ndt; ++i) {
            const double dt0 = std::abs(static_cast<double>(gr.dt_grid[i]));
            prev[gr.coord_offset + i] = box ? Stat{1.0, 0.5 * dt0, 0.5 * w, dt0}
                                            : Stat{1.0, dt0, w, dt0};
            if (!pc.level0_boxes.empty()) {
                // chan_dm plan: the box (or the sample) sits on the
                // channel's arrival, whose centroid in g is shifted by
                // curvature (g_bar - g(f_c)) from coherent dedispersion at f_c.
                const auto& b  = pc.level0_boxes[gr.coord_offset + i];
                const double c = (box ? b.lag + (0.5 * b.s) : b.point) - delta;
                const double e = box ? b.lag + b.s : b.point;
                prev[gr.coord_offset + i] = Stat{1.0, c, g(f0) - g_bar, e};
            }
        }
    }
    FractionalDelays out;
    out.shift.resize(plan.get_niters() + 1);
    for (SizeType l = 1; l <= plan.get_niters(); ++l) {
        std::vector<Stat> cur(pc.state_shape[l].ncoords);
        const auto& sums = pc.coordinates_sum[l];
        out.shift[l].resize(sums.size());
        for (SizeType i = 0; i < sums.size(); ++i) {
            const auto& c   = sums[i];
            const auto& t   = prev[c.tail_buf_offset / c.tail_nsamps];
            const auto& h   = prev[c.head_buf_offset / c.head_nsamps];
            const auto& gp  = pc.grids[l][c.i_sub];
            const auto dt   = gp.dt_grid[c.i_dt];
            double shift    = static_cast<double>(c.delay);
            const double fs = gp.f_start;
            // The tail child's upper edge (the tree is not positional:
            // see plans::FDMTCoordGrid).
            const double fmid = pc.grids[l - 1][gp.i_sub_tail].f_end;
            const double dk   = g(fs) - g(fmid); // tail edge -> head edge
            if (dt > 0) {
                const double dmg =
                    static_cast<double>(dt) / (g(fs) - g(gp.f_end));
                const double et = t.s - (t.k * dmg);
                const double eh = h.s - (h.k * dmg);
                shift           = std::max(0.0, (dk * dmg) + et - eh);
            }
            out.shift[l][i]              = shift;
            const double n               = t.n + h.n;
            cur[c.buf_offset / c.nsamps] = Stat{
                n,
                ((t.n * t.s) + (h.n * (h.s + shift))) / n,
                ((t.n * t.k) + (h.n * (h.k + dk))) / n,
                std::max(t.span, shift + h.span),
            };
        }
        for (const auto& c : pc.coordinates_copy[l]) {
            cur[c.buf_offset / c.nsamps] =
                prev[c.tail_buf_offset / c.tail_nsamps];
        }
        prev = std::move(cur);
    }
    for (const auto& st : prev) {
        out.support = std::max(out.support, st.span);
    }
    return out;
}

/// Transform geometry of one engine.
struct Geometry {
    SizeType n_fft{};   // single-transform length
    SizeType overlap{}; // valid-mode history length (0 otherwise)
    SizeType skip{};    // transform sample of output sample 0
    SizeType support{}; // context an output needs behind it (look-behind)
    SizeType guard{};   // context an output needs after it (look-ahead)
    SizeType latency{}; // valid mode: output lag behind the input (samples)
};

inline Geometry make_geometry(const plans::FDMTPlan& plan,
                              FDMTMode mode,
                              bool fractional,
                              bool box) {
    Geometry g;
    const auto nsamps = plan.get_nsamps();
    if (!fractional || mode == FDMTMode::kRoll) {
        // Roll is cyclic by definition: fractional shifts wrap within the
        // block, exactly like the integer ones.
        g.n_fft   = plan.get_fft_size();
        g.overlap = mode == FDMTMode::kValid ? plan.get_fft_overlap() : 0;
        g.skip    = g.overlap;
        g.support = plan.get_fft_support();
        g.guard   = 0;
        return g;
    }
    g.guard = kFractionalGuard;
    g.support =
        static_cast<SizeType>(std::ceil(fractional_delays(plan, box).support)) +
        g.guard;
    if (mode == FDMTMode::kValid) {
        // Window [history | block]: output o sits at skip + o, with support
        // samples behind it and guard ahead (the block's newest samples).
        g.latency = g.guard;
        g.overlap = std::max(plan.get_fft_overlap(), g.support) + g.guard;
        g.skip    = g.overlap - g.latency;
        g.n_fft   = utils::next_fft_size(nsamps + g.overlap);
    } else { // full: window [block | zeros]
        g.overlap = 0;
        g.skip    = 0;
        g.n_fft   = utils::next_fft_size(
            std::max(nsamps + g.support, plan.get_dmt_nsamps() + g.guard));
    }
    return g;
}

// Backend-neutral host descriptions of the FDMTFFT tree for engines that run
// it as data-parallel programs over frequency bins (the GPU engine), and the
// overlap-save segment rule shared by every engine.
//
// Every frequency bin k runs the same tree: node = tail + head * W^(s * k)
// (W = exp(-2 pi i / N)), so a program is a list of such merges applied to a
// tile of bins at once. A *stage* computes the nodes of level `level_out`
// from those of `level_in` (level 0: the per-channel delay nodes, formed on
// the fly from the channel spectra and the level-0 windows). Its programs
// each own a run of consecutive output nodes together with everything they
// need at the levels in between (their "cone"), numbered locally so that the
// intermediate levels fit in on-chip memory: only the stage's input and
// output levels are stored in device memory. Cones of neighbouring programs
// can overlap at the lower levels; plan_tree_stages() picks the stage
// boundaries that minimise the device-memory traffic plus the (redundant)
// merge work. A single-level stage always fits, so every plan has a plan.

/// `head` of a copy node (out = tail).
inline constexpr std::uint32_t kTreeCopy = 0xFFFFFFFFU;

/// Producer of one node: out = in[tail] + in[head] * W^(shift[sid] * k).
struct TreeOp {
    std::uint32_t tail;
    std::uint32_t head; // kTreeCopy: out = in[tail]
    std::uint32_t sid;  // index into TreeDag::shift
};

/// The plan's tree as producers per node.
struct TreeDag {
    std::vector<SizeType> ncoords;         // nodes per level 0..L
    std::vector<std::vector<TreeOp>> prod; // [l][node] for l >= 1 (global
                                           // indices of level l - 1)
    std::vector<std::uint32_t> l0_chan;    // level-0 node -> channel
    std::vector<std::uint32_t> l0_shift;   // level-0 node -> window (|dt|)
    std::vector<double> shift;             // merge shift (samples) per sid
    SizeType dt0_max{0};
    /// chan_dm plans only (else empty): the level-0 windows l0_shift
    /// indexes, each the box of shifts lag..lag+s (one shift, s = 0,
    /// without box smearing); see level0_windows().
    std::vector<plans::FDMTLevel0Box> l0_win;
    SizeType nchans{0};

    [[nodiscard]] SizeType levels() const noexcept {
        return ncoords.empty() ? 0 : ncoords.size() - 1;
    }
    [[nodiscard]] SizeType nops() const noexcept;
};

/**
 * @brief The distinct level-0 windows of a chan_dm plan: node i uses
 * window node_win[i], which spans shifts win.lag .. win.lag + win.s (box
 * smearing) or the single shift win.lag = point (s = 0, without). Empty for
 * a plan with chan_dm == 0 (window = |dt|).
 */
struct Level0Windows {
    std::vector<std::uint32_t> node_win;
    std::vector<plans::FDMTLevel0Box> win;
};
[[nodiscard]] Level0Windows level0_windows(const plans::FDMTPlanContainer& pc,
                                           bool box);

/// @brief The plan's tree. With fractional delays every merge has its own
/// shift (sid = merge op id, levels in order); otherwise sid is the plan's
/// integer delay.
[[nodiscard]] TreeDag
make_tree_dag(const plans::FDMTPlan& plan, bool fractional, bool box);

/// Programs of one stage (see above), flattened. Program p writes
/// output nodes [out_begin[p], out_begin[p] + n_out(p)) of level_out; its
/// ops for level level_in + 1 + i are ops[lvl_off[p * nlev + i],
/// lvl_off[p * nlev + i + 1]), op j producing local node j. The first level's
/// ops index level_in nodes globally (level-0 nodes when level_in == 0), the
/// others the previous level's local nodes; local nodes of the last level
/// are output nodes out_begin[p] + j.
struct TreeStage {
    SizeType level_in{};
    SizeType level_out{};
    SizeType max_nodes{}; // largest local intermediate level (0: none)
    std::vector<std::uint32_t> out_begin;
    std::vector<std::uint32_t> lvl_off; // nprograms * nlevels + 1 entries
    std::vector<TreeOp> ops;
    SizeType in_rows{}; // input rows read, summed over programs

    [[nodiscard]] SizeType nprograms() const noexcept {
        return out_begin.size();
    }
    [[nodiscard]] SizeType nlevels() const noexcept {
        return level_out - level_in;
    }
};

/// @brief Stage level_in -> level_out whose intermediate levels hold at most
/// `budget` nodes per program, or nullopt if one output node's cone alone
/// exceeds it. Programs own at most `max_out` output nodes.
[[nodiscard]] std::optional<TreeStage> make_tree_stage(const TreeDag& dag,
                                                       SizeType level_in,
                                                       SizeType level_out,
                                                       SizeType budget,
                                                       SizeType max_out);

/// @brief Stages from level 0 to the root minimising (per bin) device-memory
/// traffic plus merge work, each within `budget` intermediate nodes.
[[nodiscard]] std::vector<TreeStage>
plan_tree_stages(const TreeDag& dag, SizeType budget, SizeType max_out);

/// @brief One stage per level (level l - 1 -> l, l = 1..L): the stepper.
[[nodiscard]] std::vector<TreeStage> level_tree_stages(const TreeDag& dag,
                                                       SizeType max_out);

/// Overlap-save segments of execute(). The virtual input of a channel is
/// v = [zeros(zeros) | overlap (valid) | block | zeros...]; segment j
/// transforms v[j * hop, j * hop + n_fft) and yields output samples
/// [j * hop, (j + 1) * hop) from transform sample skip on. One segment is
/// the single-transform case (skip = the geometry's skip, zeros = 0).
struct Segments {
    SizeType n_fft{};
    SizeType nseg{1};
    SizeType hop{};
    SizeType skip{};
    SizeType zeros{};
};

/// @brief Shortest valid overlap-save segment transform length for `geom`
/// (FFT-friendly, >= 2 * (max(skip, support) + guard) + 2).
[[nodiscard]] SizeType min_segment_length(const Geometry& geom);

/// @brief execute()'s transform length: the single transform, or overlap-save
/// segments of a length that transforms faster per output sample (FFTW's
/// deterministic cost estimate, so every engine and run picks the same
/// segments and hence the same result bits). `max_len` > 0 caps the length
/// (memory; tests) where the mode allows segments (not roll).
[[nodiscard]] Segments choose_segments(const Geometry& geom,
                                       FDMTMode mode,
                                       SizeType nsamps_out,
                                       SizeType tree_nodes,
                                       SizeType nchans,
                                       SizeType ndms,
                                       SizeType max_len = 0);

/**
 * @brief Fits an engine into max_memory_bytes by shortening its overlap-save
 * segments: while `bytes()` exceeds `max_memory`, caps the transform length
 * (`max_segment`) at half the current one and calls `rebuild()`; `hop()` is
 * the current segment's output samples. Throws std::invalid_argument, naming
 * `who`, the memory at the shortest segment tried and the budget, when the
 * segments cannot be shortened further (mode "roll" has one transform of the
 * whole block).
 */
void fit_segments(const Geometry& geom,
                  FDMTMode mode,
                  SizeType max_memory,
                  std::string_view who,
                  SizeType& max_segment,
                  const std::function<void()>& rebuild,
                  const std::function<SizeType()>& bytes,
                  const std::function<SizeType()>& hop);

/**
 * @brief Fits an engine into max_memory (0: no budget) with the caps of
 * `cfg`. A CPU engine first shortens its segments at full width, since
 * batches repeat the tree and small slabs cap its threads. Otherwise the DM
 * batch is halved from `ndms` down to `min_dm_batch` (no batching for
 * `ndms` <= `dm_batch_above`), then the bin slabs and the GPU strips are cut,
 * and last the segments. A GPU engine still over budget tries short segments
 * at full width before short segments under every cap. The callbacks and the
 * error are fit_segments()'s.
 */
void fit_budget(const Geometry& geom,
                SizeType max_memory,
                std::string_view who,
                SizeType ndms,
                SizeType min_dm_batch,
                SizeType dm_batch_above,
                detail::FDMTFFTEngineConfig& cfg,
                const std::function<void()>& rebuild,
                const std::function<SizeType()>& bytes,
                const std::function<SizeType()>& hop);

} // namespace dmt::algorithms::fdmt_fft
