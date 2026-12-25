#pragma once

/**
 * @file plans.hpp
 * @brief Dedispersion execution plans, coordinate graphs, complexity
 * calculators, and parameter containers.
 */

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

namespace dmt::plans {

/** @brief FDMT state-buffer shape at one tree iteration level. */
struct FDMTShape {
    SizeType nchans;       ///< Tree subbands at this level (merged upward)
    SizeType nstaggered;   ///< Staggered subbands, after the tree subbands
    SizeType ndt_min;      ///< Min delay trials (highest-frequency subband)
    SizeType ndt_max;      ///< Max delay trials (lowest-frequency subband)
    SizeType ncoords;      ///< Active coordinates (nchans * sum of ndt)
    SizeType ncoords_sum;  ///< Coordinates that add tail + head operands
    SizeType ncoords_copy; ///< Coordinates that copy from the previous level
    SizeType nsamps;       ///< Time samples allocated per coordinate
    SizeType nelements;    ///< Buffer length in elements (ncoords * nsamps)
    /// Max subband delay (dt) at this level; at level 0 of a chan_dm plan,
    /// the farthest level-0 read (max lag + s, point)
    SizeType dt_max;

    std::string to_string() const;
};

/**
 * @brief Execution coordinate and dependency edge of the FDMT tree DAG in a
 * single iteration.
 *
 * Encapsulates the binary merge node:
 * @code
 * state[coord.buf_offset + t] = state_prev[tail_buf_offset + t] +
 * state_prev[head_buf_offset + t - delay]
 * @endcode
 */
struct FDMTCoord {
    SizeType i_sub{};      ///< Subband index
    SizeType i_dt{};       ///< Delay-trial index within the subband
    SizeType nsamps{};     ///< Valid output time samples
    SizeType buf_offset{}; ///< Start offset in the destination state buffer
    SizeType
        i_coord_tail{}; ///< Prev-level linear index of tail (lower subband)
    SizeType
        i_coord_head{}; ///< Prev-level linear index of head (upper subband)
    SizeType delay{};   ///< Head dispersive shift in samples
    SizeType tail_buf_offset{}; ///< Tail start offset in source buffer
    SizeType tail_nsamps{};     ///< Valid samples in tail operand
    SizeType head_buf_offset{}; ///< Head start offset in source buffer
    SizeType head_nsamps{};     ///< Valid samples in the head operand
    SizeType hist_offset{0};    ///< Overlap-save history offset (mode="valid")
};

/**
 * @brief Subband delay grid, channel extent and children for one FDMT level.
 *
 * The tree halves the band top-down: a subband of c channels has children
 * of ceil(c/2) (lower) and floor(c/2) (upper) channels, so the subbands at
 * any depth differ in width by at most one channel. A single-channel subband
 * above level 0 is a copy of its only child. A staggered subband (plan
 * subband_depth > 0) merges two adjacent subbands of the level below that
 * have different parents: it straddles a tree boundary, overlapping half of
 * each neighbour. Staggered subbands follow the tree subbands of their level
 * and are never merged further.
 */
struct FDMTCoordGrid {
    std::vector<IndexType> dt_grid; ///< Delay trials in sample units
    SizeType ndt{};                 ///< Number of delay trials
    SizeType coord_offset{};        ///< Offset into the global coordinate list
    float f_start{};                ///< Subband lower edge frequency (MHz)
    float f_end{};                  ///< Subband upper edge frequency (MHz)
    SizeType chan_begin{0};         ///< First input channel
    SizeType chan_end{0};           ///< One past the last input channel
    SizeType i_sub_tail{SIZE_MAX};  ///< Lower child at the previous level
    SizeType i_sub_head{SIZE_MAX};  ///< Upper child (SIZE_MAX: copy)
    bool staggered{false};          ///< Overlap subband, not merged further
    /// Rows (indices into dt_grid) the subband search scores, ascending;
    /// empty: all of them (see FDMTPlan's subband_max_snr_loss).
    std::vector<uint32_t> search_rows;
};

/**
 * @brief Level-0 box of one channel and delay trial of a plan with
 * chan_dm != 0 (coherently dedispersed channels).
 *
 * Output sample t of the row is the box mean of input samples
 * t - lag - s .. t - lag (s + 1 samples) with box smearing, or the single
 * sample t - point without it. lag, point >= 0 include the plan's causal
 * delay (FDMTPlan::get_level0_causal_delay()).
 */
struct FDMTLevel0Box {
    int32_t lag;   ///< Nearest input lag of the box (samples)
    int32_t s;     ///< Box length - 1
    int32_t point; ///< Lag of the channel's arrival (no box smearing)
};

/** @brief Precomputed FDMT execution graph and memory layout. */
struct FDMTPlanContainer {
    std::vector<FDMTShape> state_shape; ///< State shape per level (0..niters)
    std::vector<std::vector<FDMTCoordGrid>> grids;   ///< Subband grids per iter
    std::vector<std::vector<FDMTCoord>> coordinates; ///< Coords per iteration
    std::vector<std::vector<FDMTCoord>> coordinates_sum;  ///< Add ops per iter
    std::vector<std::vector<FDMTCoord>> coordinates_copy; ///< Copy ops per iter
    std::vector<std::vector<IndexType>> dt_grid_sub_top;  ///< Scratch dt grids
    SizeType tree_history_size{0}; ///< Floats needed for streaming tree history
    /// chan_dm != 0 only (else empty): the level-0 box of every level-0
    /// coordinate, in coordinate order.
    std::vector<FDMTLevel0Box> level0_boxes;
    /// chan_dm != 0 only (else empty): per level-0 coordinate slot, the
    /// channel's rows (local i_dt) sorted by (lag, s), so rows sharing a lag
    /// extend one running sum (slots aligned with the channel's
    /// coord_offset).
    std::vector<int32_t> level0_order;
    double chan_dm{0.0};              ///< Coherent dedispersion DM
    float subband_max_snr_loss{0.0F}; ///< Subband grid loss (0: unpruned)
    SizeType level0_causal_delay{0};  ///< Lag added to every level-0 read
    SizeType level0_max_box_s{0};     ///< Widest level-0 box span s

    FDMTPlanContainer() = default;
    explicit FDMTPlanContainer(SizeType niters);

    [[nodiscard]] SizeType get_memory_usage() const noexcept;
    [[nodiscard]] SizeType get_buffer_size() const noexcept;
};

/** @brief Precomputed DDMT delay tables and channel masks. */
struct DDMTPlanContainer {
    std::vector<float> dm_arr; ///< DM trials (pc/cm^3), length ndm
    std::vector<float> fractional_delay_table; ///< d(delay)/d(DM) per channel
                                               ///< relative to f_ref
    SizeType time_offset{0}; ///< ceil of the largest lag behind f_ref
    SizeType max_delay{0};   ///< Largest integer delay across all (dm, c)
    std::vector<uint8_t> kill_mask; ///< Channel mask: 1=active, 0=RFI masked
    SizeType nchans{};              ///< Number of frequency channels
    SizeType nbits = 32;            ///< Bits per sample (32, 16, 8, 4, 2, 1)
};

/** @brief FDMT vs brute-force dedispersion complexity metrics. */
struct FDMTComplexity {
    SizeType n_dt;             ///< DM delay trials
    SizeType n_chans;          ///< Frequency channels
    SizeType brute_force_ops;  ///< Ops per sample (n_dt * n_chans)
    SizeType total_tree_nodes; ///< Active coordinates on levels 1..M
    SizeType sum_additions;    ///< Additions per sample on levels 1..M
    SizeType copy_nodes;       ///< Copy nodes on levels 1..M
    float ops_ratio;           ///< Theoretical speedup (excludes level 0)
    std::vector<SizeType> ops_by_iter;   ///< Adds per sample per level (0..M)
    std::vector<SizeType> nodes_by_iter; ///< Active coords per level (0..M)

    std::string to_string() const;
};

/**
 * @brief Fast Dispersion Measure Transform (FDMT) execution plan.
 *
 * Precomputes the hierarchical dyadic subband merge tree, coordinate dependency
 * DAG, and memory requirements for incoherent dedispersion.
 *
 * The algorithm recursively merges subbands:
 * @f[
 * N_{\text{subband}} \to \frac{N_{\text{subband}}}{2} \to \dots \to 1
 * @f]
 * reducing computational complexity from brute-force @f$ O(N_{\text{chans}}
 * \cdot N_{\text{samps}} \cdot N_{\text{DM}}) @f$ to @f$ O(2 N_{\text{samps}}
 * N_{\text{chans}} + N_{\text{samps}} N_{\Delta t} \log_2 N_{\text{chans}})
 * @f$, where @f$ N_{\Delta t} @f$ is the maximum delay in samples.
 */
class FDMTPlan {
public:
    /**
     * @brief Constructs an FDMT plan with a linear delay grid.
     *
     * @param f_min Bottom edge frequency of the band in MHz.
     * @param f_max Top edge frequency of the band in MHz.
     * @param nchans Number of frequency channels (any count >= 2; the tree
     * halves the band top-down, see FDMTCoordGrid).
     * @param nsamps Number of time samples per processing block.
     * @param tsamp Sampling interval in seconds.
     * @param dt_max Maximum dispersive delay trial in samples across the full
     * band.
     * @param dt_min Minimum dispersive delay trial in samples across the band
     * (supports negative delays, default: 0).
     * @param dt_step Stride between delay trials (default: 1).
     * @param mode Output time alignment mode: "valid" (overlap-save streaming
     * history), "full" (zero-padded), or "roll" (cyclic) (default: "valid").
     * @param subband_depth Depth of the subband search the plan supports
     * (default: 0, full band only). Depth d adds, at each depth k = 1..d
     * (level niters - k), the 2^k - 1 staggered subbands that straddle the
     * boundaries between that depth's 2^k tree subbands, so a subband search
     * of depth d sees, at each depth k, 2^k equal subbands and 2^k - 1
     * overlapping ones. Must be at most niters - 1. It serves the stepper and
     * FDMTBoxcar; FDMT::execute() still computes the staggered merges (about
     * one merge level of extra work) and then discards them.
     * @param chan_dm DM (pc cm^-3) the channels were coherently dedispersed
     * to; 0 (default) for ordinary filterbank data. With chan_dm != 0 each
     * level-0 box covers the pulse's residual intra-channel sweep at the
     * trial DM, ~|dt(DM) - dt(chan_dm)| samples, centred on the channel's
     * arrival time, instead of the full |dt| (see get_level0_boxes()). All
     * outputs then lag by get_level0_causal_delay() samples. With 0 every
     * output is unchanged.
     * @param subband_max_snr_loss Subband DM grids for the subband search
     * (subband_depth > 0): 0 (default) keeps every subband's trials as the
     * tree needs them. A loss in (0, 1) gives each staggered subband its own
     * generate_dm_grid() trials at that loss (one-sample pulses, chan_dm),
     * and marks for FDMTBoxcar only the tree-subband rows closest to such a
     * grid (FDMTCoordGrid::search_rows; the tree still computes every row its
     * parents need). The full band is never pruned. The worst pulses can
     * lose up to about 1.5x this loss (narrow subbands are dominated by
     * intra-channel smearing).
     */
    FDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             IndexType dt_max,
             IndexType dt_min           = 0,
             SizeType dt_step           = 1,
             std::string_view mode      = "valid",
             SizeType subband_depth     = 0,
             double chan_dm             = 0.0,
             float subband_max_snr_loss = 0.0F);

    /**
     * @brief Constructs an FDMT plan with a custom delay trial grid.
     *
     * Top-down pruning derives optimal intermediate subband delay sets that
     * guarantee only the requested final delay trials are materialized at the
     * tree root.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of channels (any count >= 2).
     * @param nsamps Number of time samples per block.
     * @param tsamp Sampling interval in seconds.
     * @param dt_grid Explicit list of delay trials in samples (the DM-grid
     * constructor takes generate_dm_grid() trials, converted to float).
     * @param mode Transform mode: "valid", "full", or "roll".
     * @param subband_depth Subband search depth (see the first constructor).
     * @param chan_dm Coherent dedispersion DM (see the first constructor).
     * @param subband_max_snr_loss Subband grid loss (see the first
     * constructor).
     */
    FDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             const std::vector<IndexType>& dt_grid,
             std::string_view mode      = "valid",
             SizeType subband_depth     = 0,
             double chan_dm             = 0.0,
             float subband_max_snr_loss = 0.0F);

    /**
     * @brief Constructs an FDMT plan with a custom physical DM trial grid.
     *
     * Converts trial DMs (in pc/cm^3) to delay samples using the dispersion
     * constant:
     * @f$ \Delta t = k_{\text{DM}} \cdot \text{DM} \cdot (f_{\text{min}}^{-2} -
     * f_{\text{max}}^{-2}) / t_{\text{samp}} @f$.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of channels (any count >= 2).
     * @param nsamps Number of time samples per block.
     * @param tsamp Sampling interval in seconds.
     * @param dm_grid Explicit list of DM trials in pc/cm^3 (supports
     * non-uniform spacing and negative DMs).
     * @param mode Transform mode: "valid", "full", or "roll".
     * @param subband_depth Subband search depth (see the first constructor).
     * @param chan_dm Coherent dedispersion DM (see the first constructor).
     * @param subband_max_snr_loss Subband grid loss (see the first
     * constructor).
     */
    FDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             SizeType nsamps,
             float tsamp,
             const std::vector<float>& dm_grid,
             std::string_view mode      = "valid",
             SizeType subband_depth     = 0,
             double chan_dm             = 0.0,
             float subband_max_snr_loss = 0.0F);

    // --- Rule of five: PIMPL ---
    ~FDMTPlan();
    FDMTPlan(FDMTPlan&&) noexcept;
    FDMTPlan& operator=(FDMTPlan&&) noexcept;
    FDMTPlan(const FDMTPlan& /*other*/);
    FDMTPlan& operator=(const FDMTPlan& /*other*/);

    // --- Getters ---
    /// @brief Minimum frequency in MHz
    [[nodiscard]] float get_f_min() const noexcept;
    /// @brief Maximum frequency in MHz
    [[nodiscard]] float get_f_max() const noexcept;
    /// @brief Reference frequency of output times in MHz: f_min, the bottom
    /// edge of the band, for non-negative delay trials (dt >= 0). Negative-DM
    /// rows (dt < 0) in FDMT and FDMTFFT are referenced to the upper band edge
    /// f_max instead so causality holds for reverse-dispersed sweeps.
    [[nodiscard]] float get_f_ref() const noexcept;
    /// @brief Number of frequency channels
    [[nodiscard]] SizeType get_nchans() const noexcept;
    /// @brief Number of time samples per block
    [[nodiscard]] SizeType get_nsamps() const noexcept;
    /// @brief Time sampling interval in seconds
    [[nodiscard]] float get_tsamp() const noexcept;
    /// @brief Maximum delay trial in samples
    [[nodiscard]] IndexType get_dt_max() const noexcept;
    /// @brief Minimum delay trial in samples
    [[nodiscard]] IndexType get_dt_min() const noexcept;
    /// @brief Delay trial stride in samples
    [[nodiscard]] SizeType get_dt_step() const noexcept;
    /// @brief Transform mode ("valid", "full", or "roll")
    [[nodiscard]] std::string_view get_mode() const noexcept;
    /// @brief True if initialized from a custom non-uniform dt or DM grid
    [[nodiscard]] bool is_custom_grid() const noexcept;
    /// @brief Channel frequency resolution in MHz: (f_max - f_min) / nchans
    [[nodiscard]] float get_df() const noexcept;
    /// @brief Number of tree iterations: ceil(log2(nchans))
    [[nodiscard]] SizeType get_niters() const noexcept;
    /// @brief Subband search depth: staggered subbands exist at levels
    /// niters - subband_depth .. niters - 1 (0: none)
    [[nodiscard]] SizeType get_subband_depth() const noexcept;
    /// @brief DM the channels were coherently dedispersed to (pc cm^-3; 0:
    /// ordinary filterbank data).
    [[nodiscard]] double get_chan_dm() const noexcept;
    /// @brief Target S/N loss of the subband DM grids (0: not pruned).
    [[nodiscard]] float get_subband_max_snr_loss() const noexcept;
    /**
     * @brief Samples every output lags behind the bottom-edge arrival time
     * (0 unless chan_dm != 0).
     *
     * With chan_dm != 0 a level-0 box is centred on the channel's arrival,
     * so near DM = 0 it would read samples after t. Every level-0 read is
     * shifted back by this one constant (the largest such lead over all
     * channels and trials), which keeps the tree causal and its merges
     * unchanged: output sample t refers to bottom-edge arrival at
     * t - get_level0_causal_delay(). FDMTBoxcar and FDMTFFTBoxcar subtract
     * it from candidate times (and the candidate frontier).
     */
    [[nodiscard]] SizeType get_level0_causal_delay() const noexcept;
    /**
     * @brief The level-0 boxes, one per level-0 coordinate (empty when
     * chan_dm == 0, where the row of delay dt is the box of |dt| + 1
     * samples ending at t, or the single sample t - |dt| without box
     * smearing).
     */
    [[nodiscard]] const std::vector<FDMTLevel0Box>&
    get_level0_boxes() const noexcept;
    /// @brief Deepest level an engine may compute in fused channel groups:
    /// niters without staggered subbands, else one below the lowest level
    /// that holds them (a staggered merge crosses group boundaries).
    [[nodiscard]] SizeType get_max_fuse_levels() const noexcept;
    /// @brief Read-only reference to precomputed coordinate graphs and shapes
    [[nodiscard]] const FDMTPlanContainer& get_container() const noexcept;

    // --- Methods ---
    /// @brief Final delay grid in time samples at the root of the tree
    [[nodiscard]] std::vector<IndexType> get_dt_grid_final() const;
    /// @brief Final DM grid in pc/cm^3
    [[nodiscard]] std::vector<float> get_dm_grid_final() const;
    /// @brief Final intra-channel smearing grid in samples per channel
    [[nodiscard]] std::vector<float> get_smearing_grid_final() const;

    /**
     * @brief Common scale B of the level-0 box-mean weights
     * (use_box_smearing = true): B = ceil(log2(L_max)) + 2, where L_max is
     * the widest level-0 box (largest |dt| + 1, or largest s + 1 of
     * get_level0_boxes() with chan_dm != 0).
     *
     * A level-0 box of L samples is averaged: its sum times the weight
     * round(2^b(L) / L) * 2^-b(L), b(L) = ceil(log2 L) + 2: within 1/8 of
     * 1/L, so each channel contributes its box *mean* (S/N loss against the
     * exact mean is typically ~0.15%, worst-case <= 0.30%, reaching 0.295% at
     * L = 14, 15). The weight depends on L alone. Integer tree
     * state (int_tree) holds it on the common scale 2^-B.
     */
    [[nodiscard]] SizeType get_box_fraction_bits() const noexcept;

    /**
     * @brief Integer box weights on the common scale 2^-B for L = 1 ..
     * L_max (entry L - 1), B = get_box_fraction_bits(): the effective weight
     * of a level-0 box of L samples is get_box_weights()[L - 1] * 2^-B.
     */
    [[nodiscard]] std::vector<uint32_t> get_box_weights() const;

    /**
     * @brief Common fixed-point scale F of the rounded box means of packed
     * low-bit input (use_box_smearing = true): each level-0 box mean of L
     * samples is rounded to f(L) fractional bits, the smallest f with
     * 3 * 4^f >= 50 L (rounding noise <= 2% of the box-mean noise for input
     * with sigma >= 0.5 LSB), and stored in units of 2^-F, F = f(L_max).
     */
    [[nodiscard]] SizeType get_box_mean_bits() const noexcept;

    /**
     * @brief Decompiles a final DM trial's tree lineage into per-channel time
     * shifts.
     *
     * Used by @ref dmt::algorithms::add_frb_track to inject a synthetic pulse
     * landing exactly on trial @p dm_idx at the tree output.
     *
     * With chan_dm != 0 the shifts are the start of each channel's level-0
     * box. Engines without box smearing read the box's point sample instead,
     * about half a box later (get_level0_boxes()), so a pulse narrower than
     * the box injected here can miss them.
     *
     * @param dm_idx Index in the final DM trial grid (0 <= dm_idx <
     * get_dmt_ndms()).
     * @return Vector of length nchans containing sample shifts relative to
     * reference channel.
     * @throws std::out_of_range if dm_idx is invalid.
     */
    [[nodiscard]] std::vector<IndexType> trace_dm(SizeType dm_idx) const;

    /**
     * @brief Leading output samples with incomplete input support after a
     * cold start.
     *
     * Output sample t of trial d reads channel c from input sample
     * t + trace_dm(d)[c] onwards (a single sample without box smearing, the
     * channel's level-0 box with it), so it needs input back to
     * t - max_c(-trace_dm(d)[c]). In "valid" and "full" modes the first block
     * after construction or reset_history() replaces the missing history
     * with zeros: its first get_startup_samples() outputs are partial sums
     * over fewer channels. They are written (blocks keep nsamps outputs, so
     * streaming stays bit-exact), so discard or mask them. Later blocks have
     * complete support. This is the maximum over all trials, at least as
     * large as the per-trial need, and usually max(|dt_min|, |dt_max|).
     * Computed on demand in O(ndms * nchans).
     */
    [[nodiscard]] SizeType get_startup_samples() const;

    /**
     * @brief Computes theoretical noise variance for a DM trial and boxcar
     * width.
     *
     * Every variance method takes an optional per-channel @p kill_mask
     * (empty, or nchans entries; 0 = killed). Killed channels read as zero,
     * so they add no noise and are left out of the sum; pass the engine's
     * mask (FDMTFFT, FDMTFFTBoxcar) to get the noise of a masked transform.
     *
     * @param dm_idx DM trial index.
     * @param boxcar_width Downsampling / boxcar filter width in time samples
     * (default: 1).
     * @param use_box_smearing Whether intra-channel boxcar smearing was applied
     * in the tree.
     * @param kill_mask Optional channel mask (empty: every channel active).
     * @return Theoretical noise variance for unit input Gaussian noise.
     * @throws std::invalid_argument if @p kill_mask is neither empty nor
     * nchans long.
     */
    [[nodiscard]] float
    get_effective_variance(SizeType dm_idx,
                           SizeType boxcar_width,
                           bool use_box_smearing              = true,
                           std::span<const uint8_t> kill_mask = {}) const;

    /**
     * @brief Computes theoretical noise standard deviation for a DM trial and
     * boxcar width.
     * @param dm_idx DM trial index.
     * @param boxcar_width Boxcar filter width in samples.
     * @param use_box_smearing Whether boxcar smearing was enabled.
     * @param kill_mask Optional channel mask (see get_effective_variance()).
     * @return Theoretical noise standard deviation (sqrt of effective
     * variance).
     */
    [[nodiscard]] float
    get_effective_sigma(SizeType dm_idx,
                        SizeType boxcar_width,
                        bool use_box_smearing              = true,
                        std::span<const uint8_t> kill_mask = {}) const;

    /**
     * @brief Evaluates theoretical noise variance across all DM trials.
     * @param boxcar_width Boxcar filter width in samples.
     * @param use_box_smearing Whether boxcar smearing was enabled.
     * @param kill_mask Optional channel mask (see get_effective_variance()).
     * @return Vector of length ndm containing noise variance profile.
     */
    [[nodiscard]] std::vector<float>
    get_effective_variance_grid(SizeType boxcar_width,
                                bool use_box_smearing              = true,
                                std::span<const uint8_t> kill_mask = {}) const;

    /**
     * @brief Evaluates theoretical noise sigma profile across all DM trials.
     *
     * Dividing the raw output DMT matrix by this profile yields exact
     * matched-filter S/N.
     *
     * @param boxcar_width Boxcar filter width in samples.
     * @param use_box_smearing Whether boxcar smearing was enabled.
     * @param kill_mask Optional channel mask (see get_effective_variance()).
     * @return Vector of length ndm containing noise standard deviations.
     */
    [[nodiscard]] std::vector<float>
    get_effective_sigma_grid(SizeType boxcar_width,
                             bool use_box_smearing              = true,
                             std::span<const uint8_t> kill_mask = {}) const;

    /**
     * @brief Noise variance of every row of one subband: tree subband or
     * staggered subband @p subband of merge level @p level (as
     * FDMT::view_subband() and the container's grids[level] index them).
     *
     * The subband analogue of get_effective_variance_grid(): unit Gaussian
     * input, the subband's active channels only, each with its level-0
     * box-mean weight. Divide a stepper view's rows by
     * get_subband_sigma_grid() for S/N. The root (level get_niters(),
     * subband 0) equals get_effective_variance_grid(). O(ndt * width) per
     * call.
     *
     * @param level Merge level, 0 (channels) to get_niters() (root).
     * @param subband Index into grids[level] (tree subbands, then
     * staggered).
     * @param boxcar_width Boxcar filter width in samples (default 1).
     * @param use_box_smearing Whether the tree applied box smearing.
     * @param kill_mask Optional channel mask (see get_effective_variance()).
     * @throws std::out_of_range for a bad level or subband.
     * @throws std::invalid_argument for a bad @p kill_mask size.
     */
    [[nodiscard]] std::vector<float>
    get_subband_variance_grid(SizeType level,
                              SizeType subband,
                              SizeType boxcar_width              = 1,
                              bool use_box_smearing              = true,
                              std::span<const uint8_t> kill_mask = {}) const;
    /// @brief sqrt of get_subband_variance_grid().
    [[nodiscard]] std::vector<float>
    get_subband_sigma_grid(SizeType level,
                           SizeType subband,
                           SizeType boxcar_width              = 1,
                           bool use_box_smearing              = true,
                           std::span<const uint8_t> kill_mask = {}) const;

    /// @brief Number of DM trials in the final transform
    [[nodiscard]] SizeType get_dmt_ndms() const noexcept;
    /// @brief Number of time samples per DM trial in the output transform
    [[nodiscard]] SizeType get_dmt_nsamps() const noexcept;
    /// @brief Total elements in the final DMT output buffer (get_dmt_ndms() *
    /// get_dmt_nsamps())
    [[nodiscard]] SizeType get_dmt_size() const noexcept;
    /// @brief Floats of the largest tree level for one block of nsamps
    /// (state_shape nelements). The engines keep two levels of their chunk
    /// length (see FDMT::get_memory_usage()); the output needs only
    /// get_dmt_size().
    [[nodiscard]] SizeType get_buffer_size() const noexcept;
    /// @brief Level-0 raw input history in floats (mode="valid"): the last
    /// dt0_max samples of every channel, nchans * state_shape[0].dt_max
    [[nodiscard]] SizeType get_history_size() const noexcept;
    /// @brief Cross-block tree streaming history buffer size in floats
    /// (mode="valid")
    [[nodiscard]] SizeType get_tree_history_size() const noexcept;

    /// @brief Overlap length L = max(|dt_min|, |dt_max|) for FDMT-FFT
    /// full/valid modes
    [[nodiscard]] SizeType get_fft_overlap() const noexcept;
    /// @brief FFT length for FDMT-FFT convolution: the shortest length with
    /// only 2/3/5/7 prime factors that keeps circular wrap-around off the
    /// output samples (equal to nsamps in roll mode)
    [[nodiscard]] SizeType get_fft_size() const noexcept;
    /// @brief Longest delay (samples) the tree applies to any input sample
    /// on the way to a root coordinate, box smearing included
    [[nodiscard]] SizeType get_fft_support() const noexcept;
    /// @brief Number of complex bins in R2C Fourier domain (fft_size / 2 + 1)
    [[nodiscard]] SizeType get_fft_n_bins() const noexcept;
    /// @brief Buffer size in complex elements for FDMT-FFT ping-pong buffers
    [[nodiscard]] SizeType get_fft_buffer_size() const noexcept;
    /// @brief Maximum shift in samples across all tree coordinates
    [[nodiscard]] SizeType get_max_shift() const noexcept;
    /// @brief Precomputed complex phasor rotation table of shape (max_shift +
    /// 1, n_bins)
    [[nodiscard]] std::vector<ComplexType> get_fft_phasor_table() const;

    /**
     * @brief Computes complexity metrics comparing FDMT to direct brute-force
     * dedispersion.
     * @param use_box_smearing Whether boxcar smearing is enabled.
     * @return FDMTComplexity struct containing node counts, operations, and
     * speedup ratio.
     */
    [[nodiscard]] FDMTComplexity
    get_complexity(bool use_box_smearing = true) const noexcept;

    /// @brief Number of additions per time sample for each tree level (0..M)
    [[nodiscard]] std::vector<SizeType>
    get_operations_by_iteration(bool use_box_smearing = true) const;

    /// @brief Number of active tree coordinates for each tree level (0..M)
    [[nodiscard]] std::vector<SizeType> get_nodes_by_iteration() const;

    /// @brief State shape for each tree level (0..M)
    [[nodiscard]] const std::vector<FDMTShape>&
    get_state_shapes() const noexcept;

    /// @brief Total operations (additions) per time sample across all levels
    /// (0..M)
    [[nodiscard]] SizeType
    get_total_operations(bool use_box_smearing = true) const noexcept;

    /// @brief Total operations (additions) per block across all levels (0..M)
    [[nodiscard]] SizeType
    get_total_flops(bool use_box_smearing = true) const noexcept;

    /// @brief Theoretical compute throughput (GFLOPs/sec) required for
    /// real-time processing
    [[nodiscard]] float
    get_theoretical_gflops(bool use_box_smearing = true) const noexcept;

    /// @brief Human-readable summary of the plan's dimensions, memory and
    /// per-level shapes (each line starts with @p prefix).
    [[nodiscard]] std::string summary(std::string_view prefix = "") const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/**
 * @brief Memory a CohFDMT engine allocates at construction, in bytes (host
 * memory on the CPU backend, device memory on a GPU backend, `pinned` and
 * `host_pinned` apart).
 */
struct CohFDMTMemoryUsage {
    SizeType spectrum{0};    ///< Unpacked, forward-transformed input block
    SizeType waterfall{0};   ///< One coarse trial's aligned waterfall
    SizeType fdmt{0};        ///< Fine FDMT engine and its output buffer
    SizeType workspace{0};   ///< Tables and scratch (CPU: per thread); on a GPU
                             ///< also the cuFFT work areas and, once the
                             ///< first host-memory call has allocated them,
                             ///< the device copies of its input and result
    SizeType output{0};      ///< Caller-provided result per execute() (not
                             ///< owned by the engine)
    SizeType pinned{0};      ///< GPU: pinned host buffers currently held for
                             ///< host-memory calls (host memory, not in
                             ///< total())
    SizeType host_pinned{0}; ///< GPU: pinned host bytes a host-memory execute()
                             ///< allocates when output reaches the staging
                             ///< threshold (not in total(); 0 on CPU)
    SizeType host_staging{0}; ///< GPU: device bytes the first host-memory
                              ///< execute() allocates for its input and
                              ///< result, outside max_memory_bytes (not in
                              ///< total(); 0 once allocated, and on CPU)

    /// Total allocated where the instance runs (excludes `output`, `pinned`,
    /// `host_pinned` and `host_staging`).
    [[nodiscard]] constexpr SizeType total() const noexcept {
        return spectrum + waterfall + fdmt + workspace;
    }

    bool operator==(const CohFDMTMemoryUsage&) const = default;
};

/**
 * @brief Geometry of a CohFDMT (hybrid coherent + FDMT) search.
 *
 * Implements the hybrid algorithm of Zackay & Ofek for subband-channelised
 * baseband:
 * 1. Each subband block is Fourier transformed once (length nbin).
 * 2. For each coarse DM trial d_k the spectrum is split into n_p channels
 *    per subband, each coherently dedispersed to d_k within the channel
 *    (a chirp about the channel centre), inverse transformed (length mbin =
 *    nbin / n_p) and detected: Stokes I at tsamp = n_p / bw_sub.
 * 3. Channels are shifted by their inter-channel delay at d_k and a fine
 *    FDMT searches the residual dt in [-Delta, Delta] around d_k.
 *
 * The coarse step is the largest for which the residual smearing inside the
 * bottom channel at a window edge stays below smear_tol * tsamp, using the
 * total channel count nsub * n_p (not the single-band N_p^2 rule with the
 * subband sampling time, which over-partitions multi-subband data by about
 * nsub / 2).
 *
 * **Blocks (stateless skipback).** execute() processes one self-contained
 * block of get_block_nsamps() raw samples per subband and keeps no state
 * between calls. The caller advances the read position by
 * get_stride_nsamps() between calls (consecutive blocks overlap by
 * get_overlap_nsamps(), the dispersion sweep plus the coherent filter
 * margins), so the get_output_nsamps() valid output samples of consecutive
 * blocks tile the time axis. Output sample j of a block starting at raw
 * sample s0 is the arrival time at get_f_ref() (f_min, the bottom band
 * edge) t = (s0 * tbin) + get_output_time_offset() + j * tsamp, for every
 * DM row.
 *
 * **Skewed input** (CohFDMTConfig::skewed_input). Subband s of a block is
 * read from raw sample s0 + get_subband_read_offsets()[s] instead of s0,
 * which removes the dispersion delay at dm_min between the subbands: the
 * block then covers the sweep of dm_max - dm_min. s0 is the read position
 * of the earliest-read subband (offset 0, the top of the band); the stride
 * and the time formula above are unchanged. Any subband_groups work: the
 * caller fills each subband of a group's span from its own offset.
 */
class CohFDMTPlan;
namespace detail {
struct CohFDMTPlanAccess; // internal: plans with a search lead-in
} // namespace detail

class CohFDMTPlan {
public:
    /**
     * @brief Builds the plan.
     * @throws std::invalid_argument for an invalid or inconsistent config.
     */
    explicit CohFDMTPlan(const CohFDMTConfig& config);

    // --- Rule of five: PIMPL ---
    ~CohFDMTPlan();
    CohFDMTPlan(CohFDMTPlan&&) noexcept;
    CohFDMTPlan& operator=(CohFDMTPlan&&) noexcept;
    CohFDMTPlan(const CohFDMTPlan& /*other*/);
    CohFDMTPlan& operator=(const CohFDMTPlan& /*other*/);

    // --- Configuration and band ---
    /// @brief The configuration the plan was built from
    [[nodiscard]] const CohFDMTConfig& get_config() const noexcept;
    /// @brief Input format
    [[nodiscard]] const BasebandFormat& get_format() const noexcept;
    /// @brief Centre frequency of the whole band in MHz
    [[nodiscard]] float get_f_center() const noexcept;
    /// @brief Bandwidth per subband in MHz
    [[nodiscard]] float get_bw_sub() const noexcept;
    /// @brief Number of subbands (all groups)
    [[nodiscard]] SizeType get_nsub() const noexcept;
    /// @brief Subbands per input group (sums to get_nsub())
    [[nodiscard]] const std::vector<SizeType>&
    get_subband_groups() const noexcept;
    /// @brief Total bandwidth in MHz (nsub * bw_sub)
    [[nodiscard]] float get_bw() const noexcept;
    /// @brief Bottom edge of the band in MHz
    [[nodiscard]] float get_f_min() const noexcept;
    /// @brief Top edge of the band in MHz
    [[nodiscard]] float get_f_max() const noexcept;
    /// @brief Subband sampling interval in seconds (1 / bw_sub)
    [[nodiscard]] double get_tbin() const noexcept;
    /// @brief Lowest DM searched in pc cm^-3
    [[nodiscard]] float get_dm_min() const noexcept;
    /// @brief Highest DM searched in pc cm^-3
    [[nodiscard]] float get_dm_max() const noexcept;

    // --- Channelisation ---
    /// @brief Channels per subband = subband samples per output sample
    [[nodiscard]] SizeType get_n_p() const noexcept;
    /// @brief Total channels (nsub * n_p), ascending frequency
    [[nodiscard]] SizeType get_nchans() const noexcept;
    /// @brief Channel bandwidth in MHz
    [[nodiscard]] float get_bw_chan() const noexcept;
    /// @brief Centre frequency of every fine channel in MHz, ascending
    /// (`f_min + (c + 0.5) * bw_chan`, length `get_nchans()`)
    [[nodiscard]] std::vector<double> get_channel_frequencies() const;
    /// @brief Output (detected) sampling interval in seconds (n_p * tbin)
    [[nodiscard]] double get_tsamp() const noexcept;
    /// @brief Reference frequency of output times in MHz: f_min, the bottom
    /// band edge, as for every dmt engine. Channels are shifted from their
    /// centres.
    [[nodiscard]] float get_f_ref() const noexcept;

    // --- FFT geometry ---
    /// @brief Forward FFT length per subband block (n_p * mbin)
    [[nodiscard]] SizeType get_nbin() const noexcept;
    /// @brief Inverse FFT length per channel block
    [[nodiscard]] SizeType get_mbin() const noexcept;
    /// @brief Coherent filter margin per FFT block side, raw samples (a
    /// multiple of n_p)
    [[nodiscard]] SizeType get_noverlap() const noexcept;
    /// @brief Forward FFT blocks per execute() block
    [[nodiscard]] SizeType get_nfft() const noexcept;

    // --- Block bookkeeping ---
    /// @brief Raw samples per subband per execute() block
    [[nodiscard]] SizeType get_block_nsamps() const noexcept;
    /// @brief Raw samples per subband to advance between blocks
    [[nodiscard]] SizeType get_stride_nsamps() const noexcept;
    /// @brief Raw samples shared by consecutive blocks (block - stride)
    [[nodiscard]] SizeType get_overlap_nsamps() const noexcept;
    /// @brief Channel samples produced per block by the coherent stage
    [[nodiscard]] SizeType get_msamp() const noexcept;
    /// @brief Valid output samples per DM row per block
    [[nodiscard]] SizeType get_output_nsamps() const noexcept;
    /// @brief Output samples each block repeats from the previous one
    /// (0 on a plain plan; max_boxcar - 1 on CohFDMTBoxcar::get_plan())
    [[nodiscard]] SizeType get_lead_in_nsamps() const noexcept;
    /// @brief Share of the block (excluding any extra FFT blocks added for the
    /// search lead-in) that is valid output: the quantity checked against
    /// CohFDMTConfig::min_useful_fraction. Equals get_stride_nsamps() /
    /// get_block_nsamps() when get_lead_in_nsamps() == 0.
    [[nodiscard]] double get_useful_fraction() const noexcept;
    /// @brief Seconds from the block's first raw sample to output sample 0
    /// (arrival time at get_f_ref())
    [[nodiscard]] double get_output_time_offset() const noexcept;
    /// @brief Raw samples by which each subband's read position follows the
    /// block start, in the input's subband order: multiples of n_p, 0 for
    /// the earliest-read subband; all 0 without skewed_input. The caller
    /// fills each subband of a group's span from its own offset
    [[nodiscard]] const std::vector<SizeType>&
    get_subband_read_offsets() const noexcept;
    /// @brief Input bytes of group @p igroup per execute() block
    [[nodiscard]] SizeType get_input_size(SizeType igroup = 0) const;

    // --- DM grids ---
    /// @brief Coarse (coherent) DM trials: centres of windows tiling
    /// [dm_min, dm_max]
    [[nodiscard]] const std::vector<float>& get_dm_grid_coh() const noexcept;
    /// @brief Coarse DM step (window width) in pc cm^-3
    [[nodiscard]] float get_dm_step_coh() const noexcept;
    /// @brief Number of coarse trials
    [[nodiscard]] SizeType get_ndm_coh() const noexcept;
    /// @brief Fine rows per coarse trial
    [[nodiscard]] SizeType get_ndm_fine() const noexcept;
    /// @brief Half-width Delta of the fine FDMT delay range, samples
    [[nodiscard]] SizeType get_fine_dt_max() const noexcept;
    /// @brief Final DM of every output row in pc cm^-3: get_ndm_coh() blocks
    /// of get_ndm_fine() rows (coarse-major). Each block spans its coarse
    /// trial's fine window and neighbouring windows overlap, so the grid
    /// increases within a block and steps back at the next one (piecewise
    /// monotonic, rectangular by design).
    [[nodiscard]] const std::vector<float>& get_dm_grid_final() const noexcept;
    /**
     * @brief DM of output row (@p idm_coh, @p idm_fine) in double precision:
     * the coarse trial plus the fine row's offset, get_dm_grid_final()[
     * idm_coh * get_ndm_fine() + idm_fine] without its float rounding.
     * @throws std::out_of_range for a row outside the grid.
     */
    [[nodiscard]] double get_dm(SizeType idm_coh, SizeType idm_fine) const;
    /// @brief Total output rows (ndm_coh * ndm_fine)
    [[nodiscard]] SizeType get_ndm() const noexcept;
    /// @brief Largest total channel delay over all rows, samples
    [[nodiscard]] SizeType get_max_delay() const noexcept;
    /// @brief Time samples of the fine FDMT input window
    [[nodiscard]] SizeType get_fdmt_nsamps() const noexcept;
    /// @brief Aligned-frame sample at which the FDMT input window starts
    /// (may be negative: samples before the block are zero)
    [[nodiscard]] IndexType get_fdmt_window_start() const noexcept;
    /// @brief Inter-channel shifts (samples, per channel) at coarse trial
    /// @p idm_coh, from each subband's own read position (with skewed input,
    /// the delay already removed by the read offset is not included)
    [[nodiscard]] std::span<const IndexType>
    get_channel_shifts(SizeType idm_coh) const;
    /// @brief Start of each fine row's output in the FDMT output row
    [[nodiscard]] const std::vector<SizeType>& get_row_offsets() const noexcept;
    /**
     * @brief DM-seam ownership, one flag per output row (get_ndm(), coarse-
     * major): 1 if the row's DM lies in its coarse trial's cell.
     *
     * Neighbouring coarse windows overlap, so near a seam two rows of
     * different trials search almost the same DM. Each DM belongs to one
     * cell: trial k owns its fine rows of delay dt with -h < dt <= h, h the
     * cell's half-width in fine delay samples (get_dm_step_coh() / 2), and
     * trial 0 also owns dt = -h (dm_min). The rule compares the integer
     * delays with one h, so a DM on a seam goes to the lower trial and no
     * DM is owned twice. Rows outside [dm_min, dm_max] are not owned. Every
     * row is still searched; the flag is for sifting candidates.
     */
    [[nodiscard]] const std::vector<uint8_t>& get_row_owned() const noexcept;
    /// @brief Largest residual intra-channel smearing of the coarse grid, in
    /// tsamp (bottom channel, window edge; <= smear_tol)
    [[nodiscard]] float get_intra_channel_smear() const noexcept;

    // --- Output ---
    /// @brief Output rows (alias of get_ndm())
    [[nodiscard]] SizeType get_dmt_ndms() const noexcept;
    /// @brief Output samples per row (alias of get_output_nsamps())
    [[nodiscard]] SizeType get_dmt_nsamps() const noexcept;
    /// @brief Floats of the (ndm, output_nsamps) result
    [[nodiscard]] SizeType get_dmt_size() const noexcept;
    /// @brief Floats execute() needs in its output (== get_dmt_size())
    [[nodiscard]] SizeType get_buffer_size() const noexcept;

    // --- Noise statistics ---
    /// @brief Channel response |H(f)| sampled on the mbin bins of a channel
    /// (DC-centred, bin mbin/2 at the channel centre)
    [[nodiscard]] const std::vector<float>& get_channel_taper() const noexcept;
    /// @brief Correlation coefficient of detected noise at lags 0..max_lag
    /// (1 at lag 0) within a channel
    [[nodiscard]] std::vector<double>
    get_lag_correlation(SizeType max_lag) const;
    /**
     * @brief Output noise variance of every row after a boxcar of
     * @p boxcar_width samples, for Gaussian noise with normalize = true.
     *
     * Each channel contributes a (box smearing * boxcar) window of unit-
     * variance samples, weighted by its box-mean weight (see
     * FDMTPlan::get_box_fraction_bits()), whose lag correlation
     * (get_lag_correlation()) comes from the channel taper; all are included
     * exactly. Only live channels are summed: @p live is empty (all) or
     * nchans entries (0 = killed or dead, e.g. CohFDMTBlockStats::live).
     * The plan keeps the grids it has computed: every width's all-live grid
     * and its last masked one, so a repeated mask costs a copy.
     * @throws std::invalid_argument for a zero width or a bad @p live size.
     */
    [[nodiscard]] std::vector<float>
    get_effective_variance_grid(SizeType boxcar_width         = 1,
                                std::span<const uint8_t> live = {}) const;
    /// @brief sqrt of get_effective_variance_grid()
    [[nodiscard]] std::vector<float>
    get_effective_sigma_grid(SizeType boxcar_width         = 1,
                             std::span<const uint8_t> live = {}) const;
    /// @brief DC gain of every row: the output for a unit constant input,
    /// i.e. sum over channels of box-mean weight x box length (about nchans;
    /// see FDMTPlan::get_box_fraction_bits())
    [[nodiscard]] std::vector<float> get_cumulative_count_grid() const;

    /// @brief Fine FDMT plan shared by all coarse trials
    [[nodiscard]] const FDMTPlan& get_fdmt_plan() const noexcept;
    /// @brief Rough engine memory from the plan alone: a lower bound
    /// (omits per-thread scratch, power partials, the fine FDMT's own
    /// buffers and GPU work areas). CohFDMT::estimate_memory() is exact.
    [[nodiscard]] CohFDMTMemoryUsage get_memory_estimate() const noexcept;
    /// @brief Human-readable summary of the search geometry
    [[nodiscard]] std::string summary() const;

private:
    friend struct detail::CohFDMTPlanAccess;
    // Plan whose blocks also return the previous block's last lead_nsamps
    // output samples, with an optional cap on automatic base FFT blocks and
    // a switch for the automatic preference for channel FFTs of at most
    // 4096 bins (detail::CohFDMTPlanAccess).
    CohFDMTPlan(const CohFDMTConfig& config,
                SizeType lead_nsamps,
                SizeType max_base_nfft,
                bool allow_prefer_short);

    class Impl;
    std::unique_ptr<Impl> m_impl;
};

/**
 * @brief Configuration parameters for generating an optimal DM trial grid using
 * Lina Levin's formulation.
 *
 * Implements the pulse-broadening tolerance criterion from Levin (2012):
 * @f$ W_{\text{eff}} \le \text{tol} \cdot W_0 @f$.
 */
struct LevinConfig {
    float dm_start{};    ///< Lowest DM trial in pc/cm^3 (must be >= 0)
    float dm_end{};      ///< Upper DM search bound in pc/cm^3
    float pulse_width{}; ///< Intrinsic pulse width in seconds
    float tol{1.25F}; ///< Pulse broadening tolerance factor (e.g. 1.15 to 1.25,
                      ///< must be > 1.0)
    /// Use the DDplan-style piecewise-uniform grid
    /// (DDMTPlan::generate_levin_dm_grid_piecewise()) instead of the
    /// continuously varying Levin grid: typically 1.2-1.4x the trials, and
    /// DDMTFFT runs one NUFFT per segment instead of brute force.
    bool piecewise_uniform{false};
};

/**
 * @brief Direct Dispersion Measure Transform (DDMT) execution plan.
 *
 * Precomputes per-channel delay tables, fractional delays, and channel kill
 * masks for brute-force delay-and-sum dedispersion on float or packed-integer
 * filterbanks. f_min and f_max are the band edges; channel c is centred at
 * f_min + (c + 1/2) df with df = (f_max - f_min) / nchans, and each channel
 * is sampled at its centre frequency. Output times refer to f_ref
 * (get_f_ref(), get_time_offset()): by default the bottom band edge f_min,
 * as for FDMT and CohFDMT, or the top band edge f_max.
 */
class DDMTPlan {
public:
    /**
     * @brief Constructs a DDMT plan with a linear DM trial grid.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tsamp Sampling interval in seconds.
     * @param dm_max Maximum trial DM in pc/cm^3.
     * @param dm_step Linear spacing between DM trials in pc/cm^3.
     * @param dm_min Minimum trial DM in pc/cm^3 (default: 0).
     * @param nbits Precision per sample: 32 (float), or 1, 2, 4, 8, 16 (packed
     * integers).
     * @param kill_mask Optional per-channel mask (size nchans). 0 drops the
     * channel; any nonzero value is kept and stored as 1.
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min, the bottom band edge). Must be either f_min or f_max (the top
     * band edge). The engines are agnostic: only the delay table and
     * get_time_offset() change.
     */
    DDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             float tsamp,
             float dm_max,
             float dm_step,
             float dm_min                       = 0.0F,
             SizeType nbits                     = 32,
             std::span<const uint8_t> kill_mask = {},
             std::optional<float> f_ref         = std::nullopt);

    /**
     * @brief Constructs a DDMT plan with an explicit list of DM trials.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tsamp Sampling interval in seconds.
     * @param dm_arr Explicit span of DM trials in pc/cm^3.
     * @param nbits Precision per sample (default: 32).
     * @param kill_mask Optional per-channel mask.
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min), as for the first constructor.
     */
    DDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             float tsamp,
             std::span<const float> dm_arr,
             SizeType nbits                     = 32,
             std::span<const uint8_t> kill_mask = {},
             std::optional<float> f_ref         = std::nullopt);

    /**
     * @brief Constructs a DDMT plan with an optimal Lina Levin DM grid.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of channels.
     * @param tsamp Sampling interval in seconds.
     * @param levin LevinConfig specifying dm_start, dm_end, pulse_width, and
     * tol.
     * @param nbits Precision per sample (default: 32).
     * @param kill_mask Optional per-channel mask.
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min), as for the first constructor.
     */
    DDMTPlan(float f_min,
             float f_max,
             SizeType nchans,
             float tsamp,
             const LevinConfig& levin,
             SizeType nbits                     = 32,
             std::span<const uint8_t> kill_mask = {},
             std::optional<float> f_ref         = std::nullopt);

    // --- Rule of five: PIMPL ---
    ~DDMTPlan();
    DDMTPlan(DDMTPlan&&) noexcept;
    DDMTPlan& operator=(DDMTPlan&&) noexcept;
    DDMTPlan(const DDMTPlan& /*other*/);
    DDMTPlan& operator=(const DDMTPlan& /*other*/);

    // --- Getters ---
    /// @brief Minimum frequency in MHz
    [[nodiscard]] float get_f_min() const noexcept;
    /// @brief Maximum frequency in MHz
    [[nodiscard]] float get_f_max() const noexcept;
    /// @brief Reference frequency of output times in MHz: the constructor's
    /// f_ref, by default the bottom band edge f_min (as for FDMT), or f_max.
    /// Every channel is sampled at its own centre frequency
    /// f_min + (c + 1/2) df.
    [[nodiscard]] float get_f_ref() const noexcept;
    /// @brief Input-sample offset of the output times: output sample k (from
    /// the start of the stream) is the sum for a signal arriving at
    /// get_f_ref() at input sample k + get_time_offset(). It is how far the
    /// earliest channel centre arrives ahead of f_ref over the DM trials,
    /// rounded up: 0 when f_ref == f_max (independent of the kill mask).
    /// DDMT, SDMT and DDMTFFT share it.
    [[nodiscard]] SizeType get_time_offset() const noexcept;
    /// @brief Largest integer sample delay across all (DM trial, channel) pairs
    /// (independent of the kill mask).
    [[nodiscard]] SizeType get_max_delay() const noexcept;
    /// @brief Integer sample delay of (trial @p idm, channel @p chan):
    /// time_offset + nearbyint(dm_arr[idm] * rate[chan]).
    /// @throws std::out_of_range if idm >= ndm or chan >= nchans.
    [[nodiscard]] SizeType delay(SizeType idm, SizeType chan) const;
    /// @brief Fills row-major int32 delays for trials [idm0, idm0 + ndm) and
    /// channels [c0, c0 + nc) into @p out (size >= ndm * nc).
    void fill_delays(SizeType idm0,
                     SizeType ndm,
                     SizeType c0,
                     SizeType nc,
                     std::span<int32_t> out) const;
    /// @brief Fills row-major int32 delays for the indexed trials and channels
    /// into @p out (size >= dm_indices.size() * chans.size()).
    void fill_delays_indexed(std::span<const SizeType> dm_indices,
                             std::span<const int> chans,
                             std::span<int32_t> out) const;
    /// @brief Materializes the full row-major (ndm x nchans) delay table on
    /// demand. Engines do not allocate this table; call only if you need the
    /// full matrix explicitly.
    [[nodiscard]] std::vector<SizeType> compute_delay_table() const;
    /// @brief Number of frequency channels
    [[nodiscard]] SizeType get_nchans() const noexcept;
    /// @brief Time sample interval in seconds
    [[nodiscard]] float get_tsamp() const noexcept;
    /// @brief DM array in pc/cm^3
    [[nodiscard]] std::vector<float> get_dm_arr() const;
    /// @brief Read-only reference to precomputed delay tables and masks
    [[nodiscard]] const DDMTPlanContainer& get_container() const noexcept;
    /// @brief DM grid in pc/cm^3
    [[nodiscard]] std::vector<float> get_dm_grid() const;
    /// @brief Per-channel delay rate d(delay)/d(DM) (size nchans) in bins /
    /// (pc cm^-3): K (f_c^-2 - f_ref^-2) / tsamp, negative for channels
    /// above f_ref.
    [[nodiscard]] std::vector<float> get_fractional_delay_table() const;
    /// @brief Bit precision per input sample (32 => float, 1/2/4/8/16 => packed
    /// integer)
    [[nodiscard]] SizeType get_nbits() const noexcept;
    /// @brief Channel kill mask (1 = keep, 0 = masked out); size == nchans.
    /// Nonzero input values are stored as 1.
    [[nodiscard]] std::vector<uint8_t> get_kill_mask() const;
    /// @brief Human-readable summary: band, channels, DM trials and range,
    /// maximum delay, input width and masked channels.
    [[nodiscard]] std::string summary() const;

    /**
     * @brief Replaces the channel kill mask without recomputing the delay
     * table. Any nonzero entry is stored as 1.
     * @param kill_mask New per-channel mask (size must equal nchans).
     * @throws std::invalid_argument if the plan is sealed, or if
     * kill_mask.size() != nchans.
     */
    void set_kill_mask(std::span<const uint8_t> kill_mask);

    /**
     * @brief Freeze the kill mask. DDMT, SDMT and DDMTFFT call this on the
     * copy they own, after reading the mask into their execution tables.
     * The caller's own plan object is a different instance and stays mutable.
     */
    void seal() noexcept;

    /// @brief Theoretical noise variance for a DM trial (shared by all trials)
    [[nodiscard]] float get_effective_variance() const noexcept;
    /// @brief Theoretical noise standard deviation for a DM trial
    [[nodiscard]] float get_effective_sigma() const noexcept;
    /// @brief Theoretical noise variance grid, one value per DM trial
    [[nodiscard]] std::vector<float> get_effective_variance_grid() const;
    /// @brief Theoretical noise standard deviation grid, one value per DM trial
    [[nodiscard]] std::vector<float> get_effective_sigma_grid() const;

    /**
     * @brief Generates an optimal DM trial grid using Lina Levin's tolerance
     * rule.
     *
     * @param dm_start Lowest trial DM in pc/cm^3.
     * @param dm_end Highest search DM in pc/cm^3.
     * @param tsamp Sampling interval in seconds.
     * @param pulse_width Intrinsic pulse width in seconds.
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tol Broadening tolerance factor (> 1.0).
     * @return Sorted vector of trial DMs in pc/cm^3.
     */
    [[nodiscard]] static std::vector<float>
    generate_levin_dm_grid(float dm_start,
                           float dm_end,
                           float tsamp,
                           float pulse_width,
                           float f_min,
                           float f_max,
                           SizeType nchans,
                           float tol);

    /**
     * @brief DDplan-style piecewise-uniform variant of
     * generate_levin_dm_grid(): uniformly spaced segments, split where the
     * Levin step doubles, each at the smallest Levin step inside it (never
     * coarser than Levin, so at least its sensitivity; typically 1.2-1.4x
     * its trials) and at least @p min_run trials long. The grid to use for
     * DDMTFFT on a non-linear DM range: DDMTFFT detects the segments and
     * runs one NUFFT per segment.
     */
    [[nodiscard]] static std::vector<float>
    generate_levin_dm_grid_piecewise(float dm_start,
                                     float dm_end,
                                     float tsamp,
                                     float pulse_width,
                                     float f_min,
                                     float f_max,
                                     SizeType nchans,
                                     float tol,
                                     SizeType min_run = 32);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::plans
