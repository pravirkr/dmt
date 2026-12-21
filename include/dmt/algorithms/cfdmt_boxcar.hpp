#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/boxcar_plans.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

namespace dmt {

/// Settings of a CohFDMTBoxcar search: the CohFDMT transform and its boxcar
/// search. An aggregate, e.g. `CohFDMTBoxcarConfig{.cfdmt = c, .boxcar =
/// {.max_boxcar = 256}}`.
struct CohFDMTBoxcarConfig {
    /// The transform. normalize must be true: the noise tables describe the
    /// normalised output.
    CohFDMTConfig cfdmt{};
    /// The search. Float rows only (input_nbits 32, input_mean 0), boxcar
    /// widths only (no use_trapezoid). noise_sigma scales every row's sigma
    /// and per_call_masks reserves the per-block tables at construction, as
    /// in FDMTBoxcar.
    BoxcarConfig boxcar{};
};

/**
 * @brief Memory of a CohFDMTBoxcar (CohFDMTBoxcar::estimate_memory(),
 * get_memory_usage()), in bytes.
 */
struct CohFDMTBoxcarMemoryUsage {
    /// The transform: CohFDMT's engine without a result (output 0).
    plans::CohFDMTMemoryUsage transform{};
    /// The boxcar scorer of one coarse trial's fine rows.
    algorithms::FDMTBoxcarMemoryUsage search{};
    /// Per-block noise tables, counted from construction: the three table
    /// sets kept in host memory with their masks and, until a block first
    /// needs them, the scorer's share (on a GPU, device copies).
    SizeType tables{0};
    /// The block's candidate store (host memory): the block cap
    /// (max_candidates, or max_candidates_per_plane if nonzero), or twice
    /// that under kKeepBrightest.
    SizeType candidates{0};
    /// Of total(), the bytes in host memory on a GPU backend (the scorer's
    /// host share, the kept table sets and the candidate store); 0 on the
    /// CPU.
    SizeType host{0};

    /// Everything the instance holds: transform.total(), search.total(),
    /// tables and candidates (not the transform's output, pinned or
    /// unallocated host_staging). On a GPU backend, a first host-memory call
    /// allocates transform.host_staging (device copy of the input block,
    /// outside max_memory_bytes), which then moves into transform.workspace,
    /// total() and budgeted(); device-only callers never allocate it.
    [[nodiscard]] SizeType total() const noexcept {
        return transform.total() + search.total() + tables + candidates;
    }
    /// The part of total() that CohFDMTConfig::max_memory_bytes bounds at
    /// construction: device memory on a GPU (excluding transform.host_staging
    /// until a host-memory call runs), everything on the CPU.
    [[nodiscard]] SizeType budgeted() const noexcept { return total() - host; }

    bool operator==(const CohFDMTBoxcarMemoryUsage&) const = default;
};

/**
 * @brief Plan and memory estimate chosen by CohFDMTBoxcar::estimate_plan()
 * without allocating any engine buffers.
 */
struct CohFDMTBoxcarPlan {
    /// The resolved plan (including the search lead-in and budget-fitted block
    /// length), identical to CohFDMTBoxcar::get_plan().
    plans::CohFDMTPlan plan;
    /// Exact construction-time memory usage, identical to
    /// CohFDMTBoxcar::estimate_memory().
    CohFDMTBoxcarMemoryUsage memory;
};

} // namespace dmt

namespace dmt::algorithms {

/**
 * @brief Coherent dedispersion and boxcar search of baseband blocks:
 * CohFDMT's transform with FDMTBoxcar's scorer, returning candidates
 * instead of the DM-time plane.
 *
 * Each coarse trial's fine FDMT rows are searched as they are made, so the
 * whole plane is never stored. The search keeps no state between blocks:
 * every block also returns the previous block's last get_lead_in_nsamps() =
 * max_boxcar - 1 output samples (its lead-in), so every width is searched
 * at every sample of the block's core, and candidates whose window ends in
 * the lead-in are left to the previous block. The first block of a stream
 * keeps its lead-in. The plan (get_plan()) includes the lead-in: its
 * get_output_nsamps() is the core (get_stride_nsamps() / n_p) plus the
 * lead-in, and the automatic block adds FFT blocks for it while keeping
 * the stride of a CohFDMT plan of the same config.
 *
 * **Stream.** The caller reads blocks as for CohFDMT (get_block_nsamps()
 * raw samples per subband, advancing by get_stride_nsamps()). The facade
 * counts them: block b's output sample 0 is stream sample b * core, and a
 * candidate's peak_sample (the window's trailing end) is at time
 * get_plan().get_output_time_offset() + peak_sample * tsamp after the
 * stream's first raw sample, at get_plan().get_f_ref().
 * reset_history() starts a new stream.
 *
 * **Block starts.** A block's data end at the next block's first searched
 * sample (its input_sample_begin). In the contiguous peak modes a run above
 * threshold that crosses that sample is closed there by the earlier block
 * and reported with the peak of that part; the later block reports the run
 * as well when the peak of the part it sees is at or after that sample.
 * Such a pulse appears in both blocks, at the same DM row and width;
 * cluster candidates in time across blocks to merge them.
 *
 * **Candidates.** dm_idx = k * ndm_fine + r for coarse trial k and fine
 * row r, dm the row's get_dm_grid_final() entry
 * (get_plan().get_dm(k, r) in double). Neighbouring coarse windows overlap;
 * get_plan().get_row_owned() flags the row that owns each DM. Candidate caps
 * (max_candidates, max_candidates_per_plane and max_cands_per_dm) apply per
 * execute() block (so longer blocks hold proportionally fewer candidates per
 * second at the same cap). Each block keeps at most max_candidates (or
 * max_candidates_per_plane if nonzero), the first in trial order (kDropNew)
 * or the brightest of those the trials kept (kKeepBrightest /
 * kKeepBrightestByWidth). On blocks after block 0, lead-in candidates
 * (peak_sample in the repeated lead-in) are filtered out inside the scorer
 * before per-DM and block quotas and detection counts run, and open excursions
 * at the end of each block are flushed into the same per-trial quota.
 *
 * **Masks & finite-block normalisation.** Each block may take a CohFDMTMask
 * (channels and notches, as CohFDMT::execute()). Thresholds and S/N use
 * get_effective_variance_grid() of the block's live channels: kept by the
 * constructor kill mask and the call's mask, not auto-killed by
 * `min_notch_bw_frac`, and not dead in the data (get_block_stats().live). When
 * `normalize` is enabled, each block subtracts its per-channel mean over the
 * `N` output samples of the block, reducing white-noise boxcar variance by the
 * exact factor `(1 - w / N)`; CohFDMTBoxcar applies this correction to its
 * noise tables and rejects `max_boxcar >= N` (note that a real pulse of width
 * `w` still loses a fraction `w / N` of its amplitude to block-mean
 * subtraction, so keep `max_boxcar / N <= 0.1`). A block whose live channels
 * differ from the constructor's gets its own tables
 * (the last three sets are kept), computed when first seen; the notch is
 * not in the tables. Without per_call_masks, the first such block also
 * sets up the per-block tables. A new mask refills the fine FDMT tree's
 * length histogram once across all widths (a few milliseconds on large plans).
 * On the CPU the Kadane screen keeps the constructor's gate under a
 * block's own tables, so a block whose mask changes the noise a lot is
 * screened more slowly (same candidates).
 *
 * **Noise.** The block's channel normalisation removes each channel's block
 * mean over `N = get_plan().get_msamp()` samples, which scales the noise
 * variance of a `w`-sample sum by `(1 - w / N)`; the boxcar noise tables apply
 * this finite-block factor directly. For a pulse of width `w`, subtracting the
 * block mean also removes a fraction `w / N` of the pulse's window sum
 * (self-subtraction) and shifts the row baseline by `-sum / N`, so wide
 * boxcars on short blocks lose `~w / N` of S/N (with debug logging on, a
 * message is logged when `max_boxcar / N > 0.1`).
 *
 * **Threads and streams.** Not thread-safe: an instance tracks stream position
 * and owns its working buffers, so concurrent calls on the same instance are
 * not supported (use one instance per thread or stream, as for FDMTBoxcar).
 *
 * CPU and GPU backends. Input in host memory, or in device memory on a
 * GPU backend; candidates are in host memory.
 */
class CohFDMTBoxcar {
public:
    /**
     * @brief Builds the plan (with its lead-in), the transform and the
     * search.
     * @param kill_mask empty, or one entry per channel (0 = killed).
     * @throws std::invalid_argument for an invalid or unsupported config.
     * @throws MemoryBudgetError (derives from std::invalid_argument) when
     * memory (get_memory_usage().budgeted()) exceeds a nonzero
     * config.cfdmt.max_memory_bytes.
     */
    explicit CohFDMTBoxcar(const CohFDMTBoxcarConfig& config,
                           Exec exec                          = {},
                           std::span<const uint8_t> kill_mask = {});
    ~CohFDMTBoxcar();
    CohFDMTBoxcar(CohFDMTBoxcar&&) noexcept;
    CohFDMTBoxcar& operator=(CohFDMTBoxcar&&) noexcept;
    CohFDMTBoxcar(const CohFDMTBoxcar&)            = delete;
    CohFDMTBoxcar& operator=(const CohFDMTBoxcar&) = delete;

    /**
     * @brief Searches the stream's next block (one group, or one span per
     * subband group as CohFDMT::execute()).
     * @return The block's candidates, valid until the next call.
     * input_sample_begin and input_nsamps give the stream samples it
     * searched for (its core; block 0 also its lead-in).
     */
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(std::span<const DataType> data_in);
    /// @brief execute() with a per-call mask (see the class notes).
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView execute(std::span<const DataType> data_in,
                                              const CohFDMTMask& mask);
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(std::span<const std::span<const DataType>> groups);
    /// @brief Groups with a per-call mask.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(std::span<const std::span<const DataType>> groups,
            const CohFDMTMask& mask);

    /**
     * @brief Device-memory execute() (GPU backends): the block is read and
     * searched on @p stream and the call returns when it is searched, with
     * host candidates as execute().
     */
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(DeviceSpan<const DataType> d_data_in, Stream stream = {});
    /// @brief Device-memory execute() with a per-call mask (host spans).
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(DeviceSpan<const DataType> d_data_in,
            const CohFDMTMask& mask,
            Stream stream = {});
    /// @brief Device-memory execute() with one span per subband group.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(std::span<const DeviceSpan<const DataType>> d_groups,
            Stream stream = {});
    /// @brief Device groups with a per-call mask (host spans).
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute(std::span<const DeviceSpan<const DataType>> d_groups,
            const CohFDMTMask& mask,
            Stream stream = {});

    /**
     * @brief Searches the stream's last block, of which only the first
     * @p n_valid raw samples per subband are data (as
     * CohFDMT::execute_tail(): in [1, block_nsamps + largest subband read
     * offset]). Only the outputs those samples make are searched, and the
     * stream ends: the next execute() or execute_tail() throws
     * std::logic_error until reset_history(). The block's channel
     * normalisation uses its valid samples, so the wide-width deficit
     * (class notes) is about w / (valid samples per channel).
     * @return The block's candidates; input_nsamps may be short, or 0 when
     * the data end within the lead-in.
     */
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const DataType> data_in, SizeType n_valid);
    /// @brief execute_tail() with a per-call mask.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const DataType> data_in,
                 SizeType n_valid,
                 const CohFDMTMask& mask);
    /// @brief execute_tail() with one span per subband group.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const std::span<const DataType>> groups,
                 SizeType n_valid);
    /// @brief Groups with a per-call mask.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const std::span<const DataType>> groups,
                 SizeType n_valid,
                 const CohFDMTMask& mask);
    /// @brief Device-memory execute_tail() (GPU backends).
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(DeviceSpan<const DataType> d_data_in,
                 SizeType n_valid,
                 Stream stream = {});
    /// @brief Device-memory execute_tail() with a per-call mask.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(DeviceSpan<const DataType> d_data_in,
                 SizeType n_valid,
                 const CohFDMTMask& mask,
                 Stream stream = {});
    /// @brief Device-memory execute_tail() with one span per subband group.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                 SizeType n_valid,
                 Stream stream = {});
    /// @brief Device groups with a per-call mask.
    template <BasebandDataType DataType>
    [[nodiscard]] CandidateResultView
    execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                 SizeType n_valid,
                 const CohFDMTMask& mask,
                 Stream stream = {});

    /// @brief Starts a new stream: the next block is block 0.
    void reset_history() noexcept;
    /// @brief Stream output samples searched so far (0 after
    /// reset_history()).
    [[nodiscard]] uint64_t get_searched_nsamps() const noexcept;
    /// @brief Stream output samples whose candidates are complete (equals
    /// get_searched_nsamps(), as blocks are stateless).
    [[nodiscard]] uint64_t get_candidate_frontier() const noexcept;

    /// @brief The plan, with the lead-in (see the class notes).
    [[nodiscard]] const plans::CohFDMTPlan& get_plan() const noexcept;
    [[nodiscard]] const CohFDMTBoxcarConfig& get_config() const noexcept;
    /// @brief The fine rows' search plane (one table set for every trial).
    [[nodiscard]] std::span<const plans::BoxcarPlanePlan>
    get_search_plans() const noexcept;
    /// @brief Output samples each block repeats from the previous one
    /// (max_boxcar - 1).
    [[nodiscard]] SizeType get_lead_in_nsamps() const noexcept;
    /// @brief Raw samples per subband per block.
    [[nodiscard]] SizeType get_block_nsamps() const noexcept;
    /// @brief Raw samples per subband between blocks.
    [[nodiscard]] SizeType get_stride_nsamps() const noexcept;
    /// @brief Input bytes of group @p igroup per block.
    [[nodiscard]] SizeType get_input_size(SizeType igroup = 0) const;
    /// @brief Statistics of the last block (see CohFDMT::get_block_stats()).
    [[nodiscard]] CohFDMTBlockStats get_block_stats() const;
    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] int nthreads() const noexcept;
    /// @brief GPU device id (-1 on the CPU backend).
    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] std::string summary() const;
    /// @brief Memory the instance holds (see CohFDMTBoxcarMemoryUsage).
    [[nodiscard]] CohFDMTBoxcarMemoryUsage get_memory_usage() const noexcept;

    /**
     * @brief Memory an instance built with these arguments would hold at
     * construction, computed without allocating it: equal to its
     * get_memory_usage() before any host-memory call on a GPU backend (where
     * host-memory calls lazily allocate transform.host_staging outside
     * max_memory_bytes). A GPU backend needs the device but allocates no
     * device buffers.
     * @throws std::invalid_argument or MemoryBudgetError as the constructor
     * would.
     */
    [[nodiscard]] static CohFDMTBoxcarMemoryUsage
    estimate_memory(const CohFDMTBoxcarConfig& config,
                    Exec exec                          = {},
                    std::span<const uint8_t> kill_mask = {});

    /**
     * @brief Plan and memory estimate a CohFDMTBoxcar built with these
     * arguments would choose, computed without allocating any engine buffers.
     *
     * Lets callers inspect the budget-fitted block length, stride, read
     * offsets and memory usage before sizing their own buffers or constructing
     * the engine. A GPU backend needs the device but allocates no device
     * buffers.
     * @throws std::invalid_argument or MemoryBudgetError as the constructor
     * would.
     */
    [[nodiscard]] static CohFDMTBoxcarPlan
    estimate_plan(const CohFDMTBoxcarConfig& config,
                  Exec exec                          = {},
                  std::span<const uint8_t> kill_mask = {});

    /**
     * @brief Memory of the smallest configuration that builds for these
     * arguments (ignoring config.cfdmt.max_memory_bytes, honoring
     * config.cfdmt.block_nsamps and config.cfdmt.min_useful_fraction): any
     * positive max_memory_bytes >= budgeted() succeeds on this backend.
     * @throws std::invalid_argument as the constructor would (except budget).
     */
    [[nodiscard]] static CohFDMTBoxcarMemoryUsage
    estimate_minimum_memory(const CohFDMTBoxcarConfig& config,
                            Exec exec                          = {},
                            std::span<const uint8_t> kill_mask = {});

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
