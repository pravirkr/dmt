#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "dmt/common/backend.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

/**
 * @file ddmt.hpp
 * @brief Direct Dispersion Measure Transform (DDMT) brute-force delay-and-sum
 * dedispersion.
 */

namespace dmt::algorithms {

/// Default memory budget for DDMT and SDMT (10 GiB; 0 = unlimited), matching
/// kFDMTDefaultMaxMemory across all budgeted engines.
inline constexpr SizeType kDDMTDefaultMaxMemory = SizeType{10} << 30;

/**
 * @brief Memory a DDMT or SDMT instance holds, in bytes: host memory on the
 * CPU backend, device memory on a GPU backend (`pinned` apart). Plan tables
 * and history are made at construction; on a GPU the staging of
 * host-memory and time-major calls is made by the first such call and
 * kept. Not counted: the caller's input and output and per-call
 * temporaries (on the CPU, the transposed copy of a time-major block;
 * per-thread scratch windows are counted in `plan`).
 */
struct DDMTMemoryUsage {
    SizeType plan{0};    ///< Delay tables and (SDMT) shared-sum programs
    SizeType history{0}; ///< Streaming history
    SizeType staging{0}; ///< GPU: device buffers of the calls made (host-call
                         ///< input/output double buffers, time-major transpose)
    SizeType pinned{0};  ///< GPU: pinned host buffers of host-memory calls
                         ///< (host memory, not in total())

    /// Total held where the instance runs (excludes `pinned`).
    [[nodiscard]] constexpr SizeType total() const noexcept {
        return plan + history + staging;
    }
};

/**
 * @brief What a DDMT (or SDMT) making calls of a given length would hold,
 * without allocating it (DDMT::estimate_memory(), SDMT::estimate_memory()).
 */
struct DDMTMemoryEstimate {
    /// get_memory_usage() after construction, and after any calls on the
    /// CPU or with device memory in channel-major order on a GPU (staging
    /// and pinned 0).
    DDMTMemoryUsage usage{};
    /// GPU: staging and pinned bytes that host-memory execute() calls of
    /// that length add (0 on the CPU).
    SizeType host_staging{0};
    SizeType host_pinned{0};
    /// GPU, packed plans: the same for host-memory execute_time_major().
    SizeType time_major_staging{0};
    SizeType time_major_pinned{0};
    /// GPU, packed plans: staging that device-memory execute_time_major()
    /// calls of that length add.
    SizeType device_time_major_staging{0};
    /// Persistent per-beam state bytes for BeamState (create_beam_state()).
    SizeType beam_state_bytes{0};
    /// GPU: device bytes lazily allocated on first host/pinned BeamState swap
    /// (2 * beam_state_bytes); 0 on CPU or when only kDevice states are used.
    SizeType beam_swap_slots_bytes{0};
    /// Selected compute path (same string as DDMT::selected_path()).
    std::string selected_path;
};

/**
 * @brief Direct Dispersion Measure Transform (DDMT).
 *
 * Implements classical brute-force delay-and-sum incoherent dedispersion:
 * @f[
 * D[\text{DM}, t] = \sum_{\nu} I[\nu, t + \Delta t(\nu, \text{DM})]
 * @f]
 * Supports 32-bit float waterfalls as well as packed low-bit integers (1, 2, 4,
 * 8, 16 bits), per-channel kill masks for RFI mitigation, multi-beam batching,
 * and overlap-save streaming.
 *
 * Time reference: output sample k (counted from the start of the stream) is
 * the sum for a signal arriving at plan.get_f_ref() at input sample k +
 * plan.get_time_offset(); each channel is sampled at its own centre
 * frequency. f_ref defaults to the bottom band edge f_min (real-time
 * triggering, FDMT's reference); pass f_max (the top band edge) for offline
 * series whose sample 0 is the file's first sample (time_offset 0). Channels
 * are ascending in frequency (row 0 = f_min).
 *
 * Every trial sums every active channel directly: the cost is
 * nchans x ndm additions per output sample on every backend. SDMT computes
 * the same sums with fewer additions via shared partial sums on both CPU and
 * GPU backends.
 *
 * Runs on the backend chosen by the `Exec` constructor argument. Host memory
 * (`std::span`) works on every backend; a GPU backend streams it through
 * pipelined H2D/kernel/D2H transfers and blocks until the result is on the
 * host. Device memory (`DeviceSpan`) works on GPU backends only (the CPU
 * backend throws std::invalid_argument), as one asynchronous launch on the
 * given Stream.
 */
class DDMT {
public:
    /**
     * @brief Constructs a DDMT engine with a linear DM grid.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tsamp Sampling interval in seconds.
     * @param dm_max Maximum trial DM in pc/cm^3.
     * @param dm_step Linear spacing between DM trials in pc/cm^3.
     * @param dm_min Minimum trial DM in pc/cm^3 (default: 0).
     * @param exec Backend and its resources (default: CPU, 1 thread), e.g.
     * `Exec::cpu(8)` or `Exec::cuda(0)`.
     * @param nbits Input precision: 32 (float), or 1, 2, 4, 8, 16 (packed
     * integer).
     * @param kill_mask Optional per-channel mask (size nchans, 1=keep,
     * 0=exclude from sum).
     * @param nbeams Number of independent beams batched through one instance
     * (default: 1).
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min); see plans::DDMTPlan. The same for every constructor.
     */
    DDMT(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         float dm_max,
         float dm_step,
         float dm_min                       = 0.0F,
         Exec exec                          = {},
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         SizeType nbeams                    = 1,
         std::optional<float> f_ref         = std::nullopt,
         SizeType max_memory_bytes          = kDDMTDefaultMaxMemory);

    /**
     * @brief Constructs a DDMT engine with an explicit DM trial array.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tsamp Sampling interval in seconds.
     * @param dm_arr Explicit span of trial DMs in pc/cm^3.
     * @param exec Backend and its resources (default: CPU, 1 thread).
     * @param nbits Input precision (default: 32).
     * @param kill_mask Optional per-channel mask.
     * @param nbeams Number of batched beams (default: 1).
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min), as for the first constructor.
     */
    DDMT(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         std::span<const float> dm_arr,
         Exec exec                          = {},
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         SizeType nbeams                    = 1,
         std::optional<float> f_ref         = std::nullopt,
         SizeType max_memory_bytes          = kDDMTDefaultMaxMemory);

    /**
     * @brief Constructs a DDMT engine with an optimal Lina Levin DM grid.
     *
     * @param f_min Bottom edge frequency in MHz.
     * @param f_max Top edge frequency in MHz.
     * @param nchans Number of frequency channels.
     * @param tsamp Sampling interval in seconds.
     * @param levin LevinConfig specifying dm_start, dm_end, pulse_width, and
     * tol.
     * @param exec Backend and its resources (default: CPU, 1 thread).
     * @param nbits Input bit precision.
     * @param kill_mask Optional per-channel mask.
     * @param nbeams Number of batched beams.
     * @param f_ref Reference frequency of output times in MHz (default:
     * f_min), as for the first constructor.
     */
    DDMT(float f_min,
         float f_max,
         SizeType nchans,
         float tsamp,
         const plans::LevinConfig& levin,
         Exec exec                          = {},
         SizeType nbits                     = 32,
         std::span<const uint8_t> kill_mask = {},
         SizeType nbeams                    = 1,
         std::optional<float> f_ref         = std::nullopt,
         SizeType max_memory_bytes          = kDDMTDefaultMaxMemory);

    /**
     * @brief Constructs a DDMT engine directly from a pre-configured
     * DDMTPlan.
     * @param plan Pre-initialized DDMT plan.
     * @param exec Backend and its resources (default: CPU, 1 thread).
     * @param nbeams Number of batched beams.
     */
    explicit DDMT(const plans::DDMTPlan& plan,
                  Exec exec                 = {},
                  SizeType nbeams           = 1,
                  SizeType max_memory_bytes = kDDMTDefaultMaxMemory);

    /**
     * @brief Memory a DDMT built from @p plan with these arguments holds,
     * with set_gulp_size(@p gulp_size), when making calls of @p nsamps
     * input samples, computed without allocating it.
     *
     * Exact: get_memory_usage() of such an instance equals `usage` plus the
     * staging and pinned fields of the kind of call made (calls of one
     * kind; the host paths share their input and output buffers). It does
     * not depend on how warm the stream is. On the CPU it does not depend
     * on @p nsamps either. A GPU backend reads the device's limits but
     * allocates nothing. Throws MemoryBudgetError when @p max_memory_bytes
     * is positive and exceeded.
     */
    [[nodiscard]] static DDMTMemoryEstimate
    estimate_memory(const plans::DDMTPlan& plan,
                    SizeType nsamps,
                    Exec exec                 = {},
                    SizeType nbeams           = 1,
                    SizeType gulp_size        = 0,
                    SizeType max_memory_bytes = kDDMTDefaultMaxMemory);

    /**
     * @brief Memory of the smallest DDMT configuration that builds for these
     * arguments (`usage.total()` is the minimum `max_memory_bytes` that
     * succeeds; one byte less throws MemoryBudgetError).
     */
    [[nodiscard]] static DDMTMemoryEstimate
    estimate_minimum_memory(const plans::DDMTPlan& plan,
                            SizeType nsamps,
                            Exec exec       = {},
                            SizeType nbeams = 1);

    virtual ~DDMT();
    DDMT(DDMT&&) noexcept;
    DDMT& operator=(DDMT&&) noexcept;
    DDMT(const DDMT&)            = delete;
    DDMT& operator=(const DDMT&) = delete;

    /// @brief Read-only reference to underlying DDMT execution plan
    [[nodiscard]] const plans::DDMTPlan& get_plan() const noexcept;
    /// @brief Largest integer sample delay of the plan (streaming warm-up
    /// length)
    [[nodiscard]] SizeType get_max_delay() const noexcept;
    /// @brief Trial DM grid in pc/cm^3 (same as get_plan().get_dm_arr()).
    [[nodiscard]] std::vector<float> get_dm_grid_final() const;
    /// @brief Memory budget in bytes (0 = unlimited).
    [[nodiscard]] SizeType get_max_memory_bytes() const noexcept;
    /// @brief Execution path chosen for this instance (e.g. "direct",
    /// "tiled_bitslice", "tiled_wide", "tiled_narrow", "shared_sums").
    [[nodiscard]] std::string selected_path() const;
    /// @brief Number of beams batched per execute() call
    [[nodiscard]] SizeType get_nbeams() const noexcept;
    /// @brief Backend this instance runs on.
    [[nodiscard]] Backend backend() const noexcept;
    /// @brief OpenMP threads on the CPU; 1 on a GPU backend.
    [[nodiscard]] int nthreads() const noexcept;
    /// @brief Device ordinal used (GPU backend); -1 on the CPU backend.
    [[nodiscard]] int device() const noexcept;
    /// @brief Memory held now (see DDMTMemoryUsage, estimate_memory()).
    [[nodiscard]] DDMTMemoryUsage get_memory_usage() const noexcept;
    /// @brief Human-readable summary: the plan (see DDMTPlan::summary()),
    /// then the engine (DDMT or SDMT, backend, threads or device, beams) and
    /// its memory breakdown.
    [[nodiscard]] std::string summary() const;

    /**
     * @brief Dedisperses a beam-major float32 waterfall (nbeams, nchans,
     * nsamps).
     *
     * Requires get_plan().get_nbits() == 32.
     *
     * @param waterfall Input waterfall buffer.
     * @param dmt Output DM-time buffer: shape (nbeams, ndm,
     * get_output_nsamps(nsamps)).
     */
    void execute(std::span<const float> waterfall, std::span<float> dmt);

    /**
     * @brief Dedisperses a float32 waterfall resident in device memory (GPU
     * backends), as one launch on @p stream with no internal chunking.
     *
     * The stream history is kept on the device, so the call is fully
     * asynchronous with respect to the host; calls made on different streams
     * are ordered after each other on the device automatically.
     */
    void execute(DeviceSpan<const float> d_waterfall,
                 DeviceSpan<float> d_dmt,
                 Stream stream = {});

    /**
     * @brief Dedisperses a beam-major packed-integer waterfall (nbeams, nchans,
     * nsamps).
     *
     * Each channel row is packed at get_plan().get_nbits() bits per sample,
     * LSB-first. Summation accumulates in 32-bit integer arithmetic without
     * float conversions.
     *
     * @param waterfall_packed Input packed bytes.
     * @param nsamps Explicit time sample count per channel.
     * @param dmt Output int32 DM-time buffer: shape (nbeams, ndm,
     * get_output_nsamps(nsamps)).
     */
    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<int32_t> dmt);

    /// @brief Packed-integer analogue of the device-memory execute().
    void execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                 SizeType nsamps,
                 DeviceSpan<int32_t> d_dmt,
                 Stream stream = {});

    /**
     * @brief Dedisperses a time-major packed filterbank of shape (nbeams,
     * nsamps, nchans).
     *
     * Matches standard SIGPROC `.fil` disk format and telescope streaming DAQ
     * buffers. The block is transposed to channel-major form and then
     * streamed exactly like the channel-major packed execute(): it shares the
     * same cross-call history (get_output_nsamps() applies, and the two
     * overloads may be mixed within one stream). On a GPU backend the host
     * overload streams the input through the device in chunks (see
     * set_gulp_size()) and the transpose runs on the device.
     *
     * @param filterbank_packed Input packed bytes in time-major order.
     * @param nsamps Sample count in time dimension.
     * @param dmt Output int32 DM-time buffer: shape (nbeams, ndm,
     * get_output_nsamps(nsamps)).
     */
    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<int32_t> dmt);

    /// @brief Device-memory analogue of execute_time_major() (GPU backends).
    void execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                            SizeType nsamps,
                            DeviceSpan<int32_t> d_dmt,
                            Stream stream = {});

    /**
     * @brief Computes output sample count for an incoming chunk of
     * input_nsamps.
     *
     * On cold start: returns input_nsamps - max_delay, with max_delay the
     * largest delay_table entry (get_time_offset() minus the smallest lag).
     * Once stream is warm: returns input_nsamps.
     *
     * @param input_nsamps Incoming chunk size in samples.
     * @return Number of valid output time samples produced.
     */
    [[nodiscard]] SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept;

    /// @brief Discards retained cross-call history, returning execute to
    /// cold-start mode
    void reset_history() noexcept;

    /**
     * @brief Sets the chunk length, in input samples, that host-memory
     * execute() calls on a GPU backend stream through the device (pinned
     * staging, overlapped copy/kernel/copy). Host staging uses double-buffered
     * slabs of up to 64 MiB (at least one beam), outside `max_memory_bytes`.
     * 0 restores the automatic gulp (default 65536, shortened to fit
     * `max_memory_bytes` where it can); an explicit nonzero value is used as
     * given. Results do not depend on it. The CPU backend stores it but does
     * not use it.
     */
    void set_gulp_size(SizeType gulp_size);
    /// @brief Current host-path chunk length in input samples.
    [[nodiscard]] SizeType get_gulp_size() const noexcept;

    /// @brief Size of a saved history snapshot (header + payload): in floats
    /// (16 + nbeams * nchans * max_delay) when nbits == 32, or in bytes
    /// (64 + nbeams * nchans * padded_row_bytes) when nbits is a packed width.
    [[nodiscard]] SizeType history_state_size() const noexcept;

    // Errors: every execute()/save_history()/load_history() overload throws
    // std::invalid_argument for the wrong overload (float vs packed nbits),
    // a buffer size mismatch, or an invalid/incompatible history header.
    // save_history() works at any stream state (cold, partial warm-up, or
    // warm).

    /// @brief Saves current float history state to caller-owned storage (nbits
    /// == 32)
    void save_history(std::span<float> out) const;

    /// @brief Saves current packed integer history state to caller-owned
    /// storage (nbits in {1,2,4,8,16})
    void save_history(std::span<uint8_t> out) const;

    /// @brief Restores previously saved float history state (nbits == 32)
    void load_history(std::span<const float> in);

    /// @brief Restores previously saved packed history state (nbits in
    /// {1,2,4,8,16})
    void load_history(std::span<const uint8_t> in);

    /// @brief Device-memory analogues of save_history()/load_history() (GPU
    /// backends), enqueued on @p stream.
    void save_history(DeviceSpan<float> d_out, Stream stream = {}) const;
    void save_history(DeviceSpan<uint8_t> d_out, Stream stream = {}) const;
    void load_history(DeviceSpan<const float> d_in, Stream stream = {});
    void load_history(DeviceSpan<const uint8_t> d_in, Stream stream = {});

    // ---- Swappable per-beam streaming state API (requires nbeams == 1) ----

    /// @brief Persistent numeric payload bytes of one BeamState for this
    /// engine.
    [[nodiscard]] SizeType beam_state_bytes() const noexcept;

    /// @brief Allocates a fresh zeroed BeamState (default: kHost on CPU,
    /// kDevice on GPU). Requires get_nbeams() == 1.
    [[nodiscard]] BeamState
    create_beam_state(std::optional<BeamStorage> storage = std::nullopt) const;

    /// @brief Allocates @p n distinct fresh BeamStates. Requires nbeams == 1.
    [[nodiscard]] std::vector<BeamState>
    create_beam_states(SizeType n,
                       std::optional<BeamStorage> storage = std::nullopt) const;

    /// @brief Restores a BeamState previously written by BeamState::save().
    [[nodiscard]] BeamState
    load_beam_state(std::span<const std::byte> data,
                    std::optional<BeamStorage> storage = std::nullopt) const;

    /// @brief Resets @p state to cold start (position 0, zero history).
    void reset_history(BeamState& state);

    /// @brief Output samples produced for @p state given @p input_nsamps.
    [[nodiscard]] SizeType get_output_nsamps(const BeamState& state,
                                             SizeType input_nsamps) const;

    // Single-beam swappable execution (nbeams == 1).
    void execute(std::span<const float> waterfall,
                 std::span<float> dmt,
                 BeamState& state);
    void execute(std::span<const uint8_t> waterfall_packed,
                 SizeType nsamps,
                 std::span<int32_t> dmt,
                 BeamState& state);
    void execute_time_major(std::span<const uint8_t> filterbank_packed,
                            SizeType nsamps,
                            std::span<int32_t> dmt,
                            BeamState& state);
    void execute(DeviceSpan<const float> d_waterfall,
                 DeviceSpan<float> d_dmt,
                 BeamState& state,
                 Stream stream = {});
    void execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                 SizeType nsamps,
                 DeviceSpan<int32_t> d_dmt,
                 BeamState& state,
                 Stream stream = {});
    void execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                            SizeType nsamps,
                            DeviceSpan<int32_t> d_dmt,
                            BeamState& state,
                            Stream stream = {});

    // Batched swappable execution over N independent BeamStates (async 2-slot
    // H2D/D2H overlap on GPU for kPinnedHost/kHost states).
    void execute_batch(std::span<const float> waterfalls,
                       std::span<float> dmts,
                       std::span<BeamState* const> states);
    void execute_batch(std::span<const uint8_t> waterfalls_packed,
                       SizeType nsamps,
                       std::span<int32_t> dmts,
                       std::span<BeamState* const> states);
    void execute_batch_time_major(std::span<const uint8_t> filterbanks_packed,
                                  SizeType nsamps,
                                  std::span<int32_t> dmts,
                                  std::span<BeamState* const> states);
    void execute_batch(DeviceSpan<const float> d_waterfalls,
                       DeviceSpan<float> d_dmts,
                       std::span<BeamState* const> states,
                       Stream stream = {});
    void execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                       SizeType nsamps,
                       DeviceSpan<int32_t> d_dmts,
                       std::span<BeamState* const> states,
                       Stream stream = {});
    void
    execute_batch_time_major(DeviceSpan<const uint8_t> d_filterbanks_packed,
                             SizeType nsamps,
                             DeviceSpan<int32_t> d_dmts,
                             std::span<BeamState* const> states,
                             Stream stream = {});

    template <typename Alloc1 = std::allocator<float>,
              typename Alloc2 = std::allocator<float>>
    void execute(const std::vector<float, Alloc1>& waterfall,
                 std::vector<float, Alloc2>& dmt) {
        execute(std::span<const float>(waterfall), std::span<float>(dmt));
    }

    template <typename Alloc1 = std::allocator<uint8_t>,
              typename Alloc2 = std::allocator<int32_t>>
    void execute(const std::vector<uint8_t, Alloc1>& waterfall_packed,
                 SizeType nsamps,
                 std::vector<int32_t, Alloc2>& dmt) {
        execute(std::span<const uint8_t>(waterfall_packed), nsamps,
                std::span<int32_t>(dmt));
    }

    template <typename Alloc1 = std::allocator<uint8_t>,
              typename Alloc2 = std::allocator<int32_t>>
    void
    execute_time_major(const std::vector<uint8_t, Alloc1>& filterbank_packed,
                       SizeType nsamps,
                       std::vector<int32_t, Alloc2>& dmt) {
        execute_time_major(std::span<const uint8_t>(filterbank_packed), nsamps,
                           std::span<int32_t>(dmt));
    }

    template <typename Alloc = std::allocator<float>>
    void save_history(std::vector<float, Alloc>& out) const {
        save_history(std::span<float>(out));
    }

    template <typename Alloc = std::allocator<uint8_t>>
    void save_history(std::vector<uint8_t, Alloc>& out) const {
        save_history(std::span<uint8_t>(out));
    }

    template <typename Alloc = std::allocator<float>>
    void load_history(const std::vector<float, Alloc>& in) {
        load_history(std::span<const float>(in));
    }

    template <typename Alloc = std::allocator<uint8_t>>
    void load_history(const std::vector<uint8_t, Alloc>& in) {
        load_history(std::span<const uint8_t>(in));
    }

protected:
    /// Engine an instance runs: DDMT always sums directly; SDMT (a thin
    /// subclass) selects the shared-partial-sum engine on CPU and GPU.
    enum class EngineKind : uint8_t { kDirect, kSharedSums };
    DDMT(const plans::DDMTPlan& plan,
         Exec exec,
         SizeType nbeams,
         EngineKind kind,
         SizeType max_memory_bytes = kDDMTDefaultMaxMemory);
    [[nodiscard]] static DDMTMemoryEstimate
    estimate_memory(const plans::DDMTPlan& plan,
                    SizeType nsamps,
                    Exec exec,
                    SizeType nbeams,
                    SizeType gulp_size,
                    EngineKind kind,
                    SizeType max_memory_bytes = kDDMTDefaultMaxMemory);

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
