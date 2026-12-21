#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "dmt/algorithms/fdmt_boxcar.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/boxcar_plans.hpp"
#include "dmt/common/candidate.hpp"

namespace dmt::algorithms {

/**
 * @brief Streaming valid-mode FDMT-FFT followed by analytical boxcar
 * detection.
 *
 * The Fourier-domain counterpart of FDMTBoxcar, with the same configuration,
 * candidates and result views. Each overlap-save segment's DM rows are
 * searched straight from the inverse transform, so no DM-time plane is
 * allocated. Input is float32 (nbeams, nchans, nsamps), low frequency first,
 * normalized to zero mean and known common noise sigma, or packed unsigned
 * codes (config.input_nbits 1/2/4/8/16, FDMT byte order, independent row
 * padding) with input_mean and noise_sigma in code units: a packed block is
 * searched as the float rows code - input_mean (equal to float input of
 * those values), converted into a float32 block inside the budget: on the
 * CPU a copy the instance adds, on a GPU the device block host input is
 * staged in anyway, plus a device copy of one packed host block. Subband
 * search (plan subband_depth > 0) is
 * not supported: the FFT engines inverse-transform only the root rows of
 * each segment, and searching subbands would need every searched level's
 * rows too.
 *
 * The analytical S/N is FDMTBoxcar's: a merge's shift, integer or
 * fractional, is an all-pass operation that leaves each channel's noise
 * spectrum unchanged, so a row's boxcar variance depends only on its
 * channels' level-0 boxes. Channels with kill_mask[c] == 0 read as zero and
 * are excluded from it.
 *
 * Candidate sample indices are input-stream indices, as in FDMTBoxcar. With
 * fractional delays (the default) the search lags the input by
 * get_output_latency() samples: a block searches stream samples
 * [block_start - latency, block_end - latency). Pending excursions cross
 * blocks; at end of stream drain() searches the last latency samples and
 * emits them (flush() only emits); drain(tail, n_tail) first searches a
 * short last block. Host calls block; device
 * calls are asynchronous on the given stream. Not safe for concurrent calls.
 *
 * Memory: max_memory_bytes (default kFDMTDefaultMaxMemory, 10 GiB;
 * 0 = unlimited) bounds get_memory_usage().budgeted() as on FDMTBoxcar (device
 * memory on a GPU, everything on the CPU). Over a positive budget, the
 * overlap-save segments are shortened (each try halves the transform length;
 * get_chunk_nsamps() reports the segment) until the instance fits. Construction
 * throws MemoryBudgetError (derived from std::invalid_argument), naming the
 * budget and the memory at the shortest segment, when nothing fits.
 * On a GPU the device copy of a host-memory block is reserved at
 * construction inside that budget (held whether or not host input is used),
 * so host calls allocate nothing. Shorter
 * segments change the rows as the block size does: by float rounding with
 * integer delays; with fractional delays every segment still keeps the
 * support behind and the 64-sample guard ahead of each output, and only the
 * interpolation kernel's tail beyond the guard changes with the transform
 * length (a few hundredths of sigma on noise rows, so near-threshold runs
 * can split or join; see the Fourier variants page of the pipeline guide).
 */
class FDMTFFTBoxcar {
public:
    explicit FDMTFFTBoxcar(plans::FDMTPlan plan,
                           BoxcarConfig config       = {},
                           bool use_box_smearing     = true,
                           Exec exec                 = {},
                           SizeType nbeams           = 1,
                           bool fractional_delays    = true,
                           SizeType max_memory_bytes = kFDMTDefaultMaxMemory,
                           std::span<const uint8_t> kill_mask = {});
    /**
     * @brief Memory an instance built with these arguments would allocate,
     * and its chunk (the overlap-save segment), computed without allocating
     * it, as FDMTBoxcar::estimate_memory(). Throws as the constructor would
     * when nothing fits max_memory_bytes.
     */
    [[nodiscard]] static FDMTBoxcarMemoryEstimate
    estimate_memory(const plans::FDMTPlan& plan,
                    BoxcarConfig config                = {},
                    bool use_box_smearing              = true,
                    Exec exec                          = {},
                    SizeType nbeams                    = 1,
                    bool fractional_delays             = true,
                    SizeType max_memory_bytes          = kFDMTDefaultMaxMemory,
                    std::span<const uint8_t> kill_mask = {});
    /**
     * @brief The smallest configuration of these arguments: estimate_memory()
     * at the smallest max_memory_bytes an instance can be built with (the
     * result's max_memory_bytes; one byte less throws), as
     * FDMTBoxcar::estimate_minimum_memory(). It walks the constructor's
     * segment halving (a few estimates). Throws as estimate_memory() for
     * anything but the budget.
     */
    [[nodiscard]] static FDMTBoxcarMemoryEstimate
    estimate_minimum_memory(const plans::FDMTPlan& plan,
                            BoxcarConfig config                = {},
                            bool use_box_smearing              = true,
                            Exec exec                          = {},
                            SizeType nbeams                    = 1,
                            bool fractional_delays             = true,
                            std::span<const uint8_t> kill_mask = {});
    ~FDMTFFTBoxcar();
    FDMTFFTBoxcar(FDMTFFTBoxcar&&) noexcept;
    FDMTFFTBoxcar& operator=(FDMTFFTBoxcar&&) noexcept;
    FDMTFFTBoxcar(const FDMTFFTBoxcar&)            = delete;
    FDMTFFTBoxcar& operator=(const FDMTFFTBoxcar&) = delete;

    [[nodiscard]] CandidateResultView execute(std::span<const float> waterfall);
    [[nodiscard]] CandidateDeviceResultView
    execute(DeviceSpan<const float> waterfall, Stream stream = {});
    /// Packed input (config.input_nbits < 32): (nbeams, nchans, row bytes).
    [[nodiscard]] CandidateResultView
    execute(std::span<const uint8_t> waterfall);
    [[nodiscard]] CandidateDeviceResultView
    execute(DeviceSpan<const uint8_t> waterfall, Stream stream = {});
    [[nodiscard]] CandidateResultView flush();
    [[nodiscard]] CandidateDeviceResultView flush_device(Stream stream = {});
    /**
     * End of stream: searches the stream up to its last sample, then emits
     * the open excursions as flush() does. Without it the last
     * get_output_latency() samples are never searched. Endpoints after
     * the last sample are not searched; the fractional delays near the end
     * see zero signal after it.
     * A host call: after device calls, synchronize their stream first. It
     * ends the stream: execute() throws until reset_history().
     */
    [[nodiscard]] CandidateResultView drain();
    /**
     * End of stream with a short last block: searches the first @p n_tail
     * samples of each channel of @p tail, then drains as drain(). @p tail
     * is a whole block, laid out as for execute() (float or packed by
     * config.input_nbits; host or device memory); its samples from
     * @p n_tail on are padding and read as zero signal (as drain()'s
     * padding: the fractional delays look ahead), never searched.
     * get_searched_nsamps() then ends at the tail's n_tail-th sample, and
     * no candidate reaches past it. Device input is read on @p stream; the
     * call returns host results, as drain().
     * @throws std::invalid_argument unless 1 <= n_tail <= nsamps.
     */
    [[nodiscard]] CandidateResultView drain(std::span<const float> tail,
                                            SizeType n_tail);
    [[nodiscard]] CandidateResultView drain(std::span<const uint8_t> tail,
                                            SizeType n_tail);
    [[nodiscard]] CandidateResultView
    drain(DeviceSpan<const float> tail, SizeType n_tail, Stream stream = {});
    [[nodiscard]] CandidateResultView
    drain(DeviceSpan<const uint8_t> tail, SizeType n_tail, Stream stream = {});
    /// FDMT output samples [0, n) whose trailing endpoints every row has
    /// searched (after drain(), the whole stream; for a chan_dm plan this is
    /// the raw FDMT count without subtracting
    /// FDMTPlan::get_level0_causal_delay()).
    [[nodiscard]] uint64_t get_searched_nsamps() const noexcept;
    /**
     * Every candidate emitted by a later execute(), flush() or drain() has
     * begin_sample (hence peak_sample and end_sample) >= this value: the
     * smallest begin_sample of the excursions still open (any beam, row,
     * width), or get_searched_nsamps() when none is open — for a chan_dm plan
     * minus FDMTPlan::get_level0_causal_delay() clamped at 0, matching
     * candidate times. Non-decreasing between reset_history() calls, 0 after
     * reset_history(). A pipeline can release candidate groups that end before
     * it, however long an excursion stays open. A host call; after device
     * calls, synchronize their stream first (as for reading a device result).
     */
    [[nodiscard]] uint64_t get_candidate_frontier() const noexcept;
    [[nodiscard]] CandidateResultView copy_result(Stream stream = {});
    /// Discard all histories and pending peaks; restart stream sample 0.
    void reset_history(Stream stream = {});

    [[nodiscard]] const plans::FDMTPlan& get_plan() const noexcept;
    [[nodiscard]] const BoxcarConfig& get_config() const noexcept;
    [[nodiscard]] std::span<const plans::BoxcarPlanePlan>
    get_search_plans() const noexcept;
    [[nodiscard]] SizeType get_nbeams() const noexcept;
    /// Output samples per overlap-save segment, the unit of one search pass.
    [[nodiscard]] SizeType get_chunk_nsamps() const noexcept;
    /// Memory budget this instance was constructed with (0 = unlimited).
    [[nodiscard]] SizeType get_max_memory_bytes() const noexcept;
    /// Transform path chosen for this instance.
    [[nodiscard]] std::string selected_path() const;
    /// True if merges use fractional delays (the default).
    [[nodiscard]] bool fractional_delays() const noexcept;
    /// Samples by which the search lags the input (0 with integer delays).
    [[nodiscard]] SizeType get_output_latency() const noexcept;
    /// The same value under FDMTBoxcar's name (and
    /// FDMTBoxcarMemoryEstimate::search_latency): input samples a stream
    /// sample waits for before every row has searched it.
    [[nodiscard]] uint64_t get_search_latency() const noexcept;
    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] int nthreads() const noexcept;
    [[nodiscard]] FDMTBoxcarMemoryUsage get_memory_usage() const noexcept;
    [[nodiscard]] std::string summary() const;

    // =========================================================================
    // Swappable per-beam streaming state API (requires nbeams == 1)
    // =========================================================================

    [[nodiscard]] SizeType beam_state_bytes() const noexcept;
    [[nodiscard]] BeamState
    create_beam_state(std::optional<BeamStorage> storage = std::nullopt) const;
    [[nodiscard]] std::vector<BeamState>
    create_beam_states(SizeType n,
                       std::optional<BeamStorage> storage = std::nullopt) const;
    [[nodiscard]] BeamState
    load_beam_state(std::span<const std::byte> data,
                    std::optional<BeamStorage> storage = std::nullopt) const;
    void reset_history(BeamState& state);

    [[nodiscard]] CandidateResultView execute(std::span<const float> waterfall,
                                              BeamState& state);
    [[nodiscard]] CandidateResultView execute(DeviceSpan<const float> waterfall,
                                              BeamState& state,
                                              Stream stream = {});
    [[nodiscard]] CandidateResultView
    execute(std::span<const uint8_t> waterfall, BeamState& state);
    [[nodiscard]] CandidateResultView
    execute(DeviceSpan<const uint8_t> waterfall,
            BeamState& state,
            Stream stream = {});

    void execute_batch(std::span<const float> waterfalls,
                       std::span<BeamState* const> states);
    void execute_batch(DeviceSpan<const float> waterfalls,
                       std::span<BeamState* const> states,
                       Stream stream = {});
    void execute_batch(std::span<const uint8_t> waterfalls,
                       std::span<BeamState* const> states);
    void execute_batch(DeviceSpan<const uint8_t> waterfalls,
                       std::span<BeamState* const> states,
                       Stream stream = {});

    [[nodiscard]] CandidateResultView flush(BeamState& state);
    [[nodiscard]] CandidateResultView drain(BeamState& state);
    [[nodiscard]] CandidateResultView
    drain(std::span<const float> tail, SizeType n_tail, BeamState& state);
    [[nodiscard]] CandidateResultView
    drain(std::span<const uint8_t> tail, SizeType n_tail, BeamState& state);
    [[nodiscard]] CandidateResultView drain(DeviceSpan<const float> tail,
                                            SizeType n_tail,
                                            BeamState& state,
                                            Stream stream = {});
    [[nodiscard]] CandidateResultView drain(DeviceSpan<const uint8_t> tail,
                                            SizeType n_tail,
                                            BeamState& state,
                                            Stream stream = {});

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
