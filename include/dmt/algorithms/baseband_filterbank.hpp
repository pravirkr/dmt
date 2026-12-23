#pragma once

/**
 * @file baseband_filterbank.hpp
 * @brief BasebandFilterbank: channelises raw baseband voltage blocks into
 * detected float32 intensity spectra (time-major, ascending frequency).
 */

#include <complex>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "dmt/algorithms/cfdmt.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/types.hpp"

namespace dmt {

/**
 * @brief Parameters of a BasebandFilterbank channelisation stage.
 *
 * Unpacks raw dual-polarisation subband baseband blocks (in any
 * BasebandFormat), applies a power-normalised midpoint-sampled Hann window
 * over overlapping frames of `n_v` raw samples per subband (hop `max(1, n_v /
 * 2)`), frequency-shifts even `n_v` by half a bin so channels tile each
 * subband edge-to-edge (matching CohFDMT), Fourier transforms each frame,
 * detects intensity (Stokes I `|X|^2 + |Y|^2` or separate polarisations), and
 * averages groups of `tscrunch` consecutive overlapping spectra into float32
 * time-major output rows in ascending sky frequency.
 */
struct BasebandFilterbankConfig {
    /// Centre frequency of the whole band (all subbands), MHz.
    float f_center{};
    /// Bandwidth of one subband, MHz (> 0). Raw sample interval is 1 / bw_sub.
    float bw_sub{};
    /// Number of subbands (all groups together, > 0).
    SizeType nsub{};
    /// Raw samples per subband per execute() block (>= n_v).
    SizeType block_nsamps{};
    /// Channels per subband (FFT length): integer in [1, 4096] (any CohFDMT
    /// n_p in this range is accepted).
    SizeType n_v{32};
    /// Overlapping Hann spectra averaged per output row (0 averages all frames
    /// of the block into one spectrum; otherwise in [1, get_nframes()]).
    SizeType tscrunch{1};
    /// false: Stokes I (|X|^2 + |Y|^2) as (output_nsamps, nchans).
    /// true: separate polarisations (|X|^2, |Y|^2) as
    /// (2, output_nsamps, nchans).
    bool per_pol{false};
    /// Input layout and encoding (same rules as CohFDMTConfig::format).
    BasebandFormat format{};
    /// Subbands per input group (input order; must sum to nsub; empty = one
    /// group).
    std::vector<SizeType> subband_groups;
};

/**
 * @brief Memory a BasebandFilterbank instance allocates, in bytes (host memory
 * on the CPU backend, device memory on a GPU backend, `pinned` and
 * `host_pinned` apart).
 */
struct BasebandFilterbankMemoryUsage {
    SizeType workspace{0}; ///< Scratch buffers, tables and FFT work areas (GPU:
                           ///< also the device copies of host input and output
                           ///< once allocated by the first host-memory call).
    SizeType output{0};    ///< Caller-provided output bytes per execute() (not
                           ///< owned by the engine).
    SizeType pinned{0};    ///< GPU: pinned host buffers currently held for
                           ///< host-memory calls (host memory, not in total()).
    SizeType host_pinned{0};  ///< GPU: pinned host bytes a host-memory call
                              ///< allocates when output reaches the staging
                              ///< threshold (not in total(); 0 on CPU).
    SizeType host_staging{0}; ///< GPU: device bytes the first host-memory call
                              ///< allocates for input and output copies (not in
                              ///< total(); 0 once allocated, and on CPU).

    /// Total allocated where the instance runs (excludes `output`, `pinned`,
    /// `host_pinned` and `host_staging`).
    [[nodiscard]] constexpr SizeType total() const noexcept {
        return workspace;
    }

    bool operator==(const BasebandFilterbankMemoryUsage&) const = default;
};

} // namespace dmt

namespace dmt::algorithms {

/**
 * @brief Channelises raw baseband voltage blocks into detected float32
 * intensity spectra (zero-DM filterbank view or incoherent first pass).
 *
 * Each subband is unpacked (undoing `format.descending` and
 * `format.lower_sideband`), windowed with a power-normalised midpoint-sampled
 * Hann window of length `n_v` (`0.5 * (1 - cos(2*pi*(i + 0.5) / n_v))`,
 * rectangular at `n_v <= 2`) with hop `max(1, n_v / 2)`, frequency-shifted by
 * half a bin when `n_v` is even so channels are edge-aligned to each subband,
 * forward Fourier transformed (skipped when `n_v == 1`), fftshifted to
 * ascending sky frequency, detected to intensity, and averaged over `tscrunch`
 * consecutive overlapping spectra.
 *
 * **Power normalisation.** Each frame's Hann window is scaled by
 * `1 / sqrt(n_v * sum(w^2))` so that summing detected power across the `n_v`
 * channels of a subband equals the window-weighted mean raw power per sample
 * (independent of `n_v` and `tscrunch`). For a stationary signal of power P
 * per raw sample, the channel sum per output row equals P. For `n_v >= 5`
 * the squared Hann windows of overlapping frames do not sum to a constant, so
 * for an interior impulse of energy E the sum over time and channels times
 * `tscrunch * hop_nsamps` lies between 2E/3 and 4E/3 depending on where the
 * impulse falls within a hop, and equals E on average over positions. For
 * `n_v <= 4` it equals E at every position.
 *
 * **Output layout.** Row-major float32 in time-major order:
 * - `per_pol = false`: `(get_output_nsamps(), get_nchans())`
 * - `per_pol = true`: `(2, get_output_nsamps(), get_nchans())` (pol 0, then
 *   pol 1, each contiguous `(get_output_nsamps(), get_nchans())`).
 *
 * Channel `c = s * n_v + u` (`0 <= s < nsub`, `0 <= u < n_v`) covers
 * `[get_f_min() + c * get_df(), get_f_min() + (c + 1) * get_df())` MHz and is
 * centred at `get_f0() + c * get_df()` MHz in ascending frequency
 * (`get_f0() == get_f_min() + 0.5 * get_df()`, `get_df() == bw_sub / n_v > 0`),
 * matching `CohFDMTPlan::get_channel_frequencies()`. For even `n_v`, subband
 * DC sits on the boundary between `u = n_v / 2 - 1` and `u = n_v / 2`; for
 * odd `n_v`, `u = n_v / 2` is centred on subband DC.
 *
 * **Tiling.** Output row `t` averages `tscrunch` frames covering raw samples
 * `[t * tscrunch * hop, (t + 1) * tscrunch * hop + n_v - hop)`. Advancing
 * consecutive blocks by
 * `get_stride_nsamps() = get_output_nsamps() * tscrunch * hop` raw samples
 * tiles the stream with the same frame overlap across block boundaries. Note
 * that because overlapping Hann frames have `hop = n_v / 2` (for `n_v >= 2`),
 * adjacent output rows share 50% of their raw samples when `tscrunch == 1`,
 * introducing a positive lag-1 temporal noise correlation.
 *
 * **Threads and streams.** One instance owns one set of working buffers:
 * concurrent execute() calls are serialised, and GPU device calls on different
 * streams are ordered by the engine. Use one instance per stream for parallel
 * execution.
 */
class BasebandFilterbank {
public:
    /**
     * @brief Validates the configuration and allocates working memory.
     * @throws std::invalid_argument for an invalid config or unavailable
     * backend.
     */
    explicit BasebandFilterbank(const BasebandFilterbankConfig& config,
                                Exec exec = {});
    ~BasebandFilterbank();
    BasebandFilterbank(BasebandFilterbank&&) noexcept;
    BasebandFilterbank& operator=(BasebandFilterbank&&) noexcept;
    BasebandFilterbank(const BasebandFilterbank&)            = delete;
    BasebandFilterbank& operator=(const BasebandFilterbank&) = delete;

    /// @brief The configuration this instance was built from.
    [[nodiscard]] const BasebandFilterbankConfig& get_config() const noexcept;
    /// @brief Backend this instance runs on.
    [[nodiscard]] Backend backend() const noexcept;
    /// @brief OpenMP threads on the CPU; 1 on a GPU backend.
    [[nodiscard]] int nthreads() const noexcept;
    /// @brief Device ordinal used (GPU backend); -1 on the CPU backend.
    [[nodiscard]] int device() const noexcept;

    /// @brief Bottom edge of the band in MHz.
    [[nodiscard]] float get_f_min() const noexcept;
    /// @brief Top edge of the band in MHz.
    [[nodiscard]] float get_f_max() const noexcept;
    /// @brief Total bandwidth in MHz (nsub * bw_sub).
    [[nodiscard]] float get_bw() const noexcept;
    /// @brief Centre frequency of output channel 0 in MHz
    /// (== get_f_min() + 0.5 * get_df()).
    [[nodiscard]] double get_f0() const noexcept;
    /// @brief Output channel spacing in MHz (bw_sub / n_v, > 0).
    [[nodiscard]] double get_df() const noexcept;
    /// @brief Centre frequency of every output channel in MHz, ascending.
    [[nodiscard]] std::vector<double> get_channel_frequencies() const;

    /// @brief Number of input subbands.
    [[nodiscard]] SizeType get_nsub() const noexcept;
    /// @brief Subbands per input group (sums to get_nsub()).
    [[nodiscard]] const std::vector<SizeType>&
    get_subband_groups() const noexcept;
    /// @brief Channels per subband (FFT length).
    [[nodiscard]] SizeType get_n_v() const noexcept;
    /// @brief Total output channels (nsub * n_v).
    [[nodiscard]] SizeType get_nchans() const noexcept;
    /// @brief Output polarisations: 1 (Stokes I) or 2 (per_pol = true).
    [[nodiscard]] SizeType get_npol() const noexcept;
    /// @brief Raw samples between consecutive overlapping frames
    /// (max(1, n_v / 2)).
    [[nodiscard]] SizeType get_hop_nsamps() const noexcept;
    /// @brief Complete overlapping frames in one input block.
    [[nodiscard]] SizeType get_nframes() const noexcept;
    /// @brief Effective overlapping spectra averaged per output row.
    [[nodiscard]] SizeType get_tscrunch() const noexcept;
    /// @brief Subband raw sampling interval in seconds (1 / bw_sub).
    [[nodiscard]] double get_tbin() const noexcept;
    /// @brief Output sampling interval in seconds (tscrunch * hop * tbin).
    [[nodiscard]] double get_tsamp() const noexcept;
    /// @brief Seconds from the block's first raw sample to the centroid of
    /// output row 0: `((tscrunch - 1) * hop + (n_v - 1)) / 2 * tbin`.
    [[nodiscard]] double get_output_time_offset() const noexcept;
    /// @brief Raw samples per subband per execute() block.
    [[nodiscard]] SizeType get_block_nsamps() const noexcept;
    /// @brief Raw samples per subband to advance between consecutive blocks
    /// (output_nsamps * tscrunch * hop).
    [[nodiscard]] SizeType get_stride_nsamps() const noexcept;
    /// @brief Output time rows per execute() block.
    [[nodiscard]] SizeType get_output_nsamps() const noexcept;
    /// @brief Total floats in the execute() output buffer
    /// (npol * output_nsamps * nchans).
    [[nodiscard]] SizeType get_output_size() const noexcept;
    /// @brief Input bytes of group @p igroup per execute() block.
    [[nodiscard]] SizeType get_input_size(SizeType igroup = 0) const;

    /// @brief Working memory currently allocated by this instance.
    [[nodiscard]] BasebandFilterbankMemoryUsage
    get_memory_usage() const noexcept;
    /// @brief Human-readable summary of geometry and memory.
    [[nodiscard]] std::string summary() const;

    /**
     * @brief Memory an instance built with these arguments would allocate,
     * computed without allocating it: equal to get_memory_usage() right after
     * construction.
     */
    [[nodiscard]] static BasebandFilterbankMemoryUsage
    estimate_memory(const BasebandFilterbankConfig& config, Exec exec = {});

    /// @brief Minimum working memory for these arguments (equal to
    /// estimate_memory(), since BasebandFilterbank uses fixed bounded scratch).
    [[nodiscard]] static BasebandFilterbankMemoryUsage
    estimate_minimum_memory(const BasebandFilterbankConfig& config,
                            Exec exec = {});

    /**
     * @brief Channelises one baseband block (single group, host memory).
     * @param data_in Input bytes (nbits 2, 4 or 8) or std::complex<float>
     * (nbits 32), sized to get_input_size(0) bytes.
     * @param out Output buffer of at least get_output_size() floats.
     */
    template <BasebandDataType DataType>
    void execute(std::span<const DataType> data_in, std::span<float> out) const;
    /// @brief Multi-group host overload (one span per subband group).
    template <BasebandDataType DataType>
    void execute(std::span<const std::span<const DataType>> groups,
                 std::span<float> out) const;

    /**
     * @brief Device-memory single-group overload (GPU backends, asynchronous on
     * @p stream).
     */
    template <BasebandDataType DataType>
    void execute(DeviceSpan<const DataType> d_data_in,
                 DeviceSpan<float> d_out,
                 Stream stream = {}) const;
    /// @brief Device-memory multi-group overload (GPU backends, asynchronous on
    /// @p stream).
    template <BasebandDataType DataType>
    void execute(std::span<const DeviceSpan<const DataType>> d_groups,
                 DeviceSpan<float> d_out,
                 Stream stream = {}) const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
