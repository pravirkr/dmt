#pragma once

/**
 * @file baseband_dechirp.hpp
 * @brief BasebandDechirp: coherent per-subband pre-dechirp stage at a fixed
 * reference DM (all-pass phase-only overlap-save, complex64 FTPRI output).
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
 * @brief Parameters of a BasebandDechirp pre-dechirp stage.
 *
 * Unpacks raw dual-polarisation subband baseband blocks (in any
 * BasebandFormat), performs per-subband overlap-save coherent dedispersion at
 * `dm_ref` about each subband centre (phase only, no amplitude window), folds
 * each subband's fractional-sample alignment remainder into the phase ramp,
 * and writes contiguous ascending-frequency upper-sideband complex float32
 * voltages in FTPRI order (`get_output_format()`).
 *
 * Feeding the dechirped stream into `CohFDMT` or `CohFDMTBoxcar` configured
 * with `dm_min = 0, dm_max = delta_dm` and `format = get_output_format()`
 * searches `[dm_ref, dm_ref + delta_dm]` while keeping the channel FFT short
 * enough for the fused GPU kernel even at fine time resolutions (`n_p <= 4`).
 */
struct BasebandDechirpConfig {
    /// Centre frequency of the whole band (all subbands), MHz.
    float f_center{};
    /// Bandwidth of one subband, MHz (> 0). Raw sample interval is 1 / bw_sub.
    float bw_sub{};
    /// Number of subbands (all groups together, > 0).
    SizeType nsub{};
    /// Reference dispersion measure to remove coherently, pc cm^-3 (>= 0).
    float dm_ref{};
    /// Raw input samples per subband per execute() block.
    /// 0: automatic (one overlap-save FFT block of `nbin` samples, outputting
    /// `nbin - 2 * noverlap` valid samples). When nonzero, must be >
    /// `2 * noverlap` (and >= `nbin` when `nbin != 0`); execute() outputs
    /// `block_nsamps - 2 * noverlap` valid complex samples per subband.
    SizeType block_nsamps{0};
    /// Overlap-save FFT length per subband (0: automatic power of two >=
    /// max(1024, 4 * noverlap); otherwise must be > 2 * noverlap).
    SizeType nbin{0};
    /// Input layout and encoding (same rules as CohFDMTConfig::format).
    BasebandFormat format{};
    /// Subbands per input group (input order; must sum to nsub; empty = one
    /// group).
    std::vector<SizeType> subband_groups;
};

/**
 * @brief Memory a BasebandDechirp instance allocates, in bytes (host memory on
 * the CPU backend, device memory on a GPU backend, `pinned` and `host_pinned`
 * apart).
 */
struct BasebandDechirpMemoryUsage {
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

    bool operator==(const BasebandDechirpMemoryUsage&) const = default;
};

} // namespace dmt

namespace dmt::algorithms {

/**
 * @brief Coherent per-subband pre-dechirp stage at a fixed reference DM.
 *
 * Each subband is unpacked (undoing `format.descending` and
 * `format.lower_sideband`), transformed in overlapping blocks of `get_nbin()`
 * samples, multiplied by the unit-magnitude dispersion chirp at `dm_ref`
 * written about the subband centre (plus the sub-sample alignment ramp matching
 * `get_subband_read_offsets()`), inverse-transformed, and trimmed of
 * `get_noverlap()` invalid edge samples on each side.
 *
 * **Subband alignment and tiling.** Each subband `s` (in input order) is read
 * starting at `p + get_subband_read_offsets()[s]` (raw samples, zero for the
 * highest-frequency subband). Advancing `p` by `get_stride_nsamps() =
 * get_output_nsamps()` tiles consecutive output blocks seamlessly with no gap
 * or overlap. Because the per-subband filter is linear and time-invariant, the
 * read offsets may equally be applied to the dechirped output stream instead of
 * the raw input. Runs whose block seams align with the FFT step
 * (`get_nbin() - 2 * get_noverlap()`) match bit-for-bit; comparing runs whose
 * FFT-block boundaries sit at different offsets shows small wrap leakage at
 * the FFT-block edges (~-75 dB for a strong pulse, ~5% of noise sigma at edge
 * samples) from the untapered all-pass chirp.
 *
 * **Output layout.** Contiguous `std::complex<float>` in `FTPRI` order
 * `(nsub, get_output_nsamps(), 2)` (ascending sky frequency, upper sideband),
 * matching `get_output_format()`.
 *
 * **Threads and streams.** One instance owns one set of working buffers:
 * concurrent execute() calls are serialised, and GPU device calls on different
 * streams are ordered by the engine.
 */
class BasebandDechirp {
public:
    /**
     * @brief Validates the configuration and allocates working memory.
     * @throws std::invalid_argument for an invalid config or unavailable
     * backend.
     */
    explicit BasebandDechirp(const BasebandDechirpConfig& config,
                             Exec exec = {});
    ~BasebandDechirp();
    BasebandDechirp(BasebandDechirp&&) noexcept;
    BasebandDechirp& operator=(BasebandDechirp&&) noexcept;
    BasebandDechirp(const BasebandDechirp&)            = delete;
    BasebandDechirp& operator=(const BasebandDechirp&) = delete;

    /// @brief The configuration this instance was built from.
    [[nodiscard]] const BasebandDechirpConfig& get_config() const noexcept;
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
    /// @brief Reference DM removed by this stage, pc cm^-3.
    [[nodiscard]] float get_dm_ref() const noexcept;
    /// @brief Subband raw sampling interval in seconds (1 / bw_sub).
    [[nodiscard]] double get_tbin() const noexcept;
    /// @brief Output time offset in seconds relative to stream start `p`,
    /// referenced to `get_f_min()`.
    [[nodiscard]] double get_output_time_offset() const noexcept;

    /// @brief Number of subbands.
    [[nodiscard]] SizeType get_nsub() const noexcept;
    /// @brief Subbands per input group (sums to get_nsub()).
    [[nodiscard]] const std::vector<SizeType>&
    get_subband_groups() const noexcept;
    /// @brief Overlap-save FFT length per subband.
    [[nodiscard]] SizeType get_nbin() const noexcept;
    /// @brief Invalid raw samples discarded from each edge of every FFT block.
    [[nodiscard]] SizeType get_noverlap() const noexcept;
    /// @brief Valid samples produced per FFT block (`nbin - 2 * noverlap`).
    [[nodiscard]] SizeType get_step_nsamps() const noexcept;
    /// @brief Number of FFT blocks per subband per execute() call.
    [[nodiscard]] SizeType get_nfft() const noexcept;
    /// @brief Raw input samples per subband per execute() call.
    [[nodiscard]] SizeType get_block_nsamps() const noexcept;
    /// @brief Valid complex output samples per subband per execute() call
    /// (`block_nsamps - 2 * noverlap`).
    [[nodiscard]] SizeType get_output_nsamps() const noexcept;
    /// @brief Raw samples per subband to advance between consecutive blocks
    /// (`== get_output_nsamps()`).
    [[nodiscard]] SizeType get_stride_nsamps() const noexcept;
    /// @brief Total std::complex<float> elements in the execute() output buffer
    /// (`nsub * output_nsamps * 2`).
    [[nodiscard]] SizeType get_output_size() const noexcept;
    /// @brief Input bytes of group @p igroup per execute() call.
    [[nodiscard]] SizeType get_input_size(SizeType igroup = 0) const;

    /// @brief Per-subband read offset in raw samples (input subband order, 0
    /// for the highest-frequency subband) aligning every subband at `dm_ref`
    /// to `get_f_min()`.
    [[nodiscard]] const std::vector<SizeType>&
    get_subband_read_offsets() const noexcept;

    /// @brief Output BasebandFormat (`FTPRI`, `nbits = 32`, ascending, upper
    /// sideband) to pass to a downstream `CohFDMT` or `CohFDMTBoxcar`.
    [[nodiscard]] static BasebandFormat get_output_format() noexcept;

    /**
     * @brief Input `block_nsamps` needed to produce exactly @p output_nsamps
     * valid complex samples per subband (`output_nsamps + 2 * noverlap`).
     */
    [[nodiscard]] static SizeType required_block_nsamps(float f_center,
                                                        float bw_sub,
                                                        SizeType nsub,
                                                        float dm_ref,
                                                        SizeType output_nsamps);

    /// @brief Working memory currently allocated by this instance.
    [[nodiscard]] BasebandDechirpMemoryUsage get_memory_usage() const noexcept;
    /// @brief Human-readable summary of geometry and memory.
    [[nodiscard]] std::string summary() const;

    /**
     * @brief Memory an instance built with these arguments would allocate,
     * computed without allocating it: equal to get_memory_usage() right after
     * construction.
     */
    [[nodiscard]] static BasebandDechirpMemoryUsage
    estimate_memory(const BasebandDechirpConfig& config, Exec exec = {});

    /// @brief Minimum working memory for these arguments (equal to
    /// estimate_memory(), since BasebandDechirp uses fixed bounded scratch).
    [[nodiscard]] static BasebandDechirpMemoryUsage
    estimate_minimum_memory(const BasebandDechirpConfig& config,
                            Exec exec = {});

    /**
     * @brief Dechirps one baseband block (single group, host memory).
     * @param data_in Input bytes (nbits 2, 4 or 8) or std::complex<float>
     * (nbits 32), sized to get_input_size(0) bytes.
     * @param out Output buffer of at least get_output_size() complex floats.
     */
    template <BasebandDataType DataType>
    void execute(std::span<const DataType> data_in,
                 std::span<ComplexType> out) const;
    /// @brief Multi-group host overload (one span per subband group).
    template <BasebandDataType DataType>
    void execute(std::span<const std::span<const DataType>> groups,
                 std::span<ComplexType> out) const;

    /**
     * @brief Device-memory single-group overload (GPU backends, asynchronous on
     * @p stream).
     */
    template <BasebandDataType DataType>
    void execute(DeviceSpan<const DataType> d_data_in,
                 DeviceSpan<ComplexType> d_out,
                 Stream stream = {}) const;
    /// @brief Device-memory multi-group overload (GPU backends, asynchronous on
    /// @p stream).
    template <BasebandDataType DataType>
    void execute(std::span<const DeviceSpan<const DataType>> d_groups,
                 DeviceSpan<ComplexType> d_out,
                 Stream stream = {}) const;

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
