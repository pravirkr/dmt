#pragma once

/**
 * @file baseband.hpp
 * @brief Baseband voltage format descriptor and the CohFDMT search
 * configuration.
 */

#include <array>
#include <complex>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "dmt/common/types.hpp"

namespace dmt {

/**
 * @brief Memory layout and sample encoding of a block of complex, dual-
 * polarisation baseband voltages.
 *
 * A block is a 4-D array over the axes
 * - `P`  polarisation (2),
 * - `RI` real/imaginary component (2, real first),
 * - `T`  time (the block's samples per subband),
 * - `F`  subband (the group's subbands, ascending frequency; descending
 *        with @ref descending),
 *
 * stored in the order given by @ref order, outermost axis first. Every
 * permutation of the four tokens is accepted, for example:
 *
 * | order     | used by                                           |
 * |-----------|---------------------------------------------------|
 * | `"FTPRI"` | GUPPI raw (GBT, Parkes, Breakthrough Listen)      |
 * | `"PRITF"` | LOFAR (one Xr/Xi/Yr/Yi stream per pol component)  |
 * | `"TFPRI"` | PSRDADA time-major (e.g. MeerKAT beamformer)      |
 *
 * Each element is one real number of @ref nbits bits. Elements are counted
 * in memory order; for nbits < 8 consecutive elements share a byte (see
 * @ref msb_first).
 *
 * Each subband is complex baseband centred on DC at its centre frequency
 * and critically sampled (sampling interval 1 / bw_sub), upper sideband
 * unless @ref lower_sideband is set.
 *
 * A band recorded with a negative channel width (e.g. GUPPI `CHAN_BW < 0`)
 * stores its subbands from the highest frequency down (@ref descending);
 * when the whole band is mirrored, each subband's spectrum is inverted as
 * well (@ref lower_sideband). The two are independent: set each as the
 * backend records the data (a known pulsar checks both). CohFDMT reads
 * either directly, with no reordering on the host.
 */
struct BasebandFormat {
    /// Axis order, outermost first: a permutation of "P", "RI", "T", "F".
    std::string order{"FTPRI"};
    /// Bits per real element: 2, 4 or 8 (integer codes), or 32 (float32;
    /// RI innermost, each (re, im) pair one std::complex<float>, as
    /// CohFDMT::execute() takes it; is_signed, msb_first and levels_2bit
    /// do not apply).
    SizeType nbits{8};
    /// 4/8-bit: two's complement (true) or offset binary (false; the value
    /// is code - 2^(nbits-1), e.g. uint8 - 128). Ignored for 2-bit.
    bool is_signed{true};
    /// Sub-byte packing: the first element of a byte sits in its most
    /// significant bits (true; GUPPI 4-bit, real in the high nibble) or its
    /// least significant bits (false; VDIF 2-bit).
    bool msb_first{true};
    /// 2-bit: value of each code 0..3 (default: VDIF offset binary).
    std::array<float, 4> levels_2bit{-3.3359F, -1.0F, 1.0F, 3.3359F};
    /// The F axis (and CohFDMTConfig::subband_groups) runs from the highest
    /// subband down instead of up. f_center and bw_sub (> 0) still describe
    /// the band.
    bool descending{false};
    /// Lower sideband: each subband's spectrum is frequency-inverted (its
    /// voltages are the complex conjugates of upper-sideband ones).
    bool lower_sideband{false};
};

/**
 * @brief Parameters of a CohFDMT (hybrid coherent + FDMT) search.
 *
 * Only the first six fields are required; the rest default to automatic
 * choices. Use C++20 designated initialisers, e.g.
 * @code
 * dmt::CohFDMTConfig cfg{.f_center = 1406.25F, .bw_sub = 2.9296875F,
 *                        .nsub = 64, .t_p = 10.0E-6F,
 *                        .dm_min = 50.0F, .dm_max = 60.0F};
 * @endcode
 */
struct CohFDMTConfig {
    /// Centre frequency of the whole band (all subbands), MHz.
    float f_center{};
    /// Bandwidth of one subband, MHz (> 0). The subband sampling interval
    /// is 1 / bw_sub.
    float bw_sub{};
    /// Number of subbands (all groups together).
    SizeType nsub{};
    /// Target detected time resolution, s. Rounded to n_p subband samples
    /// with n_p 2,3,5,7-smooth (see CohFDMTPlan::get_tsamp()).
    float t_p{};
    /// Lowest DM searched, pc cm^-3 (>= 0).
    float dm_min{};
    /// Highest DM searched, pc cm^-3 (>= dm_min).
    float dm_max{};
    /// Raw samples per subband the caller reads per block; 0 picks one.
    /// Rounded down to whole FFT blocks (see CohFDMTPlan::get_block_nsamps()).
    SizeType block_nsamps{0};
    /// Forward FFT length (a multiple of n_p); 0 picks one.
    SizeType nbin{0};
    /// Largest intra-channel dispersion smearing left by the coarse
    /// coherent grid, in output samples (tsamp). 1 matches Zackay & Ofek.
    float smear_tol{1.0F};
    /// Share of the channel filter's impulse-response energy allowed past
    /// the overlap kept on each side of every FFT block (0 < x < 1). It
    /// sets the filter's part of get_noverlap(): smaller is closer to an
    /// ideal filter and costs longer overlaps. 1e-4 leaves a ~1% amplitude
    /// tail, below 8-bit quantisation noise.
    float filter_leakage{1.0E-4F};
    /// Stride between fine FDMT delay trials; > 1 trades DM resolution for
    /// fewer output rows (for pulses wider than dt_step samples).
    SizeType dt_step{1};
    /// Normalise every channel to zero mean and unit variance before the
    /// FDMT (then get_effective_variance_grid() is the output variance).
    bool normalize{true};
    /// Zero baseband DC bin 0 of every subband's forward spectrum before
    /// channel power statistics and coherent dedispersion (suppresses raw
    /// recorder ADC DC spikes that land in the centre channel for odd n_p).
    bool remove_dc{false};
    /// Minimum surviving unnotched filter-power fraction in [0, 1] for a
    /// partially notched fine channel to stay live (0 disables auto-kill).
    /// Channels whose unnotched filter power drops strictly below this
    /// threshold are killed (`live[c] = 0`) so wide-boxcar variance grids
    /// stay calibrated.
    float min_notch_bw_frac{0.5F};
    /// Read every subband from its own offset
    /// (CohFDMTPlan::get_subband_read_offsets()): the offsets remove the
    /// dispersion delay at dm_min, so the block covers the sweep of
    /// dm_max - dm_min instead of dm_max. The caller fills each subband of
    /// a group's buffer from its own read position.
    bool skewed_input{false};
    /// Smallest share of the automatic block (excluding any extra FFT blocks
    /// added for the search lead-in on CohFDMTBoxcar) that is valid output
    /// (CohFDMTPlan::get_useful_fraction()), in [0, 1). On plain CohFDMT this
    /// equals get_stride_nsamps() / get_block_nsamps(); on CohFDMTBoxcar
    /// get_stride_nsamps() / get_block_nsamps() is lower by the lead-in share.
    /// The automatic block is raised to reach it (within max_memory_bytes); 0
    /// turns the floor off. An explicit block_nsamps is never changed.
    float min_useful_fraction{0.25F};
    /// Memory budget in bytes for the automatic block and the engine
    /// (CohFDMT::estimate_memory()); default 10 GiB, 0 = no limit. When it
    /// limits the block, take the block from CohFDMT::estimate_plan(): a
    /// CohFDMTPlan built alone may differ.
    SizeType max_memory_bytes{SizeType{10} << 30};
    /// Input layout and encoding.
    BasebandFormat format{};
    /// Subbands per input group (e.g. one group per GUPPI node file), in
    /// the input's subband order (ascending frequency, or descending with
    /// format.descending); must sum to nsub. Empty = one group.
    std::vector<SizeType> subband_groups;
};

/// @brief A sky-frequency range [f_lo, f_hi] in MHz.
struct FreqRange {
    double f_lo{};
    double f_hi{};
};

/// Most notch intervals one CohFDMTMask may make (see CohFDMTMask::notch).
inline constexpr SizeType kCohFDMTMaxNotchIntervals = 4096;

/**
 * @brief Per-call mask of a CohFDMT block. Empty spans mean no mask. Both
 * are read before execute() returns (device calls stay asynchronous).
 */
struct CohFDMTMask {
    /// Fine channels (nchans entries, low frequency first; 0 = killed),
    /// ANDed with the constructor's kill_mask.
    std::span<const uint8_t> channel;
    /// Sky-frequency ranges to remove: every bin of the long forward
    /// spectrum that overlaps a range is zeroed before the channel
    /// statistics, so a notched channel stays live with fewer bins. The
    /// ranges, merged and split at subband edges, may make at most
    /// kCohFDMTMaxNotchIntervals intervals.
    std::span<const FreqRange> notch;
};

/**
 * @brief Statistics of the last block a CohFDMT searched
 * (CohFDMT::get_block_stats()).
 *
 * Subband quantities are per subband in ascending frequency and per
 * polarisation, (nsub, 2), over the block_nsamps raw samples of each
 * subband as recorded (before a lower-sideband conjugation).
 */
struct CohFDMTBlockStats {
    /// (nchans, 2): mean power of each polarisation after the channel
    /// filter and the notch, low frequency first. Empty unless normalize.
    std::vector<float> channel_power;
    /// (nchans): 1 if the channel was searched: kept by both masks and,
    /// with normalize, not dead (zero power in both polarisations).
    std::vector<uint8_t> live;
    /// Number of live channels.
    SizeType nlive{};
    /// (nsub, 2): real elements (re and im each count) at the lowest or
    /// highest level of integer encodings, or non-finite real components
    /// sanitized to zero for nbits == 32 (complex64).
    std::vector<uint64_t> clip_count;
    /// (nsub, 2): mean complex voltage.
    std::vector<std::complex<float>> dc_mean;
    /// (nsub, 2): mean |voltage|^2.
    std::vector<float> power;
};

/**
 * @brief Memory a BasebandDechirp or BasebandFilterbank instance allocates, in
 * bytes (host memory on the CPU backend, device memory on a GPU backend,
 * `pinned` and `host_pinned` apart).
 */
struct BasebandMemoryUsage {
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

    bool operator==(const BasebandMemoryUsage&) const = default;
};

} // namespace dmt
