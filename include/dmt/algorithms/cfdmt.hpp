#pragma once

/**
 * @file cfdmt.hpp
 * @brief Coherent Fast Dispersion Measure Transform (CohFDMT): hybrid
 * coherent + FDMT dedispersion of baseband voltages.
 */

#include <complex>
#include <concepts>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

namespace dmt {

/**
 * @brief Plan and memory estimate chosen by CohFDMT::estimate_plan()
 * without allocating any engine buffers.
 */
struct CohFDMTPlanEstimate {
    /// The resolved plan (including any budget-fitted block length), identical
    /// to CohFDMT::get_plan().
    plans::CohFDMTPlan plan;
    /// Exact construction-time memory usage, identical to
    /// CohFDMT::estimate_memory().
    plans::CohFDMTMemoryUsage memory;
};

} // namespace dmt

namespace dmt::algorithms {

/// Input element types of CohFDMT::execute(): raw bytes decoded per the
/// config's BasebandFormat (nbits 2, 4 or 8), or std::complex<float>
/// samples (BasebandFormat::nbits = 32).
template <typename T>
concept BasebandDataType =
    ByteDataType<T> || std::same_as<T, std::complex<float>>;

/**
 * @brief Hybrid coherent/incoherent dedispersion search of recorded
 * dual-polarisation, subband-channelised baseband voltages.
 *
 * For each coarse DM trial the voltages are coherently dedispersed within
 * fine channels, detected to Stokes I (|X|^2 + |Y|^2) at tsamp ~ t_p,
 * aligned across channels and searched for the residual DM with a fine
 * FDMT (see plans::CohFDMTPlan for the geometry).
 *
 * **Usage (offline, block by block).** The engine is stateless: every
 * execute() processes one self-contained block of get_block_nsamps() raw
 * samples per subband. Advance the file read position by
 * get_stride_nsamps() samples between blocks (blocks overlap by the
 * dispersion sweep); the get_output_nsamps() valid samples per row of
 * consecutive blocks then tile the time axis:
 * @code
 * dmt::algorithms::CohFDMT search(cfg, dmt::Exec::cpu(8));
 * std::vector<float> dmt(search.get_dmt_size());
 * for (SizeType s0 = 0; s0 + search.get_block_nsamps() <= nsamps_file;
 *      s0 += search.get_stride_nsamps()) {
 *     read_block(s0, search.get_block_nsamps(), block); // caller's reader
 *     search.execute<int8_t>(block, dmt);
 *     // row i, sample j: DM plan.get_dm_grid_final()[i], arrival time at
 *     // plan.get_f_ref() of s0 * tbin + plan.get_output_time_offset()
 *     //     + j * plan.get_tsamp()
 * }
 * @endcode
 *
 * With `normalize` (the default) each polarisation of every channel is
 * divided by its own mean power in the block before the two are summed, and
 * the sum is scaled to zero mean and unit variance (the cross-polarisation
 * term included), so row i's noise variance is
 * plan.get_effective_variance_grid(1, live)[i] with `live` from
 * get_block_stats().
 *
 * **Masks.** A constructor kill_mask (nchans fine channels, low frequency
 * first, 0 = killed) and a per-call CohFDMTMask (channel mask, ANDed with
 * it, and sky-frequency ranges to notch) remove channels and bins. Killed
 * channels, and with `normalize` channels with no power in the block
 * (dead), are zero and leave the noise model: pass get_block_stats().live
 * to the plan's variance grid. A notched channel stays live and is
 * renormalised over its remaining bins.
 *
 * Runs on the backend chosen by the `Exec` constructor argument. Host memory
 * works on every backend; device memory (`DeviceSpan`) on GPU backends only,
 * asynchronous on the given Stream.
 *
 * **Threads and streams.** One instance owns one set of working buffers:
 * concurrent execute() calls from several threads are serialised, and
 * device calls on different streams are ordered by the engine (each waits
 * for the previous call's device work). Use one instance per thread or
 * stream to run blocks concurrently.
 */
class CohFDMT {
public:
    /**
     * @brief Builds the plan and allocates all working memory.
     * @param kill_mask Empty, or nchans fine channels (low frequency first;
     * 0 = killed) left out of every block.
     * @throws std::invalid_argument for an invalid config or kill_mask, an
     * unavailable backend, or memory (get_memory_usage().total()) over a
     * nonzero config.max_memory_bytes.
     */
    explicit CohFDMT(const CohFDMTConfig& config,
                     Exec exec                          = {},
                     std::span<const uint8_t> kill_mask = {});

    ~CohFDMT();
    CohFDMT(CohFDMT&&) noexcept;
    CohFDMT& operator=(CohFDMT&&) noexcept;
    CohFDMT(const CohFDMT&)            = delete;
    CohFDMT& operator=(const CohFDMT&) = delete;

    /// @brief The search geometry
    [[nodiscard]] const plans::CohFDMTPlan& get_plan() const noexcept;
    /// @brief Backend this instance runs on.
    [[nodiscard]] Backend backend() const noexcept;
    /// @brief OpenMP threads on the CPU; 1 on a GPU backend.
    [[nodiscard]] int nthreads() const noexcept;
    /// @brief Device ordinal used (GPU backend); -1 on the CPU backend.
    [[nodiscard]] int device() const noexcept;

    /// @brief Raw samples per subband per block (plan.get_block_nsamps())
    [[nodiscard]] SizeType get_block_nsamps() const noexcept;
    /// @brief Raw samples per subband between blocks
    [[nodiscard]] SizeType get_stride_nsamps() const noexcept;
    /// @brief Valid output samples per row per block
    [[nodiscard]] SizeType get_output_nsamps() const noexcept;
    /// @brief Input bytes of group @p igroup per block
    [[nodiscard]] SizeType get_input_size(SizeType igroup = 0) const;
    /// @brief Floats of the (ndm, output_nsamps) result
    [[nodiscard]] SizeType get_dmt_size() const noexcept;
    /// @brief Floats execute() needs in its output (== get_dmt_size())
    [[nodiscard]] SizeType get_buffer_size() const noexcept;
    /// @brief Memory allocated by the engine
    [[nodiscard]] plans::CohFDMTMemoryUsage get_memory_usage() const noexcept;
    /// @brief Human-readable summary: the plan (see CohFDMTPlan::summary()),
    /// then the engine (backend, threads or device, block geometry) and its
    /// memory breakdown.
    [[nodiscard]] std::string summary() const;

    /**
     * @brief Memory an instance built with these arguments would allocate,
     * computed without allocating it: equal to that instance's
     * get_memory_usage() after construction. A GPU backend needs the device
     * (it reads its shared-memory limit) but allocates no device buffers.
     * What a GPU host-memory execute() allocates on first use is reported
     * separately (neither in `total()`): pinned host memory in
     * `host_pinned`, and the device copies of its input and result, outside
     * max_memory_bytes, in `host_staging`.
     * @throws std::invalid_argument as the constructor would.
     */
    [[nodiscard]] static plans::CohFDMTMemoryUsage
    estimate_memory(const CohFDMTConfig& config,
                    Exec exec                          = {},
                    std::span<const uint8_t> kill_mask = {});

    /**
     * @brief Plan and memory estimate a CohFDMT built with these arguments
     * would choose, computed without allocating any engine buffers.
     *
     * Lets callers inspect the budget-fitted block length, stride, read
     * offsets and memory usage before sizing their own buffers or constructing
     * the engine. A GPU backend needs the device but allocates no device
     * buffers.
     * @throws std::invalid_argument or MemoryBudgetError as the constructor
     * would.
     */
    [[nodiscard]] static CohFDMTPlanEstimate
    estimate_plan(const CohFDMTConfig& config,
                  Exec exec                          = {},
                  std::span<const uint8_t> kill_mask = {});

    /**
     * @brief Memory of the smallest configuration that builds for these
     * arguments (ignoring config.max_memory_bytes, honoring
     * config.block_nsamps and config.min_useful_fraction): any positive
     * max_memory_bytes >= total() succeeds on this backend.
     * @throws std::invalid_argument as the constructor would (except budget).
     */
    [[nodiscard]] static plans::CohFDMTMemoryUsage
    estimate_minimum_memory(const CohFDMTConfig& config,
                            Exec exec                          = {},
                            std::span<const uint8_t> kill_mask = {});

    /**
     * @brief Statistics of the last block searched (zeros before the
     * first): channel powers, live channels and raw-sample counts (see
     * CohFDMTBlockStats). Waits for a device call's work to finish.
     */
    [[nodiscard]] CohFDMTBlockStats get_block_stats() const;

    /**
     * @brief Searches one block given as a single span (one subband group).
     *
     * @tparam DataType char, int8_t or uint8_t (ByteDataType); the bytes are
     * decoded per the config's BasebandFormat (the type does not select the
     * signedness). Or std::complex<float> when the format's nbits is 32:
     * the samples in the same order, get_input_size() / 8 of them.
     * @throws std::invalid_argument when DataType does not match nbits.
     * @param data_in get_input_size() bytes in the configured order.
     * @param dmt At least get_dmt_size() floats: (ndm, output_nsamps), row i
     * the DM plan.get_dm_grid_final()[i].
     * @throws std::invalid_argument on a size mismatch.
     */
    template <BasebandDataType DataType>
    void execute(std::span<const DataType> data_in, std::span<float> dmt) const;

    /// @brief execute() with a per-call mask for this block (see
    /// CohFDMTMask; @throws std::invalid_argument for a bad mask).
    template <BasebandDataType DataType>
    void execute(std::span<const DataType> data_in,
                 std::span<float> dmt,
                 const CohFDMTMask& mask) const;

    /**
     * @brief Searches one block given as one span per subband group (e.g.
     * one GUPPI node file each), in the config's subband_groups order.
     */
    template <BasebandDataType DataType>
    void execute(std::span<const std::span<const DataType>> groups,
                 std::span<float> dmt) const;
    /// @brief Groups with a per-call mask.
    template <BasebandDataType DataType>
    void execute(std::span<const std::span<const DataType>> groups,
                 std::span<float> dmt,
                 const CohFDMTMask& mask) const;

    /**
     * @brief Device-memory execute() (GPU backends), asynchronous on
     * @p stream.
     */
    template <BasebandDataType DataType>
    void execute(DeviceSpan<const DataType> d_data_in,
                 DeviceSpan<float> d_dmt,
                 Stream stream = {}) const;
    /// @brief Device-memory execute() with a per-call mask (host spans).
    template <BasebandDataType DataType>
    void execute(DeviceSpan<const DataType> d_data_in,
                 DeviceSpan<float> d_dmt,
                 const CohFDMTMask& mask,
                 Stream stream = {}) const;

    /// @brief Device-memory execute() with one span per subband group.
    template <BasebandDataType DataType>
    void execute(std::span<const DeviceSpan<const DataType>> d_groups,
                 DeviceSpan<float> d_dmt,
                 Stream stream = {}) const;
    /// @brief Device groups with a per-call mask (host spans).
    template <BasebandDataType DataType>
    void execute(std::span<const DeviceSpan<const DataType>> d_groups,
                 DeviceSpan<float> d_dmt,
                 const CohFDMTMask& mask,
                 Stream stream = {}) const;

    /**
     * @brief Searches the last block of a stream, of which only the first
     * @p n_valid raw samples per subband are data.
     *
     * @p data_in is a whole block, as for execute(), read from the block
     * start; samples from @p n_valid on are ignored and searched as zeros
     * (whatever the encoding). With skewed_input subband s is read from its
     * own offset, so its first n_valid - get_subband_read_offsets()[s]
     * samples are data. With `normalize` the channel powers and block
     * statistics cover the data only.
     *
     * @param n_valid 1 to get_block_nsamps() plus the largest subband read
     * offset (which is a whole block).
     * @return The leading output samples per row that depend on data only,
     * up to the channel filter's leakage as between consecutive blocks (0
     * to get_output_nsamps()); the rest of each row is written too.
     * @throws std::invalid_argument on a size mismatch or @p n_valid out of
     * range.
     */
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const DataType> data_in,
                          SizeType n_valid,
                          std::span<float> dmt) const;
    /// @brief execute_tail() with a per-call mask.
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const DataType> data_in,
                          SizeType n_valid,
                          std::span<float> dmt,
                          const CohFDMTMask& mask) const;
    /// @brief execute_tail() with one span per subband group.
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const std::span<const DataType>> groups,
                          SizeType n_valid,
                          std::span<float> dmt) const;
    /// @brief Groups with a per-call mask.
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const std::span<const DataType>> groups,
                          SizeType n_valid,
                          std::span<float> dmt,
                          const CohFDMTMask& mask) const;
    /// @brief Device-memory execute_tail() (GPU backends), asynchronous on
    /// @p stream.
    template <BasebandDataType DataType>
    SizeType execute_tail(DeviceSpan<const DataType> d_data_in,
                          SizeType n_valid,
                          DeviceSpan<float> d_dmt,
                          Stream stream = {}) const;
    /// @brief Device-memory execute_tail() with a per-call mask.
    template <BasebandDataType DataType>
    SizeType execute_tail(DeviceSpan<const DataType> d_data_in,
                          SizeType n_valid,
                          DeviceSpan<float> d_dmt,
                          const CohFDMTMask& mask,
                          Stream stream = {}) const;
    /// @brief Device-memory execute_tail() with one span per subband group.
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                          SizeType n_valid,
                          DeviceSpan<float> d_dmt,
                          Stream stream = {}) const;
    /// @brief Device groups with a per-call mask.
    template <BasebandDataType DataType>
    SizeType execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                          SizeType n_valid,
                          DeviceSpan<float> d_dmt,
                          const CohFDMTMask& mask,
                          Stream stream = {}) const;

    template <BasebandDataType DataType,
              typename Alloc1 = std::allocator<DataType>,
              typename Alloc2 = std::allocator<float>>
    void execute(const std::vector<DataType, Alloc1>& data_in,
                 std::vector<float, Alloc2>& dmt) const {
        execute<DataType>(std::span<const DataType>(data_in),
                          std::span<float>(dmt));
    }

private:
    class Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace dmt::algorithms
