#pragma once

// Private engine interfaces: one abstract class per algorithm, implemented
// once per backend (lib/cpu/*_cpu.cpp, lib/cuda/*_cuda.cu). The public classes
// in include/dmt/algorithms/ own the plan and one engine, validate the
// backend and forward to it; nothing here includes a GPU runtime header.
//
// Device-memory entry points have throwing defaults, so a host-only engine
// (the CPU) implements only the host half.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dmt/algorithms/baseband_dechirp.hpp"
#include "dmt/algorithms/baseband_filterbank.hpp"
#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/ddmt_fft.hpp"
#include "dmt/algorithms/fdmt.hpp"
#include "dmt/common/backend.hpp"
#include "dmt/common/baseband.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/baseband_layout.hpp"
#include "lib/internal/beam_state_internal.hpp"
#include "lib/internal/fdmt_search.hpp"

namespace dmt::algorithms::detail {

// The backend lib/cuda/ is compiled for: DMT_ENABLE_CUDA (nvcc) or
// DMT_ENABLE_HIP (hip-clang, through lib/cuda/gpu_compat.cuh); DMT_ENABLE_GPU
// is set with either.
#ifdef DMT_ENABLE_HIP
inline constexpr Backend kGPUBackend = Backend::kHIP;
#elif defined(DMT_ENABLE_CUDA)
inline constexpr Backend kGPUBackend = Backend::kCUDA;
#endif

/// Throws std::invalid_argument: `what` needs device memory, which the
/// `backend` engine does not have.
[[noreturn]] void throw_no_device_memory(std::string_view what,
                                         Backend backend);

/// Throws std::invalid_argument naming available_backends(): `algorithm` was
/// asked for a backend this build does not contain.
[[noreturn]] void throw_unavailable(std::string_view algorithm,
                                    Backend backend);

/// Throws std::invalid_argument if a DeviceSpan states a device other than
/// the engine's.
void check_device(const Device& view,
                  Backend backend,
                  int device,
                  std::string_view what);

/// True for DeviceSpan, false for std::span: facade code shared by the host and
/// the device overloads.
template <class Span>
inline constexpr bool kIsDeviceSpan = requires(const Span& s) { s.device; };

/// The byte spans of one block's device groups, each checked to be on
/// `where` (`what` names the call, `who` the class).
template <typename DataType>
[[nodiscard]] std::vector<DeviceSpan<const uint8_t>>
as_baseband_byte_groups(std::span<const DeviceSpan<const DataType>> groups,
                        const Device& where,
                        std::string_view who,
                        std::string_view what) {
    std::vector<DeviceSpan<const uint8_t>> bytes;
    bytes.reserve(groups.size());
    for (const auto& g : groups) {
        check_device(g.device, where.backend, where.id, what);
        bytes.push_back(utils::as_baseband_bytes(g, who));
    }
    return bytes;
}

/// Limits `engine` to a block's first n_valid samples for one scope.
template <class Engine> class [[nodiscard]] ValidSamplesGuard {
public:
    ValidSamplesGuard(Engine& engine, SizeType n_valid) noexcept
        : m_engine(engine) {
        m_engine.set_valid_nsamps(n_valid);
    }
    ~ValidSamplesGuard() noexcept {
        m_engine.set_valid_nsamps(std::numeric_limits<SizeType>::max());
    }
    ValidSamplesGuard(const ValidSamplesGuard&)            = delete;
    ValidSamplesGuard& operator=(const ValidSamplesGuard&) = delete;
    ValidSamplesGuard(ValidSamplesGuard&&)                 = delete;
    ValidSamplesGuard& operator=(ValidSamplesGuard&&)      = delete;

private:
    Engine& m_engine;
};

/// Runs `f` when the scope ends.
template <class F> class [[nodiscard]] ScopeExit {
public:
    explicit ScopeExit(F f) noexcept : m_f(std::move(f)) {}
    ~ScopeExit() noexcept { m_f(); }
    ScopeExit(const ScopeExit&)            = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ScopeExit(ScopeExit&&)                 = delete;
    ScopeExit& operator=(ScopeExit&&)      = delete;

private:
    F m_f;
};

// GPU host-memory D2H staging parameters (shared by ChunkedStager and the
// memory estimators so the threshold and pinned footprint cannot drift).
// GPU backends stage on one host thread: two pinned chunks, used for
// results of at least that size.
inline constexpr SizeType kHostStagingChunkBytes = SizeType{8} << 20;

[[nodiscard]] constexpr SizeType
host_staging_pinned_bytes(SizeType output_bytes) noexcept {
    const SizeType need = SizeType{2} * kHostStagingChunkBytes;
    return output_bytes >= need ? need : 0;
}

[[nodiscard]] constexpr bool fits_memory_budget(SizeType required,
                                                SizeType budget) noexcept {
    return budget == 0 || required <= budget;
}

[[nodiscard]] constexpr double bytes_to_mib(SizeType bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(SizeType{1} << 20U);
}

[[nodiscard]] constexpr double bytes_to_gib(SizeType bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(SizeType{1} << 30U);
}

// ---------------------------------------------------------------------------
// FDMT and FDMT-FFT: what the two tree engines share
// ---------------------------------------------------------------------------

class TreeEngine : public BeamStateEngine {
public:
    // Search: hands rows to `sink` without writing an output plane. FDMT
    // passes them chunk by chunk. FDMT-FFT (valid mode) passes each
    // overlap-save segment's DM rows (level niters, materialized) in
    // input-stream sample coordinates: output sample o of a block is stream
    // sample block_start - latency + o, and the first `latency` output samples
    // of a stream (before sample 0) are dropped.
    virtual void execute_search(std::span<const float> waterfall,
                                FDMTSearchSink& sink) = 0;
    virtual void execute_search(std::span<const uint8_t> waterfall_packed,
                                SizeType nbits,
                                FDMTSearchSink& sink) = 0;
    virtual void execute_search(DeviceSpan<const float> /*waterfall*/,
                                FDMTSearchSink& /*sink*/,
                                Stream /*stream*/) {
        no_device_memory(" search device execution");
    }
    virtual void execute_search(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                                SizeType /*nbits*/,
                                FDMTSearchSink& /*sink*/,
                                Stream /*stream*/) {
        no_device_memory(" packed search device execution");
    }
    /// Host search of one all-zero input block of the search bit depth
    /// (drain() padding) without reading or staging one, where
    /// search_zero_supported(); the result equals execute_search() on such a
    /// block.
    [[nodiscard]] virtual bool search_zero_supported() const noexcept {
        return false;
    }
    virtual void execute_search_zero(FDMTSearchSink& /*sink*/) {
        throw std::logic_error("zero-block search not supported");
    }
    /// Short final block (execute_tail(), drain(tail, n_tail)): the samples
    /// per channel row that are data. Later ones read as zero, in the
    /// transform and in the history it keeps. SIZE_MAX (the default) reads
    /// whole blocks.
    virtual void set_valid_nsamps(SizeType n_valid) noexcept = 0;

    // Host memory: every backend.
    virtual void execute(std::span<const float> waterfall,
                         std::span<float> dmt)                           = 0;
    virtual void reset(std::span<const float> waterfall,
                       std::span<float> dmt)                             = 0;
    virtual void reset(std::span<const uint8_t> waterfall_packed,
                       SizeType nbits,
                       std::span<float> dmt)                             = 0;
    [[nodiscard]] virtual std::span<const float> view_level_data() const = 0;
    [[nodiscard]] virtual algorithms::FDMTSubbandView
    view_subband(SizeType subband_idx) const              = 0;
    virtual void save_history(std::span<float> out) const = 0;
    virtual void load_history(std::span<const float> in)  = 0;

    // Device memory: GPU backends.
    virtual void execute(DeviceSpan<const float> /*waterfall*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        no_device_memory("::execute");
    }
    virtual void reset(DeviceSpan<const float> /*waterfall*/,
                       DeviceSpan<float> /*dmt*/,
                       Stream /*stream*/) {
        no_device_memory("::reset");
    }
    virtual void reset(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                       SizeType /*nbits*/,
                       DeviceSpan<float> /*dmt*/,
                       Stream /*stream*/) {
        no_device_memory("::reset");
    }
    [[nodiscard]] virtual DeviceSpan<const float>
    view_level_data_device() const {
        no_device_memory("::view_level_data_device");
    }
    [[nodiscard]] virtual algorithms::FDMTSubbandDeviceView
    view_subband_device(SizeType /*subband_idx*/) const {
        no_device_memory("::view_subband_device");
    }
    virtual void save_history(DeviceSpan<float> /*out*/,
                              Stream /*stream*/) const {
        no_device_memory("::save_history");
    }
    virtual void load_history(DeviceSpan<const float> /*in*/,
                              Stream /*stream*/) {
        no_device_memory("::load_history");
    }

    // Stepper. `stream` is always empty on the CPU (the facade checks).
    virtual void advance(SizeType levels, Stream stream)                    = 0;
    virtual void advance_until_remaining(SizeType remaining, Stream stream) = 0;
    virtual void finalize(Stream stream)                                    = 0;
    [[nodiscard]] virtual SizeType current_level() const noexcept           = 0;
    [[nodiscard]] virtual SizeType num_subbands() const                     = 0;
    [[nodiscard]] virtual bool is_finished() const noexcept                 = 0;

    /// Clears the history and restarts the search stream at sample 0.
    virtual void reset_search_history(Stream /*stream*/) { reset_history(); }
    virtual void reset_history() noexcept = 0;
    /// Floats of save_history(); 0 where the mode keeps no history.
    [[nodiscard]] virtual SizeType history_state_size() const noexcept = 0;

    /// Allocates the working buffers of an engine built with
    /// defer_allocation (a no-op once allocated); the reported memory usage
    /// is unchanged.
    virtual void allocate() = 0;
    /// Human-readable transform path chosen for this engine (never empty).
    [[nodiscard]] virtual std::string selected_path() const = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
    /// Class name in error messages.
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    /// throw_no_device_memory() for name() + `call`.
    [[noreturn]] void no_device_memory(std::string_view call) const;
};

// ---------------------------------------------------------------------------
// FDMT
// ---------------------------------------------------------------------------

/// Transform path of an FDMT engine (private: chosen automatically by
/// default, or pinned by the FDMTBoxcar search list and internal tests).
enum class FDMTPath : uint8_t {
    kAuto,     ///< choose the fastest path that fits max_memory_bytes
    kTree,     ///< plain tree (CPU: no skewed window; GPU: no direct/skewed)
    kDirect,   ///< GPU unskewed direct levels / top (CPU: alias of kTree)
    kSkewed,   ///< skewed-window path (CPU: FDMTSkewCpu; GPU: skewed direct /
               ///< windowed top)
    kWindowed, ///< reported by GPU subband search with windowed top
};

[[nodiscard]] constexpr bool is_skewed_path(FDMTPath path) noexcept {
    return path == FDMTPath::kSkewed || path == FDMTPath::kWindowed;
}

struct FDMTEngineConfig {
    bool use_box_smearing{true};
    FDMTMode mode{FDMTMode::kValid};
    SizeType nbeams{1};
    SizeType fuse_levels{algorithms::kFDMTAutoFuse};
    bool int_tree{true};
    Exec exec{};
    SizeType chunk_nsamps{0};           ///< 0: automatic (see fdmt_chunk.hpp)
    SizeType max_fuse_levels{SIZE_MAX}; ///< Private search boundary.
    /// The search reads levels below the root (subband search), so they must
    /// be materialised (no direct top, see fdmt_direct.hpp).
    bool search_upper_levels{false};
    SizeType search_nbits{
        32}; ///< Exact dyadic integer search; ordinary FDMT unchanged.
    /// Memory budget of everything the engine allocates
    /// (FDMTMemoryUsage::total(); see algorithms::kFDMTDefaultMaxMemory).
    SizeType max_memory_bytes{algorithms::kFDMTDefaultMaxMemory};
    /// Private: requested transform path (kAuto selects by budget).
    FDMTPath path{FDMTPath::kAuto};
    /// Private (GPU): largest top-level ring in bytes (0: from the budget).
    /// try_make_fdmt_gpu() lowers it when the larger ring does not fit.
    SizeType max_top_ring_bytes{0};
    /// Private (GPU): the engine only runs execute_search() (FDMTBoxcar),
    /// which never writes a full-block root plane, so the root output is
    /// exempt from the 32-bit extent check; root-writing calls then throw.
    bool search_only{false};
    /// Private: build the engine's tables and size every working buffer
    /// (get_memory_usage()), but allocate the buffers only on allocate().
    /// Memory estimates and budget searches build engines this way.
    bool defer_allocation{false};
    /// Private (CohFDMTBoxcar): every driven search starts at sample 0 after
    /// reset_history() and flushes at end of call, so inter-call carry history
    /// is never read and can be omitted (along with per-trial frontier
    /// tracking), and GPU results can be stashed into a bounded multi-trial
    /// batch.
    bool stateless_scorer{false};
};

/// The view (host or device) of subband `idx` of a level: its grid's
/// metadata around `data`.
template <typename View>
[[nodiscard]] View make_subband_view(const plans::FDMTCoordGrid& grid,
                                     SizeType idx,
                                     SizeType nsamps,
                                     decltype(View::data) data) {
    return {
        .data        = data,
        .subband_idx = idx,
        .ndt         = grid.ndt,
        .nsamps      = nsamps,
        .f_start     = grid.f_start,
        .f_end       = grid.f_end,
        .dt_grid     = grid.dt_grid,
        .chan_begin  = grid.chan_begin,
        .chan_end    = grid.chan_end,
        .staggered   = grid.staggered,
    };
}

class FDMTEngine : public TreeEngine {
public:
    using TreeEngine::execute;

    /// Level-0 rows (beam * nchans + channel) whose `keep` byte is 0 read as
    /// zero in later execute_search() calls, and packed rows whose byte is 2
    /// read as the code `fill` (FDMTInputPacked); nullptr reads every row. On
    /// a GPU the bytes must stay valid until the queued kernels finish.
    /// Returns false (and ignores `keep`) where unsupported.
    virtual bool set_search_keep(const uint8_t* /*keep*/, float /*fill*/) {
        return false;
    }

    virtual void execute(std::span<const uint8_t> waterfall_packed,
                         SizeType nbits,
                         std::span<float> dmt) = 0;
    virtual void execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                         SizeType /*nbits*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        no_device_memory("::execute");
    }

    [[nodiscard]] virtual SizeType get_fuse_levels() const noexcept  = 0;
    [[nodiscard]] virtual SizeType get_chunk_nsamps() const noexcept = 0;
    [[nodiscard]] virtual algorithms::FDMTMemoryUsage
    get_memory_usage() const noexcept                 = 0;
    [[nodiscard]] virtual std::string summary() const = 0;
    /// The transform path this engine built.
    [[nodiscard]] virtual FDMTPath path() const noexcept = 0;
    /// The search's transform path when it differs from the plain tree
    /// (GPU direct levels and direct top), e.g. "direct levels 0-3, direct
    /// top 5 -> 9"; empty otherwise.
    [[nodiscard]] virtual std::string search_path() const { return {}; }
    /// "tree", "fused 0-F", "direct levels ...", or "skewed ...".
    [[nodiscard]] std::string selected_path() const override {
        auto p = search_path();
        if (!p.empty()) {
            return p;
        }
        const SizeType f = get_fuse_levels();
        return f > 0 ? ("fused 0-" + std::to_string(f)) : std::string("tree");
    }
    /// Number of lowest tree levels computed directly from level-0 sums
    /// (0 when running the plain or fused tree path).
    [[nodiscard]] virtual SizeType direct_levels() const noexcept { return 0; }
    /// Search latency of execute_search(): input samples that a stream
    /// sample waits for before every searched row has emitted it (the
    /// largest row lag of a subband search on the skewed paths; 0 otherwise).
    [[nodiscard]] virtual uint64_t search_latency() const noexcept { return 0; }

    /// Extra state bytes the first multi-beam stepper reset() would add.
    [[nodiscard]] virtual SizeType stepper_state_bytes() const noexcept {
        return 0;
    }

protected:
    [[nodiscard]] std::string_view name() const noexcept final {
        return "FDMT";
    }
};

/// Outcome of building an FDMT engine within cfg.max_memory_bytes.
/// On success, `engine` is non-null. On budget overflow, `engine` is null,
/// `needed` is the smallest total bytes among the tried configurations
/// (SIZE_MAX if none could be built), and `error` describes the failure.
/// Non-budget errors (invalid parameters, 32-bit extent limits) still throw.
struct FDMTEngineAttempt {
    std::unique_ptr<FDMTEngine> engine;
    SizeType needed{0};
    std::string error;
};

// The plan outlives the engine (both are owned by the FDMT facade).
FDMTEngineAttempt try_make_fdmt_cpu(const plans::FDMTPlan& plan,
                                    const FDMTEngineConfig& cfg);
FDMTEngineAttempt try_make_fdmt_gpu(const plans::FDMTPlan& plan,
                                    const FDMTEngineConfig& cfg);
std::unique_ptr<FDMTEngine> make_fdmt_cpu(const plans::FDMTPlan& plan,
                                          const FDMTEngineConfig& cfg);
std::unique_ptr<FDMTEngine> make_fdmt_gpu(const plans::FDMTPlan& plan,
                                          const FDMTEngineConfig& cfg);
/// try_make_fdmt_cpu() or _gpu() per cfg.exec; `who` names the caller when the
/// backend is not built in.
FDMTEngineAttempt try_make_fdmt(std::string_view who,
                                const plans::FDMTPlan& plan,
                                const FDMTEngineConfig& cfg);
/// GPU: the automatic chunk whose two state halves fit the fixed 96 MiB cache
/// target (fdmt_cache_chunk()) for this plan and config; 0 when none fits.
SizeType fdmt_gpu_cache_chunk(const plans::FDMTPlan& plan,
                              const FDMTEngineConfig& cfg);

// ---------------------------------------------------------------------------
// DDMT
// ---------------------------------------------------------------------------

struct DDMTEngineConfig {
    SizeType nbeams{1};
    Exec exec{};
    // Memory budget in bytes (0 = unlimited).
    SizeType max_memory_bytes{kDDMTDefaultMaxMemory};
    // Estimate-only engine: buffers are sized, never allocated (estimate()).
    bool defer_allocation{false};
    // SDMT GPU: run the shared-sum kernel whenever its programs fit, even
    // where the DDMT kernel is estimated faster (for small-plan tests).
    bool force_shared_sums{false};
};

class DDMTEngine : public BeamStateEngine {
public:
    // Host memory: every backend.
    virtual void execute(std::span<const float> waterfall,
                         std::span<float> dmt)              = 0;
    virtual void execute(std::span<const uint8_t> waterfall_packed,
                         SizeType nsamps,
                         std::span<int32_t> dmt)            = 0;
    virtual void execute_time_major(std::span<const uint8_t> filterbank_packed,
                                    SizeType nsamps,
                                    std::span<int32_t> dmt) = 0;
    virtual void save_history(std::span<float> out) const   = 0;
    virtual void save_history(std::span<uint8_t> out) const = 0;
    virtual void load_history(std::span<const float> in)    = 0;
    virtual void load_history(std::span<const uint8_t> in)  = 0;

    // Device memory: GPU backends.
    virtual void execute(DeviceSpan<const float> /*waterfall*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        throw_no_device_memory("DDMT::execute", backend());
    }
    virtual void execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                         SizeType /*nsamps*/,
                         DeviceSpan<int32_t> /*dmt*/,
                         Stream /*stream*/) {
        throw_no_device_memory("DDMT::execute", backend());
    }
    virtual void
    execute_time_major(DeviceSpan<const uint8_t> /*filterbank_packed*/,
                       SizeType /*nsamps*/,
                       DeviceSpan<int32_t> /*dmt*/,
                       Stream /*stream*/) {
        throw_no_device_memory("DDMT::execute_time_major", backend());
    }
    virtual void save_history(DeviceSpan<float> /*out*/,
                              Stream /*stream*/) const {
        throw_no_device_memory("DDMT::save_history", backend());
    }
    virtual void save_history(DeviceSpan<uint8_t> /*out*/,
                              Stream /*stream*/) const {
        throw_no_device_memory("DDMT::save_history", backend());
    }
    virtual void load_history(DeviceSpan<const float> /*in*/,
                              Stream /*stream*/) {
        throw_no_device_memory("DDMT::load_history", backend());
    }
    virtual void load_history(DeviceSpan<const uint8_t> /*in*/,
                              Stream /*stream*/) {
        throw_no_device_memory("DDMT::load_history", backend());
    }

    [[nodiscard]] virtual SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept            = 0;
    virtual void reset_history() noexcept                              = 0;
    [[nodiscard]] virtual SizeType history_state_size() const noexcept = 0;

    // Host-path chunk length in input samples (GPU; stored but unused on
    // the CPU). 0 restores the default.
    virtual void set_gulp_size(SizeType gulp_size)                      = 0;
    [[nodiscard]] virtual SizeType get_gulp_size() const noexcept       = 0;
    [[nodiscard]] virtual DDMTMemoryUsage memory_usage() const noexcept = 0;
    // Estimate-only engines: what calls of `nsamps` samples hold.
    [[nodiscard]] virtual DDMTMemoryEstimate estimate(SizeType nsamps) = 0;
    [[nodiscard]] virtual std::string selected_path() const            = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
};

std::unique_ptr<DDMTEngine> make_ddmt_cpu(const plans::DDMTPlan& plan,
                                          const DDMTEngineConfig& cfg);
std::unique_ptr<DDMTEngine> make_ddmt_gpu(const plans::DDMTPlan& plan,
                                          const DDMTEngineConfig& cfg);
// SDMT: exact shared-partial-sum engines (same interface as DDMT).
std::unique_ptr<DDMTEngine> make_sdmt_cpu(const plans::DDMTPlan& plan,
                                          const DDMTEngineConfig& cfg);
std::unique_ptr<DDMTEngine> make_sdmt_gpu(const plans::DDMTPlan& plan,
                                          const DDMTEngineConfig& cfg);
// ---------------------------------------------------------------------------
// DDMTFFT
// ---------------------------------------------------------------------------

struct DDMTFFTEngineConfig {
    SizeType nbeams{1};
    Exec exec{};
    DDMTFFTOptions options{}; // method resolved by the facade (never kAuto)
    // Longest overlap-save transform length (0: default budget).
    SizeType max_segment{0};
    // Estimate-only engine: buffers are sized, never allocated (estimate()).
    bool defer_allocation{false};
};

class DDMTFFTEngine : public BeamStateEngine {
public:
    // Host memory: every backend.
    virtual void execute(std::span<const float> waterfall,
                         std::span<float> dmt)            = 0;
    virtual void execute(std::span<const uint8_t> waterfall_packed,
                         SizeType nsamps,
                         std::span<float> dmt)            = 0;
    virtual void execute_time_major(std::span<const uint8_t> filterbank_packed,
                                    SizeType nsamps,
                                    std::span<float> dmt) = 0;
    virtual void save_history(std::span<float> out) const = 0;
    virtual void load_history(std::span<const float> in)  = 0;

    // Device memory: GPU backends.
    virtual void execute(DeviceSpan<const float> /*waterfall*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        throw_no_device_memory("DDMTFFT::execute", backend());
    }
    virtual void execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                         SizeType /*nsamps*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        throw_no_device_memory("DDMTFFT::execute", backend());
    }
    virtual void
    execute_time_major(DeviceSpan<const uint8_t> /*filterbank_packed*/,
                       SizeType /*nsamps*/,
                       DeviceSpan<float> /*dmt*/,
                       Stream /*stream*/) {
        throw_no_device_memory("DDMTFFT::execute_time_major", backend());
    }
    virtual void save_history(DeviceSpan<float> /*out*/,
                              Stream /*stream*/) const {
        throw_no_device_memory("DDMTFFT::save_history", backend());
    }
    virtual void load_history(DeviceSpan<const float> /*in*/,
                              Stream /*stream*/) {
        throw_no_device_memory("DDMTFFT::load_history", backend());
    }

    [[nodiscard]] virtual SizeType
    get_output_nsamps(SizeType input_nsamps) const noexcept            = 0;
    virtual void reset_history() noexcept                              = 0;
    [[nodiscard]] virtual SizeType history_state_size() const noexcept = 0;
    [[nodiscard]] virtual SizeType max_delay() const noexcept          = 0;
    /// "nufft", "piecewise_nufft" or "brute": how the grid's trials are
    /// summed, the same on every backend (a GPU engine transforms a run
    /// too long for shared memory as equal NUFFT sub-runs).
    [[nodiscard]] virtual std::string_view method_used() const noexcept = 0;
    /// Final trial DMs evaluated by this engine (exact arithmetic progression
    /// on NUFFT runs; requested plan DMs on brute-force trials).
    [[nodiscard]] virtual const std::vector<double>&
    dm_grid_final() const noexcept                                         = 0;
    [[nodiscard]] virtual DDMTFFTMemoryUsage memory_usage() const noexcept = 0;
    // Estimate-only engines: sizes what a cold stream of calls of `nsamps`
    // holds once warm, replaying the calls' buffer requests.
    [[nodiscard]] virtual DDMTFFTMemoryEstimate estimate(SizeType nsamps) = 0;
    [[nodiscard]] virtual std::string selected_path() const               = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
};

/// method_used() of an engine running `nruns` NUFFT runs plus `nbrute`
/// brute-force trials.
[[nodiscard]] inline std::string_view
ddmt_fft_method_used(SizeType nruns, SizeType nbrute) noexcept {
    if (nruns == 0) {
        return "brute";
    }
    return (nruns == 1 && nbrute == 0) ? "nufft" : "piecewise_nufft";
}

std::unique_ptr<DDMTFFTEngine>
make_ddmt_fft_cpu(const plans::DDMTPlan& plan, const DDMTFFTEngineConfig& cfg);
std::unique_ptr<DDMTFFTEngine>
make_ddmt_fft_gpu(const plans::DDMTPlan& plan, const DDMTFFTEngineConfig& cfg);

// ---------------------------------------------------------------------------
// FDMT-FFT
// ---------------------------------------------------------------------------

struct FDMTFFTEngineConfig {
    bool use_box_smearing{true};
    FDMTMode mode{FDMTMode::kValid};
    SizeType nbeams{1};
    Exec exec{};
    // Fractional merge delays (fdmt_fft_common.hpp); false only for
    // FDMT-equivalence tests.
    bool fractional_delays{true};
    // Per channel, 1 = keep (empty: keep all); killed channels read as zero.
    std::vector<uint8_t> kill_mask;
    // Longest overlap-save transform execute() may use (0: no cap). The
    // memory budget sets it.
    SizeType max_segment{0};
    // Maximum root DM trials processed per tree+C2R pass (0: all ndms).
    SizeType max_dm_batch{0};
    // Maximum frequency bins per tree slab for inner stage buffers (0: auto
    // L2).
    SizeType max_slab_bins{0};
    // Target elements per strip-mined GPU FFT batch (0: default 32M).
    SizeType max_strip_elems{0};
    // The engine drives a boxcar search (execute_search()): allocate the
    // search's row buffer at construction, so memory_usage() is complete
    // before the first block (the budget compares against it).
    bool search{false};
    // Packed bit depth and mean for fused `code - search_mean` boxcar search
    // (32: float32 input).
    SizeType search_nbits{32};
    float search_mean{0.0F};
    // Size every buffer (memory_usage() reports them) but allocate them
    // only on allocate(): the memory estimate and the budget search.
    bool defer_allocation{false};
};

class FDMTFFTEngine : public TreeEngine {
public:
    using TreeEngine::execute;

    [[nodiscard]] virtual bool stages_host_input() const noexcept {
        return false;
    }
    [[nodiscard]] virtual SizeType host_staging_bytes() const noexcept {
        return 0;
    }
    [[nodiscard]] virtual SizeType search_nbits() const noexcept { return 32; }
    /// Engine-owned buffers (output: the caller's DM-time plane).
    [[nodiscard]] virtual FDMTMemoryUsage memory_usage() const noexcept = 0;
    /// Output samples per overlap-save segment (the search chunk).
    [[nodiscard]] virtual SizeType segment_nsamps() const noexcept = 0;

    // Packed input is (nbeams, nchans, row bytes) at `nbits` (LSB first), or
    // with `time_major` (nbeams, nsamps, sample bytes), as FDMT's and DDMT's
    // packed layouts.
    virtual void execute(std::span<const uint8_t> packed,
                         SizeType nbits,
                         bool time_major,
                         std::span<float> dmt) = 0;
    virtual void execute(DeviceSpan<const uint8_t> /*packed*/,
                         SizeType /*nbits*/,
                         bool time_major,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
        no_device_memory(time_major ? "::execute_time_major" : "::execute");
    }

protected:
    [[nodiscard]] std::string_view name() const noexcept final {
        return "FDMTFFT";
    }
};

std::unique_ptr<FDMTFFTEngine>
make_fdmt_fft_cpu(const plans::FDMTPlan& plan, const FDMTFFTEngineConfig& cfg);
std::unique_ptr<FDMTFFTEngine>
make_fdmt_fft_gpu(const plans::FDMTPlan& plan, const FDMTFFTEngineConfig& cfg);
/// The engine of cfg.exec's backend (`who` as in try_make_fdmt()).
std::unique_ptr<FDMTFFTEngine> make_fdmt_fft(std::string_view who,
                                             const plans::FDMTPlan& plan,
                                             const FDMTFFTEngineConfig& cfg);

// ---------------------------------------------------------------------------
// CohFDMT
// ---------------------------------------------------------------------------

/// GPU coherent-stage implementation (internal; tests and benchmarks pin
/// one, the facade always uses kAuto).
enum class CohFDMTCoherentPath : uint8_t {
    kAuto,  ///< fused when the channel FFT length allows, else cuFFT
    kFused, ///< fused shared-memory kernel (throws if unsupported)
    kCuFFT, ///< gather -> batched cuFFT -> detect through a work buffer
};

struct CohFDMTEngineConfig {
    Exec exec{};
    CohFDMTCoherentPath coherent_path{CohFDMTCoherentPath::kAuto};
    /// cuFFT path work-buffer budget in bytes (0 = 1 GiB).
    SizeType work_bytes{0};
    /// Size every working buffer (and the fine FDMT) without allocating;
    /// allocate() allocates them (CohFDMT::estimate_memory()).
    bool defer_allocation{false};
    /// Constructor kill mask: empty or nchans entries (0 = killed).
    std::vector<uint8_t> kill_mask;
    /// Step by step (CohFDMTBoxcar): also keep the search row tables
    /// (CohFDMTEngine::search_row_offsets()).
    bool stepwise{false};
};

// Stateless: one self-contained block per execute(), one input span per
// subband group (raw bytes, decoded per the plan's BasebandFormat). `valid`
// is empty (the whole block is data) or holds, per subband in ascending
// frequency, the raw samples of its block that are data (execute_tail());
// the rest is searched as zeros and left out of the block statistics.
class CohFDMTEngine {
public:
    CohFDMTEngine()                                = default;
    virtual ~CohFDMTEngine()                       = default;
    CohFDMTEngine(const CohFDMTEngine&)            = delete;
    CohFDMTEngine& operator=(const CohFDMTEngine&) = delete;
    CohFDMTEngine(CohFDMTEngine&&)                 = delete;
    CohFDMTEngine& operator=(CohFDMTEngine&&)      = delete;

    // Host memory: every backend.
    virtual void execute(std::span<const std::span<const uint8_t>> groups,
                         std::span<float> dmt,
                         const CohFDMTMask& mask,
                         std::span<const SizeType> valid) = 0;

    // Device memory: GPU backends.
    virtual void execute(std::span<const DeviceSpan<const uint8_t>> /*groups*/,
                         DeviceSpan<float> /*dmt*/,
                         const CohFDMTMask& /*mask*/,
                         std::span<const SizeType> /*valid*/,
                         Stream /*stream*/) {
        throw_no_device_memory("CohFDMT::execute", backend());
    }

    // Step by step (CohFDMTBoxcar), host memory: prepare() runs one
    // block's front end (the execute() arguments without the output), then
    // trial(k) runs coarse trial k and returns its fine FDMT output:
    // get_ndm_fine() rows of get_fdmt_nsamps() samples, row r's
    // get_output_nsamps() outputs starting at get_row_offsets()[r]. The
    // span is valid until the next trial(), prepare() or execute().
    // execute() is prepare() and then trial() for every k. A GPU engine
    // takes host groups in prepare() (staged as in execute()) and returns
    // trials on the device only, through trial_device().
    virtual void prepare(std::span<const std::span<const uint8_t>> groups,
                         const CohFDMTMask& mask,
                         std::span<const SizeType> valid);
    [[nodiscard]] virtual std::span<const float> trial(SizeType k);
    // Device memory (GPU backends): prepare() of device groups on `stream`,
    // and trial k's fine output on the device, ordered on `stream`.
    virtual void prepare(std::span<const DeviceSpan<const uint8_t>> /*groups*/,
                         const CohFDMTMask& /*mask*/,
                         std::span<const SizeType> /*valid*/,
                         Stream /*stream*/) {
        throw_no_device_memory("CohFDMT::prepare", backend());
    }
    [[nodiscard]] virtual DeviceSpan<const float>
    trial_device(SizeType /*k*/, Stream /*stream*/) {
        throw_no_device_memory("CohFDMT::trial_device", backend());
    }
    // With CohFDMTEngineConfig::stepwise: where a trial's rows start in its
    // output (r * get_fdmt_nsamps() + get_row_offsets()[r]) and their lags
    // (all 0), as FDMTSearchInput::row_offset and row_lag: host arrays on
    // the CPU, device arrays on a GPU. Null otherwise.
    [[nodiscard]] virtual const SizeType* search_row_offsets() const noexcept {
        return nullptr;
    }
    [[nodiscard]] virtual const uint64_t* search_row_lags() const noexcept {
        return nullptr;
    }

    // Statistics of the last block (waits for its device work).
    [[nodiscard]] virtual CohFDMTBlockStats block_stats() = 0;
    // The channels the last block searched (nchans entries): kept by both
    // masks and, with normalize, not dead, as CohFDMTBlockStats::live
    // without the statistics. On a GPU, ordered on and synchronised with
    // `stream`.
    virtual void block_live(std::span<uint8_t> live, Stream stream);

    [[nodiscard]] virtual plans::CohFDMTMemoryUsage
    memory_usage() const noexcept = 0;

    /// Allocates what a deferred construction sized (no-op otherwise).
    virtual void allocate() = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
};

std::unique_ptr<CohFDMTEngine> make_cfdmt_cpu(const plans::CohFDMTPlan& plan,
                                              const CohFDMTEngineConfig& cfg);
std::unique_ptr<CohFDMTEngine> make_cfdmt_gpu(const plans::CohFDMTPlan& plan,
                                              const CohFDMTEngineConfig& cfg);

// ---------------------------------------------------------------------------
// BasebandFilterbank
// ---------------------------------------------------------------------------

struct BasebandFilterbankGeometry;

struct BasebandFilterbankEngineConfig {
    Exec exec{};
    bool defer_allocation{false};
};

class BasebandFilterbankEngine {
public:
    BasebandFilterbankEngine()                                = default;
    virtual ~BasebandFilterbankEngine()                       = default;
    BasebandFilterbankEngine(const BasebandFilterbankEngine&) = delete;
    BasebandFilterbankEngine&
    operator=(const BasebandFilterbankEngine&)                      = delete;
    BasebandFilterbankEngine(BasebandFilterbankEngine&&)            = delete;
    BasebandFilterbankEngine& operator=(BasebandFilterbankEngine&&) = delete;

    // Host memory: every backend.
    virtual void execute(std::span<const std::span<const uint8_t>> groups,
                         std::span<float> out) = 0;

    // Device memory: GPU backends.
    virtual void execute(std::span<const DeviceSpan<const uint8_t>> /*groups*/,
                         DeviceSpan<float> /*out*/,
                         Stream /*stream*/) {
        throw_no_device_memory("BasebandFilterbank::execute", backend());
    }

    [[nodiscard]] virtual BasebandFilterbankMemoryUsage
    memory_usage() const noexcept = 0;

    /// Allocates what a deferred construction sized (no-op otherwise).
    virtual void allocate() = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
};

std::unique_ptr<BasebandFilterbankEngine>
make_baseband_filterbank_cpu(const BasebandFilterbankGeometry& geom,
                             const BasebandFilterbankEngineConfig& cfg);
std::unique_ptr<BasebandFilterbankEngine>
make_baseband_filterbank_gpu(const BasebandFilterbankGeometry& geom,
                             const BasebandFilterbankEngineConfig& cfg);

// ---------------------------------------------------------------------------
// BasebandDechirp
// ---------------------------------------------------------------------------

struct BasebandDechirpGeometry;

struct BasebandDechirpEngineConfig {
    Exec exec{};
    bool defer_allocation{false};
};

class BasebandDechirpEngine {
public:
    BasebandDechirpEngine()                                        = default;
    virtual ~BasebandDechirpEngine()                               = default;
    BasebandDechirpEngine(const BasebandDechirpEngine&)            = delete;
    BasebandDechirpEngine& operator=(const BasebandDechirpEngine&) = delete;
    BasebandDechirpEngine(BasebandDechirpEngine&&)                 = delete;
    BasebandDechirpEngine& operator=(BasebandDechirpEngine&&)      = delete;

    // Host memory: every backend.
    virtual void execute(std::span<const std::span<const uint8_t>> groups,
                         std::span<ComplexType> out) = 0;

    // Device memory: GPU backends.
    virtual void execute(std::span<const DeviceSpan<const uint8_t>> /*groups*/,
                         DeviceSpan<ComplexType> /*out*/,
                         Stream /*stream*/) {
        throw_no_device_memory("BasebandDechirp::execute", backend());
    }

    [[nodiscard]] virtual BasebandDechirpMemoryUsage
    memory_usage() const noexcept = 0;

    /// Allocates what a deferred construction sized (no-op otherwise).
    virtual void allocate() = 0;

protected:
    [[nodiscard]] virtual Backend backend() const noexcept = 0;
};

std::unique_ptr<BasebandDechirpEngine>
make_baseband_dechirp_cpu(const BasebandDechirpGeometry& geom,
                          const BasebandDechirpEngineConfig& cfg);
std::unique_ptr<BasebandDechirpEngine>
make_baseband_dechirp_gpu(const BasebandDechirpGeometry& geom,
                          const BasebandDechirpEngineConfig& cfg);

} // namespace dmt::algorithms::detail
