#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dmt/common/backend.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/candidate.hpp"
#include "dmt/common/types.hpp"

namespace dmt::algorithms::detail {

enum class BeamEngineKind : std::uint32_t {
    kDDMT          = 1,
    kSDMT          = 2,
    kFDMT          = 3,
    kFDMTBoxcar    = 4,
    kFDMTFFT       = 5,
    kFDMTFFTBoxcar = 6,
    kDDMTFFT       = 7,
};

inline constexpr std::array<char, 8> kBeamStateMagic = {'D', 'M', 'T', 'B',
                                                        'E', 'A', 'M', '\0'};
inline constexpr std::uint32_t kBeamStateVersion     = 3;
inline constexpr SizeType kBeamStateHeaderBytes      = 64;
inline constexpr SizeType kBeamScalarCount           = 24;
/// Trailing beam_state_checksum() of every byte before it.
inline constexpr SizeType kBeamStateChecksumBytes = 8;

// Scalar word indices reserved for FDMT input-width tracking (words 16, 17,
// 18 and 20 are owned by FDMTBoxcar, which shares the 24 scalar words).
inline constexpr std::array<SizeType, 6> kFDMTWidthWords = {13, 14, 15,
                                                            19, 21, 22};
inline constexpr SizeType kFDMTDirectNbitsWord           = 23;

struct BeamScalars {
    std::array<std::uint64_t, kBeamScalarCount> words{};
};

static_assert(sizeof(BeamScalars) == kBeamScalarCount * sizeof(std::uint64_t));

struct BeamStateHeader {
    std::array<char, 8> magic{kBeamStateMagic};
    std::uint32_t version{kBeamStateVersion};
    std::uint32_t engine_kind{0};
    std::uint64_t layout_id{0};
    std::uint64_t payload_bytes{0};
    std::uint64_t stream_position{0};
    std::uint64_t flags{0}; // bit 0: ended
    std::uint64_t aux_bytes{0};
    std::uint64_t candidate_frontier{0};
};

static_assert(sizeof(BeamStateHeader) == kBeamStateHeaderBytes);

inline constexpr std::uint64_t kBeamFlagEnded = 1ULL;

// Stable 64-bit FNV-1a mixer for layout_id across TUs and processes.
struct BeamLayoutHasher {
    std::uint64_t h{0xcbf29ce484222325ULL};

    void mix_u64(std::uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFULL;
            h *= 0x100000001b3ULL;
        }
    }
};

/// Checksum of a serialized checkpoint, eight bytes at a time (a short last
/// word is zero-padded). Every step is a bijection of the running value, so
/// damage confined to one word is always detected.
[[nodiscard]] std::uint64_t
beam_state_checksum(std::span<const std::byte> bytes) noexcept;

// GPU memory helpers implemented in lib/cuda/beam_state_gpu.cu (or CPU stubs).
void* beam_alloc_pinned(SizeType bytes, int device_id);
void beam_free_pinned(void* ptr) noexcept;
void* beam_alloc_device(SizeType bytes, int device_id);
void beam_free_device(void* ptr, int device_id) noexcept;
void beam_zero_device(void* ptr, SizeType bytes, int device_id);
void beam_copy_h2d_sync(void* dst,
                        const void* src,
                        SizeType bytes,
                        int device_id);
void beam_copy_d2h_sync(void* dst,
                        const void* src,
                        SizeType bytes,
                        int device_id);

struct BeamStateImpl {
    BeamEngineKind engine_kind{BeamEngineKind::kDDMT};
    std::uint64_t layout_id{0};
    BeamStorage storage{BeamStorage::kHost};
    int device_id{-1};
    SizeType payload_bytes{0};
    std::uint64_t stream_position{0};
    bool ended{false};
    std::uint64_t candidate_frontier{0};
    BeamScalars scalars{};
    std::atomic<bool> in_use{false};

    // Exactly one of host_data / pinned_ptr / device_ptr holds payload_bytes
    // when payload_bytes > 0.
    std::vector<std::byte> host_data;
    void* pinned_ptr{nullptr};
    void* device_ptr{nullptr};

    // Auxiliary host metadata (e.g. boxcar BlockNoiseRing serialized masks).
    std::vector<std::byte> aux_data;
    // Runtime-only cached noise tables for FDMTBoxcar BeamStates (never
    // serialized). Reused only when aux_owner matches the engine's noise
    // model token.
    std::shared_ptr<const void> aux_owner;
    std::vector<std::shared_ptr<const void>> aux_tables;

    // Owned boxcar result snapshot for BeamState::result().
    std::vector<RawCandidate> last_candidates;
    std::vector<CandidateCounts> last_plane_counts;
    CandidateResultView last_view{};
    bool has_result{false};

    ~BeamStateImpl() noexcept;
    BeamStateImpl()                                = default;
    BeamStateImpl(const BeamStateImpl&)            = delete;
    BeamStateImpl& operator=(const BeamStateImpl&) = delete;
    BeamStateImpl(BeamStateImpl&&)                 = delete;
    BeamStateImpl& operator=(BeamStateImpl&&)      = delete;

    [[nodiscard]] void* data_ptr() noexcept {
        if (payload_bytes == 0) {
            return nullptr;
        }
        if (storage == BeamStorage::kDevice) {
            return device_ptr;
        }
        if (storage == BeamStorage::kPinnedHost) {
            return pinned_ptr;
        }
        return host_data.data();
    }

    [[nodiscard]] const void* data_ptr() const noexcept {
        if (payload_bytes == 0) {
            return nullptr;
        }
        if (storage == BeamStorage::kDevice) {
            return device_ptr;
        }
        if (storage == BeamStorage::kPinnedHost) {
            return pinned_ptr;
        }
        return host_data.data();
    }

    void allocate_payload(int alloc_device);
    void zero_payload();
    void copy_payload_from_host(std::span<const std::byte> src);
    void copy_payload_to_host(std::span<std::byte> dst) const;

    void set_result(const CandidateResultView& view);
    void clear_result() noexcept;
};

struct BeamStateAccess {
    static BeamState make(std::unique_ptr<BeamStateImpl> impl) noexcept {
        return BeamState(std::move(impl));
    }
    static BeamStateImpl* get(BeamState& s) noexcept { return s.m_impl.get(); }
    static const BeamStateImpl* get(const BeamState& s) noexcept {
        return s.m_impl.get();
    }
};

/// Base interface for engines that support swappable per-beam streaming state.
struct BeamStateEngine {
    BeamStateEngine()                                  = default;
    virtual ~BeamStateEngine()                         = default;
    BeamStateEngine(const BeamStateEngine&)            = delete;
    BeamStateEngine& operator=(const BeamStateEngine&) = delete;
    BeamStateEngine(BeamStateEngine&&)                 = delete;
    BeamStateEngine& operator=(BeamStateEngine&&)      = delete;

    [[nodiscard]] virtual SizeType beam_state_bytes() const noexcept {
        return 0;
    }
    [[nodiscard]] virtual BeamScalars default_beam_scalars() const noexcept {
        return {};
    }
    [[nodiscard]] virtual uint64_t beam_state_layout_hash() const noexcept {
        return 0;
    }
    [[nodiscard]] virtual Stream beam_host_stream() noexcept { return {}; }
    virtual void validate_beam_scalars(const BeamScalars& /*sc*/) const {}
    virtual void import_beam_state(const void* /*src*/,
                                   const BeamScalars& /*sc*/,
                                   Stream /*s*/) {}
    virtual void
    export_beam_state(void* /*dst*/, BeamScalars& /*sc*/, Stream /*s*/) const {}
};

/// RAII validator & exclusive-access lock for a batch of BeamState pointers.
/// Validates ALL states before acquiring or mutating any state.
class BeamBatchGuard {
public:
    BeamBatchGuard(std::span<BeamState* const> states,
                   std::uint64_t expected_layout_id,
                   int engine_device,
                   bool is_gpu,
                   std::string_view where);
    ~BeamBatchGuard() noexcept;

    BeamBatchGuard(const BeamBatchGuard&)            = delete;
    BeamBatchGuard& operator=(const BeamBatchGuard&) = delete;
    BeamBatchGuard(BeamBatchGuard&&)                 = delete;
    BeamBatchGuard& operator=(BeamBatchGuard&&)      = delete;

private:
    std::vector<BeamStateImpl*> m_locked;
};

/// Two-slot asynchronous GPU swapper for host/pinned BeamStates.
/// Lazily allocates 2 device slots + 2 pinned bounce slots on first host-state
/// call; zero VRAM overhead when unused or using only kDevice states.
class GpuBeamSwapper {
public:
    GpuBeamSwapper(int device_id, SizeType payload_bytes);
    ~GpuBeamSwapper() noexcept;

    GpuBeamSwapper(const GpuBeamSwapper&)            = delete;
    GpuBeamSwapper& operator=(const GpuBeamSwapper&) = delete;
    GpuBeamSwapper(GpuBeamSwapper&&)                 = delete;
    GpuBeamSwapper& operator=(GpuBeamSwapper&&)      = delete;

    using ImportFn = std::function<void(
        const void* dev_src, const BeamStateImpl& st, Stream s)>;
    using ExecFn   = std::function<void(SizeType batch_idx, Stream s)>;
    using ExportFn =
        std::function<void(void* dev_dst, BeamStateImpl& st, Stream s)>;

    /// Execute a validated batch of BeamStates (kDevice, kPinnedHost, and/or
    /// kHost in any mix) on `compute_stream`. On GPU, host/pinned states
    /// overlap H2D(next) and D2H(prev) on an internal copy_stream with
    /// compute on `compute_stream`.
    void run_batch(std::span<BeamState* const> states,
                   Stream compute_stream,
                   const ImportFn& import_fn,
                   const ExecFn& exec_fn,
                   const ExportFn& export_fn);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Run a validated batch of BeamStates through `swapper` if present, or
/// directly on `compute_stream` (CPU or all-device fast path).
template <class ImportFn, class ExecFn, class ExportFn>
inline void run_beam_states(GpuBeamSwapper* swapper,
                            std::span<BeamState* const> states,
                            Stream compute_stream,
                            const ImportFn& import_fn,
                            const ExecFn& exec_fn,
                            const ExportFn& export_fn) {
    if (swapper != nullptr) {
        swapper->run_batch(states, compute_stream, import_fn, exec_fn,
                           export_fn);
    } else {
        for (SizeType i = 0; i < states.size(); ++i) {
            auto* st = BeamStateAccess::get(*states[i]);
            import_fn(st->data_ptr(), *st, compute_stream);
            exec_fn(i, compute_stream);
            export_fn(st->data_ptr(), *st, compute_stream);
        }
    }
}

/// Mode latch preventing silent corruption from mixing legacy stateless
/// calls and external BeamState calls on the same nbeams == 1 engine.
struct BeamModeLatch {
    bool legacy_used{false};
    bool external_used{false};

    /// Scope of one legacy call: sets legacy_used at its end, unless the call
    /// throws, so a rejected call leaves the engine free for either mode.
    class [[nodiscard]] LegacyCall {
    public:
        explicit LegacyCall(bool& used) noexcept
            : m_used(used),
              m_uncaught(std::uncaught_exceptions()) {}
        ~LegacyCall() noexcept {
            if (std::uncaught_exceptions() == m_uncaught) {
                m_used = true;
            }
        }
        LegacyCall(const LegacyCall&)            = delete;
        LegacyCall& operator=(const LegacyCall&) = delete;
        LegacyCall(LegacyCall&&)                 = delete;
        LegacyCall& operator=(LegacyCall&&)      = delete;

    private:
        bool& m_used;
        int m_uncaught;
    };

    LegacyCall enter_legacy(std::string_view where) {
        if (external_used) {
            throw std::logic_error(
                std::string(where) +
                ": cannot mix legacy execute() with external BeamState calls "
                "on the same engine; call reset_history() first");
        }
        return LegacyCall(legacy_used);
    }
    void enter_external(std::string_view where) {
        if (legacy_used) {
            throw std::logic_error(
                std::string(where) +
                ": cannot mix external BeamState calls after legacy execute() "
                "on the same engine; call reset_history() first");
        }
        external_used = true;
    }
    void check_not_external(std::string_view where) const {
        if (external_used) {
            throw std::logic_error(
                std::string(where) +
                ": cannot call save_history() after external BeamState calls "
                "on the same engine; save the BeamState instead or call "
                "reset_history() first");
        }
    }
    void on_load_history() noexcept {
        external_used = false;
        legacy_used   = true;
    }
    void reset() noexcept {
        legacy_used   = false;
        external_used = false;
    }
};

/// The BeamState calls of one facade: creating, loading and resetting states,
/// and running batches of them. attach() binds the final engine.
class BeamFacade {
public:
    BeamFacade(std::string_view name,
               BeamEngineKind kind,
               const Exec& exec,
               SizeType nbeams) noexcept
        : m_name(name),
          m_kind(kind),
          m_is_gpu(exec.backend != Backend::kCPU),
          m_device(m_is_gpu ? exec.device : -1),
          m_nbeams(nbeams) {}

    /// `allocated`: false for an estimate-only engine, which runs no state.
    /// `mix_config` adds the facade's own settings to the layout id.
    void attach(BeamStateEngine& engine,
                bool allocated,
                const std::function<void(BeamLayoutHasher&)>& mix_config = {});

    void require_single_beam(std::string_view where) const;
    [[nodiscard]] BeamState create(std::optional<BeamStorage> storage) const;
    [[nodiscard]] std::vector<BeamState>
    create_n(SizeType n, std::optional<BeamStorage> storage) const;
    /// Deserializes a checkpoint of BeamState::save(). Its scalars, and its
    /// auxiliary data through `check_aux`, are checked before the payload is
    /// allocated.
    [[nodiscard]] BeamState
    load(std::span<const std::byte> serialized,
         std::optional<BeamStorage> storage,
         const std::function<void(std::span<const std::byte>)>& check_aux = {})
        const;
    void reset(BeamState& state) const;
    /// Scalars of a state of this engine.
    [[nodiscard]] const BeamScalars& scalars(const BeamState& state,
                                             std::string_view where) const;

    /// Locks `states` for the call `where`, calls prepare() once, then for
    /// each state i: import, imported(st, stream), exec(i, stream), export,
    /// exported(st). `ended` says how a state ends, for the error on an ended
    /// one; empty where no call ends a state.
    template <class Prepare, class Imported, class ExecFn, class Exported>
    void run(std::span<BeamState* const> states,
             Stream stream,
             std::string_view where,
             std::string_view ended,
             const Prepare& prepare,
             const Imported& imported,
             const ExecFn& exec,
             const Exported& exported) {
        require_single_beam(where);
        const auto tag = std::string(m_name) + "::" + std::string(where);
        const BeamBatchGuard guard(states, m_layout_id, m_device, m_is_gpu,
                                   tag);
        if (!ended.empty()) {
            check_not_ended(states, tag, ended);
        }
        latch.enter_external(tag);
        if (states.empty()) {
            return;
        }
        prepare();
        run_beam_states(
            m_swapper.get(), states, stream,
            [&](const void* src, const BeamStateImpl& st, Stream s) {
                m_engine->import_beam_state(src, st.scalars, s);
                imported(st, s);
            },
            exec,
            [&](void* dst, BeamStateImpl& st, Stream s) {
                m_engine->export_beam_state(dst, st.scalars, s);
                exported(st);
            });
    }
    template <class ExecFn, class Exported>
    void run(std::span<BeamState* const> states,
             Stream stream,
             std::string_view where,
             std::string_view ended,
             const ExecFn& exec,
             const Exported& exported) {
        run(
            states, stream, where, ended, [] {},
            [](const BeamStateImpl& /*st*/, Stream /*s*/) {}, exec, exported);
    }

    BeamModeLatch latch;

private:
    [[nodiscard]] BeamStorage
    resolve_storage(std::optional<BeamStorage> requested) const;
    [[nodiscard]] std::unique_ptr<BeamStateImpl>
    new_state(BeamStorage storage) const;
    static void check_not_ended(std::span<BeamState* const> states,
                                std::string_view tag,
                                std::string_view ended);

    std::string_view m_name;
    BeamEngineKind m_kind;
    bool m_is_gpu;
    int m_device; ///< -1 on the CPU
    SizeType m_nbeams;
    BeamStateEngine* m_engine{nullptr};
    std::uint64_t m_layout_id{0};
    std::unique_ptr<GpuBeamSwapper> m_swapper;
};

} // namespace dmt::algorithms::detail
