#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "dmt/common/candidate.hpp"
#include "dmt/common/types.hpp"

namespace dmt {

/**
 * @brief Memory residence of a swappable per-beam streaming state.
 *
 * - @c kHost: pageable host memory (default on CPU; bounced through pinned
 *   swap slots on GPU).
 * - @c kPinnedHost: page-locked host memory for async H2D/D2H DMA overlap on
 *   GPU (falls back to host memory on CPU-only builds).
 * - @c kDevice: resident on the engine's GPU device (default on GPU; rejected
 *   on CPU backends).
 */
enum class BeamStorage : std::uint8_t {
    kHost       = 0,
    kPinnedHost = 1,
    kDevice     = 2,
};

namespace algorithms::detail {
struct BeamStateImpl;
struct BeamStateAccess;
} // namespace algorithms::detail

/**
 * @brief Opaque, move-only per-beam streaming state owned by the caller and
 * swappable into a single shared intensity engine (`nbeams == 1`).
 *
 * Created via `engine.create_beam_state()`, `engine.create_beam_states(n)`, or
 * `engine.load_beam_state(bytes)`. Scales a single shared engine to thousands
 * of independent beams within a fixed VRAM budget (e.g. < 6 GiB) via
 * host-resident or pinned-host states swapped asynchronously across GPU slots.
 */
class BeamState {
public:
    BeamState() noexcept;
    ~BeamState();

    BeamState(const BeamState&)            = delete;
    BeamState& operator=(const BeamState&) = delete;
    BeamState(BeamState&&) noexcept;
    BeamState& operator=(BeamState&&) noexcept;

    /// True if this object holds an allocated state (false if default-created
    /// or moved-from).
    [[nodiscard]] explicit operator bool() const noexcept;

    /// Stable hash of engine kind, plan, configuration and state layout.
    [[nodiscard]] std::uint64_t layout_id() const noexcept;

    /// Persistent numeric state payload size in bytes (excluding metadata,
    /// optional boxcar per-call mask history, and per-state cached boxcar
    /// noise tables: `rows * widths * 8` bytes, or `16` for packed inputs,
    /// per distinct mask, held outside the engine's `max_memory_bytes`).
    [[nodiscard]] SizeType payload_bytes() const noexcept;

    /// Where the persistent numeric payload resides.
    [[nodiscard]] BeamStorage storage() const noexcept;

    /// GPU device ordinal for `kDevice` states, or `-1` for host/pinned states.
    [[nodiscard]] int device() const noexcept;

    /// Stream samples processed on this beam since creation or reset_history().
    [[nodiscard]] std::uint64_t stream_position() const noexcept;

    /// True after `drain()` (boxcar engines) or `execute_tail()` (`FDMT`,
    /// `FDMTFFT`) has ended this beam's stream.
    [[nodiscard]] bool ended() const noexcept;

    /// Total byte size of the binary checkpoint written by `save()`.
    [[nodiscard]] SizeType serialized_bytes() const noexcept;

    /// Serialize this beam's complete streaming state into a caller buffer.
    /// Checkpoints require the same checkpoint format version and matching
    /// engine configuration (`layout_id`). Returns the number of bytes
    /// written; throws `std::invalid_argument` if empty or `out.size() <
    /// serialized_bytes()`, and `std::runtime_error` if currently in use.
    SizeType save(std::span<std::byte> out) const;

    /// Serialize this beam's complete streaming state into a new byte vector.
    [[nodiscard]] std::vector<std::byte> save() const;

    /// Most recent boxcar result produced for this beam (null for non-boxcar
    /// engines or before the first execute/flush/drain on this state). Valid
    /// until the next operation mutating this `BeamState`.
    [[nodiscard]] const CandidateResultView* result() const noexcept;

    /// Earliest `begin_sample` of any currently open excursion on this beam
    /// (boxcar engines, matching `get_candidate_frontier()`), falling back to
    /// searched samples when none is open, and `0` on fresh, reset, or
    /// non-boxcar states.
    [[nodiscard]] std::uint64_t candidate_frontier() const noexcept;

private:
    friend struct algorithms::detail::BeamStateAccess;
    explicit BeamState(
        std::unique_ptr<algorithms::detail::BeamStateImpl> impl) noexcept;

    std::unique_ptr<algorithms::detail::BeamStateImpl> m_impl;
};

} // namespace dmt
