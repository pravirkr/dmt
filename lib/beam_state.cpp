#include "dmt/common/beam_state.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/beam_state_internal.hpp"

namespace dmt {

using algorithms::detail::beam_state_checksum;
using algorithms::detail::BeamEngineKind;
using algorithms::detail::BeamStateAccess;
using algorithms::detail::BeamStateHeader;
using algorithms::detail::BeamStateImpl;
using algorithms::detail::kBeamFlagEnded;
using algorithms::detail::kBeamStateChecksumBytes;
using algorithms::detail::kBeamStateHeaderBytes;
using algorithms::detail::kBeamStateMagic;
using algorithms::detail::kBeamStateVersion;

BeamState::BeamState() noexcept                       = default;
BeamState::~BeamState()                               = default;
BeamState::BeamState(BeamState&&) noexcept            = default;
BeamState& BeamState::operator=(BeamState&&) noexcept = default;

BeamState::BeamState(std::unique_ptr<BeamStateImpl> impl) noexcept
    : m_impl(std::move(impl)) {}

BeamState::operator bool() const noexcept { return static_cast<bool>(m_impl); }

std::uint64_t BeamState::layout_id() const noexcept {
    return m_impl ? m_impl->layout_id : 0ULL;
}

SizeType BeamState::payload_bytes() const noexcept {
    return m_impl ? m_impl->payload_bytes : 0;
}

BeamStorage BeamState::storage() const noexcept {
    return m_impl ? m_impl->storage : BeamStorage::kHost;
}

int BeamState::device() const noexcept {
    return m_impl ? m_impl->device_id : -1;
}

std::uint64_t BeamState::stream_position() const noexcept {
    return m_impl ? m_impl->stream_position : 0ULL;
}

bool BeamState::ended() const noexcept { return m_impl && m_impl->ended; }

SizeType BeamState::serialized_bytes() const noexcept {
    if (!m_impl) {
        return 0;
    }
    return kBeamStateHeaderBytes + sizeof(algorithms::detail::BeamScalars) +
           m_impl->payload_bytes + m_impl->aux_data.size() +
           kBeamStateChecksumBytes;
}

SizeType BeamState::save(std::span<std::byte> out) const {
    if (!m_impl) {
        throw std::invalid_argument("BeamState::save: empty BeamState");
    }
    if (m_impl->in_use.load(std::memory_order_acquire)) {
        throw std::runtime_error(
            "BeamState::save: BeamState is currently in use");
    }
    const SizeType need = serialized_bytes();
    if (out.size() < need) {
        throw std::invalid_argument(fmt::format(
            "BeamState::save: output buffer too small (need {} bytes, got {})",
            need, out.size()));
    }
    BeamStateHeader hdr{};
    hdr.magic              = kBeamStateMagic;
    hdr.version            = kBeamStateVersion;
    hdr.engine_kind        = static_cast<std::uint32_t>(m_impl->engine_kind);
    hdr.layout_id          = m_impl->layout_id;
    hdr.payload_bytes      = m_impl->payload_bytes;
    hdr.stream_position    = m_impl->stream_position;
    hdr.flags              = m_impl->ended ? kBeamFlagEnded : 0ULL;
    hdr.aux_bytes          = m_impl->aux_data.size();
    hdr.candidate_frontier = m_impl->candidate_frontier;

    SizeType off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);
    std::memcpy(out.data() + off, &m_impl->scalars, sizeof(m_impl->scalars));
    off += sizeof(m_impl->scalars);
    if (m_impl->payload_bytes > 0) {
        m_impl->copy_payload_to_host(out.subspan(off, m_impl->payload_bytes));
        off += m_impl->payload_bytes;
    }
    if (!m_impl->aux_data.empty()) {
        std::memcpy(out.data() + off, m_impl->aux_data.data(),
                    m_impl->aux_data.size());
        off += m_impl->aux_data.size();
    }
    const std::uint64_t sum = beam_state_checksum(out.first(off));
    std::memcpy(out.data() + off, &sum, sizeof(sum));
    return off + sizeof(sum);
}

std::vector<std::byte> BeamState::save() const {
    if (!m_impl) {
        throw std::invalid_argument("BeamState::save: empty BeamState");
    }
    std::vector<std::byte> buf(serialized_bytes());
    (void)save(buf);
    return buf;
}

const CandidateResultView* BeamState::result() const noexcept {
    if (!m_impl || !m_impl->has_result) {
        return nullptr;
    }
    return &m_impl->last_view;
}

std::uint64_t BeamState::candidate_frontier() const noexcept {
    return m_impl ? m_impl->candidate_frontier : 0ULL;
}

namespace algorithms::detail {

std::uint64_t beam_state_checksum(std::span<const std::byte> bytes) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    const auto mix  = [&h](std::uint64_t w) {
        h = (h ^ w) * 0x100000001b3ULL;
        h ^= h >> 32U;
    };
    const SizeType n = bytes.size() / sizeof(std::uint64_t);
    std::uint64_t w  = 0;
    for (SizeType i = 0; i < n; ++i) {
        std::memcpy(&w, bytes.data() + (i * sizeof(w)), sizeof(w));
        mix(w);
    }
    const auto rest = bytes.subspan(n * sizeof(w));
    if (!rest.empty()) {
        w = 0;
        std::memcpy(&w, rest.data(), rest.size());
        mix(w);
    }
    return h;
}

BeamStateImpl::~BeamStateImpl() noexcept {
    if (pinned_ptr != nullptr) {
        beam_free_pinned(pinned_ptr);
        pinned_ptr = nullptr;
    }
    if (device_ptr != nullptr) {
        beam_free_device(device_ptr, device_id);
        device_ptr = nullptr;
    }
}

void BeamStateImpl::allocate_payload(int alloc_device) {
    if (payload_bytes == 0) {
        return;
    }
    if (storage == BeamStorage::kDevice) {
        device_ptr = beam_alloc_device(payload_bytes, device_id);
        beam_zero_device(device_ptr, payload_bytes, device_id);
    } else if (storage == BeamStorage::kPinnedHost) {
        pinned_ptr = beam_alloc_pinned(payload_bytes, alloc_device);
        std::memset(pinned_ptr, 0, payload_bytes);
    } else {
        host_data.assign(payload_bytes, std::byte{0});
    }
}

void BeamStateImpl::zero_payload() {
    if (payload_bytes == 0) {
        return;
    }
    if (storage == BeamStorage::kDevice) {
        beam_zero_device(device_ptr, payload_bytes, device_id);
    } else if (storage == BeamStorage::kPinnedHost) {
        std::memset(pinned_ptr, 0, payload_bytes);
    } else {
        std::fill(host_data.begin(), host_data.end(), std::byte{0});
    }
}

void BeamStateImpl::copy_payload_from_host(std::span<const std::byte> src) {
    if (src.size() != payload_bytes) {
        throw std::invalid_argument("BeamState: payload size mismatch");
    }
    if (payload_bytes == 0) {
        return;
    }
    if (storage == BeamStorage::kDevice) {
        beam_copy_h2d_sync(device_ptr, src.data(), payload_bytes, device_id);
    } else if (storage == BeamStorage::kPinnedHost) {
        std::memcpy(pinned_ptr, src.data(), payload_bytes);
    } else {
        std::memcpy(host_data.data(), src.data(), payload_bytes);
    }
}

void BeamStateImpl::copy_payload_to_host(std::span<std::byte> dst) const {
    if (dst.size() != payload_bytes) {
        throw std::invalid_argument("BeamState: payload size mismatch");
    }
    if (payload_bytes == 0) {
        return;
    }
    if (storage == BeamStorage::kDevice) {
        beam_copy_d2h_sync(dst.data(), device_ptr, payload_bytes, device_id);
    } else if (storage == BeamStorage::kPinnedHost) {
        std::memcpy(dst.data(), pinned_ptr, payload_bytes);
    } else {
        std::memcpy(dst.data(), host_data.data(), payload_bytes);
    }
}

void BeamStateImpl::set_result(const CandidateResultView& view) {
    last_candidates.assign(view.candidates.begin(), view.candidates.end());
    last_plane_counts.assign(view.plane_counts.begin(),
                             view.plane_counts.end());
    last_view              = view;
    last_view.candidates   = last_candidates;
    last_view.plane_counts = last_plane_counts;
    has_result             = true;
}

void BeamStateImpl::clear_result() noexcept {
    last_candidates.clear();
    last_plane_counts.clear();
    last_view  = {};
    has_result = false;
}

BeamStorage resolve_beam_storage(std::optional<BeamStorage> requested,
                                 Backend backend,
                                 std::string_view engine_name) {
    const bool is_gpu = (backend != Backend::kCPU);
    if (!requested.has_value()) {
        return is_gpu ? BeamStorage::kDevice : BeamStorage::kHost;
    }
    if (!is_gpu && *requested == BeamStorage::kDevice) {
        throw std::invalid_argument(fmt::format(
            "{}: BeamStorage::kDevice is not supported on CPU backend",
            engine_name));
    }
    return *requested;
}

BeamState create_beam_state_impl(BeamEngineKind kind,
                                 std::uint64_t layout_id,
                                 SizeType payload_bytes,
                                 const BeamScalars& init_scalars,
                                 std::span<const std::byte> init_aux,
                                 BeamStorage storage,
                                 int device_id) {
    auto impl           = std::make_unique<BeamStateImpl>();
    impl->engine_kind   = kind;
    impl->layout_id     = layout_id;
    impl->storage       = storage;
    impl->device_id     = (storage == BeamStorage::kDevice) ? device_id : -1;
    impl->payload_bytes = payload_bytes;
    impl->scalars       = init_scalars;
    impl->aux_data.assign(init_aux.begin(), init_aux.end());
    impl->allocate_payload(device_id);
    return BeamStateAccess::make(std::move(impl));
}

std::vector<BeamState>
create_beam_states_impl(SizeType n,
                        BeamEngineKind kind,
                        std::uint64_t layout_id,
                        SizeType payload_bytes,
                        const BeamScalars& init_scalars,
                        std::span<const std::byte> init_aux,
                        BeamStorage storage,
                        int device_id) {
    std::vector<BeamState> out;
    out.reserve(n);
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(create_beam_state_impl(kind, layout_id, payload_bytes,
                                             init_scalars, init_aux, storage,
                                             device_id));
    }
    return out;
}

BeamState load_beam_state_impl(std::span<const std::byte> serialized,
                               BeamEngineKind expected_kind,
                               std::uint64_t expected_layout_id,
                               SizeType expected_payload_bytes,
                               BeamStorage storage,
                               int device_id,
                               std::string_view engine_name) {
    const SizeType min_bytes =
        kBeamStateHeaderBytes + sizeof(BeamScalars) + kBeamStateChecksumBytes;
    if (serialized.size() < min_bytes) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: truncated checkpoint ({} bytes, need at "
            "least {})",
            engine_name, serialized.size(), min_bytes));
    }
    BeamStateHeader hdr{};
    std::memcpy(&hdr, serialized.data(), sizeof(hdr));
    if (hdr.magic != kBeamStateMagic) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: invalid checkpoint magic", engine_name));
    }
    if (hdr.version != kBeamStateVersion) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: unsupported checkpoint version {}",
            engine_name, hdr.version));
    }
    if (hdr.engine_kind != static_cast<std::uint32_t>(expected_kind) ||
        hdr.layout_id != expected_layout_id) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: checkpoint layout mismatch (saved by a "
            "different engine, plan, or configuration)",
            engine_name));
    }
    if (hdr.payload_bytes != expected_payload_bytes) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: payload size mismatch (expected {}, got {})",
            engine_name, expected_payload_bytes, hdr.payload_bytes));
    }
    if ((hdr.flags & ~kBeamFlagEnded) != 0ULL) {
        throw std::invalid_argument(
            fmt::format("{}::load_beam_state: unknown checkpoint flags 0x{:x}",
                        engine_name, hdr.flags));
    }
    if (serialized.size() - min_bytes < expected_payload_bytes ||
        hdr.aux_bytes !=
            (serialized.size() - min_bytes - expected_payload_bytes)) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: checkpoint size mismatch (got {} bytes, "
            "header expects {} payload + {} aux)",
            engine_name, serialized.size(), expected_payload_bytes,
            hdr.aux_bytes));
    }
    const auto body =
        serialized.first(serialized.size() - kBeamStateChecksumBytes);
    std::uint64_t sum = 0;
    std::memcpy(&sum, serialized.data() + body.size(), sizeof(sum));
    if (sum != beam_state_checksum(body)) {
        throw std::invalid_argument(fmt::format(
            "{}::load_beam_state: checkpoint checksum mismatch (damaged data)",
            engine_name));
    }
    auto impl             = std::make_unique<BeamStateImpl>();
    impl->engine_kind     = expected_kind;
    impl->layout_id       = expected_layout_id;
    impl->storage         = storage;
    impl->device_id       = (storage == BeamStorage::kDevice) ? device_id : -1;
    impl->payload_bytes   = expected_payload_bytes;
    impl->stream_position = hdr.stream_position;
    impl->ended           = (hdr.flags & kBeamFlagEnded) != 0ULL;
    impl->candidate_frontier = hdr.candidate_frontier;

    SizeType off = sizeof(hdr);
    std::memcpy(&impl->scalars, serialized.data() + off, sizeof(impl->scalars));
    off += sizeof(impl->scalars);
    impl->allocate_payload(device_id);
    if (expected_payload_bytes > 0) {
        impl->copy_payload_from_host(
            serialized.subspan(off, expected_payload_bytes));
        off += expected_payload_bytes;
    }
    if (hdr.aux_bytes > 0) {
        const auto aux = body.subspan(off);
        impl->aux_data.assign(aux.begin(), aux.end());
    }
    return BeamStateAccess::make(std::move(impl));
}

void reset_beam_state_impl(BeamState& state,
                           std::uint64_t expected_layout_id,
                           const BeamScalars& init_scalars,
                           std::span<const std::byte> init_aux,
                           int engine_device,
                           bool is_gpu,
                           std::string_view engine_name) {
    BeamState* ptr = &state;
    BeamBatchGuard guard(std::span<BeamState* const>(&ptr, 1),
                         expected_layout_id, engine_device, is_gpu,
                         fmt::format("{}::reset_history", engine_name));
    auto* impl = BeamStateAccess::get(state);
    impl->zero_payload();
    impl->scalars            = init_scalars;
    impl->stream_position    = 0;
    impl->ended              = false;
    impl->candidate_frontier = 0ULL;
    impl->aux_data.assign(init_aux.begin(), init_aux.end());
    impl->aux_owner.reset();
    impl->aux_tables.clear();
    impl->clear_result();
}

BeamBatchGuard::BeamBatchGuard(std::span<BeamState* const> states,
                               std::uint64_t expected_layout_id,
                               int engine_device,
                               bool is_gpu,
                               std::string_view where) {
    m_locked.reserve(states.size());
    try {
        for (SizeType i = 0; i < states.size(); ++i) {
            BeamState* s = states[i];
            if (s == nullptr || !(*s)) {
                throw std::invalid_argument(fmt::format(
                    "{}: beam state {} is null or empty", where, i));
            }
            auto* impl = BeamStateAccess::get(*s);
            if (impl->layout_id != expected_layout_id) {
                throw std::invalid_argument(fmt::format(
                    "{}: beam state {} belongs to a different engine, plan, "
                    "or configuration (layout_id mismatch)",
                    where, i));
            }
            if (impl->storage == BeamStorage::kDevice) {
                if (!is_gpu) {
                    throw std::invalid_argument(fmt::format(
                        "{}: beam state {} is kDevice on a CPU engine", where,
                        i));
                }
                if (impl->device_id != engine_device) {
                    throw std::invalid_argument(fmt::format(
                        "{}: beam state {} resides on device {}, expected "
                        "device {}",
                        where, i, impl->device_id, engine_device));
                }
            }
            bool expected = false;
            if (!impl->in_use.compare_exchange_strong(
                    expected, true, std::memory_order_acq_rel)) {
                // Distinguish duplicate in same batch vs concurrent busy.
                for (const auto* prev : m_locked) {
                    if (prev == impl) {
                        throw std::invalid_argument(fmt::format(
                            "{}: duplicate BeamState pointer at index {}",
                            where, i));
                    }
                }
                throw std::runtime_error(fmt::format(
                    "{}: beam state {} is currently in use", where, i));
            }
            m_locked.push_back(impl);
        }
    } catch (...) {
        for (auto* impl : m_locked) {
            impl->in_use.store(false, std::memory_order_release);
        }
        m_locked.clear();
        throw;
    }
}

BeamBatchGuard::~BeamBatchGuard() noexcept {
    for (auto* impl : m_locked) {
        impl->in_use.store(false, std::memory_order_release);
    }
}

#ifndef DMT_ENABLE_GPU
void* beam_alloc_pinned(SizeType bytes, int /*device_id*/) {
    void* p = std::malloc(bytes > 0 ? bytes : 1); // NOLINT
    if (p == nullptr) {
        throw std::bad_alloc();
    }
    return p;
}
void beam_free_pinned(void* ptr) noexcept { std::free(ptr); } // NOLINT
void* beam_alloc_device(SizeType /*bytes*/, int /*device_id*/) {
    throw std::invalid_argument(
        "BeamState: kDevice storage requires a GPU build");
}
void beam_free_device(void* /*ptr*/, int /*device_id*/) noexcept {}
void beam_zero_device(void* /*ptr*/, SizeType /*bytes*/, int /*device_id*/) {
    throw std::invalid_argument(
        "BeamState: kDevice storage requires a GPU build");
}
void beam_copy_h2d_sync(void* /*dst*/,
                        const void* /*src*/,
                        SizeType /*bytes*/,
                        int /*device_id*/) {
    throw std::invalid_argument(
        "BeamState: kDevice storage requires a GPU build");
}
void beam_copy_d2h_sync(void* /*dst*/,
                        const void* /*src*/,
                        SizeType /*bytes*/,
                        int /*device_id*/) {
    throw std::invalid_argument(
        "BeamState: kDevice storage requires a GPU build");
}

struct GpuBeamSwapper::Impl {};
GpuBeamSwapper::GpuBeamSwapper(int /*device_id*/,
                               SizeType /*payload_bytes*/) noexcept {}
GpuBeamSwapper::~GpuBeamSwapper() noexcept = default;
// The GPU build's version uses m_impl, so this one cannot be static.
// NOLINTNEXTLINE(readability-convert-member-functions-to-static)
void GpuBeamSwapper::run_batch(std::span<BeamState* const> states,
                               Stream compute_stream,
                               const ImportFn& import_fn,
                               const ExecFn& exec_fn,
                               const ExportFn& export_fn) {
    for (SizeType i = 0; i < states.size(); ++i) {
        auto* impl = BeamStateAccess::get(*states[i]);
        import_fn(impl->data_ptr(), *impl, compute_stream);
        exec_fn(i, compute_stream);
        export_fn(impl->data_ptr(), *impl, compute_stream);
    }
}
#endif

} // namespace algorithms::detail
} // namespace dmt
