#include "dmt/algorithms/ddmt.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/engines.hpp"

namespace dmt::algorithms {

namespace {

// The engines index delays and DM trials with int (kernel arguments and
// tile tables): larger plans are rejected here instead of wrapping.
void check_int_range(const plans::DDMTPlan& plan, bool shared_sums) {
    const auto& pc           = plan.get_container();
    const SizeType max_delay = plan.get_max_delay();
    constexpr auto kIntMax =
        static_cast<SizeType>(std::numeric_limits<int>::max());
    if (max_delay > kIntMax || pc.dm_arr.size() > kIntMax ||
        pc.nchans > kIntMax) {
        throw std::invalid_argument(fmt::format(
            "{}: the plan's largest delay ({} samples), DM trial count ({}), "
            "and channel count ({}) must fit an int ({})",
            shared_sums ? "SDMT" : "DDMT", max_delay, pc.dm_arr.size(),
            pc.nchans, kIntMax));
    }
}

std::unique_ptr<detail::DDMTEngine>
make_ddmt_engine(const plans::DDMTPlan& plan,
                 const detail::DDMTEngineConfig& cfg,
                 bool shared_sums) {
    check_int_range(plan, shared_sums);
    if (cfg.exec.backend == Backend::kCPU) {
        return shared_sums ? detail::make_sdmt_cpu(plan, cfg)
                           : detail::make_ddmt_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return shared_sums ? detail::make_sdmt_gpu(plan, cfg)
                           : detail::make_ddmt_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable(shared_sums ? "SDMT" : "DDMT", cfg.exec.backend);
}

SizeType require_nbeams(SizeType nbeams, bool shared_sums) {
    if (nbeams == 0) {
        throw std::invalid_argument(fmt::format("{}: nbeams must be >= 1",
                                                shared_sums ? "SDMT" : "DDMT"));
    }
    return nbeams;
}

} // namespace

class DDMT::Impl {
public:
    Impl(plans::DDMTPlan plan,
         Exec exec,
         SizeType nbeams,
         SizeType max_memory_bytes = kDDMTDefaultMaxMemory,
         bool shared_sums          = false,
         bool estimate_only        = false)
        : m_shared_sums(shared_sums),
          m_plan(std::move(plan)),
          m_cfg{.nbeams           = require_nbeams(nbeams, shared_sums),
                .exec             = exec,
                .max_memory_bytes = max_memory_bytes,
                .defer_allocation = estimate_only},
          m_engine(make_ddmt_engine(m_plan, m_cfg, shared_sums)),
          m_swapper((!estimate_only && exec.backend != Backend::kCPU)
                        ? std::make_unique<detail::GpuBeamSwapper>(
                              exec.device, m_engine->beam_state_bytes())
                        : nullptr) {
        // The engine has already cached the mask. Later writes through the
        // aliased Python plan must fail instead of desynchronising variance.
        m_plan.seal();
    }

    bool m_shared_sums; ///< SDMT
    // The engine holds a reference to m_plan; declaration order matters.
    plans::DDMTPlan m_plan;
    detail::DDMTEngineConfig m_cfg;
    std::unique_ptr<detail::DDMTEngine> m_engine;
    std::unique_ptr<detail::GpuBeamSwapper> m_swapper;
    detail::BeamModeLatch m_beam_latch;

    [[nodiscard]] detail::BeamEngineKind beam_kind() const noexcept {
        return m_shared_sums ? detail::BeamEngineKind::kSDMT
                             : detail::BeamEngineKind::kDDMT;
    }
    [[nodiscard]] const char* engine_name() const noexcept {
        return m_shared_sums ? "SDMT" : "DDMT";
    }
    [[nodiscard]] uint64_t beam_layout_id() const noexcept {
        detail::BeamLayoutHasher h;
        h.mix_u64(static_cast<uint64_t>(beam_kind()));
        h.mix_u64(m_engine->beam_state_layout_hash());
        h.mix_u64(m_engine->beam_state_bytes());
        return h.h;
    }
    void require_single_beam(std::string_view where) const {
        if (m_cfg.nbeams != 1) {
            throw std::invalid_argument(fmt::format(
                "{}::{}: BeamState API requires nbeams == 1 (got {})",
                engine_name(), where, m_cfg.nbeams));
        }
    }
    template <typename ExecFn>
    void run_beam_batch(std::span<BeamState* const> states,
                        Stream compute_stream,
                        SizeType nsamps,
                        std::string_view where,
                        const ExecFn& exec_fn) {
        m_beam_latch.enter_external(fmt::format("{}::{}", engine_name(), where),
                                    m_cfg.nbeams);
        const bool is_gpu = (m_cfg.exec.backend != Backend::kCPU);
        detail::BeamBatchGuard guard(
            states, beam_layout_id(), is_gpu ? m_cfg.exec.device : -1, is_gpu,
            fmt::format("{}::{}", engine_name(), where));
        if (states.empty()) {
            return;
        }
        auto import_fn = [&](const void* src, const detail::BeamStateImpl& st,
                             Stream s) {
            m_engine->import_beam_state(src, st.scalars, s);
        };
        auto export_fn = [&](void* dst, detail::BeamStateImpl& st, Stream s) {
            m_engine->export_beam_state(dst, st.scalars, s);
            st.stream_position += nsamps;
        };
        if (m_swapper) {
            m_swapper->run_batch(states, compute_stream, import_fn, exec_fn,
                                 export_fn);
        } else {
            for (SizeType i = 0; i < states.size(); ++i) {
                auto* st = detail::BeamStateAccess::get(*states[i]);
                import_fn(st->data_ptr(), *st, compute_stream);
                exec_fn(i, compute_stream);
                export_fn(st->data_ptr(), *st, compute_stream);
            }
        }
    }

    template <typename T>
    void check_device(const DeviceSpan<T>& span, std::string_view what) const {
        detail::check_device(span.device, m_cfg.exec.backend, m_cfg.exec.device,
                             what);
    }
};

DDMT::DDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           float dm_max,
           float dm_step,
           float dm_min,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(plans::DDMTPlan(f_min,
                                                    f_max,
                                                    nchans,
                                                    tsamp,
                                                    dm_max,
                                                    dm_step,
                                                    dm_min,
                                                    nbits,
                                                    kill_mask,
                                                    f_ref),
                                    exec,
                                    nbeams,
                                    max_memory_bytes)) {}

DDMT::DDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           std::span<const float> dm_arr,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::DDMTPlan(
              f_min, f_max, nchans, tsamp, dm_arr, nbits, kill_mask, f_ref),
          exec,
          nbeams,
          max_memory_bytes)) {}

DDMT::DDMT(float f_min,
           float f_max,
           SizeType nchans,
           float tsamp,
           const plans::LevinConfig& levin,
           Exec exec,
           SizeType nbits,
           std::span<const uint8_t> kill_mask,
           SizeType nbeams,
           std::optional<float> f_ref,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(
          plans::DDMTPlan(
              f_min, f_max, nchans, tsamp, levin, nbits, kill_mask, f_ref),
          exec,
          nbeams,
          max_memory_bytes)) {}

DDMT::DDMT(const plans::DDMTPlan& plan,
           Exec exec,
           SizeType nbeams,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(plan, exec, nbeams, max_memory_bytes)) {}

DDMT::DDMT(const plans::DDMTPlan& plan,
           Exec exec,
           SizeType nbeams,
           EngineKind kind,
           SizeType max_memory_bytes)
    : m_impl(std::make_unique<Impl>(plan,
                                    exec,
                                    nbeams,
                                    max_memory_bytes,
                                    kind == EngineKind::kSharedSums)) {}

DDMTMemoryEstimate DDMT::estimate_memory(const plans::DDMTPlan& plan,
                                         SizeType nsamps,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType gulp_size,
                                         SizeType max_memory_bytes) {
    return estimate_memory(plan, nsamps, exec, nbeams, gulp_size,
                           EngineKind::kDirect, max_memory_bytes);
}

DDMTMemoryEstimate DDMT::estimate_memory(const plans::DDMTPlan& plan,
                                         SizeType nsamps,
                                         Exec exec,
                                         SizeType nbeams,
                                         SizeType gulp_size,
                                         EngineKind kind,
                                         SizeType max_memory_bytes) {
    Impl impl(plan, exec, nbeams, max_memory_bytes,
              kind == EngineKind::kSharedSums,
              /*estimate_only=*/true);
    impl.m_engine->set_gulp_size(gulp_size);
    auto e             = impl.m_engine->estimate(nsamps);
    e.beam_state_bytes = impl.m_engine->beam_state_bytes();
    e.beam_swap_slots_bytes =
        (exec.backend != Backend::kCPU) ? (2 * e.beam_state_bytes) : 0;
    return e;
}

DDMT::~DDMT()                                = default;
DDMT::DDMT(DDMT&& other) noexcept            = default;
DDMT& DDMT::operator=(DDMT&& other) noexcept = default;

const plans::DDMTPlan& DDMT::get_plan() const noexcept {
    return m_impl->m_plan;
}
SizeType DDMT::get_max_delay() const noexcept {
    return m_impl->m_plan.get_max_delay();
}
std::vector<float> DDMT::get_dm_grid_final() const {
    return m_impl->m_plan.get_dm_arr();
}
SizeType DDMT::get_max_memory_bytes() const noexcept {
    return m_impl->m_cfg.max_memory_bytes;
}
std::string DDMT::selected_path() const {
    return m_impl->m_engine->selected_path();
}
SizeType DDMT::get_nbeams() const noexcept { return m_impl->m_cfg.nbeams; }
Backend DDMT::backend() const noexcept { return m_impl->m_cfg.exec.backend; }
int DDMT::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int DDMT::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_cfg.exec.device;
}
DDMTMemoryUsage DDMT::get_memory_usage() const noexcept {
    return m_impl->m_engine->memory_usage();
}
std::string DDMT::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
    return get_plan().summary() +
           fmt::format(
               "*** {} ({}) ***\n{}, path {}, nbeams {}{}\n"
               "Memory: plan {:.1f} MiB, history {:.1f} MiB, staging {:.1f} "
               "MiB (total {:.1f} MiB{})\n",
               m_impl->m_shared_sums ? "SDMT" : "DDMT", to_string(backend()),
               backend() == Backend::kCPU
                   ? fmt::format("{} threads", nthreads())
                   : fmt::format("device {}", device()),
               selected_path(), get_nbeams(),
               backend() == Backend::kCPU
                   ? std::string{}
                   : fmt::format(", host-call gulp {} samples",
                                 get_gulp_size()),
               mib(mem.plan), mib(mem.history), mib(mem.staging),
               mib(mem.total()),
               get_max_memory_bytes() > 0
                   ? fmt::format(", budget {:.1f} MiB",
                                 mib(get_max_memory_bytes()))
                   : std::string{", unlimited"});
}

void DDMT::execute(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy(m_impl->m_shared_sums ? "SDMT::execute"
                                                            : "DDMT::execute");
    m_impl->m_engine->execute(waterfall, dmt);
}
void DDMT::execute(DeviceSpan<const float> d_waterfall,
                   DeviceSpan<float> d_dmt,
                   Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute" : "DDMT::execute";
    m_impl->m_beam_latch.enter_legacy(tag);
    m_impl->check_device(d_waterfall, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void DDMT::execute(std::span<const uint8_t> waterfall_packed,
                   SizeType nsamps,
                   std::span<int32_t> dmt) {
    m_impl->m_beam_latch.enter_legacy(m_impl->m_shared_sums ? "SDMT::execute"
                                                            : "DDMT::execute");
    m_impl->m_engine->execute(waterfall_packed, nsamps, dmt);
}
void DDMT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                   SizeType nsamps,
                   DeviceSpan<int32_t> d_dmt,
                   Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute" : "DDMT::execute";
    m_impl->m_beam_latch.enter_legacy(tag);
    m_impl->check_device(d_waterfall_packed, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute(d_waterfall_packed, nsamps, d_dmt, stream);
}
void DDMT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                              SizeType nsamps,
                              std::span<int32_t> dmt) {
    m_impl->m_beam_latch.enter_legacy(m_impl->m_shared_sums
                                          ? "SDMT::execute_time_major"
                                          : "DDMT::execute_time_major");
    m_impl->m_engine->execute_time_major(filterbank_packed, nsamps, dmt);
}
void DDMT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                              SizeType nsamps,
                              DeviceSpan<int32_t> d_dmt,
                              Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute_time_major"
                                            : "DDMT::execute_time_major";
    m_impl->m_beam_latch.enter_legacy(tag);
    m_impl->check_device(d_filterbank_packed, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute_time_major(d_filterbank_packed, nsamps, d_dmt,
                                         stream);
}

SizeType DDMT::get_output_nsamps(SizeType input_nsamps) const noexcept {
    return m_impl->m_engine->get_output_nsamps(input_nsamps);
}
void DDMT::reset_history() noexcept {
    m_impl->m_engine->reset_history();
    m_impl->m_beam_latch.reset();
}
void DDMT::set_gulp_size(SizeType gulp_size) {
    m_impl->m_engine->set_gulp_size(gulp_size);
}
SizeType DDMT::get_gulp_size() const noexcept {
    return m_impl->m_engine->get_gulp_size();
}
SizeType DDMT::history_state_size() const noexcept {
    return m_impl->m_engine->history_state_size();
}

void DDMT::save_history(std::span<float> out) const {
    m_impl->m_engine->save_history(out);
}
void DDMT::save_history(std::span<uint8_t> out) const {
    m_impl->m_engine->save_history(out);
}
void DDMT::load_history(std::span<const float> in) {
    m_impl->m_engine->load_history(in);
}
void DDMT::load_history(std::span<const uint8_t> in) {
    m_impl->m_engine->load_history(in);
}
void DDMT::save_history(DeviceSpan<float> d_out, Stream stream) const {
    const auto* tag =
        m_impl->m_shared_sums ? "SDMT::save_history" : "DDMT::save_history";
    m_impl->check_device(d_out, tag);
    m_impl->m_engine->save_history(d_out, stream);
}
void DDMT::save_history(DeviceSpan<uint8_t> d_out, Stream stream) const {
    const auto* tag =
        m_impl->m_shared_sums ? "SDMT::save_history" : "DDMT::save_history";
    m_impl->check_device(d_out, tag);
    m_impl->m_engine->save_history(d_out, stream);
}
void DDMT::load_history(DeviceSpan<const float> d_in, Stream stream) {
    const auto* tag =
        m_impl->m_shared_sums ? "SDMT::load_history" : "DDMT::load_history";
    m_impl->check_device(d_in, tag);
    m_impl->m_engine->load_history(d_in, stream);
}
void DDMT::load_history(DeviceSpan<const uint8_t> d_in, Stream stream) {
    const auto* tag =
        m_impl->m_shared_sums ? "SDMT::load_history" : "DDMT::load_history";
    m_impl->check_device(d_in, tag);
    m_impl->m_engine->load_history(d_in, stream);
}

SizeType DDMT::beam_state_bytes() const noexcept {
    return m_impl->m_engine->beam_state_bytes();
}

BeamState DDMT::create_beam_state(std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_state");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), m_impl->engine_name());
    return detail::create_beam_state_impl(
        m_impl->beam_kind(), m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(),
        m_impl->m_engine->default_beam_scalars(), {}, st, device(),
        m_impl->engine_name());
}

std::vector<BeamState>
DDMT::create_beam_states(SizeType n, std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_states");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), m_impl->engine_name());
    std::vector<BeamState> out;
    out.reserve(n);
    const auto lid   = m_impl->beam_layout_id();
    const auto bytes = m_impl->m_engine->beam_state_bytes();
    const auto sc    = m_impl->m_engine->default_beam_scalars();
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(detail::create_beam_state_impl(
            m_impl->beam_kind(), lid, bytes, sc, {}, st, device(),
            m_impl->engine_name()));
    }
    return out;
}

BeamState DDMT::load_beam_state(std::span<const std::byte> data,
                                std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("load_beam_state");
    const auto st =
        detail::resolve_beam_storage(storage, backend(), m_impl->engine_name());
    return detail::load_beam_state_impl(data, m_impl->beam_kind(),
                                        m_impl->beam_layout_id(),
                                        m_impl->m_engine->beam_state_bytes(),
                                        st, device(), m_impl->engine_name());
}

void DDMT::reset_history(BeamState& state) {
    m_impl->require_single_beam("reset_history");
    detail::reset_beam_state_impl(state, m_impl->beam_layout_id(),
                                  m_impl->m_engine->default_beam_scalars(), {},
                                  device(), backend() != Backend::kCPU,
                                  m_impl->engine_name());
}

SizeType DDMT::get_output_nsamps(const BeamState& state,
                                 SizeType input_nsamps) const {
    m_impl->require_single_beam("get_output_nsamps");
    if (!state || state.layout_id() != m_impl->beam_layout_id()) {
        throw std::invalid_argument(fmt::format(
            "{}::get_output_nsamps: invalid or mismatched BeamState",
            m_impl->engine_name()));
    }
    const auto* impl    = detail::BeamStateAccess::get(state);
    const SizeType hlen = static_cast<SizeType>(impl->scalars.words[0]);
    const SizeType maxd = m_impl->m_plan.get_max_delay();
    const SizeType tot  = hlen + input_nsamps;
    return tot > maxd ? tot - maxd : 0;
}

namespace {
SizeType check_ddmt_batch_out_nsamps(const DDMT& self,
                                     std::span<BeamState* const> states,
                                     SizeType nsamps,
                                     std::string_view where) {
    if (states.empty()) {
        return 0;
    }
    const SizeType first = self.get_output_nsamps(*states[0], nsamps);
    for (SizeType i = 1; i < states.size(); ++i) {
        if (self.get_output_nsamps(*states[i], nsamps) != first) {
            throw std::invalid_argument(fmt::format(
                "{}: execute_batch requires uniform output length across "
                "BeamStates (beam 0: {}, beam {}: {})",
                where, first, i, self.get_output_nsamps(*states[i], nsamps)));
        }
    }
    return first;
}
} // namespace

void DDMT::execute(std::span<const float> waterfall,
                   std::span<float> dmt,
                   BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, dmt, std::span<BeamState* const>(&ptr, 1));
}
void DDMT::execute(std::span<const uint8_t> waterfall_packed,
                   SizeType nsamps,
                   std::span<int32_t> dmt,
                   BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall_packed, nsamps, dmt,
                  std::span<BeamState* const>(&ptr, 1));
}
void DDMT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                              SizeType nsamps,
                              std::span<int32_t> dmt,
                              BeamState& state) {
    BeamState* ptr = &state;
    execute_batch_time_major(filterbank_packed, nsamps, dmt,
                             std::span<BeamState* const>(&ptr, 1));
}
void DDMT::execute(DeviceSpan<const float> d_waterfall,
                   DeviceSpan<float> d_dmt,
                   BeamState& state,
                   Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall, d_dmt, std::span<BeamState* const>(&ptr, 1),
                  stream);
}
void DDMT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                   SizeType nsamps,
                   DeviceSpan<int32_t> d_dmt,
                   BeamState& state,
                   Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall_packed, nsamps, d_dmt,
                  std::span<BeamState* const>(&ptr, 1), stream);
}
void DDMT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                              SizeType nsamps,
                              DeviceSpan<int32_t> d_dmt,
                              BeamState& state,
                              Stream stream) {
    BeamState* ptr = &state;
    execute_batch_time_major(d_filterbank_packed, nsamps, d_dmt,
                             std::span<BeamState* const>(&ptr, 1), stream);
}

void DDMT::execute_batch(std::span<const float> waterfalls,
                         std::span<float> dmts,
                         std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    if (waterfalls.size() % (n * nchans) != 0) {
        throw std::invalid_argument(
            fmt::format("{}::execute_batch: waterfall size {} not divisible by "
                        "nbeams*nchans",
                        m_impl->engine_name(), waterfalls.size()));
    }
    const SizeType nsamps = waterfalls.size() / (n * nchans);
    const SizeType n_out  = check_ddmt_batch_out_nsamps(
        *this, states, nsamps,
        fmt::format("{}::execute_batch", m_impl->engine_name()));
    const SizeType beam_in = nchans * nsamps;
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(
            fmt::format("{}::execute_batch: expected {} output floats, got {}",
                        m_impl->engine_name(), n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(states, m_impl->m_engine->beam_host_stream(), nsamps,
                           "execute_batch", [&](SizeType i, Stream /*s*/) {
                               m_impl->m_engine->execute(
                                   waterfalls.subspan(i * beam_in, beam_in),
                                   dmts.subspan(i * beam_out, beam_out));
                           });
}

void DDMT::execute_batch(std::span<const uint8_t> waterfalls_packed,
                         SizeType nsamps,
                         std::span<int32_t> dmts,
                         std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType rbytes =
        bit_pack_utils::packed_row_bytes(nsamps, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nchans * rbytes;
    if (waterfalls_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "{}::execute_batch: expected {} packed bytes, got {}",
            m_impl->engine_name(), n * beam_in, waterfalls_packed.size()));
    }
    const SizeType n_out = check_ddmt_batch_out_nsamps(
        *this, states, nsamps,
        fmt::format("{}::execute_batch", m_impl->engine_name()));
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(
            fmt::format("{}::execute_batch: expected {} output int32s, got {}",
                        m_impl->engine_name(), n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(), nsamps, "execute_batch",
        [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute(
                waterfalls_packed.subspan(i * beam_in, beam_in), nsamps,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void DDMT::execute_batch_time_major(std::span<const uint8_t> filterbanks_packed,
                                    SizeType nsamps,
                                    std::span<int32_t> dmts,
                                    std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType sbytes =
        bit_pack_utils::packed_row_bytes(nchans, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nsamps * sbytes;
    if (filterbanks_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "{}::execute_batch_time_major: expected {} packed bytes, got {}",
            m_impl->engine_name(), n * beam_in, filterbanks_packed.size()));
    }
    const SizeType n_out = check_ddmt_batch_out_nsamps(
        *this, states, nsamps,
        fmt::format("{}::execute_batch_time_major", m_impl->engine_name()));
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "{}::execute_batch_time_major: expected {} output int32s, got {}",
            m_impl->engine_name(), n * beam_out, dmts.size()));
    }
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(), nsamps,
        "execute_batch_time_major", [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute_time_major(
                filterbanks_packed.subspan(i * beam_in, beam_in), nsamps,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void DDMT::execute_batch(DeviceSpan<const float> d_waterfalls,
                         DeviceSpan<float> d_dmts,
                         std::span<BeamState* const> states,
                         Stream stream) {
    const auto tag = fmt::format("{}::execute_batch", m_impl->engine_name());
    m_impl->check_device(d_waterfalls, tag);
    m_impl->check_device(d_dmts, tag);
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    if (d_waterfalls.size() % (n * nchans) != 0) {
        throw std::invalid_argument(fmt::format(
            "{}: device waterfall size {} not divisible by nbeams*nchans", tag,
            d_waterfalls.size()));
    }
    const SizeType nsamps = d_waterfalls.size() / (n * nchans);
    const SizeType n_out =
        check_ddmt_batch_out_nsamps(*this, states, nsamps, tag);
    const SizeType beam_in = nchans * nsamps;
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} device output floats, got {}", tag,
                        n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, nsamps, "execute_batch", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                DeviceSpan<const float>(d_waterfalls.data() + (i * beam_in),
                                        beam_in, d_waterfalls.device),
                DeviceSpan<float>(d_dmts.data() + (i * beam_out), beam_out,
                                  d_dmts.device),
                s);
        });
}

void DDMT::execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                         SizeType nsamps,
                         DeviceSpan<int32_t> d_dmts,
                         std::span<BeamState* const> states,
                         Stream stream) {
    const auto tag = fmt::format("{}::execute_batch", m_impl->engine_name());
    m_impl->check_device(d_waterfalls_packed, tag);
    m_impl->check_device(d_dmts, tag);
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType rbytes =
        bit_pack_utils::packed_row_bytes(nsamps, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nchans * rbytes;
    if (d_waterfalls_packed.size() != n * beam_in) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} packed device bytes, got {}", tag,
                        n * beam_in, d_waterfalls_packed.size()));
    }
    const SizeType n_out =
        check_ddmt_batch_out_nsamps(*this, states, nsamps, tag);
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} device output int32s, got {}", tag,
                        n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, nsamps, "execute_batch", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                DeviceSpan<const uint8_t>(d_waterfalls_packed.data() +
                                              (i * beam_in),
                                          beam_in, d_waterfalls_packed.device),
                nsamps,
                DeviceSpan<int32_t>(d_dmts.data() + (i * beam_out), beam_out,
                                    d_dmts.device),
                s);
        });
}

void DDMT::execute_batch_time_major(
    DeviceSpan<const uint8_t> d_filterbanks_packed,
    SizeType nsamps,
    DeviceSpan<int32_t> d_dmts,
    std::span<BeamState* const> states,
    Stream stream) {
    const auto tag =
        fmt::format("{}::execute_batch_time_major", m_impl->engine_name());
    m_impl->check_device(d_filterbanks_packed, tag);
    m_impl->check_device(d_dmts, tag);
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType sbytes =
        bit_pack_utils::packed_row_bytes(nchans, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nsamps * sbytes;
    if (d_filterbanks_packed.size() != n * beam_in) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} packed device bytes, got {}", tag,
                        n * beam_in, d_filterbanks_packed.size()));
    }
    const SizeType n_out =
        check_ddmt_batch_out_nsamps(*this, states, nsamps, tag);
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(
            fmt::format("{}: expected {} device output int32s, got {}", tag,
                        n * beam_out, d_dmts.size()));
    }
    m_impl->run_beam_batch(
        states, stream, nsamps, "execute_batch_time_major",
        [&](SizeType i, Stream s) {
            m_impl->m_engine->execute_time_major(
                DeviceSpan<const uint8_t>(d_filterbanks_packed.data() +
                                              (i * beam_in),
                                          beam_in, d_filterbanks_packed.device),
                nsamps,
                DeviceSpan<int32_t>(d_dmts.data() + (i * beam_out), beam_out,
                                    d_dmts.device),
                s);
        });
}

} // namespace dmt::algorithms
