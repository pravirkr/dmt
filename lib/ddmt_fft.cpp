#include "dmt/algorithms/ddmt_fft.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/bit_pack_utils.hpp"
#include "dmt/ddmt_fft_common.hpp"
#include "dmt/dm_utils.hpp"
#include "dmt/engines.hpp"
#include "dmt/logging.hpp"

namespace dmt::algorithms {

DDMTFFTMethod parse_ddmt_fft_method(std::string_view name) {
    if (name == "auto") {
        return DDMTFFTMethod::kAuto;
    }
    if (name == "brute") {
        return DDMTFFTMethod::kBrute;
    }
    if (name == "nufft") {
        return DDMTFFTMethod::kNUFFT;
    }
    throw std::invalid_argument(fmt::format(
        "DDMTFFT: unknown method '{}' (expected auto, brute or nufft)", name));
}

std::string_view to_string(DDMTFFTMethod method) noexcept {
    switch (method) {
    case DDMTFFTMethod::kBrute:
        return "brute";
    case DDMTFFTMethod::kNUFFT:
        return "nufft";
    case DDMTFFTMethod::kAuto:
        break;
    }
    return "auto";
}

namespace {

DDMTFFTOptions resolve_options(const plans::DDMTPlan& plan,
                               DDMTFFTOptions options) {
    if (!utils::is_finite_bits(options.tolerance) ||
        options.tolerance < 1.0E-7 || options.tolerance > 1.0E-2) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT: tolerance {} outside [1e-7, 1e-2]", options.tolerance));
    }
    const ddmt_fft::DelayModel model(plan, options.guard);
    options.method = ddmt_fft::resolve_method(options.method, model);
    return options;
}

std::unique_ptr<detail::DDMTFFTEngine>
make_engine(const plans::DDMTPlan& plan,
            const detail::DDMTFFTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_ddmt_fft_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_ddmt_fft_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable("DDMTFFT", cfg.exec.backend);
}

SizeType require_nbeams(SizeType nbeams) {
    if (nbeams == 0) {
        throw std::invalid_argument("DDMTFFT: nbeams must be >= 1");
    }
    return nbeams;
}

} // namespace

class DDMTFFT::Impl {
public:
    Impl(plans::DDMTPlan plan,
         Exec exec,
         SizeType nbeams,
         DDMTFFTOptions options,
         bool estimate_only = false)
        : m_plan(std::move(plan)),
          m_cfg{.nbeams           = require_nbeams(nbeams),
                .exec             = exec,
                .options          = resolve_options(m_plan, options),
                .defer_allocation = estimate_only},
          m_engine(make_engine(m_plan, m_cfg)),
          m_swapper((!estimate_only && exec.backend != Backend::kCPU)
                        ? std::make_unique<detail::GpuBeamSwapper>(
                              exec.device, m_engine->beam_state_bytes())
                        : nullptr) {
        m_plan.seal();
    }

    // The engine holds a reference to m_plan; declaration order matters.
    plans::DDMTPlan m_plan;
    detail::DDMTFFTEngineConfig m_cfg;
    std::unique_ptr<detail::DDMTFFTEngine> m_engine;
    std::unique_ptr<detail::GpuBeamSwapper> m_swapper;
    detail::BeamModeLatch m_beam_latch;

    [[nodiscard]] uint64_t beam_layout_id() const noexcept {
        detail::BeamLayoutHasher h;
        h.mix_u64(static_cast<uint64_t>(detail::BeamEngineKind::kDDMTFFT));
        h.mix_u64(m_engine->beam_state_layout_hash());
        h.mix_u64(m_engine->beam_state_bytes());
        return h.h;
    }
    void require_single_beam(std::string_view where) const {
        if (m_cfg.nbeams != 1) {
            throw std::invalid_argument(fmt::format(
                "DDMTFFT::{}: BeamState API requires nbeams == 1 (got {})",
                where, m_cfg.nbeams));
        }
    }
    template <typename ExecFn>
    void run_beam_batch(std::span<BeamState* const> states,
                        Stream compute_stream,
                        SizeType nsamps,
                        std::string_view where,
                        const ExecFn& exec_fn) {
        m_beam_latch.enter_external(fmt::format("DDMTFFT::{}", where),
                                    m_cfg.nbeams);
        const bool is_gpu = (m_cfg.exec.backend != Backend::kCPU);
        detail::BeamBatchGuard guard(states, beam_layout_id(),
                                     is_gpu ? m_cfg.exec.device : -1, is_gpu,
                                     fmt::format("DDMTFFT::{}", where));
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

    // Once per engine: blocks short against the context waste most of every
    // transform on overlap (the time-domain engines have no such cost).
    void note_block(SizeType nsamps) {
        if (m_noted) {
            return;
        }
        m_noted        = true;
        const auto ctx = m_engine->max_delay() + m_cfg.options.guard;
        const double eff =
            static_cast<double>(nsamps) / static_cast<double>(nsamps + ctx);
        if (eff < 0.6) {
            logging::debug("DDMTFFT: blocks of {} samples keep only {:.0f}% of "
                           "each transform (context {} samples); blocks of "
                           ">= {} samples (get_suggested_nsamps()) keep 80%",
                           nsamps, 100.0 * eff, ctx,
                           ddmt_fft::suggested_nsamps(ctx));
        }
    }
    bool m_noted{false};

    template <typename T>
    void check_device(const DeviceSpan<T>& span, std::string_view what) const {
        detail::check_device(span.device, m_cfg.exec.backend, m_cfg.exec.device,
                             what);
    }
};

DDMTFFT::DDMTFFT(float f_min,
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
                 DDMTFFTOptions options,
                 std::optional<float> f_ref)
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
                                    options)) {}

DDMTFFT::DDMTFFT(float f_min,
                 float f_max,
                 SizeType nchans,
                 float tsamp,
                 std::span<const float> dm_arr,
                 Exec exec,
                 SizeType nbits,
                 std::span<const uint8_t> kill_mask,
                 SizeType nbeams,
                 DDMTFFTOptions options,
                 std::optional<float> f_ref)
    : m_impl(std::make_unique<Impl>(
          plans::DDMTPlan(
              f_min, f_max, nchans, tsamp, dm_arr, nbits, kill_mask, f_ref),
          exec,
          nbeams,
          options)) {}

DDMTFFT::DDMTFFT(float f_min,
                 float f_max,
                 SizeType nchans,
                 float tsamp,
                 const plans::LevinConfig& levin,
                 Exec exec,
                 SizeType nbits,
                 std::span<const uint8_t> kill_mask,
                 SizeType nbeams,
                 DDMTFFTOptions options,
                 std::optional<float> f_ref)
    : m_impl(std::make_unique<Impl>(
          plans::DDMTPlan(
              f_min, f_max, nchans, tsamp, levin, nbits, kill_mask, f_ref),
          exec,
          nbeams,
          options)) {}

DDMTFFT::DDMTFFT(const plans::DDMTPlan& plan,
                 Exec exec,
                 SizeType nbeams,
                 DDMTFFTOptions options)
    : m_impl(std::make_unique<Impl>(plan, exec, nbeams, options)) {}

DDMTFFTMemoryEstimate DDMTFFT::estimate_memory(const plans::DDMTPlan& plan,
                                               SizeType nsamps,
                                               Exec exec,
                                               SizeType nbeams,
                                               DDMTFFTOptions options) {
    Impl impl(plan, exec, nbeams, options, /*estimate_only=*/true);
    auto e             = impl.m_engine->estimate(nsamps);
    e.max_memory_bytes = options.max_memory_bytes;
    e.selected_path    = impl.m_engine->selected_path();
    e.beam_state_bytes = impl.m_engine->beam_state_bytes();
    e.beam_swap_slots_bytes =
        (exec.backend != Backend::kCPU) ? (2 * e.beam_state_bytes) : 0;
    return e;
}

DDMTFFTMemoryEstimate
DDMTFFT::estimate_minimum_memory(const plans::DDMTPlan& plan,
                                 SizeType nsamps,
                                 Exec exec,
                                 SizeType nbeams,
                                 DDMTFFTOptions options) {
    options.max_memory_bytes = 0;
    auto e        = estimate_memory(plan, nsamps, exec, nbeams, options);
    SizeType best = e.usage.total();
    for (;;) {
        if (best <= 1) {
            break;
        }
        options.max_memory_bytes = best - 1;
        try {
            e = estimate_memory(plan, nsamps, exec, nbeams, options);
        } catch (const MemoryBudgetError&) {
            break;
        }
        if (e.usage.total() >= best) {
            break;
        }
        best = e.usage.total();
    }
    options.max_memory_bytes = best;
    return estimate_memory(plan, nsamps, exec, nbeams, options);
}

DDMTFFT::~DDMTFFT()                                   = default;
DDMTFFT::DDMTFFT(DDMTFFT&& other) noexcept            = default;
DDMTFFT& DDMTFFT::operator=(DDMTFFT&& other) noexcept = default;

const plans::DDMTPlan& DDMTFFT::get_plan() const noexcept {
    return m_impl->m_plan;
}
SizeType DDMTFFT::get_nbeams() const noexcept { return m_impl->m_cfg.nbeams; }
Backend DDMTFFT::backend() const noexcept { return m_impl->m_cfg.exec.backend; }
int DDMTFFT::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int DDMTFFT::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_cfg.exec.device;
}
DDMTFFTMemoryUsage DDMTFFT::get_memory_usage() const noexcept {
    return m_impl->m_engine->memory_usage();
}
DDMTFFTOptions DDMTFFT::get_options() const noexcept {
    return m_impl->m_cfg.options;
}
SizeType DDMTFFT::get_max_memory_bytes() const noexcept {
    return m_impl->m_cfg.options.max_memory_bytes;
}
std::string DDMTFFT::selected_path() const {
    return m_impl->m_engine->selected_path();
}
std::string DDMTFFT::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
    const auto opt = get_options();
    return get_plan().summary() +
           fmt::format(
               "*** DDMTFFT ({}) ***\n{}, nbeams {}, method {} (tolerance "
               "{:g}), guard {}, max delay {} samples, suggested block {} "
               "samples\n"
               "Path: {}\n"
               "Memory: plan {:.1f} MiB, history {:.1f} MiB, transform {:.1f} "
               "MiB, workspace {:.1f} MiB, staging {:.1f} MiB (total {:.1f} "
               "MiB, budget {})\n",
               to_string(backend()),
               backend() == Backend::kCPU
                   ? fmt::format("{} threads", nthreads())
                   : fmt::format("device {}", device()),
               get_nbeams(), method_used(), opt.tolerance, opt.guard,
               get_max_delay(), get_suggested_nsamps(), selected_path(),
               mib(mem.plan), mib(mem.history), mib(mem.transform),
               mib(mem.workspace), mib(mem.staging), mib(mem.total()),
               opt.max_memory_bytes == 0
                   ? std::string("unlimited")
                   : fmt::format("{:.1f} MiB", mib(opt.max_memory_bytes)));
}
std::string_view DDMTFFT::method_used() const noexcept {
    return m_impl->m_engine->method_used();
}
std::vector<double> DDMTFFT::get_dm_grid_final() const {
    return m_impl->m_engine->dm_grid_final();
}
SizeType DDMTFFT::get_max_delay() const noexcept {
    return m_impl->m_engine->max_delay();
}
SizeType DDMTFFT::get_suggested_nsamps() const noexcept {
    return ddmt_fft::suggested_nsamps(m_impl->m_engine->max_delay() +
                                      m_impl->m_cfg.options.guard);
}

void DDMTFFT::execute(std::span<const float> waterfall, std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute");
    const auto rows = m_impl->m_cfg.nbeams * m_impl->m_plan.get_nchans();
    m_impl->note_block(rows > 0 ? waterfall.size() / rows : 0);
    m_impl->m_engine->execute(waterfall, dmt);
}
void DDMTFFT::execute(DeviceSpan<const float> d_waterfall,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute");
    m_impl->check_device(d_waterfall, "DDMTFFT::execute");
    m_impl->check_device(d_dmt, "DDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void DDMTFFT::execute(std::span<const uint8_t> waterfall_packed,
                      SizeType nsamps,
                      std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute");
    m_impl->note_block(nsamps);
    m_impl->m_engine->execute(waterfall_packed, nsamps, dmt);
}
void DDMTFFT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                      SizeType nsamps,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute");
    m_impl->check_device(d_waterfall_packed, "DDMTFFT::execute");
    m_impl->check_device(d_dmt, "DDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall_packed, nsamps, d_dmt, stream);
}
void DDMTFFT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                                 SizeType nsamps,
                                 std::span<float> dmt) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute_time_major");
    m_impl->note_block(nsamps);
    m_impl->m_engine->execute_time_major(filterbank_packed, nsamps, dmt);
}
void DDMTFFT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                                 SizeType nsamps,
                                 DeviceSpan<float> d_dmt,
                                 Stream stream) {
    m_impl->m_beam_latch.enter_legacy("DDMTFFT::execute_time_major");
    m_impl->check_device(d_filterbank_packed, "DDMTFFT::execute_time_major");
    m_impl->check_device(d_dmt, "DDMTFFT::execute_time_major");
    m_impl->m_engine->execute_time_major(d_filterbank_packed, nsamps, d_dmt,
                                         stream);
}

SizeType DDMTFFT::get_output_nsamps(SizeType input_nsamps) const noexcept {
    return m_impl->m_engine->get_output_nsamps(input_nsamps);
}
void DDMTFFT::reset_history() noexcept {
    m_impl->m_engine->reset_history();
    m_impl->m_beam_latch.reset();
}
SizeType DDMTFFT::history_state_size() const noexcept {
    return m_impl->m_engine->history_state_size();
}
void DDMTFFT::save_history(std::span<float> out) const {
    m_impl->m_engine->save_history(out);
}
void DDMTFFT::load_history(std::span<const float> in) {
    m_impl->m_engine->load_history(in);
}
void DDMTFFT::save_history(DeviceSpan<float> d_out, Stream stream) const {
    m_impl->check_device(d_out, "DDMTFFT::save_history");
    m_impl->m_engine->save_history(d_out, stream);
}
void DDMTFFT::load_history(DeviceSpan<const float> d_in, Stream stream) {
    m_impl->check_device(d_in, "DDMTFFT::load_history");
    m_impl->m_engine->load_history(d_in, stream);
}

SizeType DDMTFFT::beam_state_bytes() const noexcept {
    return m_impl->m_engine->beam_state_bytes();
}

BeamState DDMTFFT::create_beam_state(std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "DDMTFFT");
    return detail::create_beam_state_impl(
        detail::BeamEngineKind::kDDMTFFT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(),
        m_impl->m_engine->default_beam_scalars(), {}, st, device(), "DDMTFFT");
}

std::vector<BeamState>
DDMTFFT::create_beam_states(SizeType n,
                            std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("create_beam_states");
    const auto st = detail::resolve_beam_storage(storage, backend(), "DDMTFFT");
    std::vector<BeamState> out;
    out.reserve(n);
    const auto lid   = m_impl->beam_layout_id();
    const auto bytes = m_impl->m_engine->beam_state_bytes();
    const auto sc    = m_impl->m_engine->default_beam_scalars();
    for (SizeType i = 0; i < n; ++i) {
        out.push_back(detail::create_beam_state_impl(
            detail::BeamEngineKind::kDDMTFFT, lid, bytes, sc, {}, st, device(),
            "DDMTFFT"));
    }
    return out;
}

BeamState DDMTFFT::load_beam_state(std::span<const std::byte> data,
                                   std::optional<BeamStorage> storage) const {
    m_impl->require_single_beam("load_beam_state");
    const auto st = detail::resolve_beam_storage(storage, backend(), "DDMTFFT");
    return detail::load_beam_state_impl(
        data, detail::BeamEngineKind::kDDMTFFT, m_impl->beam_layout_id(),
        m_impl->m_engine->beam_state_bytes(), st, device(), "DDMTFFT");
}

void DDMTFFT::reset_history(BeamState& state) {
    m_impl->require_single_beam("reset_history");
    detail::reset_beam_state_impl(state, m_impl->beam_layout_id(),
                                  m_impl->m_engine->default_beam_scalars(), {},
                                  device(), backend() != Backend::kCPU,
                                  "DDMTFFT");
}

SizeType DDMTFFT::get_output_nsamps(const BeamState& state,
                                    SizeType input_nsamps) const {
    m_impl->require_single_beam("get_output_nsamps");
    if (!state || state.layout_id() != m_impl->beam_layout_id()) {
        throw std::invalid_argument(
            "DDMTFFT::get_output_nsamps: invalid or mismatched BeamState");
    }
    const auto* impl    = detail::BeamStateAccess::get(state);
    const SizeType hlen = static_cast<SizeType>(impl->scalars.words[1]);
    const SizeType ctx =
        m_impl->m_engine->max_delay() + m_impl->m_cfg.options.guard;
    const SizeType tot = hlen + input_nsamps;
    return tot > ctx ? tot - ctx : 0;
}

namespace {
SizeType check_ddmt_fft_batch_out(const DDMTFFT& self,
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

void DDMTFFT::execute(std::span<const float> waterfall,
                      std::span<float> dmt,
                      BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall, dmt, std::span<BeamState* const>(&ptr, 1));
}
void DDMTFFT::execute(std::span<const uint8_t> waterfall_packed,
                      SizeType nsamps,
                      std::span<float> dmt,
                      BeamState& state) {
    BeamState* ptr = &state;
    execute_batch(waterfall_packed, nsamps, dmt,
                  std::span<BeamState* const>(&ptr, 1));
}
void DDMTFFT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                                 SizeType nsamps,
                                 std::span<float> dmt,
                                 BeamState& state) {
    BeamState* ptr = &state;
    execute_batch_time_major(filterbank_packed, nsamps, dmt,
                             std::span<BeamState* const>(&ptr, 1));
}
void DDMTFFT::execute(DeviceSpan<const float> d_waterfall,
                      DeviceSpan<float> d_dmt,
                      BeamState& state,
                      Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall, d_dmt, std::span<BeamState* const>(&ptr, 1),
                  stream);
}
void DDMTFFT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                      SizeType nsamps,
                      DeviceSpan<float> d_dmt,
                      BeamState& state,
                      Stream stream) {
    BeamState* ptr = &state;
    execute_batch(d_waterfall_packed, nsamps, d_dmt,
                  std::span<BeamState* const>(&ptr, 1), stream);
}
void DDMTFFT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                                 SizeType nsamps,
                                 DeviceSpan<float> d_dmt,
                                 BeamState& state,
                                 Stream stream) {
    BeamState* ptr = &state;
    execute_batch_time_major(d_filterbank_packed, nsamps, d_dmt,
                             std::span<BeamState* const>(&ptr, 1), stream);
}

void DDMTFFT::execute_batch(std::span<const float> waterfalls,
                            std::span<float> dmts,
                            std::span<BeamState* const> states) {
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    if (waterfalls.size() % (n * nchans) != 0) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: waterfall size {} not divisible by "
            "nbeams*nchans",
            waterfalls.size()));
    }
    const SizeType nsamps  = waterfalls.size() / (n * nchans);
    const SizeType n_out   = check_ddmt_fft_batch_out(*this, states, nsamps,
                                                      "DDMTFFT::execute_batch");
    const SizeType beam_in = nchans * nsamps;
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: expected {} output floats, got {}",
            n * beam_out, dmts.size()));
    }
    m_impl->note_block(nsamps);
    m_impl->run_beam_batch(states, m_impl->m_engine->beam_host_stream(), nsamps,
                           "execute_batch", [&](SizeType i, Stream /*s*/) {
                               m_impl->m_engine->execute(
                                   waterfalls.subspan(i * beam_in, beam_in),
                                   dmts.subspan(i * beam_out, beam_out));
                           });
}

void DDMTFFT::execute_batch(std::span<const uint8_t> waterfalls_packed,
                            SizeType nsamps,
                            std::span<float> dmts,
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
            "DDMTFFT::execute_batch: expected {} packed bytes, got {}",
            n * beam_in, waterfalls_packed.size()));
    }
    const SizeType n_out = check_ddmt_fft_batch_out(*this, states, nsamps,
                                                    "DDMTFFT::execute_batch");
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: expected {} output floats, got {}",
            n * beam_out, dmts.size()));
    }
    m_impl->note_block(nsamps);
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(), nsamps, "execute_batch",
        [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute(
                waterfalls_packed.subspan(i * beam_in, beam_in), nsamps,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void DDMTFFT::execute_batch_time_major(
    std::span<const uint8_t> filterbanks_packed,
    SizeType nsamps,
    std::span<float> dmts,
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
            "DDMTFFT::execute_batch_time_major: expected {} packed bytes, got "
            "{}",
            n * beam_in, filterbanks_packed.size()));
    }
    const SizeType n_out = check_ddmt_fft_batch_out(
        *this, states, nsamps, "DDMTFFT::execute_batch_time_major");
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch_time_major: expected {} output floats, got "
            "{}",
            n * beam_out, dmts.size()));
    }
    m_impl->note_block(nsamps);
    m_impl->run_beam_batch(
        states, m_impl->m_engine->beam_host_stream(), nsamps,
        "execute_batch_time_major", [&](SizeType i, Stream /*s*/) {
            m_impl->m_engine->execute_time_major(
                filterbanks_packed.subspan(i * beam_in, beam_in), nsamps,
                dmts.subspan(i * beam_out, beam_out));
        });
}

void DDMTFFT::execute_batch(DeviceSpan<const float> d_waterfalls,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    m_impl->check_device(d_waterfalls, "DDMTFFT::execute_batch");
    m_impl->check_device(d_dmts, "DDMTFFT::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    if (d_waterfalls.size() % (n * nchans) != 0) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: device waterfall size {} not divisible by "
            "nbeams*nchans",
            d_waterfalls.size()));
    }
    const SizeType nsamps  = d_waterfalls.size() / (n * nchans);
    const SizeType n_out   = check_ddmt_fft_batch_out(*this, states, nsamps,
                                                      "DDMTFFT::execute_batch");
    const SizeType beam_in = nchans * nsamps;
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: expected {} device output floats, got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->note_block(nsamps);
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

void DDMTFFT::execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                            SizeType nsamps,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    m_impl->check_device(d_waterfalls_packed, "DDMTFFT::execute_batch");
    m_impl->check_device(d_dmts, "DDMTFFT::execute_batch");
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType rbytes =
        bit_pack_utils::packed_row_bytes(nsamps, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nchans * rbytes;
    if (d_waterfalls_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: expected {} packed device bytes, got {}",
            n * beam_in, d_waterfalls_packed.size()));
    }
    const SizeType n_out = check_ddmt_fft_batch_out(*this, states, nsamps,
                                                    "DDMTFFT::execute_batch");
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch: expected {} device output floats, got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->note_block(nsamps);
    m_impl->run_beam_batch(
        states, stream, nsamps, "execute_batch", [&](SizeType i, Stream s) {
            m_impl->m_engine->execute(
                DeviceSpan<const uint8_t>(d_waterfalls_packed.data() +
                                              (i * beam_in),
                                          beam_in, d_waterfalls_packed.device),
                nsamps,
                DeviceSpan<float>(d_dmts.data() + (i * beam_out), beam_out,
                                  d_dmts.device),
                s);
        });
}

void DDMTFFT::execute_batch_time_major(
    DeviceSpan<const uint8_t> d_filterbanks_packed,
    SizeType nsamps,
    DeviceSpan<float> d_dmts,
    std::span<BeamState* const> states,
    Stream stream) {
    m_impl->check_device(d_filterbanks_packed,
                         "DDMTFFT::execute_batch_time_major");
    m_impl->check_device(d_dmts, "DDMTFFT::execute_batch_time_major");
    if (states.empty()) {
        return;
    }
    const SizeType n      = states.size();
    const SizeType nchans = m_impl->m_plan.get_nchans();
    const SizeType sbytes =
        bit_pack_utils::packed_row_bytes(nchans, m_impl->m_plan.get_nbits());
    const SizeType beam_in = nsamps * sbytes;
    if (d_filterbanks_packed.size() != n * beam_in) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch_time_major: expected {} packed device "
            "bytes, got {}",
            n * beam_in, d_filterbanks_packed.size()));
    }
    const SizeType n_out = check_ddmt_fft_batch_out(
        *this, states, nsamps, "DDMTFFT::execute_batch_time_major");
    const SizeType beam_out =
        m_impl->m_plan.get_container().dm_arr.size() * n_out;
    if (d_dmts.size() != n * beam_out) {
        throw std::invalid_argument(fmt::format(
            "DDMTFFT::execute_batch_time_major: expected {} device output "
            "floats, got {}",
            n * beam_out, d_dmts.size()));
    }
    m_impl->note_block(nsamps);
    m_impl->run_beam_batch(
        states, stream, nsamps, "execute_batch_time_major",
        [&](SizeType i, Stream s) {
            m_impl->m_engine->execute_time_major(
                DeviceSpan<const uint8_t>(d_filterbanks_packed.data() +
                                              (i * beam_in),
                                          beam_in, d_filterbanks_packed.device),
                nsamps,
                DeviceSpan<float>(d_dmts.data() + (i * beam_out), beam_out,
                                  d_dmts.device),
                s);
        });
}

} // namespace dmt::algorithms
