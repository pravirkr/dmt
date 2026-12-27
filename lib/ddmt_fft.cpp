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

#include "lib/internal/ddmt_fft_common.hpp"
#include "lib/internal/dm_utils.hpp"
#include "lib/internal/engines.hpp"
#include "lib/internal/facade_batch.hpp"
#include "lib/internal/logging.hpp"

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
          m_beams(
              engine_name(), detail::BeamEngineKind::kDDMTFFT, exec, nbeams) {
        m_beams.attach(*m_engine, !estimate_only);
        m_plan.seal();
    }

    // The engine holds a reference to m_plan; declaration order matters.
    plans::DDMTPlan m_plan;
    detail::DDMTFFTEngineConfig m_cfg;
    std::unique_ptr<detail::DDMTFFTEngine> m_engine;
    detail::BeamFacade m_beams;

    [[nodiscard]] static const char* engine_name() noexcept {
        return "DDMTFFT";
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

    void check_batch_input(std::string_view method, bool packed) const {
        if (packed) {
            ddmt_fft::check_packed(m_plan.get_nbits(), method);
        } else {
            ddmt_fft::check_float(m_plan.get_nbits(), method);
        }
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
    const auto mib = detail::bytes_to_mib;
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
    const auto legacy = m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute");
    ddmt_fft::check_float(m_impl->m_plan.get_nbits(), "execute");
    const auto rows = m_impl->m_cfg.nbeams * m_impl->m_plan.get_nchans();
    m_impl->note_block(rows > 0 ? waterfall.size() / rows : 0);
    m_impl->m_engine->execute(waterfall, dmt);
}
void DDMTFFT::execute(DeviceSpan<const float> d_waterfall,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    const auto legacy = m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute");
    m_impl->check_device(d_waterfall, "DDMTFFT::execute");
    m_impl->check_device(d_dmt, "DDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void DDMTFFT::execute(std::span<const uint8_t> waterfall_packed,
                      SizeType nsamps,
                      std::span<float> dmt) {
    const auto legacy = m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute");
    ddmt_fft::check_packed(m_impl->m_plan.get_nbits(), "execute");
    m_impl->note_block(nsamps);
    m_impl->m_engine->execute(waterfall_packed, nsamps, dmt);
}
void DDMTFFT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                      SizeType nsamps,
                      DeviceSpan<float> d_dmt,
                      Stream stream) {
    const auto legacy = m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute");
    m_impl->check_device(d_waterfall_packed, "DDMTFFT::execute");
    m_impl->check_device(d_dmt, "DDMTFFT::execute");
    m_impl->m_engine->execute(d_waterfall_packed, nsamps, d_dmt, stream);
}
void DDMTFFT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                                 SizeType nsamps,
                                 std::span<float> dmt) {
    const auto legacy =
        m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute_time_major");
    ddmt_fft::check_packed(m_impl->m_plan.get_nbits(), "execute_time_major");
    m_impl->note_block(nsamps);
    m_impl->m_engine->execute_time_major(filterbank_packed, nsamps, dmt);
}
void DDMTFFT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                                 SizeType nsamps,
                                 DeviceSpan<float> d_dmt,
                                 Stream stream) {
    const auto legacy =
        m_impl->m_beams.latch.enter_legacy("DDMTFFT::execute_time_major");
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
    m_impl->m_beams.latch.reset();
}
SizeType DDMTFFT::history_state_size() const noexcept {
    return m_impl->m_engine->history_state_size();
}
void DDMTFFT::save_history(std::span<float> out) const {
    m_impl->m_beams.latch.check_not_external("DDMTFFT::save_history");
    m_impl->m_engine->save_history(out);
}
void DDMTFFT::load_history(std::span<const float> in) {
    m_impl->m_engine->load_history(in);
    m_impl->m_beams.latch.on_load_history();
}
void DDMTFFT::save_history(DeviceSpan<float> d_out, Stream stream) const {
    m_impl->m_beams.latch.check_not_external("DDMTFFT::save_history");
    m_impl->check_device(d_out, "DDMTFFT::save_history");
    m_impl->m_engine->save_history(d_out, stream);
}
void DDMTFFT::load_history(DeviceSpan<const float> d_in, Stream stream) {
    m_impl->check_device(d_in, "DDMTFFT::load_history");
    m_impl->m_engine->load_history(d_in, stream);
    m_impl->m_beams.latch.on_load_history();
}

SizeType DDMTFFT::beam_state_bytes() const noexcept {
    return m_impl->m_engine->beam_state_bytes();
}

BeamState DDMTFFT::create_beam_state(std::optional<BeamStorage> storage) const {
    return m_impl->m_beams.create(storage);
}

std::vector<BeamState>
DDMTFFT::create_beam_states(SizeType n,
                            std::optional<BeamStorage> storage) const {
    return m_impl->m_beams.create_n(n, storage);
}

BeamState DDMTFFT::load_beam_state(std::span<const std::byte> data,
                                   std::optional<BeamStorage> storage) const {
    return m_impl->m_beams.load(data, storage);
}

void DDMTFFT::reset_history(BeamState& state) { m_impl->m_beams.reset(state); }

SizeType DDMTFFT::get_output_nsamps(const BeamState& state,
                                    SizeType input_nsamps) const {
    const auto& sc      = m_impl->m_beams.scalars(state, "get_output_nsamps");
    const SizeType hlen = static_cast<SizeType>(sc.words[1]);
    const SizeType ctx =
        m_impl->m_engine->max_delay() + m_impl->m_cfg.options.guard;
    const SizeType tot = hlen + input_nsamps;
    return tot > ctx ? tot - ctx : 0;
}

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
    detail::batch_float(
        *this, *m_impl, waterfalls, dmts, states,
        m_impl->m_engine->beam_host_stream(),
        [&](std::span<const float> wf, std::span<float> out, Stream /*s*/) {
            m_impl->m_engine->execute(wf, out);
        });
}

void DDMTFFT::execute_batch(std::span<const uint8_t> waterfalls_packed,
                            SizeType nsamps,
                            std::span<float> dmts,
                            std::span<BeamState* const> states) {
    detail::batch_packed(
        *this, *m_impl, /*time_major=*/false, waterfalls_packed, nsamps, dmts,
        states, m_impl->m_engine->beam_host_stream(),
        [&](std::span<const uint8_t> in, std::span<float> out, Stream /*s*/) {
            m_impl->m_engine->execute(in, nsamps, out);
        });
}

void DDMTFFT::execute_batch_time_major(
    std::span<const uint8_t> filterbanks_packed,
    SizeType nsamps,
    std::span<float> dmts,
    std::span<BeamState* const> states) {
    detail::batch_packed(
        *this, *m_impl, /*time_major=*/true, filterbanks_packed, nsamps, dmts,
        states, m_impl->m_engine->beam_host_stream(),
        [&](std::span<const uint8_t> in, std::span<float> out, Stream /*s*/) {
            m_impl->m_engine->execute_time_major(in, nsamps, out);
        });
}

void DDMTFFT::execute_batch(DeviceSpan<const float> d_waterfalls,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    detail::batch_float(
        *this, *m_impl, d_waterfalls, d_dmts, states, stream,
        [&](DeviceSpan<const float> wf, DeviceSpan<float> out, Stream s) {
            m_impl->m_engine->execute(wf, out, s);
        });
}

void DDMTFFT::execute_batch(DeviceSpan<const uint8_t> d_waterfalls_packed,
                            SizeType nsamps,
                            DeviceSpan<float> d_dmts,
                            std::span<BeamState* const> states,
                            Stream stream) {
    detail::batch_packed(
        *this, *m_impl, /*time_major=*/false, d_waterfalls_packed, nsamps,
        d_dmts, states, stream,
        [&](DeviceSpan<const uint8_t> in, DeviceSpan<float> out, Stream s) {
            m_impl->m_engine->execute(in, nsamps, out, s);
        });
}

void DDMTFFT::execute_batch_time_major(
    DeviceSpan<const uint8_t> d_filterbanks_packed,
    SizeType nsamps,
    DeviceSpan<float> d_dmts,
    std::span<BeamState* const> states,
    Stream stream) {
    detail::batch_packed(
        *this, *m_impl, /*time_major=*/true, d_filterbanks_packed, nsamps,
        d_dmts, states, stream,
        [&](DeviceSpan<const uint8_t> in, DeviceSpan<float> out, Stream s) {
            m_impl->m_engine->execute_time_major(in, nsamps, out, s);
        });
}

} // namespace dmt::algorithms
