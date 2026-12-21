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
          m_engine(make_ddmt_engine(m_plan, m_cfg, shared_sums)) {
        // The engine has already cached the mask. Later writes through the
        // aliased Python plan must fail instead of desynchronising variance.
        m_plan.seal();
    }

    bool m_shared_sums; ///< SDMT
    // The engine holds a reference to m_plan; declaration order matters.
    plans::DDMTPlan m_plan;
    detail::DDMTEngineConfig m_cfg;
    std::unique_ptr<detail::DDMTEngine> m_engine;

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
    return impl.m_engine->estimate(nsamps);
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
    m_impl->m_engine->execute(waterfall, dmt);
}
void DDMT::execute(DeviceSpan<const float> d_waterfall,
                   DeviceSpan<float> d_dmt,
                   Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute" : "DDMT::execute";
    m_impl->check_device(d_waterfall, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute(d_waterfall, d_dmt, stream);
}
void DDMT::execute(std::span<const uint8_t> waterfall_packed,
                   SizeType nsamps,
                   std::span<int32_t> dmt) {
    m_impl->m_engine->execute(waterfall_packed, nsamps, dmt);
}
void DDMT::execute(DeviceSpan<const uint8_t> d_waterfall_packed,
                   SizeType nsamps,
                   DeviceSpan<int32_t> d_dmt,
                   Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute" : "DDMT::execute";
    m_impl->check_device(d_waterfall_packed, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute(d_waterfall_packed, nsamps, d_dmt, stream);
}
void DDMT::execute_time_major(std::span<const uint8_t> filterbank_packed,
                              SizeType nsamps,
                              std::span<int32_t> dmt) {
    m_impl->m_engine->execute_time_major(filterbank_packed, nsamps, dmt);
}
void DDMT::execute_time_major(DeviceSpan<const uint8_t> d_filterbank_packed,
                              SizeType nsamps,
                              DeviceSpan<int32_t> d_dmt,
                              Stream stream) {
    const auto* tag = m_impl->m_shared_sums ? "SDMT::execute_time_major"
                                            : "DDMT::execute_time_major";
    m_impl->check_device(d_filterbank_packed, tag);
    m_impl->check_device(d_dmt, tag);
    m_impl->m_engine->execute_time_major(d_filterbank_packed, nsamps, d_dmt,
                                         stream);
}

SizeType DDMT::get_output_nsamps(SizeType input_nsamps) const noexcept {
    return m_impl->m_engine->get_output_nsamps(input_nsamps);
}
void DDMT::reset_history() noexcept { m_impl->m_engine->reset_history(); }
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

} // namespace dmt::algorithms
