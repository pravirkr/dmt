#include "dmt/algorithms/cfdmt.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "lib/internal/baseband_layout.hpp"
#include "lib/internal/cfdmt_common.hpp"
#include "lib/internal/engines.hpp"

namespace dmt::algorithms {

namespace {

std::unique_ptr<detail::CohFDMTEngine>
make_cfdmt_engine(const plans::CohFDMTPlan& plan,
                  const detail::CohFDMTEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_cfdmt_cpu(plan, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_cfdmt_gpu(plan, cfg);
    }
#endif
    detail::throw_unavailable("CohFDMT", cfg.exec.backend);
}

std::vector<uint8_t> checked_mask(SizeType nchans,
                                  std::span<const uint8_t> mask) {
    if (!mask.empty() && mask.size() != nchans) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: kill_mask has {} entries, expected {} (nchans)",
            mask.size(), nchans));
    }
    return {mask.begin(), mask.end()};
}

} // namespace

class CohFDMT::Impl {
public:
    Impl(const CohFDMTConfig& config,
         Exec exec,
         std::span<const uint8_t> kill_mask,
         bool estimate_only = false,
         bool minimum_only  = false) {
        m_cfg.exec             = exec;
        m_cfg.defer_allocation = true;
        struct Built {
            std::unique_ptr<plans::CohFDMTPlan> plan;
            std::unique_ptr<detail::CohFDMTEngine> engine;
            Built(std::unique_ptr<plans::CohFDMTPlan> p,
                  std::unique_ptr<detail::CohFDMTEngine> e) noexcept
                : plan(std::move(p)),
                  engine(std::move(e)) {}
            Built(Built&&) noexcept = default;
            Built& operator=(Built&& other) noexcept {
                if (this != &other) {
                    engine.reset();
                    plan   = std::move(other.plan);
                    engine = std::move(other.engine);
                }
                return *this;
            }
            Built(const Built&)            = delete;
            Built& operator=(const Built&) = delete;
            ~Built()                       = default;
        };
        const auto build = [&](plans::CohFDMTPlan plan, const Built* /*reuse*/,
                               SizeType work_bytes) -> Built {
            if (m_cfg.kill_mask.empty() && !kill_mask.empty()) {
                m_cfg.kill_mask = checked_mask(plan.get_nchans(), kill_mask);
            }
            auto cfg_w       = m_cfg;
            cfg_w.work_bytes = work_bytes;
            auto ptr = std::make_unique<plans::CohFDMTPlan>(std::move(plan));
            auto eng = make_cfdmt_engine(*ptr, cfg_w);
            return {std::move(ptr), std::move(eng)};
        };
        const auto budgeted = [](const Built& b) {
            return b.engine->memory_usage().total();
        };
        const auto plan_of = [](const Built& b) -> const plans::CohFDMTPlan& {
            return *b.plan;
        };
        auto built =
            minimum_only
                ? cfdmt::fit_minimum_block(config, 0, build, budgeted, plan_of)
                : cfdmt::fit_auto_block(config, 0, exec.backend, "CohFDMT",
                                        build, budgeted, plan_of);
        m_plan   = std::move(built.plan);
        m_engine = std::move(built.engine);
        if (!estimate_only && !minimum_only) {
            m_engine->allocate();
        }
    }

    [[nodiscard]] std::vector<SizeType> tail_valid(SizeType n_valid) const {
        return cfdmt::tail_valid(*m_plan, n_valid, "CohFDMT");
    }
    [[nodiscard]] SizeType tail_outputs(SizeType n_valid) const {
        return cfdmt::tail_outputs(*m_plan, n_valid);
    }

    /// One block: `n_valid` for the last block of a stream (execute_tail()).
    template <BasebandDataType DataType>
    void run(std::span<const std::span<const DataType>> groups,
             std::span<float> dmt,
             const CohFDMTMask& mask,
             std::optional<SizeType> n_valid = {}) const {
        const auto bytes = utils::as_baseband_byte_groups(groups);
        const auto valid =
            n_valid ? tail_valid(*n_valid) : std::vector<SizeType>{};
        utils::check_baseband_input_type<DataType>(m_plan->get_format(),
                                                   "CohFDMT");
        const std::scoped_lock lock(m_mutex);
        m_engine->execute(bytes, dmt, mask, valid);
    }
    template <BasebandDataType DataType>
    void run(std::span<const DeviceSpan<const DataType>> d_groups,
             DeviceSpan<float> d_dmt,
             const CohFDMTMask& mask,
             Stream stream,
             std::optional<SizeType> n_valid = {}) const {
        const Exec& exec = m_cfg.exec;
        const char* what =
            n_valid ? "CohFDMT::execute_tail" : "CohFDMT::execute";
        const auto bytes = detail::as_baseband_byte_groups(
            d_groups, {.backend = exec.backend, .id = exec.device}, "CohFDMT",
            what);
        detail::check_device(d_dmt.device, exec.backend, exec.device, what);
        const auto valid =
            n_valid ? tail_valid(*n_valid) : std::vector<SizeType>{};
        utils::check_baseband_input_type<DataType>(m_plan->get_format(),
                                                   "CohFDMT");
        const std::scoped_lock lock(m_mutex);
        m_engine->execute(bytes, d_dmt, mask, valid, stream);
    }

    // The engine holds a reference to *m_plan; declaration order matters.
    std::unique_ptr<plans::CohFDMTPlan> m_plan;
    detail::CohFDMTEngineConfig m_cfg;
    std::unique_ptr<detail::CohFDMTEngine> m_engine;
    // execute() is const but runs on the engine's buffers: calls from
    // several threads take turns (device calls only while they enqueue;
    // the engine orders their device work across streams).
    mutable std::mutex m_mutex;
};

CohFDMT::CohFDMT(const CohFDMTConfig& config,
                 Exec exec,
                 std::span<const uint8_t> kill_mask)
    : m_impl(std::make_unique<Impl>(config, exec, kill_mask)) {}

CohFDMT::~CohFDMT()                                   = default;
CohFDMT::CohFDMT(CohFDMT&& other) noexcept            = default;
CohFDMT& CohFDMT::operator=(CohFDMT&& other) noexcept = default;

const plans::CohFDMTPlan& CohFDMT::get_plan() const noexcept {
    return *m_impl->m_plan;
}
Backend CohFDMT::backend() const noexcept { return m_impl->m_cfg.exec.backend; }
int CohFDMT::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int CohFDMT::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_cfg.exec.device;
}
SizeType CohFDMT::get_block_nsamps() const noexcept {
    return m_impl->m_plan->get_block_nsamps();
}
SizeType CohFDMT::get_stride_nsamps() const noexcept {
    return m_impl->m_plan->get_stride_nsamps();
}
SizeType CohFDMT::get_output_nsamps() const noexcept {
    return m_impl->m_plan->get_output_nsamps();
}
SizeType CohFDMT::get_input_size(SizeType igroup) const {
    return m_impl->m_plan->get_input_size(igroup);
}
SizeType CohFDMT::get_dmt_size() const noexcept {
    return m_impl->m_plan->get_dmt_size();
}
plans::CohFDMTMemoryUsage CohFDMT::get_memory_usage() const noexcept {
    const std::scoped_lock lock(m_impl->m_mutex);
    return m_impl->m_engine->memory_usage();
}
std::string CohFDMT::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = detail::bytes_to_mib;
    return get_plan().summary() +
           fmt::format(
               "*** CohFDMT ({}) ***\n{}, block {} raw samples per subband, "
               "stride {}, {} output samples\n"
               "Memory: spectrum {:.1f} MiB, waterfall {:.1f} MiB, fine FDMT "
               "{:.1f} MiB, workspace {:.1f} MiB (total {:.1f} MiB); output "
               "buffer {:.1f} MiB per execute()\n",
               to_string(backend()),
               backend() == Backend::kCPU
                   ? fmt::format("{} threads", nthreads())
                   : fmt::format("device {}", device()),
               get_block_nsamps(), get_stride_nsamps(), get_output_nsamps(),
               mib(mem.spectrum), mib(mem.waterfall), mib(mem.fdmt),
               mib(mem.workspace), mib(mem.total()),
               mib(get_dmt_size() * sizeof(float)));
}

plans::CohFDMTMemoryUsage
CohFDMT::estimate_memory(const CohFDMTConfig& config,
                         Exec exec,
                         std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true);
    return impl.m_engine->memory_usage();
}

CohFDMTPlanEstimate CohFDMT::estimate_plan(const CohFDMTConfig& config,
                                           Exec exec,
                                           std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true);
    return {.plan = *impl.m_plan, .memory = impl.m_engine->memory_usage()};
}

plans::CohFDMTMemoryUsage
CohFDMT::estimate_minimum_memory(const CohFDMTConfig& config,
                                 Exec exec,
                                 std::span<const uint8_t> kill_mask) {
    const Impl impl(config, exec, kill_mask, true, true);
    return impl.m_engine->memory_usage();
}

CohFDMTBlockStats CohFDMT::get_block_stats() const {
    const std::scoped_lock lock(m_impl->m_mutex);
    return m_impl->m_engine->block_stats();
}

template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const DataType> data_in,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    m_impl->run<DataType>(std::span(&std::as_const(data_in), 1), dmt, mask);
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const std::span<const DataType>> groups,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    m_impl->run<DataType>(groups, dmt, mask);
}
template <BasebandDataType DataType>
void CohFDMT::execute(DeviceSpan<const DataType> d_data_in,
                      DeviceSpan<float> d_dmt,
                      Stream stream) const {
    execute(d_data_in, d_dmt, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
void CohFDMT::execute(DeviceSpan<const DataType> d_data_in,
                      DeviceSpan<float> d_dmt,
                      const CohFDMTMask& mask,
                      Stream stream) const {
    m_impl->run<DataType>(std::span(&std::as_const(d_data_in), 1), d_dmt, mask,
                          stream);
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const DeviceSpan<const DataType>> d_groups,
                      DeviceSpan<float> d_dmt,
                      Stream stream) const {
    execute(d_groups, d_dmt, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const DeviceSpan<const DataType>> d_groups,
                      DeviceSpan<float> d_dmt,
                      const CohFDMTMask& mask,
                      Stream stream) const {
    m_impl->run<DataType>(d_groups, d_dmt, mask, stream);
}

template <BasebandDataType DataType>
SizeType CohFDMT::execute_tail(std::span<const DataType> data_in,
                               SizeType n_valid,
                               std::span<float> dmt,
                               const CohFDMTMask& mask) const {
    m_impl->run<DataType>(std::span(&std::as_const(data_in), 1), dmt, mask,
                          n_valid);
    return m_impl->tail_outputs(n_valid);
}
template <BasebandDataType DataType>
SizeType
CohFDMT::execute_tail(std::span<const std::span<const DataType>> groups,
                      SizeType n_valid,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    m_impl->run<DataType>(groups, dmt, mask, n_valid);
    return m_impl->tail_outputs(n_valid);
}
template <BasebandDataType DataType>
SizeType CohFDMT::execute_tail(DeviceSpan<const DataType> d_data_in,
                               SizeType n_valid,
                               DeviceSpan<float> d_dmt,
                               Stream stream) const {
    return execute_tail(d_data_in, n_valid, d_dmt, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
SizeType CohFDMT::execute_tail(DeviceSpan<const DataType> d_data_in,
                               SizeType n_valid,
                               DeviceSpan<float> d_dmt,
                               const CohFDMTMask& mask,
                               Stream stream) const {
    m_impl->run<DataType>(std::span(&std::as_const(d_data_in), 1), d_dmt, mask,
                          stream, n_valid);
    return m_impl->tail_outputs(n_valid);
}
template <BasebandDataType DataType>
SizeType
CohFDMT::execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                      SizeType n_valid,
                      DeviceSpan<float> d_dmt,
                      Stream stream) const {
    return execute_tail(d_groups, n_valid, d_dmt, CohFDMTMask{}, stream);
}
template <BasebandDataType DataType>
SizeType
CohFDMT::execute_tail(std::span<const DeviceSpan<const DataType>> d_groups,
                      SizeType n_valid,
                      DeviceSpan<float> d_dmt,
                      const CohFDMTMask& mask,
                      Stream stream) const {
    m_impl->run<DataType>(d_groups, d_dmt, mask, stream, n_valid);
    return m_impl->tail_outputs(n_valid);
}

// Instantiate the public execute methods for each ByteDataType.
#define DMT_CFDMT_INSTANTIATE(T)                                               \
    template void CohFDMT::execute<T>(std::span<const T>, std::span<float>,    \
                                      const CohFDMTMask&) const;               \
    template void CohFDMT::execute<T>(std::span<const std::span<const T>>,     \
                                      std::span<float>, const CohFDMTMask&)    \
        const;                                                                 \
    template void CohFDMT::execute<T>(DeviceSpan<const T>, DeviceSpan<float>,  \
                                      Stream) const;                           \
    template void CohFDMT::execute<T>(DeviceSpan<const T>, DeviceSpan<float>,  \
                                      const CohFDMTMask&, Stream) const;       \
    template void CohFDMT::execute<T>(std::span<const DeviceSpan<const T>>,    \
                                      DeviceSpan<float>, Stream) const;        \
    template void CohFDMT::execute<T>(std::span<const DeviceSpan<const T>>,    \
                                      DeviceSpan<float>, const CohFDMTMask&,   \
                                      Stream) const;                           \
    template SizeType CohFDMT::execute_tail<T>(std::span<const T>, SizeType,   \
                                               std::span<float>,               \
                                               const CohFDMTMask&) const;      \
    template SizeType CohFDMT::execute_tail<T>(                                \
        std::span<const std::span<const T>>, SizeType, std::span<float>,       \
        const CohFDMTMask&) const;                                             \
    template SizeType CohFDMT::execute_tail<T>(                                \
        DeviceSpan<const T>, SizeType, DeviceSpan<float>, Stream) const;       \
    template SizeType CohFDMT::execute_tail<T>(                                \
        DeviceSpan<const T>, SizeType, DeviceSpan<float>, const CohFDMTMask&,  \
        Stream) const;                                                         \
    template SizeType CohFDMT::execute_tail<T>(                                \
        std::span<const DeviceSpan<const T>>, SizeType, DeviceSpan<float>,     \
        Stream) const;                                                         \
    template SizeType CohFDMT::execute_tail<T>(                                \
        std::span<const DeviceSpan<const T>>, SizeType, DeviceSpan<float>,     \
        const CohFDMTMask&, Stream) const;
DMT_CFDMT_INSTANTIATE(char)
DMT_CFDMT_INSTANTIATE(int8_t)
DMT_CFDMT_INSTANTIATE(uint8_t)
DMT_CFDMT_INSTANTIATE(std::complex<float>)
#undef DMT_CFDMT_INSTANTIATE

} // namespace dmt::algorithms
