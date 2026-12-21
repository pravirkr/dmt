#include "dmt/algorithms/cfdmt.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "dmt/common/backend.hpp"
#include "dmt/common/plans.hpp"
#include "dmt/common/types.hpp"

#include "dmt/cfdmt_common.hpp"
#include "dmt/engines.hpp"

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

// The engines take raw bytes; int8_t and uint8_t views of the same memory
// are interchangeable (the BasebandFormat decides the decoding), and
// complex float samples are their float32 elements' bytes (nbits 32).
template <typename DataType>
std::span<const uint8_t> as_bytes_view(std::span<const DataType> s) {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size_bytes()};
}

template <typename DataType>
DeviceSpan<const uint8_t> as_bytes_view(DeviceSpan<const DataType> s) {
    if (s.count > std::numeric_limits<SizeType>::max() / sizeof(DataType)) {
        throw std::invalid_argument(
            "CohFDMT: device span byte length overflows SizeType");
    }
    DeviceSpan<const uint8_t> out;
    out.handle      = s.handle;
    out.byte_offset = s.byte_offset;
    out.count       = s.count * sizeof(DataType);
    out.device      = s.device;
    return out;
}

// std::complex<float> input exactly when the format's elements are float32.
template <typename DataType>
void check_input_type(const plans::CohFDMTPlan& plan) {
    constexpr bool kIsFloat = std::is_same_v<DataType, std::complex<float>>;
    const bool want_float   = plan.get_format().nbits == 32;
    if (kIsFloat != want_float) {
        throw std::invalid_argument(fmt::format(
            "CohFDMT: BasebandFormat nbits={} takes {} input",
            plan.get_format().nbits,
            want_float ? "std::complex<float>" : "byte (char, int8, uint8)"));
    }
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
SizeType CohFDMT::get_buffer_size() const noexcept {
    return m_impl->m_plan->get_buffer_size();
}
plans::CohFDMTMemoryUsage CohFDMT::get_memory_usage() const noexcept {
    const std::scoped_lock lock(m_impl->m_mutex);
    return m_impl->m_engine->memory_usage();
}
std::string CohFDMT::summary() const {
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType b) {
        return static_cast<double>(b) / 1048576.0;
    };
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
                      std::span<float> dmt) const {
    execute(data_in, dmt, CohFDMTMask{});
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const DataType> data_in,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    const std::span<const uint8_t> group = as_bytes_view(data_in);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), dmt, mask, {});
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const std::span<const DataType>> groups,
                      std::span<float> dmt) const {
    execute(groups, dmt, CohFDMTMask{});
}
template <BasebandDataType DataType>
void CohFDMT::execute(std::span<const std::span<const DataType>> groups,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    std::vector<std::span<const uint8_t>> bytes;
    bytes.reserve(groups.size());
    for (const auto& g : groups) {
        bytes.push_back(as_bytes_view(g));
    }
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, dmt, mask, {});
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
    detail::check_device(d_data_in.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute");
    detail::check_device(d_dmt.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute");
    const DeviceSpan<const uint8_t> group = as_bytes_view(d_data_in);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), d_dmt, mask, {}, stream);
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
    std::vector<DeviceSpan<const uint8_t>> bytes;
    bytes.reserve(d_groups.size());
    for (const auto& g : d_groups) {
        detail::check_device(g.device, backend(), m_impl->m_cfg.exec.device,
                             "CohFDMT::execute");
        bytes.push_back(as_bytes_view(g));
    }
    detail::check_device(d_dmt.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute");
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, d_dmt, mask, {}, stream);
}

template <BasebandDataType DataType>
SizeType CohFDMT::execute_tail(std::span<const DataType> data_in,
                               SizeType n_valid,
                               std::span<float> dmt) const {
    return execute_tail(data_in, n_valid, dmt, CohFDMTMask{});
}
template <BasebandDataType DataType>
SizeType CohFDMT::execute_tail(std::span<const DataType> data_in,
                               SizeType n_valid,
                               std::span<float> dmt,
                               const CohFDMTMask& mask) const {
    const std::span<const uint8_t> group = as_bytes_view(data_in);
    const auto valid                     = m_impl->tail_valid(n_valid);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), dmt, mask, valid);
    return m_impl->tail_outputs(n_valid);
}
template <BasebandDataType DataType>
SizeType
CohFDMT::execute_tail(std::span<const std::span<const DataType>> groups,
                      SizeType n_valid,
                      std::span<float> dmt) const {
    return execute_tail(groups, n_valid, dmt, CohFDMTMask{});
}
template <BasebandDataType DataType>
SizeType
CohFDMT::execute_tail(std::span<const std::span<const DataType>> groups,
                      SizeType n_valid,
                      std::span<float> dmt,
                      const CohFDMTMask& mask) const {
    std::vector<std::span<const uint8_t>> bytes;
    bytes.reserve(groups.size());
    for (const auto& g : groups) {
        bytes.push_back(as_bytes_view(g));
    }
    const auto valid = m_impl->tail_valid(n_valid);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, dmt, mask, valid);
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
    detail::check_device(d_data_in.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute_tail");
    detail::check_device(d_dmt.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute_tail");
    const DeviceSpan<const uint8_t> group = as_bytes_view(d_data_in);
    const auto valid                      = m_impl->tail_valid(n_valid);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), d_dmt, mask, valid, stream);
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
    std::vector<DeviceSpan<const uint8_t>> bytes;
    bytes.reserve(d_groups.size());
    for (const auto& g : d_groups) {
        detail::check_device(g.device, backend(), m_impl->m_cfg.exec.device,
                             "CohFDMT::execute_tail");
        bytes.push_back(as_bytes_view(g));
    }
    detail::check_device(d_dmt.device, backend(), m_impl->m_cfg.exec.device,
                         "CohFDMT::execute_tail");
    const auto valid = m_impl->tail_valid(n_valid);
    check_input_type<DataType>(*m_impl->m_plan);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, d_dmt, mask, valid, stream);
    return m_impl->tail_outputs(n_valid);
}

// Instantiate the public execute methods for each ByteDataType.
#define DMT_CFDMT_INSTANTIATE(T)                                               \
    template void CohFDMT::execute<T>(std::span<const T>, std::span<float>)    \
        const;                                                                 \
    template void CohFDMT::execute<T>(std::span<const T>, std::span<float>,    \
                                      const CohFDMTMask&) const;               \
    template void CohFDMT::execute<T>(std::span<const std::span<const T>>,     \
                                      std::span<float>) const;                 \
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
                                               std::span<float>) const;        \
    template SizeType CohFDMT::execute_tail<T>(std::span<const T>, SizeType,   \
                                               std::span<float>,               \
                                               const CohFDMTMask&) const;      \
    template SizeType CohFDMT::execute_tail<T>(                                \
        std::span<const std::span<const T>>, SizeType, std::span<float>)       \
        const;                                                                 \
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
