#include "dmt/algorithms/baseband_dechirp.hpp"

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
#include "dmt/common/types.hpp"

#include "dmt/baseband_dechirp_common.hpp"
#include "dmt/engines.hpp"

namespace dmt::algorithms {

namespace {

std::unique_ptr<detail::BasebandDechirpEngine>
make_dechirp_engine(const detail::BasebandDechirpGeometry& geom,
                    const detail::BasebandDechirpEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_baseband_dechirp_cpu(geom, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_baseband_dechirp_gpu(geom, cfg);
    }
#endif
    detail::throw_unavailable("BasebandDechirp", cfg.exec.backend);
}

template <typename DataType>
std::span<const uint8_t> as_bytes_view(std::span<const DataType> s) {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size_bytes()};
}

template <typename DataType>
DeviceSpan<const uint8_t> as_bytes_view(DeviceSpan<const DataType> s) {
    if (s.count > std::numeric_limits<SizeType>::max() / sizeof(DataType)) {
        throw std::invalid_argument(
            "BasebandDechirp: device span byte length overflows SizeType");
    }
    DeviceSpan<const uint8_t> out;
    out.handle      = s.handle;
    out.byte_offset = s.byte_offset;
    out.count       = s.count * sizeof(DataType);
    out.device      = s.device;
    return out;
}

template <typename DataType>
void check_input_type(const BasebandFormat& format) {
    constexpr bool kIsFloat = std::is_same_v<DataType, std::complex<float>>;
    const bool want_float   = format.nbits == 32;
    if (kIsFloat != want_float) {
        throw std::invalid_argument(fmt::format(
            "BasebandDechirp: BasebandFormat nbits={} takes {} input",
            format.nbits,
            want_float ? "std::complex<float>" : "byte (char, int8, uint8)"));
    }
}

} // namespace

class BasebandDechirp::Impl {
public:
    Impl(const BasebandDechirpConfig& config,
         Exec exec,
         bool estimate_only = false)
        : m_geom(detail::make_dechirp_geometry(config)),
          m_cfg{.exec = exec, .defer_allocation = true},
          m_engine(make_dechirp_engine(m_geom, m_cfg)) {
        if (!estimate_only) {
            m_engine->allocate();
        }
    }

    // The engine keeps a reference to m_geom; declaration order matters.
    detail::BasebandDechirpGeometry m_geom;
    detail::BasebandDechirpEngineConfig m_cfg;
    std::unique_ptr<detail::BasebandDechirpEngine> m_engine;
    mutable std::mutex m_mutex;
};

BasebandDechirp::BasebandDechirp(const BasebandDechirpConfig& config, Exec exec)
    : m_impl(std::make_unique<Impl>(config, exec)) {}

BasebandDechirp::~BasebandDechirp()                          = default;
BasebandDechirp::BasebandDechirp(BasebandDechirp&&) noexcept = default;
BasebandDechirp&
BasebandDechirp::operator=(BasebandDechirp&&) noexcept = default;

const BasebandDechirpConfig& BasebandDechirp::get_config() const noexcept {
    return m_impl->m_geom.config;
}
Backend BasebandDechirp::backend() const noexcept {
    return m_impl->m_cfg.exec.backend;
}
int BasebandDechirp::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int BasebandDechirp::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_cfg.exec.device;
}
float BasebandDechirp::get_f_min() const noexcept {
    return m_impl->m_geom.f_min;
}
float BasebandDechirp::get_f_max() const noexcept {
    return m_impl->m_geom.f_max;
}
float BasebandDechirp::get_bw() const noexcept {
    return m_impl->m_geom.f_max - m_impl->m_geom.f_min;
}
float BasebandDechirp::get_dm_ref() const noexcept {
    return m_impl->m_geom.config.dm_ref;
}
double BasebandDechirp::get_tbin() const noexcept {
    return m_impl->m_geom.tbin;
}
double BasebandDechirp::get_output_time_offset() const noexcept {
    return m_impl->m_geom.output_time_offset;
}
SizeType BasebandDechirp::get_nsub() const noexcept {
    return m_impl->m_geom.config.nsub;
}
const std::vector<SizeType>&
BasebandDechirp::get_subband_groups() const noexcept {
    return m_impl->m_geom.groups;
}
SizeType BasebandDechirp::get_nbin() const noexcept {
    return m_impl->m_geom.nbin;
}
SizeType BasebandDechirp::get_noverlap() const noexcept {
    return m_impl->m_geom.noverlap;
}
SizeType BasebandDechirp::get_step_nsamps() const noexcept {
    return m_impl->m_geom.step;
}
SizeType BasebandDechirp::get_nfft() const noexcept {
    return m_impl->m_geom.nfft;
}
SizeType BasebandDechirp::get_block_nsamps() const noexcept {
    return m_impl->m_geom.block_nsamps;
}
SizeType BasebandDechirp::get_output_nsamps() const noexcept {
    return m_impl->m_geom.output_nsamps;
}
SizeType BasebandDechirp::get_stride_nsamps() const noexcept {
    return m_impl->m_geom.stride_nsamps;
}
SizeType BasebandDechirp::get_output_size() const noexcept {
    return m_impl->m_geom.output_size;
}

SizeType BasebandDechirp::get_input_size(SizeType igroup) const {
    if (igroup >= m_impl->m_geom.input_bytes.size()) {
        throw std::out_of_range(
            fmt::format("BasebandDechirp: group index {} out of range [0, {})",
                        igroup, m_impl->m_geom.input_bytes.size()));
    }
    return m_impl->m_geom.input_bytes[igroup];
}

const std::vector<SizeType>&
BasebandDechirp::get_subband_read_offsets() const noexcept {
    return m_impl->m_geom.read_offsets;
}

BasebandFormat BasebandDechirp::get_output_format() noexcept {
    return BasebandFormat{.order          = "FTPRI",
                          .nbits          = 32,
                          .is_signed      = true,
                          .msb_first      = true,
                          .descending     = false,
                          .lower_sideband = false};
}

SizeType BasebandDechirp::required_block_nsamps(float f_center,
                                                float bw_sub,
                                                SizeType nsub,
                                                float dm_ref,
                                                SizeType output_nsamps) {
    if (output_nsamps == 0) {
        throw std::invalid_argument(
            "BasebandDechirp: output_nsamps must be > 0");
    }
    const SizeType noverlap =
        detail::compute_dechirp_noverlap(f_center, bw_sub, nsub, dm_ref);
    const SizeType two_ov = detail::dc_checked_mul(2, noverlap, "2 * noverlap");
    return detail::dc_checked_add(output_nsamps, two_ov, "block_nsamps");
}

BasebandDechirpMemoryUsage BasebandDechirp::get_memory_usage() const noexcept {
    const std::scoped_lock lock(m_impl->m_mutex);
    return m_impl->m_engine->memory_usage();
}

BasebandDechirpMemoryUsage
BasebandDechirp::estimate_memory(const BasebandDechirpConfig& config,
                                 Exec exec) {
    const Impl probe(config, exec, /*estimate_only=*/true);
    return probe.m_engine->memory_usage();
}

BasebandDechirpMemoryUsage
BasebandDechirp::estimate_minimum_memory(const BasebandDechirpConfig& config,
                                         Exec exec) {
    return estimate_memory(config, exec);
}

std::string BasebandDechirp::summary() const {
    const auto& g         = m_impl->m_geom;
    const auto m          = get_memory_usage();
    const double eff      = static_cast<double>(g.output_nsamps) /
                            static_cast<double>(g.block_nsamps);
    constexpr double kMiB = 1024.0 * 1024.0;
    return fmt::format(
        "BasebandDechirp ({}, dm_ref={:.4g}, {}x{:.4g} MHz, {:.3f}-{:.3f} MHz, "
        "nbin={}, noverlap={}, step={}, nfft={}, block={} -> out={} "
        "(eff={:.1f}%), workspace={:.2f} MiB, output={:.2f} MiB)",
        to_string(backend()), g.config.dm_ref, g.config.nsub, g.config.bw_sub,
        g.f_min, g.f_max, g.nbin, g.noverlap, g.step, g.nfft, g.block_nsamps,
        g.output_nsamps, 100.0 * eff, static_cast<double>(m.workspace) / kMiB,
        static_cast<double>(m.output) / kMiB);
}

template <BasebandDataType DataType>
void BasebandDechirp::execute(std::span<const DataType> data_in,
                              std::span<ComplexType> out) const {
    check_input_type<DataType>(m_impl->m_geom.config.format);
    const std::span<const uint8_t> one = as_bytes_view(data_in);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&one, 1), out);
}

template <BasebandDataType DataType>
void BasebandDechirp::execute(std::span<const std::span<const DataType>> groups,
                              std::span<ComplexType> out) const {
    check_input_type<DataType>(m_impl->m_geom.config.format);
    std::vector<std::span<const uint8_t>> raw;
    raw.reserve(groups.size());
    for (const auto& s : groups) {
        raw.push_back(as_bytes_view(s));
    }
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(raw, out);
}

template <BasebandDataType DataType>
void BasebandDechirp::execute(DeviceSpan<const DataType> d_data_in,
                              DeviceSpan<ComplexType> d_out,
                              Stream stream) const {
    check_input_type<DataType>(m_impl->m_geom.config.format);
    detail::check_device(d_data_in.device, backend(), device(),
                         "BasebandDechirp::execute input");
    detail::check_device(d_out.device, backend(), device(),
                         "BasebandDechirp::execute output");
    const DeviceSpan<const uint8_t> one = as_bytes_view(d_data_in);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&one, 1), d_out, stream);
}

template <BasebandDataType DataType>
void BasebandDechirp::execute(
    std::span<const DeviceSpan<const DataType>> d_groups,
    DeviceSpan<ComplexType> d_out,
    Stream stream) const {
    check_input_type<DataType>(m_impl->m_geom.config.format);
    detail::check_device(d_out.device, backend(), device(),
                         "BasebandDechirp::execute output");
    std::vector<DeviceSpan<const uint8_t>> raw;
    raw.reserve(d_groups.size());
    for (const auto& s : d_groups) {
        detail::check_device(s.device, backend(), device(),
                             "BasebandDechirp::execute input");
        raw.push_back(as_bytes_view(s));
    }
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(raw, d_out, stream);
}

// Explicit template instantiations for all BasebandDataType types.
#define DMT_INSTANTIATE_DECHIRP(T)                                             \
    template void BasebandDechirp::execute<T>(std::span<const T>,              \
                                              std::span<ComplexType>) const;   \
    template void BasebandDechirp::execute<T>(                                 \
        std::span<const std::span<const T>>, std::span<ComplexType>) const;    \
    template void BasebandDechirp::execute<T>(                                 \
        DeviceSpan<const T>, DeviceSpan<ComplexType>, Stream) const;           \
    template void BasebandDechirp::execute<T>(                                 \
        std::span<const DeviceSpan<const T>>, DeviceSpan<ComplexType>, Stream) \
        const;

DMT_INSTANTIATE_DECHIRP(uint8_t)
DMT_INSTANTIATE_DECHIRP(int8_t)
DMT_INSTANTIATE_DECHIRP(char)
DMT_INSTANTIATE_DECHIRP(ComplexType)

#undef DMT_INSTANTIATE_DECHIRP

} // namespace dmt::algorithms
