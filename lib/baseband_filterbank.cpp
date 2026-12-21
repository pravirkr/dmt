#include "dmt/algorithms/baseband_filterbank.hpp"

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

#include "dmt/baseband_filterbank_common.hpp"
#include "dmt/engines.hpp"

namespace dmt::algorithms {

namespace {

std::unique_ptr<detail::BasebandFilterbankEngine>
make_filterbank_engine(const detail::BasebandFilterbankGeometry& geom,
                       const detail::BasebandFilterbankEngineConfig& cfg) {
    if (cfg.exec.backend == Backend::kCPU) {
        return detail::make_baseband_filterbank_cpu(geom, cfg);
    }
#ifdef DMT_ENABLE_GPU
    if (cfg.exec.backend == detail::kGPUBackend) {
        return detail::make_baseband_filterbank_gpu(geom, cfg);
    }
#endif
    detail::throw_unavailable("BasebandFilterbank", cfg.exec.backend);
}

template <typename DataType>
std::span<const uint8_t> as_bytes_view(std::span<const DataType> s) {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size_bytes()};
}

template <typename DataType>
DeviceSpan<const uint8_t> as_bytes_view(DeviceSpan<const DataType> s) {
    if (s.count > std::numeric_limits<SizeType>::max() / sizeof(DataType)) {
        throw std::invalid_argument(
            "BasebandFilterbank: device span byte length overflows SizeType");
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
            "BasebandFilterbank: BasebandFormat nbits={} takes {} input",
            format.nbits,
            want_float ? "std::complex<float>" : "byte (char, int8, uint8)"));
    }
}

} // namespace

class BasebandFilterbank::Impl {
public:
    Impl(const BasebandFilterbankConfig& config,
         Exec exec,
         bool estimate_only = false)
        : m_geom(detail::make_filterbank_geometry(config)),
          m_cfg{.exec = exec, .defer_allocation = true},
          m_engine(make_filterbank_engine(m_geom, m_cfg)) {
        if (!estimate_only) {
            m_engine->allocate();
        }
    }

    // The engine keeps a reference to m_geom; declaration order matters.
    detail::BasebandFilterbankGeometry m_geom;
    detail::BasebandFilterbankEngineConfig m_cfg;
    std::unique_ptr<detail::BasebandFilterbankEngine> m_engine;
    mutable std::mutex m_mutex;
};

BasebandFilterbank::BasebandFilterbank(const BasebandFilterbankConfig& config,
                                       Exec exec)
    : m_impl(std::make_unique<Impl>(config, exec)) {}

BasebandFilterbank::~BasebandFilterbank()                             = default;
BasebandFilterbank::BasebandFilterbank(BasebandFilterbank&&) noexcept = default;
BasebandFilterbank&
BasebandFilterbank::operator=(BasebandFilterbank&&) noexcept = default;

const BasebandFilterbankConfig&
BasebandFilterbank::get_config() const noexcept {
    return m_impl->m_geom.config;
}
Backend BasebandFilterbank::backend() const noexcept {
    return m_impl->m_cfg.exec.backend;
}
int BasebandFilterbank::nthreads() const noexcept {
    return backend() == Backend::kCPU ? std::max(1, m_impl->m_cfg.exec.nthreads)
                                      : 1;
}
int BasebandFilterbank::device() const noexcept {
    return backend() == Backend::kCPU ? -1 : m_impl->m_cfg.exec.device;
}
float BasebandFilterbank::get_f_min() const noexcept {
    return m_impl->m_geom.f_min;
}
float BasebandFilterbank::get_f_max() const noexcept {
    return m_impl->m_geom.f_max;
}
float BasebandFilterbank::get_bw() const noexcept {
    return m_impl->m_geom.f_max - m_impl->m_geom.f_min;
}
double BasebandFilterbank::get_f0() const noexcept {
    return m_impl->m_geom.f_min_d + (0.5 * m_impl->m_geom.df);
}
double BasebandFilterbank::get_df() const noexcept { return m_impl->m_geom.df; }
std::vector<double> BasebandFilterbank::get_channel_frequencies() const {
    const auto nchans = m_impl->m_geom.nchans;
    const double fmin = m_impl->m_geom.f_min_d;
    const double df   = m_impl->m_geom.df;
    std::vector<double> freqs(nchans);
    for (SizeType c = 0; c < nchans; ++c) {
        freqs[c] = fmin + ((static_cast<double>(c) + 0.5) * df);
    }
    return freqs;
}
SizeType BasebandFilterbank::get_nsub() const noexcept {
    return m_impl->m_geom.config.nsub;
}
const std::vector<SizeType>&
BasebandFilterbank::get_subband_groups() const noexcept {
    return m_impl->m_geom.groups;
}
SizeType BasebandFilterbank::get_n_v() const noexcept {
    return m_impl->m_geom.n_v;
}
SizeType BasebandFilterbank::get_nchans() const noexcept {
    return m_impl->m_geom.nchans;
}
SizeType BasebandFilterbank::get_npol() const noexcept {
    return m_impl->m_geom.npol;
}
SizeType BasebandFilterbank::get_hop_nsamps() const noexcept {
    return m_impl->m_geom.hop;
}
SizeType BasebandFilterbank::get_nframes() const noexcept {
    return m_impl->m_geom.nframes;
}
SizeType BasebandFilterbank::get_tscrunch() const noexcept {
    return m_impl->m_geom.tscrunch;
}
double BasebandFilterbank::get_tbin() const noexcept {
    return m_impl->m_geom.tbin;
}
double BasebandFilterbank::get_tsamp() const noexcept {
    return m_impl->m_geom.tsamp;
}
double BasebandFilterbank::get_output_time_offset() const noexcept {
    return m_impl->m_geom.output_time_offset;
}
SizeType BasebandFilterbank::get_block_nsamps() const noexcept {
    return m_impl->m_geom.config.block_nsamps;
}
SizeType BasebandFilterbank::get_stride_nsamps() const noexcept {
    return m_impl->m_geom.stride_nsamps;
}
SizeType BasebandFilterbank::get_output_nsamps() const noexcept {
    return m_impl->m_geom.nout;
}
SizeType BasebandFilterbank::get_output_size() const noexcept {
    return m_impl->m_geom.output_size;
}
SizeType BasebandFilterbank::get_input_size(SizeType igroup) const {
    if (igroup >= m_impl->m_geom.input_bytes.size()) {
        throw std::out_of_range(
            fmt::format("BasebandFilterbank: group {} out of range [0, {})",
                        igroup, m_impl->m_geom.input_bytes.size()));
    }
    return m_impl->m_geom.input_bytes[igroup];
}
BasebandFilterbankMemoryUsage
BasebandFilterbank::get_memory_usage() const noexcept {
    const std::scoped_lock lock(m_impl->m_mutex);
    return m_impl->m_engine->memory_usage();
}
BasebandFilterbankMemoryUsage
BasebandFilterbank::estimate_memory(const BasebandFilterbankConfig& config,
                                    Exec exec) {
    const Impl impl(config, exec, true);
    return impl.m_engine->memory_usage();
}
BasebandFilterbankMemoryUsage BasebandFilterbank::estimate_minimum_memory(
    const BasebandFilterbankConfig& config, Exec exec) {
    return estimate_memory(config, exec);
}
std::string BasebandFilterbank::summary() const {
    const auto& g  = m_impl->m_geom;
    const auto mem = get_memory_usage();
    const auto mib = [](SizeType bytes) {
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    };
    return fmt::format(
        "*** BasebandFilterbank ({}) ***\n"
        "{}, band {:.4f}-{:.4f} MHz ({} subbands x {:.6f} MHz, {} group(s))\n"
        "Channels: n_v={} per subband, {} total (df {:.6f} MHz, f0 {:.4f} MHz, "
        "ascending)\n"
        "Block: {} raw samples/subband, hop {}, {} frames, tscrunch {} -> {} "
        "output rows (tsamp {:.4g} s, stride {}, {})\n"
        "Memory: workspace {:.1f} MiB; output {:.1f} MiB per execute()\n",
        to_string(backend()),
        backend() == Backend::kCPU ? fmt::format("{} threads", nthreads())
                                   : fmt::format("device {}", device()),
        g.f_min, g.f_max, g.config.nsub, g.config.bw_sub, g.groups.size(),
        g.n_v, g.nchans, g.df, get_f0(), g.config.block_nsamps, g.hop,
        g.nframes, g.tscrunch, g.nout, g.tsamp, g.stride_nsamps,
        g.config.per_pol ? "per-pol (2 pols)" : "Stokes I", mib(mem.workspace),
        mib(mem.output));
}

template <BasebandDataType DataType>
void BasebandFilterbank::execute(std::span<const DataType> data_in,
                                 std::span<float> out) const {
    const std::span<const uint8_t> group = as_bytes_view(data_in);
    check_input_type<DataType>(m_impl->m_geom.config.format);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), out);
}

template <BasebandDataType DataType>
void BasebandFilterbank::execute(
    std::span<const std::span<const DataType>> groups,
    std::span<float> out) const {
    std::vector<std::span<const uint8_t>> bytes;
    bytes.reserve(groups.size());
    for (const auto& g : groups) {
        bytes.push_back(as_bytes_view(g));
    }
    check_input_type<DataType>(m_impl->m_geom.config.format);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, out);
}

template <BasebandDataType DataType>
void BasebandFilterbank::execute(DeviceSpan<const DataType> d_data_in,
                                 DeviceSpan<float> d_out,
                                 Stream stream) const {
    detail::check_device(d_data_in.device, backend(), m_impl->m_cfg.exec.device,
                         "BasebandFilterbank::execute");
    detail::check_device(d_out.device, backend(), m_impl->m_cfg.exec.device,
                         "BasebandFilterbank::execute");
    const DeviceSpan<const uint8_t> group = as_bytes_view(d_data_in);
    check_input_type<DataType>(m_impl->m_geom.config.format);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(std::span(&group, 1), d_out, stream);
}

template <BasebandDataType DataType>
void BasebandFilterbank::execute(
    std::span<const DeviceSpan<const DataType>> d_groups,
    DeviceSpan<float> d_out,
    Stream stream) const {
    std::vector<DeviceSpan<const uint8_t>> bytes;
    bytes.reserve(d_groups.size());
    for (const auto& g : d_groups) {
        detail::check_device(g.device, backend(), m_impl->m_cfg.exec.device,
                             "BasebandFilterbank::execute");
        bytes.push_back(as_bytes_view(g));
    }
    detail::check_device(d_out.device, backend(), m_impl->m_cfg.exec.device,
                         "BasebandFilterbank::execute");
    check_input_type<DataType>(m_impl->m_geom.config.format);
    const std::scoped_lock lock(m_impl->m_mutex);
    m_impl->m_engine->execute(bytes, d_out, stream);
}

#define DMT_FILTERBANK_INSTANTIATE(T)                                          \
    template void BasebandFilterbank::execute<T>(std::span<const T>,           \
                                                 std::span<float>) const;      \
    template void BasebandFilterbank::execute<T>(                              \
        std::span<const std::span<const T>>, std::span<float>) const;          \
    template void BasebandFilterbank::execute<T>(                              \
        DeviceSpan<const T>, DeviceSpan<float>, Stream) const;                 \
    template void BasebandFilterbank::execute<T>(                              \
        std::span<const DeviceSpan<const T>>, DeviceSpan<float>, Stream)       \
        const;
DMT_FILTERBANK_INSTANTIATE(char)
DMT_FILTERBANK_INSTANTIATE(int8_t)
DMT_FILTERBANK_INSTANTIATE(uint8_t)
DMT_FILTERBANK_INSTANTIATE(std::complex<float>)
#undef DMT_FILTERBANK_INSTANTIATE

} // namespace dmt::algorithms
