#include "dmt/common/backend.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/common/types.hpp"

#include "dmt/engines.hpp"

namespace dmt {

std::string_view to_string(Backend backend) noexcept {
    switch (backend) {
    case Backend::kCPU:
        return "cpu";
    case Backend::kCUDA:
        return "cuda";
    case Backend::kHIP:
        return "hip";
    }
    return "unknown";
}

Backend parse_backend(std::string_view name) {
    for (const auto b : {Backend::kCPU, Backend::kCUDA, Backend::kHIP}) {
        if (name == to_string(b)) {
            return b;
        }
    }
    throw std::invalid_argument(fmt::format(
        "Unknown backend '{}'. Expected 'cpu', 'cuda' or 'hip'", name));
}

std::vector<Backend> available_backends() {
    std::vector<Backend> out{Backend::kCPU};
#ifdef DMT_ENABLE_GPU
    out.push_back(algorithms::detail::kGPUBackend);
#endif
    return out;
}

bool is_available(Backend backend) {
    const auto avail = available_backends();
    return std::ranges::find(avail, backend) != avail.end();
}

#ifndef DMT_ENABLE_GPU
// GPU builds define these in lib/cuda/backend_gpu.cu.
int pointer_device(Backend /*backend*/, const void* /*ptr*/) { return -1; }

void stream_wait(Backend backend,
                 int /*device*/,
                 Stream /*consumer*/,
                 Stream /*producer*/) {
    algorithms::detail::throw_unavailable("stream_wait", backend);
}

namespace backend_detail {

void* record_stream_event(Backend /*backend*/,
                          int /*device*/,
                          Stream /*stream*/) noexcept {
    return nullptr;
}

bool event_ready(Backend /*backend*/,
                 int /*device*/,
                 void* /*event*/) noexcept {
    return true;
}

void destroy_stream_event(Backend /*backend*/,
                          int /*device*/,
                          void* /*event*/,
                          bool /*wait*/) noexcept {}

void stream_synchronize(Backend /*backend*/,
                        int /*device*/,
                        Stream /*stream*/) noexcept {}

} // namespace backend_detail
#endif

} // namespace dmt

namespace dmt::algorithms::detail {

void throw_no_device_memory(std::string_view what, Backend backend) {
    throw std::invalid_argument(
        fmt::format("{}: device memory is not supported by the {} backend; "
                    "pass host memory (std::span) instead",
                    what, to_string(backend)));
}

void throw_unavailable(std::string_view algorithm, Backend backend) {
    std::string names;
    for (const auto b : available_backends()) {
        names += names.empty() ? "" : ", ";
        names += to_string(b);
    }
    throw std::invalid_argument(
        fmt::format("{}: backend '{}' is not available in this build "
                    "(available: {})",
                    algorithm, to_string(backend), names));
}

void check_device(const Device& view,
                  Backend backend,
                  int device,
                  std::string_view what) {
    if (view.id < 0) {
        return;
    }
    if (view.backend != backend || view.id != device) {
        throw std::invalid_argument(fmt::format(
            "{}: memory is on {}:{} but this instance runs on {}:{}", what,
            to_string(view.backend), view.id, to_string(backend), device));
    }
}

// Device-memory defaults: host-only engines inherit these.
void FDMTEngine::execute(DeviceSpan<const float> /*waterfall*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
    throw_no_device_memory("FDMT::execute", backend());
}
void FDMTEngine::execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                         SizeType /*nbits*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
    throw_no_device_memory("FDMT::execute", backend());
}
void FDMTEngine::reset(DeviceSpan<const float> /*waterfall*/,
                       DeviceSpan<float> /*dmt*/,
                       Stream /*stream*/) {
    throw_no_device_memory("FDMT::reset", backend());
}
void FDMTEngine::reset(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                       SizeType /*nbits*/,
                       DeviceSpan<float> /*dmt*/,
                       Stream /*stream*/) {
    throw_no_device_memory("FDMT::reset", backend());
}
DeviceSpan<const float> FDMTEngine::view_level_data_device() const {
    throw_no_device_memory("FDMT::view_level_data_device", backend());
}
algorithms::FDMTSubbandDeviceView
FDMTEngine::view_subband_device(SizeType /*subband_idx*/) const {
    throw_no_device_memory("FDMT::view_subband_device", backend());
}
void FDMTEngine::save_history(DeviceSpan<float> /*out*/,
                              Stream /*stream*/) const {
    throw_no_device_memory("FDMT::save_history", backend());
}
void FDMTEngine::load_history(DeviceSpan<const float> /*in*/,
                              Stream /*stream*/) {
    throw_no_device_memory("FDMT::load_history", backend());
}

void DDMTEngine::execute(DeviceSpan<const float> /*waterfall*/,
                         DeviceSpan<float> /*dmt*/,
                         Stream /*stream*/) {
    throw_no_device_memory("DDMT::execute", backend());
}
void DDMTEngine::execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                         SizeType /*nsamps*/,
                         DeviceSpan<int32_t> /*dmt*/,
                         Stream /*stream*/) {
    throw_no_device_memory("DDMT::execute", backend());
}
void DDMTEngine::execute_time_major(
    DeviceSpan<const uint8_t> /*filterbank_packed*/,
    SizeType /*nsamps*/,
    DeviceSpan<int32_t> /*dmt*/,
    Stream /*stream*/) {
    throw_no_device_memory("DDMT::execute_time_major", backend());
}
void DDMTEngine::save_history(DeviceSpan<float> /*out*/,
                              Stream /*stream*/) const {
    throw_no_device_memory("DDMT::save_history", backend());
}
void DDMTEngine::save_history(DeviceSpan<uint8_t> /*out*/,
                              Stream /*stream*/) const {
    throw_no_device_memory("DDMT::save_history", backend());
}
void DDMTEngine::load_history(DeviceSpan<const float> /*in*/,
                              Stream /*stream*/) {
    throw_no_device_memory("DDMT::load_history", backend());
}
void DDMTEngine::load_history(DeviceSpan<const uint8_t> /*in*/,
                              Stream /*stream*/) {
    throw_no_device_memory("DDMT::load_history", backend());
}

void DDMTFFTEngine::execute(DeviceSpan<const float> /*waterfall*/,
                            DeviceSpan<float> /*dmt*/,
                            Stream /*stream*/) {
    throw_no_device_memory("DDMTFFT::execute", backend());
}
void DDMTFFTEngine::execute(DeviceSpan<const uint8_t> /*waterfall_packed*/,
                            SizeType /*nsamps*/,
                            DeviceSpan<float> /*dmt*/,
                            Stream /*stream*/) {
    throw_no_device_memory("DDMTFFT::execute", backend());
}
void DDMTFFTEngine::execute_time_major(
    DeviceSpan<const uint8_t> /*filterbank_packed*/,
    SizeType /*nsamps*/,
    DeviceSpan<float> /*dmt*/,
    Stream /*stream*/) {
    throw_no_device_memory("DDMTFFT::execute_time_major", backend());
}
void DDMTFFTEngine::save_history(DeviceSpan<float> /*out*/,
                                 Stream /*stream*/) const {
    throw_no_device_memory("DDMTFFT::save_history", backend());
}
void DDMTFFTEngine::load_history(DeviceSpan<const float> /*in*/,
                                 Stream /*stream*/) {
    throw_no_device_memory("DDMTFFT::load_history", backend());
}

void FDMTFFTEngine::execute(DeviceSpan<const float> /*waterfall*/,
                            DeviceSpan<float> /*dmt*/,
                            Stream /*stream*/) {
    throw_no_device_memory("FDMTFFT::execute", backend());
}
void FDMTFFTEngine::reset(DeviceSpan<const float> /*waterfall*/,
                          DeviceSpan<float> /*dmt*/,
                          Stream /*stream*/) {
    throw_no_device_memory("FDMTFFT::reset", backend());
}
void FDMTFFTEngine::execute(DeviceSpan<const uint8_t> /*packed*/,
                            SizeType /*nbits*/,
                            bool time_major,
                            DeviceSpan<float> /*dmt*/,
                            Stream /*stream*/) {
    throw_no_device_memory(time_major ? "FDMTFFT::execute_time_major"
                                      : "FDMTFFT::execute",
                           backend());
}
void FDMTFFTEngine::reset(DeviceSpan<const uint8_t> /*packed*/,
                          SizeType /*nbits*/,
                          DeviceSpan<float> /*dmt*/,
                          Stream /*stream*/) {
    throw_no_device_memory("FDMTFFT::reset", backend());
}
void FDMTFFTEngine::save_history(DeviceSpan<float> /*out*/,
                                 Stream /*stream*/) const {
    throw_no_device_memory("FDMTFFT::save_history", backend());
}
void FDMTFFTEngine::load_history(DeviceSpan<const float> /*in*/,
                                 Stream /*stream*/) {
    throw_no_device_memory("FDMTFFT::load_history", backend());
}
DeviceSpan<const float> FDMTFFTEngine::view_level_data_device() const {
    throw_no_device_memory("FDMTFFT::view_level_data_device", backend());
}
algorithms::FDMTSubbandDeviceView
FDMTFFTEngine::view_subband_device(SizeType /*subband_idx*/) const {
    throw_no_device_memory("FDMTFFT::view_subband_device", backend());
}

void CohFDMTEngine::execute(
    std::span<const DeviceSpan<const uint8_t>> /*groups*/,
    DeviceSpan<float> /*dmt*/,
    const CohFDMTMask& /*mask*/,
    std::span<const SizeType> /*valid*/,
    Stream /*stream*/) {
    throw_no_device_memory("CohFDMT::execute", backend());
}
void CohFDMTEngine::prepare(
    std::span<const std::span<const uint8_t>> /*groups*/,
    const CohFDMTMask& /*mask*/,
    std::span<const SizeType> /*valid*/) {
    throw std::invalid_argument(
        fmt::format("CohFDMT: step-by-step execution is not available on {}",
                    to_string(backend())));
}
std::span<const float> CohFDMTEngine::trial(SizeType /*k*/) {
    throw std::invalid_argument(
        fmt::format("CohFDMT: step-by-step execution is not available on {}",
                    to_string(backend())));
}
void CohFDMTEngine::prepare(
    std::span<const DeviceSpan<const uint8_t>> /*groups*/,
    const CohFDMTMask& /*mask*/,
    std::span<const SizeType> /*valid*/,
    Stream /*stream*/) {
    throw_no_device_memory("CohFDMT::prepare", backend());
}
void CohFDMTEngine::block_live(std::span<uint8_t> /*live*/, Stream /*stream*/) {
    throw std::invalid_argument(fmt::format(
        "CohFDMT: block_live() is not available on {}", to_string(backend())));
}
DeviceSpan<const float> CohFDMTEngine::trial_device(SizeType /*k*/,
                                                    Stream /*stream*/) {
    throw_no_device_memory("CohFDMT::trial_device", backend());
}

void BasebandFilterbankEngine::execute(
    std::span<const DeviceSpan<const uint8_t>> /*groups*/,
    DeviceSpan<float> /*out*/,
    Stream /*stream*/) {
    throw_no_device_memory("BasebandFilterbank::execute", backend());
}

void BasebandDechirpEngine::execute(
    std::span<const DeviceSpan<const uint8_t>> /*groups*/,
    DeviceSpan<ComplexType> /*out*/,
    Stream /*stream*/) {
    throw_no_device_memory("BasebandDechirp::execute", backend());
}

} // namespace dmt::algorithms::detail
