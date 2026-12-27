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

#include "lib/internal/engines.hpp"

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

void TreeEngine::no_device_memory(std::string_view call) const {
    throw_no_device_memory(fmt::format("{}{}", name(), call), backend());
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
void CohFDMTEngine::block_live(std::span<uint8_t> /*live*/, Stream /*stream*/) {
    throw std::invalid_argument(fmt::format(
        "CohFDMT: block_live() is not available on {}", to_string(backend())));
}

} // namespace dmt::algorithms::detail
