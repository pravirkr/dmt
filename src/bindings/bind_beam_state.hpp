#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/common/beam_state.hpp"
#include "dmt/common/types.hpp"

#include "pybind_utils.hpp"

namespace dmt {

namespace py = pybind11;

/// Strong-referenced BeamState pointer list safe to pass across
/// `py::gil_scoped_release`.
struct ExtractedBeamStates {
    std::vector<py::object> keep_alive;
    std::vector<BeamState*> ptrs;
};

inline BeamState* extract_optional_beam_state(const py::object& obj,
                                              std::string_view where) {
    if (obj.is_none()) {
        return nullptr;
    }
    if (!py::isinstance<BeamState>(obj)) {
        throw py::type_error(
            fmt::format("{}: state must be a BeamState or None, got {}", where,
                        std::string(py::str(py::type::of(obj)))));
    }
    return obj.cast<BeamState*>();
}

inline ExtractedBeamStates extract_beam_states(const py::sequence& seq,
                                               std::string_view where) {
    ExtractedBeamStates out;
    const auto n = static_cast<SizeType>(py::len(seq));
    out.keep_alive.reserve(n);
    out.ptrs.reserve(n);
    for (SizeType i = 0; i < n; ++i) {
        py::object obj = seq[static_cast<py::ssize_t>(i)];
        if (!py::isinstance<BeamState>(obj)) {
            throw py::type_error(
                fmt::format("{}: states[{}] must be a BeamState, got {}", where,
                            i, std::string(py::str(py::type::of(obj)))));
        }
        auto* ptr = obj.cast<BeamState*>();
        out.keep_alive.push_back(std::move(obj));
        out.ptrs.push_back(ptr);
    }
    return out;
}

/// Extract None (empty), 1-D (nchans,) shared mask, or 2-D (nbeams, nchans)
/// per-beam kill masks on the host (bool or integer dtype).
inline std::vector<uint8_t> extract_batch_kill_masks(const py::object& obj,
                                                     SizeType nbeams_batch,
                                                     SizeType nchans,
                                                     std::string_view where) {
    if (obj.is_none()) {
        return {};
    }
    if (py::hasattr(obj, "__cuda_array_interface__") ||
        has_non_host_dlpack_device(obj)) {
        throw py::type_error(fmt::format(
            "{}: kill_masks must be a host array, got a device array", where));
    }
    const auto arr = py::array::ensure(obj);
    if (!arr) {
        throw py::type_error(fmt::format(
            "{}: kill_masks must be a 1-D or 2-D bool/integer array", where));
    }
    if (arr.size() == 0) {
        return {};
    }
    const char kind = arr.dtype().kind();
    if (kind != 'b' && kind != 'i' && kind != 'u') {
        throw py::type_error(fmt::format(
            "{}: kill_masks must have bool or integer dtype, got {}", where,
            std::string(py::str(arr.dtype()))));
    }
    if (arr.ndim() == 1) {
        if (std::cmp_not_equal(arr.shape(0), nchans)) {
            throw std::invalid_argument(fmt::format(
                "{}: 1-D kill_masks must have length nchans ({}), got {}",
                where, nchans, arr.shape(0)));
        }
    } else if (arr.ndim() == 2) {
        if (std::cmp_not_equal(arr.shape(0), nbeams_batch) ||
            std::cmp_not_equal(arr.shape(1), nchans)) {
            throw std::invalid_argument(fmt::format(
                "{}: 2-D kill_masks must have shape ({}, {}), got ({}, {})",
                where, nbeams_batch, nchans, arr.shape(0), arr.shape(1)));
        }
    } else {
        throw py::value_error(
            fmt::format("{}: kill_masks must be 1-D or 2-D, got {} dimensions",
                        where, arr.ndim()));
    }
    const auto keep =
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(
            arr.attr("astype")(py::dtype::of<bool>()));
    if (!keep) {
        throw py::type_error(fmt::format(
            "{}: kill_masks could not be converted to uint8", where));
    }
    return std::vector<uint8_t>(keep.data(), keep.data() + keep.size());
}

/// Bind the common BeamState factory & reset_history(state) methods on any
/// intensity engine class.
template <typename Engine, typename Cls>
void bind_beam_state_factory(Cls& cls) {
    using namespace pybind11::literals; // NOLINT
    cls.def_property_readonly(
           "beam_state_bytes", &Engine::beam_state_bytes,
           "Persistent numeric state payload bytes for one BeamState.")
        .def(
            "create_beam_state",
            [](const Engine& eng, std::optional<BeamStorage> storage) {
                const py::gil_scoped_release release;
                return eng.create_beam_state(storage);
            },
            "storage"_a = std::nullopt,
            "Allocate a freshly initialized BeamState for this single-beam "
            "engine.")
        .def(
            "create_beam_states",
            [](const Engine& eng, SizeType n,
               std::optional<BeamStorage> storage) {
                std::vector<BeamState> states;
                {
                    const py::gil_scoped_release release;
                    states = eng.create_beam_states(n, storage);
                }
                py::list out;
                for (auto& s : states) {
                    out.append(py::cast(std::move(s)));
                }
                return out;
            },
            "n"_a, "storage"_a = std::nullopt,
            "Allocate ``n`` freshly initialized BeamStates for this "
            "single-beam engine.")
        .def(
            "load_beam_state",
            [](const Engine& eng, const py::buffer& buf,
               std::optional<BeamStorage> storage) {
                const py::buffer_info info = buf.request();
                // Require a C-contiguous buffer so non-contiguous / negative-
                // stride memoryviews cannot read out of bounds.
                py::ssize_t expected_stride = info.itemsize;
                for (py::ssize_t d = info.ndim - 1; d >= 0; --d) {
                    if (info.shape[d] > 1 &&
                        info.strides[d] != expected_stride) {
                        throw py::value_error(
                            "load_beam_state: checkpoint buffer must be "
                            "C-contiguous");
                    }
                    expected_stride *= info.shape[d];
                }
                const auto nbytes =
                    static_cast<SizeType>(info.size * info.itemsize);
                const auto* ptr = static_cast<const std::byte*>(info.ptr);
                const std::span<const std::byte> data(ptr, nbytes);
                const py::gil_scoped_release release;
                return eng.load_beam_state(data, storage);
            },
            "data"_a, "storage"_a = std::nullopt,
            "Restore a BeamState from bytes produced by ``state.save()``.")
        .def(
            "reset_history",
            [](Engine& eng, BeamState& state) {
                const py::gil_scoped_release release;
                eng.reset_history(state);
            },
            "state"_a, "Reset a single BeamState back to cold start.");
}

} // namespace dmt
