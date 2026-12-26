#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/common/beam_state.hpp"
#include "dmt/common/types.hpp"

#include "dlpack_utils.hpp"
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

/// Calls `f(*state)`, or `f()` without a state: `f` takes `auto&... st` and
/// passes `st...` on, since state is an optional argument of the C++ calls.
template <typename F> auto with_state(BeamState* state, F&& f) {
    if (state != nullptr) {
        return f(*state);
    }
    return f();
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
    const auto keep =
        host_keep_mask(obj, fmt::format("{}: kill_masks", where), 2);
    if (keep.size() == 0) {
        return {};
    }
    if (keep.ndim() == 1 && std::cmp_not_equal(keep.shape(0), nchans)) {
        throw std::invalid_argument(fmt::format(
            "{}: 1-D kill_masks must have length nchans ({}), got {}", where,
            nchans, keep.shape(0)));
    }
    if (keep.ndim() == 2 && (std::cmp_not_equal(keep.shape(0), nbeams_batch) ||
                             std::cmp_not_equal(keep.shape(1), nchans))) {
        throw std::invalid_argument(fmt::format(
            "{}: 2-D kill_masks must have shape ({}, {}), got ({}, {})", where,
            nbeams_batch, nchans, keep.shape(0), keep.shape(1)));
    }
    return {keep.data(), keep.data() + keep.size()};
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
                // A strided memoryview must not be read out of bounds.
                if (PyBuffer_IsContiguous(info.view(), 'C') == 0) {
                    throw py::value_error("load_beam_state: checkpoint buffer "
                                          "must be C-contiguous");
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
