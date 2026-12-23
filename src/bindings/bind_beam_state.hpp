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
    const auto arr = ensure_host_mask_array(
        obj,
        fmt::format("{}: kill_masks must be a host array, got a device array",
                    where),
        fmt::format("{}: kill_masks must be a 1-D or 2-D bool/integer array",
                    where),
        fmt::format("{}: kill_masks must have bool or integer dtype, got ",
                    where),
        /*empty_is_ok_any_ndim=*/true);
    if (!arr.has_value()) {
        return {};
    }
    if (arr->ndim() == 1) {
        if (std::cmp_not_equal(arr->shape(0), nchans)) {
            throw std::invalid_argument(fmt::format(
                "{}: 1-D kill_masks must have length nchans ({}), got {}",
                where, nchans, arr->shape(0)));
        }
    } else if (arr->ndim() == 2) {
        if (std::cmp_not_equal(arr->shape(0), nbeams_batch) ||
            std::cmp_not_equal(arr->shape(1), nchans)) {
            throw std::invalid_argument(fmt::format(
                "{}: 2-D kill_masks must have shape ({}, {}), got ({}, {})",
                where, nbeams_batch, nchans, arr->shape(0), arr->shape(1)));
        }
    } else {
        throw py::value_error(
            fmt::format("{}: kill_masks must be 1-D or 2-D, got {} dimensions",
                        where, arr->ndim()));
    }
    return mask_array_to_u8(
        *arr,
        fmt::format("{}: kill_masks could not be converted to uint8", where));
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

/// Device-memory packed execute() / execute_time_major() for DDMT-family
/// engines: `Out` is int32_t for DDMT/SDMT and float for DDMTFFT.
template <typename Out, typename Engine, typename Run>
py::object ddmt_packed_device(Engine& eng,
                              std::string_view what,
                              const DeviceArray& packed,
                              SizeType nsamps,
                              const py::object& out,
                              const py::object& stream,
                              BeamState* state,
                              bool time_major,
                              Run&& run) {
    const char* name = time_major ? "filterbank_packed" : "waterfall_packed";
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), packed, stream);
    const auto input = call.consume<uint8_t>(packed.obj, name, false);
    const auto& dl   = input.tensor();
    check_ddmt_packed_shape(
        eng, what, name,
        std::span<const int64_t>(dl.shape, static_cast<SizeType>(dl.ndim)),
        nsamps, time_major);
    const SizeType nsamps_out = state != nullptr
                                    ? eng.get_output_nsamps(*state, nsamps)
                                    : eng.get_output_nsamps(nsamps);
    const SizeType lead       = dl.ndim == 3 ? eng.get_nbeams() : 0;
    return ddmt_execute_device<uint8_t, Out>(
        eng, call, packed.obj, input, nsamps_out, lead, out,
        [&](DeviceSpan<const uint8_t> in, DeviceSpan<Out> dmt, Stream s) {
            run(in, nsamps, dmt, s);
        });
}

/// Host-memory execute_batch / execute_batch_time_major for the DDMT family.
template <typename In, typename Out, typename Engine, typename Run>
py::array_t<Out, py::array::c_style>
ddmt_execute_batch_host(Engine& eng,
                        std::string_view what,
                        const py::array& in_obj,
                        const py::sequence& states_seq,
                        const std::optional<py::array>& out,
                        std::optional<SizeType> packed_nsamps,
                        bool time_major,
                        std::string_view float_shape_msg,
                        Run&& run) {
    constexpr const char* kDtype =
        std::is_same_v<In, float> ? "float32" : "uint8";
    const auto arr        = require_contiguous_array<In>(in_obj, what, kDtype);
    auto ex               = extract_beam_states(states_seq, what);
    const SizeType n      = ex.ptrs.size();
    const auto& plan      = eng.get_plan();
    const SizeType nchans = plan.get_nchans();
    const SizeType ndm    = plan.get_container().dm_arr.size();
    SizeType nsamps       = 0;
    if (!packed_nsamps.has_value()) {
        if (arr.ndim() != 3 || std::cmp_not_equal(arr.shape(0), n) ||
            std::cmp_not_equal(arr.shape(1), nchans)) {
            throw std::invalid_argument(fmt::format(
                "{}: waterfalls must have shape {}", what,
                fmt::format(fmt::runtime(float_shape_msg), n, nchans)));
        }
        nsamps = static_cast<SizeType>(arr.shape(2));
    } else if (!time_major) {
        nsamps                = *packed_nsamps;
        const SizeType rbytes = packed_bytes(nsamps, plan.get_nbits());
        if (arr.ndim() != 3 || std::cmp_not_equal(arr.shape(0), n) ||
            std::cmp_not_equal(arr.shape(1), nchans) ||
            std::cmp_not_equal(arr.shape(2), rbytes)) {
            throw std::invalid_argument(fmt::format(
                "{}: waterfalls_packed must have shape ({}, {}, {})", what, n,
                nchans, rbytes));
        }
    } else {
        nsamps                = *packed_nsamps;
        const SizeType sbytes = packed_bytes(nchans, plan.get_nbits());
        if (arr.ndim() != 3 || std::cmp_not_equal(arr.shape(0), n) ||
            std::cmp_not_equal(arr.shape(1), nsamps) ||
            std::cmp_not_equal(arr.shape(2), sbytes)) {
            throw std::invalid_argument(fmt::format(
                "{}: filterbanks_packed must have shape ({}, {}, {})", what, n,
                nsamps, sbytes));
        }
    }
    const SizeType nsamps_out =
        n > 0 ? eng.get_output_nsamps(*ex.ptrs[0], nsamps) : 0;
    auto dmt = shaped_output<Out>({static_cast<py::ssize_t>(n),
                                   static_cast<py::ssize_t>(ndm),
                                   static_cast<py::ssize_t>(nsamps_out)},
                                  what, out);
    const std::span<const In> in_span(arr.data(), arr.size());
    const std::span<Out> out_span(dmt.mutable_data(), dmt.size());
    check_disjoint_bytes(in_span.data(), in_span.size_bytes(), out_span.data(),
                         out_span.size_bytes(), what);
    {
        const py::gil_scoped_release release;
        run(in_span, nsamps, out_span, ex.ptrs);
    }
    return dmt;
}

/// Device-memory execute_batch / execute_batch_time_major for the DDMT family.
template <typename In, typename Out, typename Engine, typename Run>
py::object ddmt_execute_batch_device(Engine& eng,
                                     std::string_view what,
                                     const DeviceArray& in_arr,
                                     const py::sequence& states_seq,
                                     const py::object& out,
                                     const py::object& stream,
                                     std::optional<SizeType> packed_nsamps,
                                     bool time_major,
                                     Run&& run) {
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), in_arr, stream);
    const char* arg_name =
        !packed_nsamps.has_value()
            ? "waterfalls"
            : (time_major ? "filterbanks_packed" : "waterfalls_packed");
    const auto input      = call.consume<In>(in_arr.obj, arg_name, false);
    auto ex               = extract_beam_states(states_seq, what);
    const SizeType n      = ex.ptrs.size();
    const auto& plan      = eng.get_plan();
    const SizeType nchans = plan.get_nchans();
    const auto& dl        = input.tensor();
    SizeType nsamps       = 0;
    if (!packed_nsamps.has_value()) {
        if (dl.ndim != 3 || std::cmp_not_equal(dl.shape[0], n) ||
            std::cmp_not_equal(dl.shape[1], nchans)) {
            throw std::invalid_argument(
                fmt::format("{}: waterfalls must have shape ({}, {}, nsamps)",
                            what, n, nchans));
        }
        nsamps = static_cast<SizeType>(dl.shape[2]);
    } else if (!time_major) {
        nsamps                = *packed_nsamps;
        const SizeType rbytes = packed_bytes(nsamps, plan.get_nbits());
        if (dl.ndim != 3 || std::cmp_not_equal(dl.shape[0], n) ||
            std::cmp_not_equal(dl.shape[1], nchans) ||
            std::cmp_not_equal(dl.shape[2], rbytes)) {
            throw std::invalid_argument(fmt::format(
                "{}: waterfalls_packed must have shape ({}, {}, {})", what, n,
                nchans, rbytes));
        }
    } else {
        nsamps                = *packed_nsamps;
        const SizeType sbytes = packed_bytes(nchans, plan.get_nbits());
        if (dl.ndim != 3 || std::cmp_not_equal(dl.shape[0], n) ||
            std::cmp_not_equal(dl.shape[1], nsamps) ||
            std::cmp_not_equal(dl.shape[2], sbytes)) {
            throw std::invalid_argument(fmt::format(
                "{}: filterbanks_packed must have shape ({}, {}, {})", what, n,
                nsamps, sbytes));
        }
    }
    const SizeType nsamps_out =
        n > 0 ? eng.get_output_nsamps(*ex.ptrs[0], nsamps) : 0;
    auto result =
        device_output<Out>(call, in_arr.obj, out,
                           {n, plan.get_container().dm_arr.size(), nsamps_out});
    check_disjoint_device(input, result.tensor, call.what);
    {
        const py::gil_scoped_release release;
        run(call.span<const In>(input), nsamps, call.span<Out>(result.tensor),
            ex.ptrs, call.native_stream());
    }
    return std::move(result.array);
}

} // namespace dmt
