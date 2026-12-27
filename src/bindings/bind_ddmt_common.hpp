#pragma once

#include <cstdint>
#include <optional>
#include <span>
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

#include "bindings/bind_beam_state.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace dmt {

namespace py = pybind11;

/// The three inputs of the DDMT family (DDMT, SDMT, DDMTFFT): a float32
/// waterfall, or packed samples in channel-major or time-major order.
enum class DDMTInput : uint8_t { kFloat, kPacked, kTimeMajor };

template <DDMTInput K>
using DDMTSample = std::conditional_t<K == DDMTInput::kFloat, float, uint8_t>;

/// The C++ call for input K: `rest` is the optional state (or a batch's
/// states) and the stream of a device call.
template <DDMTInput K, typename Engine, typename In, typename Out>
void ddmt_execute(
    Engine& eng, In in, SizeType nsamps, Out dmt, auto&&... rest) {
    if constexpr (K == DDMTInput::kFloat) {
        eng.execute(in, dmt, rest...);
    } else if constexpr (K == DDMTInput::kPacked) {
        eng.execute(in, nsamps, dmt, rest...);
    } else {
        eng.execute_time_major(in, nsamps, dmt, rest...);
    }
}

template <DDMTInput K, typename Engine, typename In, typename Out>
void ddmt_execute_batch(
    Engine& eng, In in, SizeType nsamps, Out dmt, auto&&... rest) {
    if constexpr (K == DDMTInput::kFloat) {
        eng.execute_batch(in, dmt, rest...);
    } else if constexpr (K == DDMTInput::kPacked) {
        eng.execute_batch(in, nsamps, dmt, rest...);
    } else {
        eng.execute_batch_time_major(in, nsamps, dmt, rest...);
    }
}

/// Checks one call's input against the engine, with a leading beam axis for
/// nbeams > 1, and returns its samples: the last extent of a float waterfall,
/// else the `nsamps` given.
template <DDMTInput K, typename Engine, typename Extent>
SizeType check_ddmt_input(const Engine& eng,
                          std::string_view what,
                          std::string_view name,
                          std::span<const Extent> shape,
                          SizeType nsamps) {
    const auto& plan  = eng.get_plan();
    const auto nbeams = eng.get_nbeams();
    const auto nchans = plan.get_nchans();
    if constexpr (K == DDMTInput::kFloat) {
        check_input_shape(what, name, shape, nbeams, nchans, 0,
                          "nchans, nsamps");
        return static_cast<SizeType>(shape.back());
    } else if constexpr (K == DDMTInput::kPacked) {
        check_input_shape(what, name, shape, nbeams, nchans,
                          packed_bytes(nsamps, plan.get_nbits()),
                          "nchans, row_bytes");
    } else {
        check_input_shape(what, name, shape, nbeams, nsamps,
                          packed_bytes(nchans, plan.get_nbits()),
                          "nsamps, sample_bytes");
    }
    return nsamps;
}

/// check_ddmt_input() for a batch of `n` waterfalls.
template <DDMTInput K, typename Engine, typename Extent>
SizeType check_ddmt_batch(const Engine& eng,
                          std::string_view what,
                          std::string_view name,
                          std::span<const Extent> shape,
                          SizeType n,
                          SizeType nsamps) {
    const auto& plan  = eng.get_plan();
    const auto nchans = plan.get_nchans();
    if constexpr (K == DDMTInput::kFloat) {
        check_batch_shape(what, name, shape, n, nchans, std::nullopt);
        return static_cast<SizeType>(shape.back());
    } else if constexpr (K == DDMTInput::kPacked) {
        check_batch_shape(what, name, shape, n, nchans,
                          packed_bytes(nsamps, plan.get_nbits()));
    } else {
        check_batch_shape(what, name, shape, n, nsamps,
                          packed_bytes(nchans, plan.get_nbits()));
    }
    return nsamps;
}

/// Output shape of one call: (ndm, nout), or (nbeams, ndm, nout) when the
/// input has a beam axis.
template <typename Extent, typename Engine>
std::vector<Extent> ddmt_out_shape(const Engine& eng,
                                   bool batched,
                                   SizeType nbeams,
                                   SizeType nout) {
    std::vector<Extent> shape;
    if (batched) {
        shape.push_back(static_cast<Extent>(nbeams));
    }
    shape.push_back(
        static_cast<Extent>(eng.get_plan().get_container().dm_arr.size()));
    shape.push_back(static_cast<Extent>(nout));
    return shape;
}

/// Host-memory execute() / execute_time_major().
template <DDMTInput K, typename Out, typename Engine>
py::array_t<Out, py::array::c_style>
ddmt_host(Engine& eng,
          std::string_view what,
          const py::array& in_obj,
          SizeType nsamps_in,
          const std::optional<py::array>& out,
          const py::object& state_obj) {
    BeamState* state = extract_optional_beam_state(state_obj, what);
    const auto arr   = require_contiguous_array<DDMTSample<K>>(in_obj, what);
    const char* name = K == DDMTInput::kFloat    ? "waterfall"
                       : K == DDMTInput::kPacked ? "waterfall_packed"
                                                 : "filterbank_packed";
    const auto nsamps =
        check_ddmt_input<K>(eng, what, name, shape_of(arr), nsamps_in);
    const auto nout    = with_state(state, [&](const auto&... st) {
        return eng.get_output_nsamps(st..., nsamps);
    });
    const bool batched = arr.ndim() == 3;
    auto dmt           = shaped_output<Out>(
        ddmt_out_shape<py::ssize_t>(eng, batched, eng.get_nbeams(), nout), what,
        out);
    const std::span in_span(arr.data(), static_cast<SizeType>(arr.size()));
    const std::span out_span(dmt.mutable_data(),
                             static_cast<SizeType>(dmt.size()));
    check_disjoint_bytes(in_span.data(), in_span.size_bytes(), out_span.data(),
                         out_span.size_bytes(), what);
    {
        const py::gil_scoped_release release;
        with_state(state, [&](auto&... st) {
            ddmt_execute<K>(eng, in_span, nsamps, out_span, st...);
        });
    }
    return dmt;
}

/// Device-memory execute() / execute_time_major().
template <DDMTInput K, typename Out, typename Engine>
py::object ddmt_device(Engine& eng,
                       std::string_view what,
                       const DeviceArray& in_arr,
                       SizeType nsamps_in,
                       const py::object& out,
                       const py::object& stream,
                       const py::object& state_obj) {
    using In         = DDMTSample<K>;
    BeamState* state = extract_optional_beam_state(state_obj, what);
    const char* name = K == DDMTInput::kFloat    ? "waterfall"
                       : K == DDMTInput::kPacked ? "waterfall_packed"
                                                 : "filterbank_packed";
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), in_arr, stream);
    const auto input = call.consume<In>(in_arr.obj, name, false);
    const auto nsamps =
        check_ddmt_input<K>(eng, what, name, shape_of(input), nsamps_in);
    const auto nout    = with_state(state, [&](const auto&... st) {
        return eng.get_output_nsamps(st..., nsamps);
    });
    const bool batched = input.tensor().ndim == 3;
    auto result        = device_output<Out>(
        call, in_arr.obj, out,
        ddmt_out_shape<SizeType>(eng, batched, eng.get_nbeams(), nout));
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        with_state(state, [&](auto&... st) {
            ddmt_execute<K>(eng, call.span<const In>(input), nsamps,
                            call.span<Out>(result.tensor), st...,
                            call.native_stream());
        });
    }
    return std::move(result.array);
}

/// Host-memory execute_batch() / execute_batch_time_major().
template <DDMTInput K, typename Out, typename Engine>
py::array_t<Out, py::array::c_style>
ddmt_batch_host(Engine& eng,
                std::string_view what,
                const py::array& in_obj,
                const py::sequence& states_seq,
                SizeType nsamps_in,
                const std::optional<py::array>& out) {
    const auto arr   = require_contiguous_array<DDMTSample<K>>(in_obj, what);
    const auto ex    = extract_beam_states(states_seq, what);
    const auto n     = ex.ptrs.size();
    const char* name = K == DDMTInput::kFloat    ? "waterfalls"
                       : K == DDMTInput::kPacked ? "waterfalls_packed"
                                                 : "filterbanks_packed";
    const auto nsamps =
        check_ddmt_batch<K>(eng, what, name, shape_of(arr), n, nsamps_in);
    const auto nout =
        n > 0 ? eng.get_output_nsamps(*ex.ptrs[0], nsamps) : SizeType{0};
    auto dmt = shaped_output<Out>(
        ddmt_out_shape<py::ssize_t>(eng, true, n, nout), what, out);
    const std::span in_span(arr.data(), static_cast<SizeType>(arr.size()));
    const std::span out_span(dmt.mutable_data(),
                             static_cast<SizeType>(dmt.size()));
    check_disjoint_bytes(in_span.data(), in_span.size_bytes(), out_span.data(),
                         out_span.size_bytes(), what);
    {
        const py::gil_scoped_release release;
        ddmt_execute_batch<K>(eng, in_span, nsamps, out_span, ex.ptrs);
    }
    return dmt;
}

/// Device-memory execute_batch() / execute_batch_time_major().
template <DDMTInput K, typename Out, typename Engine>
py::object ddmt_batch_device(Engine& eng,
                             std::string_view what,
                             const DeviceArray& in_arr,
                             const py::sequence& states_seq,
                             SizeType nsamps_in,
                             const py::object& out,
                             const py::object& stream) {
    using In = DDMTSample<K>;
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), in_arr, stream);
    const char* name = K == DDMTInput::kFloat    ? "waterfalls"
                       : K == DDMTInput::kPacked ? "waterfalls_packed"
                                                 : "filterbanks_packed";
    const auto input = call.consume<In>(in_arr.obj, name, false);
    const auto ex    = extract_beam_states(states_seq, what);
    const auto n     = ex.ptrs.size();
    const auto nsamps =
        check_ddmt_batch<K>(eng, what, name, shape_of(input), n, nsamps_in);
    const auto nout =
        n > 0 ? eng.get_output_nsamps(*ex.ptrs[0], nsamps) : SizeType{0};
    auto result = device_output<Out>(
        call, in_arr.obj, out, ddmt_out_shape<SizeType>(eng, true, n, nout));
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        ddmt_execute_batch<K>(eng, call.span<const In>(input), nsamps,
                              call.span<Out>(result.tensor), ex.ptrs,
                              call.native_stream());
    }
    return std::move(result.array);
}

/// Calls `f` with a value of the history's sample type: float, or uint8 for
/// packed DDMT and SDMT plans.
template <typename PackedOut, typename Engine, typename F>
auto with_history_sample(const Engine& eng, F&& f) {
    if constexpr (!std::is_same_v<PackedOut, float>) {
        if (eng.get_plan().get_nbits() != 32) {
            return f(uint8_t{});
        }
    }
    return f(float{});
}

/// The execute and history methods of a DDMT-family class named `name`.
/// Packed input gives `PackedOut` samples: int32 for DDMT and SDMT, float32
/// for DDMTFFT. Packed DDMT and SDMT plans keep their history as uint8.
template <typename Engine, typename PackedOut, typename Cls>
void bind_ddmt_common(Cls& cls, const std::string& name) {
    using namespace pybind11::literals; // NOLINT
    using enum DDMTInput;
    constexpr bool kFloatOut = std::is_same_v<PackedOut, float>;
    const char* packed_out   = kFloatOut ? "float32" : "int32";
    const auto method        = [&](std::string_view m) {
        return fmt::format("{}.{}", name, m);
    };
    bind_exec_properties<Engine>(cls);
    cls.def(
           "execute",
           [what = method("execute")](Engine& eng, const py::array& waterfall,
                                      const std::optional<py::array>& out,
                                      const py::object& state) {
               return ddmt_host<kFloat, float>(eng, what, waterfall, 0, out,
                                               state);
           },
           "waterfall"_a.noconvert(), py::kw_only(), "out"_a = py::none(),
           "state"_a = py::none(),
           fmt::format(R"doc(
            Dedisperse a float32 waterfall of shape ``(nchans, nsamps)``, or
            ``(nbeams, nchans, nsamps)`` if this instance's nbeams > 1.
            Produces ``(n_dm, output_nsamps)`` or ``(nbeams, n_dm, output_nsamps)``.
            Keyword-only ``out``: a writeable, C-contiguous array of at least
            that many elements (float32{}), filled and
            returned as that shape instead of a new array (the packed
            overloads take it too). Keyword-only ``state``: optional
            :class:`BeamState` for single-beam engines (``nbeams == 1``).
            )doc",
                       kFloatOut ? "" : "; int32 for packed input")
               .c_str())
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const py::array& waterfall_packed, SizeType nsamps,
                const std::optional<py::array>& out, const py::object& state) {
                return ddmt_host<kPacked, PackedOut>(
                    eng, what, waterfall_packed, nsamps, out, state);
            },
            "waterfall_packed"_a.noconvert(), py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "state"_a = py::none(),
            fmt::format(R"doc(
            Dedisperse a channel-major packed integer waterfall of shape
            ``(nchans, row_bytes)``, or ``(nbeams, nchans, row_bytes)`` if
            this instance's nbeams > 1.
            Produces {} ``(n_dm, output_nsamps)`` or
            ``(nbeams, n_dm, output_nsamps)``.
            )doc",
                        packed_out)
                .c_str())
        .def(
            "execute_time_major",
            [what = method("execute_time_major")](
                Engine& eng, const py::array& filterbank_packed,
                SizeType nsamps, const std::optional<py::array>& out,
                const py::object& state) {
                return ddmt_host<kTimeMajor, PackedOut>(
                    eng, what, filterbank_packed, nsamps, out, state);
            },
            "filterbank_packed"_a.noconvert(), py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "state"_a = py::none(),
            fmt::format(R"doc(
            Dedisperse a time-major packed filterbank of shape
            ``(nsamps, samp_bytes)``, or ``(nbeams, nsamps, samp_bytes)`` if
            this instance's nbeams > 1.
            Produces {} ``(n_dm, output_nsamps)`` or
            ``(nbeams, n_dm, output_nsamps)``, where ``output_nsamps =
            get_output_nsamps(nsamps)``. Shares the stream history with
            :meth:`execute`: consecutive calls continue one stream; call
            :meth:`reset_history` to start a new one.
            )doc",
                        packed_out)
                .c_str())
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const DeviceArray& waterfall,
                const py::object& out, const py::object& stream,
                const py::object& state) {
                return ddmt_device<kFloat, float>(eng, what, waterfall, 0, out,
                                                  stream, state);
            },
            "waterfall"_a, py::kw_only(), "out"_a = py::none(),
            "stream"_a = py::none(), "state"_a = py::none(),
            "Dedisperse a float32 device array (GPU backends) without copies.")
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const DeviceArray& waterfall_packed,
                SizeType nsamps, const py::object& out,
                const py::object& stream, const py::object& state) {
                return ddmt_device<kPacked, PackedOut>(
                    eng, what, waterfall_packed, nsamps, out, stream, state);
            },
            "waterfall_packed"_a, py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "state"_a = py::none(),
            fmt::format("Packed analogue of the device-memory execute() ({} "
                        "output).",
                        packed_out)
                .c_str())
        .def(
            "execute_time_major",
            [what = method("execute_time_major")](
                Engine& eng, const DeviceArray& filterbank_packed,
                SizeType nsamps, const py::object& out,
                const py::object& stream, const py::object& state) {
                return ddmt_device<kTimeMajor, PackedOut>(
                    eng, what, filterbank_packed, nsamps, out, stream, state);
            },
            "filterbank_packed"_a, py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "state"_a = py::none(),
            fmt::format("Device-memory execute_time_major() (GPU backends, {} "
                        "output).",
                        packed_out)
                .c_str())
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const py::array& waterfalls,
                const py::sequence& states,
                const std::optional<py::array>& out) {
                return ddmt_batch_host<kFloat, float>(eng, what, waterfalls,
                                                      states, 0, out);
            },
            "waterfalls"_a.noconvert(), "states"_a, py::kw_only(),
            "out"_a = py::none(),
            "Dedisperse a batch of float32 waterfalls ``(B, nchans, nsamps)`` "
            "using external :class:`BeamState` objects.")
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const py::array& waterfalls_packed,
                const py::sequence& states, SizeType nsamps,
                const std::optional<py::array>& out) {
                return ddmt_batch_host<kPacked, PackedOut>(
                    eng, what, waterfalls_packed, states, nsamps, out);
            },
            "waterfalls_packed"_a.noconvert(), "states"_a, py::kw_only(),
            "nsamps"_a, "out"_a = py::none(),
            "Dedisperse a batch of packed uint8 waterfalls using external "
            ":class:`BeamState` objects.")
        .def(
            "execute_batch_time_major",
            [what = method("execute_batch_time_major")](
                Engine& eng, const py::array& filterbanks_packed,
                const py::sequence& states, SizeType nsamps,
                const std::optional<py::array>& out) {
                return ddmt_batch_host<kTimeMajor, PackedOut>(
                    eng, what, filterbanks_packed, states, nsamps, out);
            },
            "filterbanks_packed"_a.noconvert(), "states"_a, py::kw_only(),
            "nsamps"_a, "out"_a = py::none(),
            "Dedisperse a batch of time-major packed filterbanks using "
            "external :class:`BeamState` objects.")
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const DeviceArray& waterfalls,
                const py::sequence& states, const py::object& out,
                const py::object& stream) {
                return ddmt_batch_device<kFloat, float>(eng, what, waterfalls,
                                                        states, 0, out, stream);
            },
            "waterfalls"_a, "states"_a, py::kw_only(), "out"_a = py::none(),
            "stream"_a = py::none(),
            "Device-memory execute_batch() for float32 waterfalls.")
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const DeviceArray& waterfalls_packed,
                const py::sequence& states, SizeType nsamps,
                const py::object& out, const py::object& stream) {
                return ddmt_batch_device<kPacked, PackedOut>(
                    eng, what, waterfalls_packed, states, nsamps, out, stream);
            },
            "waterfalls_packed"_a, "states"_a, py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "Device-memory execute_batch() for packed uint8 waterfalls.")
        .def(
            "execute_batch_time_major",
            [what = method("execute_batch_time_major")](
                Engine& eng, const DeviceArray& filterbanks_packed,
                const py::sequence& states, SizeType nsamps,
                const py::object& out, const py::object& stream) {
                return ddmt_batch_device<kTimeMajor, PackedOut>(
                    eng, what, filterbanks_packed, states, nsamps, out, stream);
            },
            "filterbanks_packed"_a, "states"_a, py::kw_only(), "nsamps"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "Device-memory execute_batch_time_major() for packed uint8 "
            "filterbanks.")
        .def(
            "get_output_nsamps",
            [](const Engine& eng, SizeType input_nsamps) {
                return eng.get_output_nsamps(input_nsamps);
            },
            "input_nsamps"_a)
        .def(
            "get_output_nsamps",
            [](const Engine& eng, const BeamState& state,
               SizeType input_nsamps) {
                return eng.get_output_nsamps(state, input_nsamps);
            },
            "state"_a, "input_nsamps"_a)
        .def(
            "reset_history", [](Engine& eng) { eng.reset_history(); },
            py::call_guard<py::gil_scoped_release>())
        .def("history_state_size", &Engine::history_state_size)
        .def("save_history",
             [](const Engine& eng) {
                 return with_history_sample<PackedOut>(
                     eng, [&]<typename T>(T) -> py::array {
                         return save_history_host<T>(eng);
                     });
             })
        .def(
            "load_history",
            [what = method("load_history")](Engine& eng,
                                            const py::array& history) {
                with_history_sample<PackedOut>(eng, [&]<typename T>(T) {
                    load_history_host<T>(eng, what, history);
                });
            },
            "history"_a.noconvert())
        .def(
            "save_history",
            [what = method("save_history")](const Engine& eng,
                                            const DeviceArray& out,
                                            const py::object& stream) {
                return with_history_sample<PackedOut>(eng, [&]<typename T>(T) {
                    return save_history_device<T>(eng, what, out, stream);
                });
            },
            "out"_a, py::kw_only(), "stream"_a = py::none(),
            fmt::format("Save the streaming history into ``out``, a device "
                        "array of history_state_size() elements (float32{}; "
                        "GPU backends, asynchronous on ``stream``). Returns "
                        "``out``.",
                        kFloatOut ? "" : " at nbits=32, else uint8")
                .c_str())
        .def(
            "load_history",
            [what = method("load_history")](Engine& eng,
                                            const DeviceArray& history,
                                            const py::object& stream) {
                with_history_sample<PackedOut>(eng, [&]<typename T>(T) {
                    load_history_device<T>(eng, what, history, stream);
                });
            },
            "history"_a, py::kw_only(), "stream"_a = py::none(),
            "Restore the streaming history from a device array (GPU "
            "backends, asynchronous on ``stream``).");
    bind_beam_state_factory<Engine>(cls);
}

} // namespace dmt
