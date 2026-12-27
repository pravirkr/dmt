#pragma once

#include <algorithm>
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

#include "dmt/algorithms/fdmt.hpp"
#include "dmt/algorithms/fdmt_fft.hpp"
#include "dmt/common/beam_state.hpp"
#include "dmt/common/types.hpp"

#include "bindings/bind_beam_state.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace dmt {

namespace py = pybind11;

/// One FDMT or FDMTFFT call: float32 input (`nbits` unset) or packed, a whole
/// block or the stream's tail (`n_tail` set), channel-major or (FDMTFFT,
/// packed) time-major.
struct FDMTCall {
    std::optional<SizeType> nbits{std::nullopt};
    std::optional<SizeType> n_tail{std::nullopt};
    bool time_major{false};

    [[nodiscard]] const char* input_name() const {
        return time_major          ? "filterbank_packed"
               : nbits.has_value() ? "waterfall_packed"
                                   : "waterfall";
    }
    [[nodiscard]] const char* batch_name() const {
        return time_major ? "filterbanks_packed" : "waterfalls";
    }
    [[nodiscard]] const char* axes() const {
        return time_major          ? "nsamps, sample_bytes"
               : nbits.has_value() ? "nchans, row_bytes"
                                   : "nchans, nsamps";
    }
    /// The two inner extents of the input.
    [[nodiscard]] std::pair<SizeType, SizeType>
    extents(const plans::FDMTPlan& plan) const {
        SizeType rows = plan.get_nchans();
        SizeType cols = plan.get_nsamps();
        if (time_major) {
            std::swap(rows, cols);
        }
        return {rows, nbits.has_value() ? packed_bytes(cols, *nbits) : cols};
    }
};

/// Calls `f` with a value of the call's sample type: uint8 or float.
template <typename F> auto with_fdmt_sample(const FDMTCall& call, F&& f) {
    return call.nbits.has_value() ? f(uint8_t{}) : f(float{});
}

/// The C++ call: `rest` is the optional state and the stream of a device
/// call.
template <typename T, typename Engine, typename In, typename Out>
void fdmt_execute(
    Engine& eng, const FDMTCall& call, In in, Out dmt, auto&&... rest) {
    if constexpr (std::is_same_v<T, float>) {
        if (call.n_tail.has_value()) {
            eng.execute_tail(in, *call.n_tail, dmt, rest...);
        } else {
            eng.execute(in, dmt, rest...);
        }
    } else {
        // Set for packed input, which selects this branch.
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const SizeType nbits = *call.nbits;
        if constexpr (std::is_same_v<Engine, algorithms::FDMTFFT>) {
            if (call.time_major) {
                eng.execute_time_major(in, nbits, dmt, rest...);
                return;
            }
        }
        if (call.n_tail.has_value()) {
            eng.execute_tail(in, nbits, *call.n_tail, dmt, rest...);
        } else {
            eng.execute(in, nbits, dmt, rest...);
        }
    }
}

template <typename T, typename Engine, typename In, typename Out>
void fdmt_execute_batch(
    Engine& eng, const FDMTCall& call, In in, Out dmt, auto&&... rest) {
    if constexpr (std::is_same_v<T, float>) {
        eng.execute_batch(in, dmt, rest...);
    } else {
        // Set for packed input, which selects this branch.
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        const SizeType nbits = *call.nbits;
        if constexpr (std::is_same_v<Engine, algorithms::FDMTFFT>) {
            if (call.time_major) {
                eng.execute_batch_time_major(in, nbits, dmt, rest...);
                return;
            }
        }
        eng.execute_batch(in, nbits, dmt, rest...);
    }
}

/// Output shape of one call: (ndms, dmt_nsamps), or (nbeams, ndms,
/// dmt_nsamps) when the input has a beam axis.
template <typename Extent>
std::vector<Extent>
fdmt_out_shape(const plans::FDMTPlan& plan, bool batched, SizeType nbeams) {
    std::vector<Extent> shape;
    if (batched) {
        shape.push_back(static_cast<Extent>(nbeams));
    }
    shape.push_back(static_cast<Extent>(plan.get_dmt_ndms()));
    shape.push_back(static_cast<Extent>(plan.get_dmt_nsamps()));
    return shape;
}

[[noreturn]] inline void throw_uint8_waterfall(std::string_view what) {
    throw py::type_error(
        fmt::format("{}: got a uint8 waterfall; pass nbits for packed input or "
                    "convert to float32 explicitly",
                    what));
}

/// A host input block of the call's dtype and shape.
template <typename T, typename Engine>
py::array_t<T, py::array::c_style> fdmt_host_input(const Engine& eng,
                                                   std::string_view what,
                                                   const py::array& in_obj,
                                                   const FDMTCall& call) {
    if (std::is_same_v<T, float> && in_obj.dtype().kind() == 'u' &&
        in_obj.itemsize() == 1) {
        throw_uint8_waterfall(what);
    }
    auto arr                = require_contiguous_array<T>(in_obj, what);
    const auto [rows, cols] = call.extents(eng.get_plan());
    check_input_shape(what, call.input_name(), arr, eng.get_nbeams(), rows,
                      cols, call.axes());
    return arr;
}

/// A device input block of the call's dtype and shape.
template <typename Engine>
DeviceTensor fdmt_device_input(const Engine& eng,
                               const DeviceCall& dev,
                               const DeviceArray& in_arr,
                               const FDMTCall& call) {
    const char* name = call.input_name();
    auto input       = dev.consume(in_arr.obj, name);
    if (call.nbits.has_value()) {
        dev.check<uint8_t>(input, name);
    } else if (same_dtype(input.tensor().dtype, dl_dtype<uint8_t>())) {
        throw_uint8_waterfall(dev.what);
    } else {
        dev.check<float>(input, name);
    }
    const auto [rows, cols] = call.extents(eng.get_plan());
    check_input_shape(dev.what, name, shape_of(input), eng.get_nbeams(), rows,
                      cols, call.axes());
    return input;
}

/// Host-memory execute(), execute_tail() and execute_time_major().
template <typename Engine>
py::array_t<float, py::array::c_style>
fdmt_host(Engine& eng,
          std::string_view what,
          const py::array& in_obj,
          const FDMTCall& call,
          const std::optional<py::array>& out,
          const py::object& state_obj) {
    BeamState* state = extract_optional_beam_state(state_obj, what);
    return with_fdmt_sample(call, [&]<typename T>(T) {
        const auto arr     = fdmt_host_input<T>(eng, what, in_obj, call);
        const bool batched = arr.ndim() == 3;
        auto dmt =
            shaped_output<float>(fdmt_out_shape<py::ssize_t>(
                                     eng.get_plan(), batched, eng.get_nbeams()),
                                 what, out);
        const std::span<const T> in(arr.data(),
                                    static_cast<SizeType>(arr.size()));
        const std::span<float> out_span(dmt.mutable_data(),
                                        static_cast<SizeType>(dmt.size()));
        check_disjoint_bytes(in.data(), in.size_bytes(), out_span.data(),
                             out_span.size_bytes(), what);
        {
            const py::gil_scoped_release release;
            with_state(state, [&](auto&... st) {
                fdmt_execute<T>(eng, call, in, out_span, st...);
            });
        }
        return dmt;
    });
}

/// Device-memory execute(), execute_tail() and execute_time_major():
/// asynchronous on the stream, into `out` or a new array of the input's
/// library.
template <typename Engine>
py::object fdmt_device(Engine& eng,
                       std::string_view what,
                       const DeviceArray& in_arr,
                       const FDMTCall& call,
                       const py::object& out,
                       const py::object& stream,
                       const py::object& state_obj) {
    BeamState* state = extract_optional_beam_state(state_obj, what);
    const DeviceCall dev =
        device_call(what, eng.backend(), eng.device(), in_arr, stream);
    const auto input   = fdmt_device_input(eng, dev, in_arr, call);
    const bool batched = input.tensor().ndim == 3;
    auto result        = device_output<float>(
        dev, in_arr.obj, out,
        fdmt_out_shape<SizeType>(eng.get_plan(), batched, eng.get_nbeams()));
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        with_fdmt_sample(call, [&]<typename T>(T) {
            with_state(state, [&](auto&... st) {
                fdmt_execute<T>(eng, call, dev.span<const T>(input),
                                dev.span<float>(result.tensor), st...,
                                dev.native_stream());
            });
        });
    }
    return std::move(result.array);
}

/// Host-memory execute_batch() and execute_batch_time_major().
template <typename Engine>
py::array_t<float, py::array::c_style>
fdmt_batch_host(Engine& eng,
                std::string_view what,
                const py::array& in_obj,
                const py::sequence& states_seq,
                const FDMTCall& call,
                const std::optional<py::array>& out) {
    return with_fdmt_sample(call, [&]<typename T>(T) {
        const auto arr          = require_contiguous_array<T>(in_obj, what);
        const auto ex           = extract_beam_states(states_seq, what);
        const auto n            = ex.ptrs.size();
        const auto [rows, cols] = call.extents(eng.get_plan());
        check_batch_shape(what, call.batch_name(), shape_of(arr), n, rows,
                          cols);
        auto dmt = shaped_output<float>(
            fdmt_out_shape<py::ssize_t>(eng.get_plan(), true, n), what, out);
        const std::span<const T> in(arr.data(),
                                    static_cast<SizeType>(arr.size()));
        const std::span<float> out_span(dmt.mutable_data(),
                                        static_cast<SizeType>(dmt.size()));
        check_disjoint_bytes(in.data(), in.size_bytes(), out_span.data(),
                             out_span.size_bytes(), what);
        {
            const py::gil_scoped_release release;
            fdmt_execute_batch<T>(eng, call, in, out_span, ex.ptrs);
        }
        return dmt;
    });
}

/// Device-memory execute_batch() and execute_batch_time_major().
template <typename Engine>
py::object fdmt_batch_device(Engine& eng,
                             std::string_view what,
                             const DeviceArray& in_arr,
                             const py::sequence& states_seq,
                             const FDMTCall& call,
                             const py::object& out,
                             const py::object& stream) {
    const DeviceCall dev =
        device_call(what, eng.backend(), eng.device(), in_arr, stream);
    const auto ex           = extract_beam_states(states_seq, what);
    const auto n            = ex.ptrs.size();
    const auto input        = with_fdmt_sample(call, [&]<typename T>(T) {
        return dev.consume<T>(in_arr.obj, call.batch_name(), false);
    });
    const auto [rows, cols] = call.extents(eng.get_plan());
    check_batch_shape(what, call.batch_name(), shape_of(input), n, rows, cols);
    auto result =
        device_output<float>(dev, in_arr.obj, out,
                             fdmt_out_shape<SizeType>(eng.get_plan(), true, n));
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        with_fdmt_sample(call, [&]<typename T>(T) {
            fdmt_execute_batch<T>(eng, call, dev.span<const T>(input),
                                  dev.span<float>(result.tensor), ex.ptrs,
                                  dev.native_stream());
        });
    }
    return std::move(result.array);
}

// Stepper view_* results. CPU FDMT views point into the engine's fixed level
// buffers, or at the root into the dmt buffer given to reset(), which the
// next reset() may release, so a view keeps both alive. Every other engine
// views a host snapshot that later views resize, so it returns copies.
template <typename Engine> bool stepper_views_in_place(const Engine& eng) {
    return std::is_same_v<Engine, algorithms::FDMT> &&
           eng.backend() == Backend::kCPU;
}

template <typename Engine>
py::object stepper_view_owner(const py::object& self, const Engine& eng) {
    if (eng.is_finished() && py::hasattr(self, "_dmt_buffer")) {
        return py::make_tuple(self, self.attr("_dmt_buffer"));
    }
    return self;
}

template <typename Engine>
py::array_t<float> stepper_view_array(const py::object& self,
                                      const Engine& eng,
                                      std::span<const float> data,
                                      std::vector<py::ssize_t> shape) {
    if (!stepper_views_in_place(eng)) {
        py::array_t<float> out(std::move(shape));
        std::ranges::copy(data.first(static_cast<SizeType>(out.size())),
                          out.mutable_data());
        return out;
    }
    return py::array_t<float>(std::move(shape), data.data(),
                              stepper_view_owner(self, eng));
}

template <typename Engine>
py::object stepper_view_subband(const py::object& self,
                                Engine& eng,
                                SizeType subband_idx) {
    algorithms::FDMTSubbandView view;
    {
        const py::gil_scoped_release release;
        view = eng.view_subband(subband_idx);
    }
    py::object extra;
    if (!stepper_views_in_place(eng)) {
        py::array_t<float> copy(static_cast<py::ssize_t>(view.data.size()));
        std::ranges::copy(view.data, copy.mutable_data());
        view.data = {copy.data(), view.data.size()};
        extra     = std::move(copy);
    } else if (eng.is_finished() && py::hasattr(self, "_dmt_buffer")) {
        extra = self.attr("_dmt_buffer");
    }
    py::object result = py::cast(view);
    py::detail::keep_alive_impl(result, self);
    if (extra) {
        py::detail::keep_alive_impl(result, extra);
    }
    return result;
}

// Host finalize() view of the stepper's dmt buffer: keeps `dmt` alive
// (not `self`, which may replace `_dmt_buffer` on the next reset()) and
// exposes a writeable view.
template <typename Engine>
py::object fdmt_finalize_host(const Engine& eng, const py::object& buffer) {
    auto dmt          = buffer.cast<py::array_t<float, py::array::c_style>>();
    const auto& plan  = eng.get_plan();
    const auto ndms   = plan.get_dmt_ndms();
    const auto nsamps = plan.get_dmt_nsamps();
    const auto fsize  = sizeof(float);
    if (eng.get_nbeams() == 1) {
        return py::array_t<float>({ndms, nsamps}, {nsamps * fsize, fsize},
                                  dmt.mutable_data(), dmt);
    }
    return py::array_t<float>(
        {eng.get_nbeams(), ndms, nsamps},
        {plan.get_dmt_size() * fsize, nsamps * fsize, fsize},
        dmt.mutable_data(), dmt);
}

// Host-memory reset() of the steppers. The buffers are kept alive on `self`
// only once reset() succeeds: a rejected reset() leaves the running block's
// in place.
template <typename Engine>
void fdmt_reset_host(const py::object& self,
                     std::string_view what,
                     const py::array& in_obj,
                     std::optional<SizeType> nbits,
                     const std::optional<py::array>& dmt_opt) {
    auto& eng = self.cast<Engine&>();
    const FDMTCall call{.nbits = nbits};
    with_fdmt_sample(call, [&]<typename T>(T) {
        const auto arr = fdmt_host_input<T>(eng, what, in_obj, call);
        auto dmt       = stepper_dmt_buffer(eng, what, dmt_opt);
        const std::span<const T> in(arr.data(),
                                    static_cast<SizeType>(arr.size()));
        const std::span<float> out(dmt.mutable_data(),
                                   static_cast<SizeType>(dmt.size()));
        check_disjoint_bytes(in.data(), in.size_bytes(), out.data(),
                             out.size_bytes(), what);
        {
            const py::gil_scoped_release release;
            if constexpr (std::is_same_v<T, float>) {
                eng.reset(in, out);
            } else {
                eng.reset(in, *nbits, out);
            }
        }
        self.attr("_waterfall_buffer") = arr;
        self.attr("_dmt_buffer")       = dmt;
    });
}

// Device-memory reset() of the FDMT and FDMTFFT steppers. Both buffers are
// kept alive on `self` until the next reset(); finalize() returns a view of
// the dmt buffer.
template <typename Engine>
void fdmt_reset_device(const py::object& self,
                       std::string_view what,
                       const DeviceArray& waterfall,
                       std::optional<SizeType> nbits,
                       const py::object& dmt,
                       const py::object& stream) {
    auto& eng = self.cast<Engine&>();
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), waterfall, stream);
    auto input  = fdmt_device_input(eng, call, waterfall, {.nbits = nbits});
    auto result = device_output<float>(
        call, waterfall.obj, dmt,
        {eng.get_nbeams() * eng.get_plan().get_dmt_size()});
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        if (nbits.has_value()) {
            eng.reset(call.span<const uint8_t>(input), *nbits,
                      call.span<float>(result.tensor), call.native_stream());
        } else {
            eng.reset(call.span<const float>(input),
                      call.span<float>(result.tensor), call.native_stream());
        }
    }
    self.attr("_waterfall_buffer") = py::make_tuple(
        keep_alive(std::move(input)), keep_alive(std::move(result.tensor)));
    self.attr("_dmt_buffer") = result.array;
}

inline void release_stepper_input(const py::object& self, Stream s) {
    if (!py::hasattr(self, "_waterfall_buffer")) {
        return;
    }
    const py::object held = self.attr("_waterfall_buffer");
    if (py::isinstance<py::tuple>(held)) {
        for (const auto& item : py::reinterpret_borrow<py::tuple>(held)) {
            retarget_keep_alive(item, s);
        }
    }
    self.attr("_waterfall_buffer") = py::none();
}

// finalize() after a device reset(): the transform as a view of the dmt
// buffer, (ndms, dmt_nsamps) for one beam or (nbeams, ndms, dmt_nsamps).
template <typename Engine>
py::object fdmt_device_result(const Engine& eng, const py::object& dmt) {
    const auto& plan      = eng.get_plan();
    const auto ndms       = plan.get_dmt_ndms();
    const auto nout       = plan.get_dmt_nsamps();
    const auto nb         = eng.get_nbeams();
    const py::tuple shape = nb == 1 ? py::tuple(py::make_tuple(ndms, nout))
                                    : py::tuple(py::make_tuple(nb, ndms, nout));
    return device_helper("view")(dmt, nb * plan.get_dmt_size(), shape);
}

/// The texts of bind_fdmt_common() that differ between FDMT and FDMTFFT.
struct FDMTDocs {
    const char* execute_tail;
    const char* save_history;
    const char* load_history;
};

/// The properties, transforms, stepper and history methods shared by FDMT and
/// FDMTFFT; `name` is the Python class name.
template <typename Engine, typename Cls>
void bind_fdmt_common(Cls& cls, const std::string& name, const FDMTDocs& docs) {
    using namespace pybind11::literals; // NOLINT
    const auto method = [&](std::string_view m) {
        return fmt::format("{}.{}", name, m);
    };
    bind_exec_properties<Engine>(cls);
    cls.def_property_readonly(
           "plan", &Engine::get_plan,
           "Get the FDMTPlan object containing transform details.")
        .def_property_readonly(
            "max_memory_bytes", &Engine::get_max_memory_bytes,
            "Memory budget this instance was constructed with (0 = unlimited).")
        .def("summary", &Engine::summary,
             "Human-readable summary: plan, engine configuration and memory.")
        .def_property_readonly(
            "nbeams", &Engine::get_nbeams,
            "Number of beams this instance processes together (see the "
            "nbeams constructor argument). Supports 2D arrays (nchans, nsamps) "
            "when nbeams=1, and 3D arrays (nbeams, nchans, nsamps) when "
            "nbeams>=1.")
        .def_property_readonly("dt_grid_final",
                               [](const Engine& eng) {
                                   return as_pyarray(
                                       eng.get_plan().get_dt_grid_final());
                               })
        .def_property_readonly("dm_grid_final",
                               [](const Engine& eng) {
                                   return as_pyarray(
                                       eng.get_plan().get_dm_grid_final());
                               })
        .def("get_effective_variance", &Engine::get_effective_variance,
             "dm_idx"_a, "boxcar_width"_a = 1,
             R"doc(
             Compute theoretical noise variance for a DM trial and boxcar width.

             Parameters
             ----------
             dm_idx : int
                 Index into the final DM/dt trial grid.
             boxcar_width : int, optional
                 Width of subsequent boxcar filter in samples (default 1).

             Returns
             -------
             float
                 Predicted noise variance scaled from input noise.
             )doc")
        .def("get_effective_sigma", &Engine::get_effective_sigma, "dm_idx"_a,
             "boxcar_width"_a = 1,
             R"doc(
             Compute theoretical noise standard deviation (sigma) for a DM trial and boxcar width.

             Parameters
             ----------
             dm_idx : int
                 Index into the final DM/dt trial grid.
             boxcar_width : int, optional
                 Width of subsequent boxcar filter in samples (default 1).

             Returns
             -------
             float
                 Predicted noise standard deviation (sqrt(variance)).
             )doc")
        .def(
            "get_effective_variance_grid",
            [](const Engine& eng, SizeType boxcar_width) {
                return as_pyarray(
                    eng.get_effective_variance_grid(boxcar_width));
            },
            "boxcar_width"_a = 1,
            R"doc(
            Compute theoretical noise variance for all DM trials across the grid.

            Parameters
            ----------
            boxcar_width : int, optional
                Width of subsequent boxcar filter in samples (default 1).

            Returns
            -------
            numpy.ndarray
                1D float32 array of shape ``(n_dm,)`` of theoretical variances.
            )doc")
        .def(
            "get_effective_sigma_grid",
            [](const Engine& eng, SizeType boxcar_width) {
                return as_pyarray(eng.get_effective_sigma_grid(boxcar_width));
            },
            "boxcar_width"_a = 1,
            R"doc(
            Compute theoretical noise standard deviation (sigma) for all DM trials.

            Parameters
            ----------
            boxcar_width : int, optional
                Width of subsequent boxcar filter in samples (default 1).

            Returns
            -------
            numpy.ndarray
                1D float32 array of shape ``(n_dm,)`` of theoretical standard deviations.
            )doc")
        .def(
            "get_subband_variance_grid",
            [](const Engine& eng, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(eng.get_subband_variance_grid(level, subband,
                                                                boxcar_width));
            },
            "level"_a, "subband"_a, "boxcar_width"_a = 1,
            "Noise variance of every row of stepper subband ``subband`` at "
            "merge ``level``, with this engine's box smearing and "
            "kill mask (:meth:`FDMTPlan.get_subband_variance_grid`).")
        .def(
            "get_subband_sigma_grid",
            [](const Engine& eng, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(
                    eng.get_subband_sigma_grid(level, subband, boxcar_width));
            },
            "level"_a, "subband"_a, "boxcar_width"_a = 1,
            "Square root of :meth:`get_subband_variance_grid`: divide a "
            "subband view's rows by it for S/N.")
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const py::array& waterfall_packed, SizeType nbits,
                const std::optional<py::array>& out, const py::object& state) {
                return fdmt_host(eng, what, waterfall_packed, {.nbits = nbits},
                                 out, state);
            },
            "waterfall_packed"_a.noconvert(), py::kw_only(), "nbits"_a,
            "out"_a = py::none(), "state"_a = py::none(),
            "Run the transform on packed low-bit integer input "
            "(``waterfall_packed``, ``nbits=...``); see below.")
        .def(
            "execute",
            [what = method("execute")](Engine& eng, const py::array& waterfall,
                                       const std::optional<py::array>& out,
                                       const py::object& state) {
                return fdmt_host(eng, what, waterfall, {}, out, state);
            },
            "waterfall"_a.noconvert(), py::kw_only(), "out"_a = py::none(),
            "state"_a = py::none(),
            R"doc(
            Run the transform on float or packed low-bit input, in host
            or device memory.

            Parameters
            ----------
            waterfall : numpy.ndarray or device array
                C-contiguous float32 ``(nchans, nsamps)`` for ``nbeams=1``, or
                ``(nbeams, nchans, nsamps)``;
                uint8 input needs ``nbits`` (packed overload). Device memory
                (GPU backends, no copies): a PyTorch, CuPy, Numba or any
                other ``__dlpack__`` / ``__cuda_array_interface__`` array on
                this instance's device (DLPack is used when both exist),
                C-contiguous float32 or packed uint8 with ``nbits``; never
                converted: a wrong dtype raises ``TypeError`` and a
                non-C-contiguous or read-only layout raises ``ValueError``.
            waterfall_packed : numpy.ndarray or device array, dtype uint8
                Packed overload, called as ``execute(waterfall_packed, nbits=...)``:
                C-contiguous ``(nchans, row_bytes)`` or ``(nbeams, nchans,
                row_bytes)``; each row holds ``nsamps`` unsigned samples of
                ``nbits`` bits, LSB-first for ``nbits < 8`` (same convention
                as :class:`DDMT`), ``row_bytes = ceil(nsamps*nbits/8)``.
                The result equals float input with the same values, except
                that with box smearing every level-0 box mean is rounded to a
                few fractional bits (see :attr:`FDMTPlan.box_mean_bits`).
            nbits : int
                Packed sample width: 1, 2, 4, 8 or 16.
            out : numpy.ndarray or device array, optional
                Writeable C-contiguous float32 buffer of at least
                ``nbeams * plan.dmt_size`` elements, reused instead of
                allocating a new one per call (e.g.
                ``np.empty(fdmt.nbeams * fdmt.plan.dmt_size, np.float32)``).
                For device input, a device array; default: a new array from
                the input's library (PyTorch, CuPy or Numba; other libraries
                must pass ``out``).
            stream : int or stream, optional
                Device input only. ``cudaStream_t`` / ``hipStream_t`` handle
                as an int, or a ``torch.cuda.Stream`` / ``cupy.cuda.Stream`` /
                Numba stream / ``__cuda_stream__`` object. Default: the
                current stream of the input's library on its device (Numba:
                its default stream). The input's pending work is ordered
                before the call (``__dlpack__(stream=...)``, or an event on
                the ``__cuda_array_interface__`` ``stream``).

            Returns
            -------
            numpy.ndarray or device array
                float32 view ``(n_delays, n_times)`` or ``(nbeams, n_delays,
                n_times)`` of the output buffer; ``n_times`` is
                ``plan.dmt_nsamps``. With ``out``, the next call overwrites
                the returned view. For device input, a device view of the
                input's (or ``out``'s) library.

            Notes
            -----
            In ``valid`` mode, successive calls keep inter-block history:
            pass contiguous, non-overlapping blocks. Call
            :meth:`reset_history` to start a new stream.

            Device input is asynchronous: the work is queued on ``stream``
            after the producers' pending work on the arrays, and the call
            returns at once. Keep caller-owned arrays alive and read the result
            on that stream, or synchronize it first. PyTorch inputs are marked
            with ``record_stream``; generic or copied DLPack capsules are held
            until a GPU event on ``stream`` completes (reaped on subsequent
            device calls and interpreter exit) so capsule-owned temporary
            buffers are not freed while kernels are queued.
            )doc")
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const DeviceArray& waterfall_packed,
                SizeType nbits, const py::object& out, const py::object& stream,
                const py::object& state) {
                return fdmt_device(eng, what, waterfall_packed,
                                   {.nbits = nbits}, out, stream, state);
            },
            "waterfall_packed"_a, py::kw_only(), "nbits"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "state"_a = py::none(),
            "Packed overload of the device-memory execute() below.")
        .def(
            "execute",
            [what = method("execute")](
                Engine& eng, const DeviceArray& waterfall,
                const py::object& out, const py::object& stream,
                const py::object& state) {
                return fdmt_device(eng, what, waterfall, {}, out, stream,
                                   state);
            },
            "waterfall"_a, py::kw_only(), "out"_a = py::none(),
            "stream"_a = py::none(), "state"_a = py::none(),
            "Run the transform on device memory (GPU backends), without "
            "copies; see above.")
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const py::array& waterfalls,
                const py::sequence& states, std::optional<SizeType> nbits,
                const std::optional<py::array>& out) {
                return fdmt_batch_host(eng, what, waterfalls, states,
                                       {.nbits = nbits}, out);
            },
            "waterfalls"_a.noconvert(), "states"_a, py::kw_only(),
            "nbits"_a = py::none(), "out"_a = py::none(),
            "Transform a batch of waterfalls using external :class:`BeamState` "
            "objects.")
        .def(
            "execute_batch",
            [what = method("execute_batch")](
                Engine& eng, const DeviceArray& waterfalls,
                const py::sequence& states, std::optional<SizeType> nbits,
                const py::object& out, const py::object& stream) {
                return fdmt_batch_device(eng, what, waterfalls, states,
                                         {.nbits = nbits}, out, stream);
            },
            "waterfalls"_a, "states"_a, py::kw_only(), "nbits"_a = py::none(),
            "out"_a = py::none(), "stream"_a = py::none(),
            "Device-memory execute_batch() (GPU backends).")
        .def(
            "execute_tail",
            [what = method("execute_tail")](
                Engine& eng, const py::array& waterfall, SizeType n_tail,
                std::optional<SizeType> nbits,
                const std::optional<py::array>& out, const py::object& state) {
                return fdmt_host(eng, what, waterfall,
                                 {.nbits = nbits, .n_tail = n_tail}, out,
                                 state);
            },
            "waterfall"_a.noconvert(), "n_tail"_a, py::kw_only(),
            "nbits"_a = py::none(), "out"_a = py::none(),
            "state"_a = py::none(), docs.execute_tail)
        .def(
            "execute_tail",
            [what = method("execute_tail")](
                Engine& eng, const DeviceArray& waterfall, SizeType n_tail,
                std::optional<SizeType> nbits, const py::object& out,
                const py::object& stream, const py::object& state) {
                return fdmt_device(eng, what, waterfall,
                                   {.nbits = nbits, .n_tail = n_tail}, out,
                                   stream, state);
            },
            "waterfall"_a, "n_tail"_a, py::kw_only(), "nbits"_a = py::none(),
            "out"_a = py::none(), "stream"_a = py::none(),
            "state"_a = py::none(),
            "Device-memory overload of :meth:`execute_tail` (GPU backends).")
        .def(
            "reset",
            [what = method("reset")](
                const py::object& self, const py::array& waterfall_packed,
                SizeType nbits, const std::optional<py::array>& dmt) {
                fdmt_reset_host<Engine>(self, what, waterfall_packed, nbits,
                                        dmt);
            },
            "waterfall_packed"_a.noconvert(), py::kw_only(), "nbits"_a,
            "dmt"_a.noconvert() = py::none(),
            "Reset and initialize the stepper with a packed low-bit waterfall "
            "(see execute(waterfall_packed, nbits=...)) and optional dmt "
            "buffer of at least nbeams * plan.dmt_size floats.")
        .def(
            "reset",
            [what = method("reset")](const py::object& self,
                                     const py::array& waterfall,
                                     const std::optional<py::array>& dmt) {
                fdmt_reset_host<Engine>(self, what, waterfall, std::nullopt,
                                        dmt);
            },
            "waterfall"_a.noconvert(), py::kw_only(),
            "dmt"_a.noconvert() = py::none(),
            R"doc(
            Reset and initialize the stepper with waterfall and an optional
            keyword-only ``dmt`` buffer (at least ``nbeams * plan.dmt_size``
            floats).

            In ``mode='valid'`` a block must be finalized before the next
            ``reset``/``execute`` (else RuntimeError); :meth:`reset_history`
            abandons it. The stepper never fuses. On a GPU backend a NumPy
            block is staged on the device, and the ``view_*`` methods return
            a host snapshot of the current level.

            On a GPU backend ``waterfall`` (and ``dmt``) may also be device
            arrays, used in place as for the device-memory :meth:`execute`
            (keyword-only ``stream``; default: the input library's current
            stream). The stepper then keeps queueing on that stream, and
            :meth:`finalize` returns a device view of ``dmt``.
            )doc")
        .def(
            "reset",
            [what = method("reset")](const py::object& self,
                                     const DeviceArray& waterfall_packed,
                                     SizeType nbits, const py::object& dmt,
                                     const py::object& stream) {
                fdmt_reset_device<Engine>(self, what, waterfall_packed, nbits,
                                          dmt, stream);
            },
            "waterfall_packed"_a, py::kw_only(), "nbits"_a,
            "dmt"_a = py::none(), "stream"_a = py::none())
        .def(
            "reset",
            [what = method("reset")](
                const py::object& self, const DeviceArray& waterfall,
                const py::object& dmt, const py::object& stream) {
                fdmt_reset_device<Engine>(self, what, waterfall, std::nullopt,
                                          dmt, stream);
            },
            "waterfall"_a, py::kw_only(), "dmt"_a = py::none(),
            "stream"_a = py::none())
        .def(
            "advance",
            [](Engine& eng, SizeType levels, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                eng.advance(levels, s);
            },
            "levels"_a = 1, py::kw_only(), "stream"_a = py::none(),
            "Advance execution by a given number of levels (``stream``: GPU "
            "stream, default the one given to reset()).")
        .def(
            "advance_until_remaining",
            [](Engine& eng, SizeType remaining, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                eng.advance_until_remaining(remaining, s);
            },
            "remaining_levels"_a, py::kw_only(), "stream"_a = py::none(),
            "Advance execution until N levels remain before root.")
        .def("view_level_data",
             [](const py::object& self) {
                 auto& eng = self.cast<Engine&>();
                 std::span<const float> span;
                 {
                     const py::gil_scoped_release release;
                     span = eng.view_level_data();
                 }
                 return stepper_view_array(
                     self, eng, span, {static_cast<py::ssize_t>(span.size())});
             })
        .def(
            "view_subband_data",
            [](const py::object& self, SizeType subband_idx) {
                auto& eng = self.cast<Engine&>();
                algorithms::FDMTSubbandView sub_view;
                {
                    const py::gil_scoped_release release;
                    sub_view = eng.view_subband(subband_idx);
                }
                return stepper_view_array(
                    self, eng, sub_view.data,
                    {static_cast<py::ssize_t>(sub_view.ndt),
                     static_cast<py::ssize_t>(sub_view.nsamps)});
            },
            "subband_idx"_a)
        .def(
            "view_subband",
            [](const py::object& self, SizeType subband_idx) {
                return stepper_view_subband(self, self.cast<Engine&>(),
                                            subband_idx);
            },
            "subband_idx"_a)
        .def(
            "finalize",
            [](const py::object& self, const py::object& stream) -> py::object {
                auto& eng    = self.cast<Engine&>();
                const auto s = stepper_stream(stream);
                {
                    const py::gil_scoped_release release;
                    eng.finalize(s);
                }
                release_stepper_input(self, s);
                const py::object buffer = self.attr("_dmt_buffer");
                if (!py::isinstance<py::array>(buffer)) {
                    return fdmt_device_result(eng, buffer);
                }
                return fdmt_finalize_host(eng, buffer);
            },
            py::kw_only(), "stream"_a = py::none(),
            "Advance to the root and return the transform, (n_delays, "
            "n_times) or (nbeams, n_delays, n_times), as a view into the dmt "
            "buffer given to reset() (a device array after a device "
            "reset()).")
        .def_property_readonly("current_level", &Engine::current_level)
        .def_property_readonly("total_levels", &Engine::total_levels)
        .def_property_readonly("remaining_levels", &Engine::remaining_levels)
        .def_property_readonly("num_subbands", &Engine::num_subbands)
        .def_property_readonly("is_finished", &Engine::is_finished)
        .def(
            "reset_history", [](Engine& eng) { eng.reset_history(); },
            py::call_guard<py::gil_scoped_release>(),
            "Reset the internal history buffers for valid-mode streaming.")
        .def(
            "save_history",
            [](const Engine& eng) { return save_history_host<float>(eng); },
            docs.save_history)
        .def(
            "load_history",
            [what = method("load_history")](Engine& eng,
                                            const py::array& history) {
                load_history_host<float>(eng, what, history);
            },
            "history"_a.noconvert(), docs.load_history)
        .def(
            "save_history",
            [what = method("save_history")](const Engine& eng,
                                            const DeviceArray& out,
                                            const py::object& stream) {
                return save_history_device<float>(eng, what, out, stream);
            },
            "out"_a, py::kw_only(), "stream"_a = py::none(),
            "Save the streaming history into ``out``, a float32 device array "
            "of history_state_size() elements (GPU backends; asynchronous on "
            "``stream``). Returns ``out``.")
        .def(
            "load_history",
            [what = method("load_history")](Engine& eng,
                                            const DeviceArray& history,
                                            const py::object& stream) {
                load_history_device<float>(eng, what, history, stream);
            },
            "history"_a, py::kw_only(), "stream"_a = py::none(),
            "Restore the streaming history from a float32 device array (GPU "
            "backends; asynchronous on ``stream``).");
    bind_beam_state_factory<Engine>(cls);
}

} // namespace dmt
