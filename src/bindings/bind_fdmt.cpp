#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/dmt.hpp"

#include "bindings/bind.hpp"
#include "bindings/bind_beam_state.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace dmt {
using algorithms::FDMT;
using algorithms::FDMTFFT;
using algorithms::FDMTMemoryEstimate;
using algorithms::FDMTMemoryUsage;
using algorithms::kFDMTAutoFuse;
using algorithms::kFDMTDefaultMaxMemory;
using plans::FDMTPlan;

namespace py = pybind11;
using namespace pybind11::literals; // NOLINT

namespace {

// Consumes a device waterfall: float32 (`nbits` unset) or packed uint8, 2D
// for nbeams == 1 or 3D (beams first).
template <typename Engine>
DeviceTensor consume_device_waterfall(const Engine& eng,
                                      const DeviceCall& call,
                                      const DeviceArray& waterfall,
                                      std::optional<SizeType> nbits) {
    auto input     = call.consume(waterfall.obj, "waterfall");
    const auto& dl = input.tensor();
    if (nbits.has_value()) {
        call.check<uint8_t>(input, "waterfall_packed");
    } else if (same_dtype(dl.dtype, dl_dtype<uint8_t>())) {
        throw py::type_error(fmt::format(
            "{}: got a uint8 waterfall; pass nbits for packed input or "
            "convert to float32 explicitly",
            call.what));
    } else {
        call.check<float>(input, "waterfall");
    }
    const auto& plan = eng.get_plan();
    const std::span<const int64_t> shape(dl.shape,
                                         static_cast<SizeType>(dl.ndim));
    if (nbits.has_value()) {
        check_input_shape(call.what, "waterfall_packed", shape,
                          eng.get_nbeams(), plan.get_nchans(),
                          packed_bytes(plan.get_nsamps(), *nbits),
                          "nchans, row_bytes");
    } else {
        check_input_shape(call.what, "waterfall", shape, eng.get_nbeams(),
                          plan.get_nchans(), plan.get_nsamps(),
                          "nchans, nsamps");
    }
    return input;
}

// Host float32 waterfall of FDMT / FDMTFFT: rejects uint8 with a clear
// TypeError pointing to `nbits=`, rejects other non-float32 dtypes with
// TypeError, and rejects non-contiguous / wrong shape with ValueError.
template <typename Engine>
py::array_t<float, py::array::c_style> require_float_waterfall(
    const Engine& eng, std::string_view what, const py::array& waterfall_obj) {
    if (waterfall_obj.dtype().kind() == 'u' && waterfall_obj.itemsize() == 1) {
        throw py::type_error(fmt::format(
            "{}: got a uint8 waterfall; pass nbits for packed input or "
            "convert to float32 explicitly",
            what));
    }
    auto waterfall =
        require_contiguous_array<float>(waterfall_obj, what, "float32");
    const auto& plan = eng.get_plan();
    check_input_shape(what, "waterfall", waterfall, eng.get_nbeams(),
                      plan.get_nchans(), plan.get_nsamps(), "nchans, nsamps");
    return waterfall;
}

// Host packed waterfall of FDMT / FDMTFFT: (nchans, row_bytes) or (nbeams,
// nchans, row_bytes) at nbits.
template <typename Engine>
void check_packed_waterfall(const Engine& eng,
                            std::string_view what,
                            const py::array& packed,
                            SizeType nbits) {
    const auto& plan = eng.get_plan();
    check_input_shape(what, "waterfall_packed", packed, eng.get_nbeams(),
                      plan.get_nchans(), packed_bytes(plan.get_nsamps(), nbits),
                      "nchans, row_bytes");
}

// Stepper view_* results. CPU FDMT views point into the engine's fixed level
// buffers, or at the root into the dmt buffer given to reset(), which the
// next reset() may release, so a view keeps both alive. Every other engine
// views a host snapshot that later views resize, so it returns copies.
template <typename Engine> bool stepper_views_in_place(const Engine& eng) {
    return std::is_same_v<Engine, FDMT> && eng.backend() == Backend::kCPU;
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

// Device-memory execute() of FDMT and FDMTFFT: asynchronous on the stream,
// into `out` or a new array of the input's library; returns (ndms,
// dmt_nsamps) or (nbeams, ndms, dmt_nsamps) as the input is 2D or 3D.
template <typename Engine>
py::object fdmt_execute_device(Engine& eng,
                               std::string_view what,
                               const DeviceArray& waterfall,
                               std::optional<SizeType> nbits,
                               const py::object& out,
                               const py::object& stream,
                               std::optional<SizeType> n_tail = std::nullopt,
                               BeamState* state               = nullptr) {
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), waterfall, stream);
    const auto input = consume_device_waterfall(eng, call, waterfall, nbits);
    const auto& plan = eng.get_plan();
    std::vector<SizeType> shape{plan.get_dmt_ndms(), plan.get_dmt_nsamps()};
    if (input.tensor().ndim == 3) {
        shape.insert(shape.begin(), eng.get_nbeams());
    }
    auto result = device_output<float>(call, waterfall.obj, out, shape);
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        if (n_tail.has_value()) {
            if (nbits.has_value()) {
                if (state != nullptr) {
                    eng.execute_tail(call.span<const uint8_t>(input), *nbits,
                                     *n_tail, call.span<float>(result.tensor),
                                     *state, call.native_stream());
                } else {
                    eng.execute_tail(call.span<const uint8_t>(input), *nbits,
                                     *n_tail, call.span<float>(result.tensor),
                                     call.native_stream());
                }
            } else {
                if (state != nullptr) {
                    eng.execute_tail(call.span<const float>(input), *n_tail,
                                     call.span<float>(result.tensor), *state,
                                     call.native_stream());
                } else {
                    eng.execute_tail(call.span<const float>(input), *n_tail,
                                     call.span<float>(result.tensor),
                                     call.native_stream());
                }
            }
        } else if (nbits.has_value()) {
            if (state != nullptr) {
                eng.execute(call.span<const uint8_t>(input), *nbits,
                            call.span<float>(result.tensor), *state,
                            call.native_stream());
            } else {
                eng.execute(call.span<const uint8_t>(input), *nbits,
                            call.span<float>(result.tensor),
                            call.native_stream());
            }
        } else {
            if (state != nullptr) {
                eng.execute(call.span<const float>(input),
                            call.span<float>(result.tensor), *state,
                            call.native_stream());
            } else {
                eng.execute(call.span<const float>(input),
                            call.span<float>(result.tensor),
                            call.native_stream());
            }
        }
    }
    return result.array;
}

// Host-memory execute_tail() of FDMT and FDMTFFT: float32 waterfall, or
// packed at `nbits`; returns the DM-time array as execute() does.
template <typename Engine>
py::object fdmt_execute_tail_host(Engine& eng,
                                  std::string_view name,
                                  const py::array& waterfall_obj,
                                  SizeType n_tail,
                                  std::optional<SizeType> nbits,
                                  const std::optional<py::array>& out,
                                  BeamState* state = nullptr) {
    const auto& plan       = eng.get_plan();
    const std::string what = fmt::format("{}.execute_tail", name);
    if (nbits.has_value()) {
        const auto packed =
            require_contiguous_array<uint8_t>(waterfall_obj, what, "uint8");
        check_packed_waterfall(eng, what, packed, *nbits);
        const std::span<const uint8_t> in_span(packed.data(), packed.size());
        return fdmt_execute_to_array(
            eng, name, packed.ndim() == 3, static_cast<SizeType>(packed.size()),
            eng.get_nbeams() * plan.get_nchans() *
                packed_bytes(plan.get_nsamps(), *nbits),
            in_span.data(), in_span.size_bytes(), out,
            [&](std::span<float> dmt) {
                if (state != nullptr) {
                    eng.execute_tail(in_span, *nbits, n_tail, dmt, *state);
                } else {
                    eng.execute_tail(in_span, *nbits, n_tail, dmt);
                }
            },
            "execute_tail");
    }
    const auto waterfall = require_float_waterfall(eng, what, waterfall_obj);
    const std::span<const float> in_span(waterfall.data(), waterfall.size());
    return fdmt_execute_to_array(
        eng, name, waterfall.ndim() == 3,
        static_cast<SizeType>(waterfall.size()),
        eng.get_nbeams() * plan.get_nchans() * plan.get_nsamps(),
        in_span.data(), in_span.size_bytes(), out,
        [&](std::span<float> dmt) {
            if (state != nullptr) {
                eng.execute_tail(in_span, n_tail, dmt, *state);
            } else {
                eng.execute_tail(in_span, n_tail, dmt);
            }
        },
        "execute_tail");
}

template <typename Engine>
py::object fdmt_execute_batch_host(Engine& eng,
                                   std::string_view name,
                                   const py::array& waterfalls_obj,
                                   const py::sequence& states_seq,
                                   std::optional<SizeType> nbits,
                                   const std::optional<py::array>& out) {
    const std::string what = fmt::format("{}.execute_batch", name);
    auto ex                = extract_beam_states(states_seq, what);
    const SizeType n       = ex.ptrs.size();
    const auto& plan       = eng.get_plan();
    const SizeType nchans  = plan.get_nchans();
    const SizeType row     = nbits.has_value()
                                 ? packed_bytes(plan.get_nsamps(), *nbits)
                                 : plan.get_nsamps();
    if (nbits.has_value()) {
        static_cast<void>(
            require_contiguous_array<uint8_t>(waterfalls_obj, what, "uint8"));
    } else {
        static_cast<void>(
            require_contiguous_array<float>(waterfalls_obj, what, "float32"));
    }
    if (waterfalls_obj.ndim() != 3 ||
        std::cmp_not_equal(waterfalls_obj.shape(0), n) ||
        std::cmp_not_equal(waterfalls_obj.shape(1), nchans) ||
        std::cmp_not_equal(waterfalls_obj.shape(2), row)) {
        throw std::invalid_argument(
            fmt::format("{}: waterfalls must have shape ({}, {}, {})", what, n,
                        nchans, row));
    }
    const auto ndms       = static_cast<py::ssize_t>(plan.get_dmt_ndms());
    const auto dmt_ns     = static_cast<py::ssize_t>(plan.get_dmt_nsamps());
    const auto buf_size   = static_cast<py::ssize_t>(plan.get_dmt_size());
    const SizeType needed = n * plan.get_dmt_size();
    auto dmt = float_output_buffer(needed, name, "len(states) * plan.dmt_size",
                                   out, "execute_batch");
    const std::span<float> dmt_span(dmt.mutable_data(), needed);
    const SizeType in_bytes = static_cast<SizeType>(waterfalls_obj.size()) *
                              static_cast<SizeType>(waterfalls_obj.itemsize());
    check_disjoint_bytes(waterfalls_obj.data(), in_bytes, dmt_span.data(),
                         dmt_span.size_bytes(), what);
    {
        const py::gil_scoped_release release;
        if (nbits.has_value()) {
            eng.execute_batch(
                std::span<const uint8_t>(
                    static_cast<const uint8_t*>(waterfalls_obj.data()),
                    static_cast<SizeType>(waterfalls_obj.size())),
                *nbits, dmt_span, ex.ptrs);
        } else {
            eng.execute_batch(
                std::span<const float>(
                    static_cast<const float*>(waterfalls_obj.data()),
                    static_cast<SizeType>(waterfalls_obj.size())),
                dmt_span, ex.ptrs);
        }
    }
    const auto fsize = static_cast<py::ssize_t>(sizeof(float));
    return py::array_t<float>({static_cast<py::ssize_t>(n), ndms, dmt_ns},
                              {buf_size * fsize, dmt_ns * fsize, fsize},
                              dmt.mutable_data(), dmt);
}

template <typename Engine>
py::object fdmt_execute_batch_device(Engine& eng,
                                     std::string_view what,
                                     const DeviceArray& waterfalls,
                                     const py::sequence& states_seq,
                                     std::optional<SizeType> nbits,
                                     const py::object& out,
                                     const py::object& stream) {
    const DeviceCall call =
        device_call(what, eng.backend(), eng.device(), waterfalls, stream);
    auto ex               = extract_beam_states(states_seq, what);
    const SizeType n      = ex.ptrs.size();
    const auto& plan      = eng.get_plan();
    const SizeType nchans = plan.get_nchans();
    const SizeType row    = nbits.has_value()
                                ? packed_bytes(plan.get_nsamps(), *nbits)
                                : plan.get_nsamps();
    auto input =
        nbits.has_value()
            ? call.consume<uint8_t>(waterfalls.obj, "waterfalls", false)
            : call.consume<float>(waterfalls.obj, "waterfalls", false);
    const auto& dl = input.tensor();
    if (dl.ndim != 3 || std::cmp_not_equal(dl.shape[0], n) ||
        std::cmp_not_equal(dl.shape[1], nchans) ||
        std::cmp_not_equal(dl.shape[2], row)) {
        throw std::invalid_argument(
            fmt::format("{}: waterfalls must have shape ({}, {}, {})", what, n,
                        nchans, row));
    }
    auto result =
        device_output<float>(call, waterfalls.obj, out,
                             {n, plan.get_dmt_ndms(), plan.get_dmt_nsamps()});
    check_disjoint_device(input, result.tensor, what);
    {
        const py::gil_scoped_release release;
        if (nbits.has_value()) {
            eng.execute_batch(call.span<const uint8_t>(input), *nbits,
                              call.span<float>(result.tensor), ex.ptrs,
                              call.native_stream());
        } else {
            eng.execute_batch(call.span<const float>(input),
                              call.span<float>(result.tensor), ex.ptrs,
                              call.native_stream());
        }
    }
    return result.array;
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
    auto input  = consume_device_waterfall(eng, call, waterfall, nbits);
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

} // namespace

void bind_fdmt(py::module_& mod) {
    py::class_<FDMTMemoryUsage>(mod, "FDMTMemoryUsage", R"doc(
        Memory an FDMT engine holds, in bytes (host memory on the CPU
        backend, device memory on a GPU backend, ``pinned`` apart). The
        constructor allocates it; on a GPU the first host-memory ``execute``
        adds device copies of the input block and output plane
        (``FDMT.estimate_memory`` reports them as ``host_staging``) and, for
        outputs at or above the pinned-staging threshold, page-locked host
        buffers in ``pinned`` (reported as ``host_pinned``). ``output`` (the
        caller-side output buffer per call) and ``pinned`` are not part of
        ``total``.
        )doc")
        .def_readonly("plan", &FDMTMemoryUsage::plan)
        .def_readonly("state", &FDMTMemoryUsage::state)
        .def_readonly("history", &FDMTMemoryUsage::history)
        .def_readonly("workspace", &FDMTMemoryUsage::workspace)
        .def_readonly("output", &FDMTMemoryUsage::output)
        .def_readonly("pinned", &FDMTMemoryUsage::pinned)
        .def_property_readonly("total", &FDMTMemoryUsage::total)
        .def("__repr__", [](const FDMTMemoryUsage& m) {
            return fmt::format(
                "FDMTMemoryUsage(plan={}, state={}, history={}, workspace={}, "
                "pinned={}, total={}, output={})",
                m.plan, m.state, m.history, m.workspace, m.pinned, m.total(),
                m.output);
        });

    py::class_<FDMTMemoryEstimate>(mod, "FDMTMemoryEstimate", R"doc(
        What an instance built with the same arguments would allocate, from
        ``estimate_memory`` (computed without allocating it).

        ``usage`` equals that instance's ``memory_usage``; ``chunk_nsamps``
        its ``chunk_nsamps`` (``FDMTFFT``: the output samples per overlap-save
        segment); ``host_staging`` (GPU backends) the device bytes
        the first host-memory call adds outside ``max_memory_bytes`` (float32
        input block and output plane; 0 on the CPU); ``host_pinned`` (GPU
        backends) the pinned host bytes a host-memory call adds when the
        output reaches the staging threshold (0 otherwise and on the CPU);
        ``device_staging`` (GPU ``FDMTFFT``) the device bytes the first
        device-memory ``execute_time_major`` on packed input adds (0 for
        ``FDMT`` and on the CPU).
        )doc")
        .def_readonly("usage", &FDMTMemoryEstimate::usage)
        .def_readonly("chunk_nsamps", &FDMTMemoryEstimate::chunk_nsamps)
        .def_readonly("host_staging", &FDMTMemoryEstimate::host_staging)
        .def_readonly("host_pinned", &FDMTMemoryEstimate::host_pinned)
        .def_readonly("device_staging", &FDMTMemoryEstimate::device_staging)
        .def_readonly("selected_path", &FDMTMemoryEstimate::selected_path)
        .def_readonly("max_memory_bytes", &FDMTMemoryEstimate::max_memory_bytes)
        .def_readonly("beam_state_bytes", &FDMTMemoryEstimate::beam_state_bytes)
        .def_readonly("beam_swap_slots_bytes",
                      &FDMTMemoryEstimate::beam_swap_slots_bytes)
        .def("__repr__", [](const FDMTMemoryEstimate& e) {
            return fmt::format(
                "FDMTMemoryEstimate(total={}, chunk_nsamps={}, "
                "host_staging={}, host_pinned={}, device_staging={}, "
                "selected_path='{}', max_memory_bytes={})",
                e.usage.total(), e.chunk_nsamps, e.host_staging, e.host_pinned,
                e.device_staging, e.selected_path, e.max_memory_bytes);
        });

    py::class_<FDMT> fdmt_cls(mod, "FDMT", py::dynamic_attr(),
                              R"doc(
        Incoherent Fast Dispersion Measure Transform.

        Transforms a frequency–time waterfall into a DM/delay–time plane.
        Output sample ``t`` is the arrival time at ``f_min`` (:attr:`plan`
        ``.f_ref``, the band's bottom edge). ``mode='valid'`` keeps a
        streaming history so consecutive blocks join without a wrap
        artefact; after construction or :meth:`reset_history` the first
        :attr:`startup_samples` outputs are partial sums over zero-filled
        history.

        Parameters
        ----------
        f_min, f_max : float
            Band edges in MHz.
        nchans, nsamps : int
            Channels and samples per block.
        tsamp : float
            Sampling interval in seconds.
        dt_max : int
            Maximum delay trial in samples (regular grid constructor).
        dt_min, dt_step : int, optional
            Delay-grid range and stride.
        use_box_smearing : bool, optional
            Default ``True``: each channel contributes the mean of its level-0
            box, the ``|dt|+1`` samples between its upper- and lower-edge
            arrival times. That is a matched filter for intra-channel
            dispersion smearing (best for single-pulse searches), and also a
            per-channel low-pass filter of the *noise*: the output noise is
            coloured (correlated in time, suppressed toward Nyquist), and a
            single sigma cannot whiten its power spectrum. ``False`` takes the
            channel's upper-edge sample only: white input gives white output
            with variance ``nchans``, identical in distribution to DDMT, as
            periodicity / power-spectrum searches need.
        mode : {'valid', 'full', 'roll'}, optional
            ``'valid'`` (default): ``nsamps`` outputs per block, streaming
            history kept across calls (bit-exact with one long call).
            ``'full'``: ``nsamps + dt_max`` outputs. ``'roll'``: circular.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1); GPU backends
            ignore it.
        nbeams : int, optional
            Independent beams packed as ``(nbeams, nchans, nsamps)``.
        fuse_levels : int or None, optional
            Performance parameter (most users keep the default): ``execute``
            fuses level-0 initialisation with the first ``fuse_levels`` tree
            merges (cache-resident channel groups on the CPU, walked in time
            tiles in ``mode='valid'``; shared-memory tiles on a GPU). 0 =
            original level-by-level path; ``None``
            (default) picks the depth from the plan (and ``nthreads`` on the
            CPU). Packed paths (on the GPU direct levels while their integer
            sums stay below 2^24 units), integer-valued input, explicit fusion
            depths and the CPU tree are bit-identical. On a GPU in
            ``mode='valid'`` with float or packed input and many delays per
            channel the default computes the lowest and highest levels
            directly, equal to the tree within float rounding (exactly for
            integer-valued input, and for packed input while its integer sums
            stay below 2^24 units) and not bit-identical across chunks.
        int_tree : bool, optional
            Performance parameter: packed input stores tree levels as
            uint8/uint16 where the exact bound allows (default True). Set
            False to inspect every level of a packed stepper run.
        chunk_nsamps : int or None, optional
            Memory parameter (``mode='valid'`` only): ``execute`` runs each
            block in chunks of this many samples, so the tree state is two
            levels of ``rows x chunk`` instead of ``rows x nsamps`` (tens of
            GB at high DM for a block of a few hundred MB). Packed paths (on
            the GPU direct levels while their integer sums stay below 2^24
            units), integer-valued input, explicit fusion depths and the CPU
            tree are bit-identical for any chunk. Automatic GPU direct levels
            on other input agree within float rounding and are not
            bit-identical across chunks.
            Each chunk costs a little cross-block
            history traffic. ``None`` (default) picks the longest power of
            two >= 2048 whose state fits 2 GiB, capped at ``nsamps`` (GPU:
            the longest power of two >= 512 whose state fits a fixed 96 MiB
            cache target, the L40S's L2, when one does; see :attr:`chunk_nsamps`); other values are
            rounded up to a multiple of 64. The stepper needs ``chunk_nsamps >= nsamps``.
        max_memory_bytes : int, optional
            Keyword-only. Budget for everything the instance allocates
            (:attr:`memory_usage`; default 10 GiB). A fast streaming path
            that fits is taken (close to the fastest); a valid-mode plan
            whose tree history does not fit (e.g. 6656 channels at 64 us to
            DM 2000) runs the skewed-window path with the longest automatic
            chunk that fits.
            Raises :class:`MemoryBudgetError` when nothing fits.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``). See
            :func:`available_backends` for the backends in this build; any
            other raises ``ValueError``.
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        dt_grid, dt_arr, dm_grid, dm_arr : array_like, optional
            Keyword-only custom trial grid. Provide exactly one of these.

        NumPy (host) arrays work on every backend; a GPU backend copies the
        input to the device and the result back, and blocks until it is on
        the host. On a GPU backend :meth:`execute`, :meth:`reset` and the
        history methods also take device arrays (PyTorch, CuPy, Numba, or
        any other ``__dlpack__`` or ``__cuda_array_interface__`` array on
        this instance's device) without a copy: the call is asynchronous on
        ``stream`` and the result is a device array of the input's library.
        Packed paths (on the GPU direct levels while their integer sums stay
        below 2^24 units), integer-valued input, explicit fusion depths and
        the CPU tree are bit-identical. Automatic GPU direct levels on other
        input agree within float rounding.

        Working memory is allocated by the constructor (see
        :attr:`memory_usage` and :meth:`estimate_memory`). ``execute``
        allocates its output array (nothing when ``out=`` is given); on a GPU
        the first call with host arrays also allocates device copies of the
        input block and output plane, kept for later calls.

        Transform and stepper methods release the GIL during C++/GPU
        execution; a single instance holds mutable streaming state and
        workspace buffers and is not safe for concurrent calls from multiple
        threads.

        See also
        --------
        FDMTPlan, FDMTFFT, compute_fdmt, available_backends
        )doc");
    fdmt_cls
        .def(py::init([](float f_min, float f_max, SizeType nchans,
                         SizeType nsamps, float tsamp, IndexType dt_max,
                         IndexType dt_min, SizeType dt_step,
                         bool use_box_smearing, std::string_view mode,
                         int nthreads, SizeType nbeams,
                         std::optional<SizeType> fuse_levels, bool int_tree,
                         std::string_view backend, int device,
                         std::optional<SizeType> chunk_nsamps,
                         SizeType max_memory_bytes) {
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                             dt_min, dt_step, use_box_smearing, mode,
                             make_exec(backend, nthreads, device), nbeams,
                             fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                             chunk_nsamps.value_or(0), max_memory_bytes);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
             "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1,
             "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
             "nbeams"_a = 1, "fuse_levels"_a = py::none(), "int_tree"_a = true,
             py::kw_only(), "backend"_a = "cpu", "device"_a = 0,
             "chunk_nsamps"_a     = py::none(),
             "max_memory_bytes"_a = kFDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans,
                        SizeType nsamps, float tsamp, const py::object& dt_grid,
                        const py::object& dt_arr, const py::object& dm_grid,
                        const py::object& dm_arr, bool use_box_smearing,
                        std::string_view mode, int nthreads, SizeType nbeams,
                        std::optional<SizeType> fuse_levels, bool int_tree,
                        std::string_view backend, int device,
                        std::optional<SizeType> chunk_nsamps,
                        SizeType max_memory_bytes) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto fuse  = fuse_levels.value_or(kFDMTAutoFuse);
                const auto exec  = make_exec(backend, nthreads, device);
                const auto chunk = chunk_nsamps.value_or(0);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    // Pure C++ from here: other Python threads run meanwhile.
                    const py::gil_scoped_release release;
                    return FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                                use_box_smearing, mode, exec, nbeams, fuse,
                                int_tree, chunk, max_memory_bytes);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return FDMT(f_min, f_max, nchans, nsamps, tsamp, dm_grid_v,
                            use_box_smearing, mode, exec, nbeams, fuse,
                            int_tree, chunk, max_memory_bytes);
            }),
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("fuse_levels") = py::none(), py::arg("int_tree") = true,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("chunk_nsamps")     = py::none(),
            py::arg("max_memory_bytes") = kFDMTDefaultMaxMemory)
        .def(py::init([](const FDMTPlan& plan, bool use_box_smearing,
                         int nthreads, SizeType nbeams,
                         std::optional<SizeType> fuse_levels, bool int_tree,
                         std::string_view backend, int device,
                         std::optional<SizeType> chunk_nsamps,
                         SizeType max_memory_bytes) {
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return FDMT(plan, use_box_smearing,
                             make_exec(backend, nthreads, device), nbeams,
                             fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                             chunk_nsamps.value_or(0), max_memory_bytes);
             }),
             "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
             "nthreads"_a = 1, "nbeams"_a = 1, "fuse_levels"_a = py::none(),
             "int_tree"_a = true, "backend"_a = "cpu", "device"_a = 0,
             "chunk_nsamps"_a     = py::none(),
             "max_memory_bytes"_a = kFDMTDefaultMaxMemory,
             "Build from a prepared :class:`FDMTPlan` (its mode and, for "
             "``subband_depth > 0``, its staggered subbands, which the "
             "stepper's ``num_subbands``/``view_subband`` then include).")
        .def_static(
            "estimate_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, IndexType dt_max, IndexType dt_min,
               SizeType dt_step, bool use_box_smearing, std::string_view mode,
               int nthreads, SizeType nbeams,
               std::optional<SizeType> fuse_levels, bool int_tree,
               std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps,
               SizeType max_memory_bytes) {
                // Pure C++ from here: other Python threads run meanwhile.
                const py::gil_scoped_release release;
                return FDMT::estimate_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                    dt_step, use_box_smearing, mode,
                    make_exec(backend, nthreads, device), nbeams,
                    fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                    chunk_nsamps.value_or(0), max_memory_bytes);
            },
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a, "dt_max"_a,
            "dt_min"_a = 0, "dt_step"_a = 1, "use_box_smearing"_a = true,
            "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1,
            "fuse_levels"_a = py::none(), "int_tree"_a = true, py::kw_only(),
            "backend"_a = "cpu", "device"_a = 0, "chunk_nsamps"_a = py::none(),
            "max_memory_bytes"_a = kFDMTDefaultMaxMemory,
            R"doc(
            Memory an ``FDMT`` built with the same arguments would allocate,
            and its chunk, without allocating it (:class:`FDMTMemoryEstimate`).

            Exact: the constructor's decisions and tables are computed and
            every working buffer is sized, not allocated. Raises as the
            constructor would when nothing fits ``max_memory_bytes``. GPU
            backends read the device's limits (no device memory is allocated;
            the CUDA context is not counted). One overload per constructor,
            with the same arguments.
            )doc")
        .def_static(
            "estimate_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, const py::object& dt_grid, const py::object& dt_arr,
               const py::object& dm_grid, const py::object& dm_arr,
               bool use_box_smearing, std::string_view mode, int nthreads,
               SizeType nbeams, std::optional<SizeType> fuse_levels,
               bool int_tree, std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps,
               SizeType max_memory_bytes) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto fuse  = fuse_levels.value_or(kFDMTAutoFuse);
                const auto exec  = make_exec(backend, nthreads, device);
                const auto chunk = chunk_nsamps.value_or(0);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    // Pure C++ from here: other Python threads run meanwhile.
                    const py::gil_scoped_release release;
                    return FDMT::estimate_memory(
                        f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                        use_box_smearing, mode, exec, nbeams, fuse, int_tree,
                        chunk, max_memory_bytes);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return FDMT::estimate_memory(f_min, f_max, nchans, nsamps,
                                             tsamp, dm_grid_v, use_box_smearing,
                                             mode, exec, nbeams, fuse, int_tree,
                                             chunk, max_memory_bytes);
            },
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("fuse_levels") = py::none(), py::arg("int_tree") = true,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("chunk_nsamps")     = py::none(),
            py::arg("max_memory_bytes") = kFDMTDefaultMaxMemory)
        .def_static(
            "estimate_memory",
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::optional<SizeType> fuse_levels,
               bool int_tree, std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps,
               SizeType max_memory_bytes) {
                // Pure C++ from here: other Python threads run meanwhile.
                const py::gil_scoped_release release;
                return FDMT::estimate_memory(
                    plan, use_box_smearing,
                    make_exec(backend, nthreads, device), nbeams,
                    fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                    chunk_nsamps.value_or(0), max_memory_bytes);
            },
            "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
            "nthreads"_a = 1, "nbeams"_a = 1, "fuse_levels"_a = py::none(),
            "int_tree"_a = true, "backend"_a = "cpu", "device"_a = 0,
            "chunk_nsamps"_a     = py::none(),
            "max_memory_bytes"_a = kFDMTDefaultMaxMemory)
        .def_static(
            "estimate_minimum_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, IndexType dt_max, IndexType dt_min,
               SizeType dt_step, bool use_box_smearing, std::string_view mode,
               int nthreads, SizeType nbeams,
               std::optional<SizeType> fuse_levels, bool int_tree,
               std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps) {
                const py::gil_scoped_release release;
                return FDMT::estimate_minimum_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                    dt_step, use_box_smearing, mode,
                    make_exec(backend, nthreads, device), nbeams,
                    fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                    chunk_nsamps.value_or(0));
            },
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a, "dt_max"_a,
            "dt_min"_a = 0, "dt_step"_a = 1, "use_box_smearing"_a = true,
            "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1,
            "fuse_levels"_a = py::none(), "int_tree"_a = true, py::kw_only(),
            "backend"_a = "cpu", "device"_a = 0, "chunk_nsamps"_a = py::none(),
            R"doc(
            Smallest ``max_memory_bytes`` an ``FDMT`` instance can be built
            with (:attr:`FDMTMemoryEstimate.max_memory_bytes`; one byte less
            raises :class:`MemoryBudgetError`), and that configuration's exact
            memory estimate.
            )doc")
        .def_static(
            "estimate_minimum_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, const py::object& dt_grid, const py::object& dt_arr,
               const py::object& dm_grid, const py::object& dm_arr,
               bool use_box_smearing, std::string_view mode, int nthreads,
               SizeType nbeams, std::optional<SizeType> fuse_levels,
               bool int_tree, std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto fuse  = fuse_levels.value_or(kFDMTAutoFuse);
                const auto exec  = make_exec(backend, nthreads, device);
                const auto chunk = chunk_nsamps.value_or(0);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    const py::gil_scoped_release release;
                    return FDMT::estimate_minimum_memory(
                        f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                        use_box_smearing, mode, exec, nbeams, fuse, int_tree,
                        chunk);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return FDMT::estimate_minimum_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dm_grid_v,
                    use_box_smearing, mode, exec, nbeams, fuse, int_tree,
                    chunk);
            },
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("fuse_levels") = py::none(), py::arg("int_tree") = true,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("chunk_nsamps") = py::none())
        .def_static(
            "estimate_minimum_memory",
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::optional<SizeType> fuse_levels,
               bool int_tree, std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps) {
                const py::gil_scoped_release release;
                return FDMT::estimate_minimum_memory(
                    plan, use_box_smearing,
                    make_exec(backend, nthreads, device), nbeams,
                    fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                    chunk_nsamps.value_or(0));
            },
            "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
            "nthreads"_a = 1, "nbeams"_a = 1, "fuse_levels"_a = py::none(),
            "int_tree"_a = true, "backend"_a = "cpu", "device"_a = 0,
            "chunk_nsamps"_a = py::none())
        .def_property_readonly(
            "plan", &FDMT::get_plan,
            "Get the FDMTPlan object containing transform details.")
        .def_property_readonly(
            "startup_samples",
            [](const FDMT& fdmt) {
                return fdmt.get_plan().get_startup_samples();
            },
            "Leading outputs after construction or reset_history() whose "
            "input history is incomplete (zero-filled partial sums). Blocks "
            "keep nsamps outputs, so these are written: discard or mask "
            "them. Later blocks have complete support.")
        .def_property_readonly(
            "backend",
            [](const FDMT& fdmt) {
                return std::string(to_string(fdmt.backend()));
            },
            "Backend this instance runs on ('cpu', 'cuda', ...).")
        .def_property_readonly("nthreads", &FDMT::nthreads,
                               "OpenMP threads on the CPU; 1 on a GPU backend.")
        .def_property_readonly("device", &FDMT::device,
                               "Device ordinal (GPU backend); -1 on the CPU.")
        .def_property_readonly(
            "fuse_levels", &FDMT::get_fuse_levels,
            "Fusion depth execute() uses (0 = unfused); resolves the "
            "automatic default for this plan and backend.")
        .def_property_readonly("int_tree", &FDMT::get_int_tree,
                               "Whether packed input uses the integer tree.")
        .def_property_readonly(
            "chunk_nsamps", &FDMT::get_chunk_nsamps,
            "Chunk length execute() runs each block in (= nsamps: whole "
            "blocks); resolves the automatic default for this plan.")
        .def_property_readonly(
            "memory_usage", &FDMT::get_memory_usage,
            "FDMTMemoryUsage: bytes held (host memory on the CPU backend, "
            "device memory on a GPU, including the staging of host-memory "
            "calls once made).")
        .def_property_readonly(
            "max_memory_bytes", &FDMT::get_max_memory_bytes,
            "Memory budget this instance was constructed with (0 = unlimited).")
        .def_property_readonly(
            "selected_path", &FDMT::selected_path,
            "Transform path chosen for this instance ('tree', 'fused 0-F', "
            "'direct levels ...', or 'skewed ...').")
        .def_property_readonly(
            "direct_levels", &FDMT::direct_levels,
            "Number of lowest tree levels computed directly from level-0 sums "
            "(0 on the plain or fused tree path).")
        .def("summary", &FDMT::summary,
             "Human-readable summary: plan, engine configuration and memory.")
        .def_property_readonly(
            "nbeams", &FDMT::get_nbeams,
            "Number of beams this instance processes together (see the "
            "nbeams constructor argument). Supports 2D arrays (nchans, nsamps) "
            "when nbeams=1, and 3D arrays (nbeams, nchans, nsamps) when "
            "nbeams>=1.")
        .def_property_readonly("dt_grid_final",
                               [](FDMT& fdmt) {
                                   return as_pyarray(
                                       fdmt.get_plan().get_dt_grid_final());
                               })
        .def_property_readonly("dm_grid_final",
                               [](FDMT& fdmt) {
                                   return as_pyarray(
                                       fdmt.get_plan().get_dm_grid_final());
                               })
        .def("get_dt_grid_final",
             [](FDMT& fdmt) {
                 return as_pyarray(fdmt.get_plan().get_dt_grid_final());
             })
        .def("get_dm_grid_final",
             [](FDMT& fdmt) {
                 return as_pyarray(fdmt.get_plan().get_dm_grid_final());
             })
        .def("get_effective_variance", &FDMT::get_effective_variance,
             py::arg("dm_idx"), py::arg("boxcar_width") = 1,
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
        .def("get_effective_sigma", &FDMT::get_effective_sigma,
             py::arg("dm_idx"), py::arg("boxcar_width") = 1,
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
            [](const FDMT& fdmt, SizeType boxcar_width) {
                return as_pyarray(
                    fdmt.get_effective_variance_grid(boxcar_width));
            },
            py::arg("boxcar_width") = 1,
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
            [](const FDMT& fdmt, SizeType boxcar_width) {
                return as_pyarray(fdmt.get_effective_sigma_grid(boxcar_width));
            },
            py::arg("boxcar_width") = 1,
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
            [](const FDMT& fdmt, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(fdmt.get_subband_variance_grid(level, subband,
                                                                 boxcar_width));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            "Noise variance of every row of stepper subband ``subband`` at "
            "merge ``level``, with this engine's box smearing "
            "(:meth:`FDMTPlan.get_subband_variance_grid`).")
        .def(
            "get_subband_sigma_grid",
            [](const FDMT& fdmt, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(
                    fdmt.get_subband_sigma_grid(level, subband, boxcar_width));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            "Square root of :meth:`get_subband_variance_grid`: divide a "
            "subband view's rows by it for S/N.")
        // execute takes 2d or 3d array as input, and returns 2d or 3d array as
        // output
        .def(
            "execute",
            [](FDMT& fdmt, const py::array& waterfall_obj, SizeType nbits,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute");
                const auto packed = require_contiguous_array<uint8_t>(
                    waterfall_obj, "FDMT.execute", "uint8");
                check_packed_waterfall(fdmt, "FDMT.execute", packed, nbits);
                const std::span<const uint8_t> in_span(packed.data(),
                                                       packed.size());
                return fdmt_execute_to_array(
                    fdmt, "FDMT", packed.ndim() == 3,
                    static_cast<SizeType>(packed.size()),
                    fdmt.get_nbeams() * fdmt.get_plan().get_nchans() *
                        (((fdmt.get_plan().get_nsamps() * nbits) + 7) / 8),
                    in_span.data(), in_span.size_bytes(), out,
                    [&](std::span<float> dmt) {
                        if (state != nullptr) {
                            fdmt.execute(in_span, nbits, dmt, *state);
                        } else {
                            fdmt.execute(in_span, nbits, dmt);
                        }
                    });
            },
            py::arg("waterfall_packed").noconvert(), py::kw_only(),
            py::arg("nbits"), py::arg("out") = py::none(),
            py::arg("state") = py::none(),
            "Run the FDMT transform on packed low-bit integer input "
            "(``waterfall_packed``, ``nbits=...``); see below.")
        .def(
            "execute",
            [](FDMT& fdmt, const py::array& waterfall_obj,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute");
                const auto waterfall = require_float_waterfall(
                    fdmt, "FDMT.execute", waterfall_obj);
                const std::span<const float> in_span(waterfall.data(),
                                                     waterfall.size());
                return fdmt_execute_to_array(
                    fdmt, "FDMT", waterfall.ndim() == 3,
                    static_cast<SizeType>(waterfall.size()),
                    fdmt.get_nbeams() * fdmt.get_plan().get_nchans() *
                        fdmt.get_plan().get_nsamps(),
                    in_span.data(), in_span.size_bytes(), out,
                    [&](std::span<float> dmt) {
                        if (state != nullptr) {
                            fdmt.execute(in_span, dmt, *state);
                        } else {
                            fdmt.execute(in_span, dmt);
                        }
                    });
            },
            py::arg("waterfall").noconvert(), py::kw_only(),
            py::arg("out") = py::none(), py::arg("state") = py::none(),
            R"doc(
            Run the FDMT transform on float or packed low-bit input, in host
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
            [](FDMT& fdmt, const DeviceArray& waterfall_packed, SizeType nbits,
               const py::object& out, const py::object& stream,
               const py::object& state_obj) {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute");
                return fdmt_execute_device(fdmt, "FDMT.execute",
                                           waterfall_packed, nbits, out, stream,
                                           std::nullopt, state);
            },
            py::arg("waterfall_packed"), py::kw_only(), py::arg("nbits"),
            py::arg("out") = py::none(), py::arg("stream") = py::none(),
            py::arg("state") = py::none(),
            "Packed overload of the device-memory execute() below.")
        .def(
            "execute",
            [](FDMT& fdmt, const DeviceArray& waterfall, const py::object& out,
               const py::object& stream, const py::object& state_obj) {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute");
                return fdmt_execute_device(fdmt, "FDMT.execute", waterfall,
                                           std::nullopt, out, stream,
                                           std::nullopt, state);
            },
            py::arg("waterfall"), py::kw_only(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(), py::arg("state") = py::none(),
            "Run the FDMT transform on device memory (GPU backends), without "
            "copies; see above.")
        .def(
            "execute_batch",
            [](FDMT& fdmt, const py::array& waterfalls,
               const py::sequence& states, std::optional<SizeType> nbits,
               const std::optional<py::array>& out) -> py::object {
                return fdmt_execute_batch_host(fdmt, "FDMT", waterfalls, states,
                                               nbits, out);
            },
            py::arg("waterfalls").noconvert(), py::arg("states"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            "Run FDMT on a batch of waterfalls using external BeamState "
            "objects.")
        .def(
            "execute_batch",
            [](FDMT& fdmt, const DeviceArray& waterfalls,
               const py::sequence& states, std::optional<SizeType> nbits,
               const py::object& out, const py::object& stream) {
                return fdmt_execute_batch_device(fdmt, "FDMT.execute_batch",
                                                 waterfalls, states, nbits, out,
                                                 stream);
            },
            py::arg("waterfalls"), py::arg("states"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(),
            "Device-memory execute_batch() for FDMT.")
        .def(
            "execute_tail",
            [](FDMT& fdmt, const py::array& waterfall, SizeType n_tail,
               const std::optional<SizeType> nbits,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute_tail");
                return fdmt_execute_tail_host(fdmt, "FDMT", waterfall, n_tail,
                                              nbits, out, state);
            },
            py::arg("waterfall").noconvert(), py::arg("n_tail"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("state") = py::none(),
            R"doc(
            The stream's last, short block (mode ``"valid"``): a whole block
            (as :meth:`execute`; packed with ``nbits=``) whose first
            ``n_tail`` samples per channel are data and the rest padding
            (e.g. zeros).
            )doc")
        .def(
            "execute_tail",
            [](FDMT& fdmt, const DeviceArray& waterfall, SizeType n_tail,
               const std::optional<SizeType> nbits, const py::object& out,
               const py::object& stream, const py::object& state_obj) {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMT.execute_tail");
                return fdmt_execute_device(fdmt, "FDMT.execute_tail", waterfall,
                                           nbits, out, stream, n_tail, state);
            },
            py::arg("waterfall"), py::arg("n_tail"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(), py::arg("state") = py::none(),
            "Device-memory overload of :meth:`execute_tail` (GPU backends).")
        .def(
            "reset",
            [](const py::object& self, const py::array& waterfall_obj,
               SizeType nbits, const std::optional<py::array>& dmt_opt) {
                auto& fdmt                  = self.cast<FDMT&>();
                const auto waterfall_packed = require_contiguous_array<uint8_t>(
                    waterfall_obj, "FDMT.reset", "uint8");
                check_packed_waterfall(fdmt, "FDMT.reset", waterfall_packed,
                                       nbits);
                auto dmt = stepper_dmt_buffer(fdmt, "FDMT.reset", dmt_opt);
                const std::span<const uint8_t> in_span(waterfall_packed.data(),
                                                       waterfall_packed.size());
                const std::span<float> dmt_span(dmt.mutable_data(), dmt.size());
                check_disjoint_bytes(in_span.data(), in_span.size_bytes(),
                                     dmt_span.data(), dmt_span.size_bytes(),
                                     "FDMT.reset");
                {
                    const py::gil_scoped_release release;
                    fdmt.reset(in_span, nbits, dmt_span);
                }
                // Kept alive for finalize() only once reset() has
                // succeeded: a rejected reset() leaves the running
                // block's buffers in place.
                self.attr("_waterfall_buffer") = waterfall_packed;
                self.attr("_dmt_buffer")       = dmt;
            },
            py::arg("waterfall_packed").noconvert(), py::kw_only(),
            py::arg("nbits"), py::arg("dmt").noconvert() = py::none(),
            "Reset and initialize the stepper with a packed low-bit waterfall "
            "(see execute(waterfall_packed, nbits=...)) and optional dmt "
            "buffer "
            "of at least nbeams * plan.dmt_size floats.")
        .def(
            "reset",
            [](const py::object& self, const py::array& waterfall_obj,
               const std::optional<py::array>& dmt_opt) {
                auto& fdmt = self.cast<FDMT&>();
                const auto waterfall =
                    require_float_waterfall(fdmt, "FDMT.reset", waterfall_obj);
                auto dmt = stepper_dmt_buffer(fdmt, "FDMT.reset", dmt_opt);
                const std::span<const float> in_span(waterfall.data(),
                                                     waterfall.size());
                const std::span<float> dmt_span(dmt.mutable_data(), dmt.size());
                check_disjoint_bytes(in_span.data(), in_span.size_bytes(),
                                     dmt_span.data(), dmt_span.size_bytes(),
                                     "FDMT.reset");
                {
                    const py::gil_scoped_release release;
                    fdmt.reset(in_span, dmt_span);
                }
                // Kept alive for finalize() only once reset() has
                // succeeded: a rejected reset() leaves the running
                // block's buffers in place.
                self.attr("_waterfall_buffer") = waterfall;
                self.attr("_dmt_buffer")       = dmt;
            },
            py::arg("waterfall").noconvert(), py::kw_only(),
            py::arg("dmt").noconvert() = py::none(),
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
            [](const py::object& self, const DeviceArray& waterfall_packed,
               SizeType nbits, const py::object& dmt,
               const py::object& stream) {
                fdmt_reset_device<FDMT>(self, "FDMT.reset", waterfall_packed,
                                        nbits, dmt, stream);
            },
            py::arg("waterfall_packed"), py::kw_only(), py::arg("nbits"),
            py::arg("dmt") = py::none(), py::arg("stream") = py::none())
        .def(
            "reset",
            [](const py::object& self, const DeviceArray& waterfall,
               const py::object& dmt, const py::object& stream) {
                fdmt_reset_device<FDMT>(self, "FDMT.reset", waterfall,
                                        std::nullopt, dmt, stream);
            },
            py::arg("waterfall"), py::kw_only(), py::arg("dmt") = py::none(),
            py::arg("stream") = py::none())
        .def(
            "advance",
            [](FDMT& fdmt, SizeType levels, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                fdmt.advance(levels, s);
            },
            py::arg("levels") = 1, py::kw_only(),
            py::arg("stream") = py::none(),
            "Advance execution by a given number of levels (``stream``: GPU "
            "stream, default the one given to reset()).")
        .def(
            "advance_until_remaining",
            [](FDMT& fdmt, SizeType remaining, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                fdmt.advance_until_remaining(remaining, s);
            },
            py::arg("remaining_levels"), py::kw_only(),
            py::arg("stream") = py::none(),
            "Advance execution until N levels remain before root.")
        .def("view_level_data",
             [](const py::object& self) {
                 auto& fdmt = self.cast<FDMT&>();
                 std::span<const float> span;
                 {
                     const py::gil_scoped_release release;
                     span = fdmt.view_level_data();
                 }
                 return stepper_view_array(
                     self, fdmt, span, {static_cast<py::ssize_t>(span.size())});
             })
        .def(
            "view_subband_data",
            [](const py::object& self, SizeType subband_idx) {
                auto& fdmt = self.cast<FDMT&>();
                algorithms::FDMTSubbandView sub_view;
                {
                    const py::gil_scoped_release release;
                    sub_view = fdmt.view_subband(subband_idx);
                }
                return stepper_view_array(
                    self, fdmt, sub_view.data,
                    {static_cast<py::ssize_t>(sub_view.ndt),
                     static_cast<py::ssize_t>(sub_view.nsamps)});
            },
            py::arg("subband_idx"))
        .def(
            "view_subband",
            [](const py::object& self, SizeType subband_idx) {
                return stepper_view_subband(self, self.cast<FDMT&>(),
                                            subband_idx);
            },
            py::arg("subband_idx"))
        .def(
            "finalize",
            [](const py::object& self, const py::object& stream) -> py::object {
                auto& fdmt   = self.cast<FDMT&>();
                const auto s = stepper_stream(stream);
                {
                    const py::gil_scoped_release release;
                    fdmt.finalize(s);
                }
                const py::object buffer = self.attr("_dmt_buffer");
                if (!py::isinstance<py::array>(buffer)) {
                    return fdmt_device_result(fdmt, buffer);
                }
                return fdmt_finalize_host(fdmt, buffer);
            },
            py::kw_only(), py::arg("stream") = py::none(),
            "Advance to the root and return the transform, (n_delays, "
            "n_times) or (nbeams, n_delays, n_times), as a view into the dmt "
            "buffer given to reset() (a device array after a device "
            "reset()).")
        .def_property_readonly("current_level", &FDMT::current_level)
        .def_property_readonly("total_levels", &FDMT::total_levels)
        .def_property_readonly("remaining_levels", &FDMT::remaining_levels)
        .def_property_readonly("num_subbands", &FDMT::num_subbands)
        .def_property_readonly("is_finished", &FDMT::is_finished)
        .def(
            "reset_history", [](FDMT& fdmt) { fdmt.reset_history(); },
            py::call_guard<py::gil_scoped_release>(),
            "Reset the internal history buffers for valid-mode streaming.")
        .def("history_state_size", &FDMT::history_state_size,
             R"doc(
             Size (in float32 elements) of this instance's streaming history state.
             Zero for "full" or "roll" modes. On the CPU skewed-window path the
             size follows the input seen so far: smaller while only packed
             (8- or 16-bit) blocks have arrived, the float size after a float
             block. save_history() always returns the current size.
             )doc")
        .def(
            "save_history",
            [](const FDMT& fdmt) -> py::object {
                const auto sz = fdmt.history_state_size();
                py::array_t<float, py::array::c_style> hist(
                    static_cast<py::ssize_t>(sz));
                const std::span<float> out(hist.mutable_data(), hist.size());
                {
                    const py::gil_scoped_release release;
                    fdmt.save_history(out);
                }
                return hist;
            },
            R"doc(
        Save the internal streaming history state into a 1D float32 NumPy array.
        Enables time-multiplexing multiple beams or sub-streams on a single FDMT instance.
        Off the skewed-window path the layout is the same on every backend:
        a 16-word header (magic, version, layout hash, stream position), then
        the level-0 input history and the tree history.
        )doc")
        .def(
            "load_history",
            [](FDMT& fdmt, const py::array& hist_obj) {
                const auto hist = require_contiguous_array<float>(
                    hist_obj, "FDMT.load_history", "float32");
                // The size is checked by the engine (a CPU skewed-window
                // engine accepts a packed or a float ring layout).
                const std::span<const float> in(hist.data(), hist.size());
                const py::gil_scoped_release release;
                fdmt.load_history(in);
            },
            py::arg("history").noconvert(),
            R"doc(
        Restore previously saved streaming history state from a 1D float32 NumPy array.
        Raises ValueError when the header shows a different configuration (DM
        grid or tree, nbeams, use_box_smearing), the skewed-window path, or no
        header (a zeroed array is not a history: use reset_history()).
        )doc")
        .def(
            "save_history",
            [](const FDMT& fdmt, const DeviceArray& out,
               const py::object& stream) {
                return save_history_device<float>(fdmt, "FDMT.save_history",
                                                  out, stream);
            },
            py::arg("out"), py::kw_only(), py::arg("stream") = py::none(),
            "Save the streaming history into ``out``, a float32 device array "
            "of history_state_size() elements (GPU backends; asynchronous on "
            "``stream``). Returns ``out``.")
        .def(
            "load_history",
            [](FDMT& fdmt, const DeviceArray& history,
               const py::object& stream) {
                load_history_device<float>(fdmt, "FDMT.load_history", history,
                                           stream);
            },
            py::arg("history"), py::kw_only(), py::arg("stream") = py::none(),
            "Restore the streaming history from a float32 device array (GPU "
            "backends; asynchronous on ``stream``).");
    bind_beam_state_factory<FDMT>(fdmt_cls);

    py::class_<FDMTFFT> fdmt_fft_cls(mod, "FDMTFFT", py::dynamic_attr(),
                                     R"doc(
        FFT-domain FDMT.

        Same interface as :class:`FDMT`, but delay shifts are applied
        with FFTs (overlap-save in ``mode='valid'``, zero-padded linear
        convolution in ``mode='full'``, cyclic in ``mode='roll'``).

        Parameters
        ----------
        f_min, f_max : float
            Band edges in MHz.
        nchans, nsamps : int
            Channels and samples per block.
        tsamp : float
            Sampling interval in seconds.
        dt_max : int
            Maximum delay trial in samples (regular grid constructor).
        dt_min, dt_step : int, optional
            Delay-grid range and stride.
        use_box_smearing : bool, optional
            Default ``True``: each channel contributes the mean of its level-0
            box, the ``|dt|+1`` samples between its upper- and lower-edge
            arrival times. That is a matched filter for intra-channel
            dispersion smearing (best for single-pulse searches), and also a
            per-channel low-pass filter of the *noise*: the output noise is
            coloured (correlated in time, suppressed toward Nyquist), and a
            single sigma cannot whiten its power spectrum. ``False`` takes the
            channel's upper-edge sample only: white input gives white output
            with variance ``nchans``, identical in distribution to DDMT, as
            periodicity / power-spectrum searches need. Level 0 is the same as
            :class:`FDMT`'s.
        mode : {'valid', 'full', 'roll'}, optional
            Output time alignment, as for :class:`FDMT`. After a cold start
            the first :attr:`startup_samples` outputs are incomplete.
        nthreads : int, optional
            OpenMP / FFTW threads on the CPU backend; GPU backends ignore
            it.
        nbeams : int, optional
            Packed independent beams.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``); see
            :func:`available_backends`.
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        dt_grid, dt_arr, dm_grid, dm_arr : array_like, optional
            Keyword-only custom trial grid.
        fractional_delays : bool, optional
            Keyword-only. True by default, and by the nature of the
            Fourier-domain tree: each merge shifts by a real-valued,
            least-squares delay (band-limited interpolation) instead of the
            rounded integer delay of the time-domain FDMT, which roughly
            halves the per-channel misalignment. In valid mode the output
            then lags the input by 64 samples (:attr:`output_latency`).
            ``False`` rounds the shifts like :class:`FDMT` and exists only for
            equivalence tests against FDMT.
        kill_mask : array_like, optional
            Keyword-only. Per-channel mask of bool or any integer dtype
            (nonzero = keep, 0 = kill; floats raise ``TypeError``); killed
            channels read as zero.
        max_memory_bytes : int, optional
            Keyword-only. Budget for what the constructor allocates
            (``memory_usage.total``; default 10 GiB; ``0`` = unlimited). Over
            it, the overlap-save segments are shortened (each try halves the
            transform length) until the instance fits; raises
            :class:`MemoryBudgetError` (a ``ValueError`` subclass) when nothing
            fits (mode ``'roll'`` cannot be segmented). Under the budget the
            output does not depend on it. The stepper state, the time-major
            unpack buffer and GPU host-call staging are allocated on first use,
            outside the budget.

        On a GPU backend :meth:`execute`, :meth:`reset` and the history
        methods also take device arrays without a copy, as for :class:`FDMT`.

        Transform and stepper methods release the GIL during C++/GPU
        execution; a single instance holds mutable streaming state and
        workspace buffers and is not safe for concurrent calls from multiple
        threads.

        See also
        --------
        FDMT, compute_fdmt_fft
        )doc");
    fdmt_fft_cls
        .def(py::init([](float f_min, float f_max, SizeType nchans,
                         SizeType nsamps, float tsamp, IndexType dt_max,
                         IndexType dt_min, SizeType dt_step,
                         bool use_box_smearing, std::string_view mode,
                         int nthreads, SizeType nbeams,
                         std::string_view backend, int device,
                         bool fractional_delays, const py::object& kill_mask,
                         SizeType max_memory_bytes) {
                 const auto mask = extract_kill_mask(kill_mask);
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return FDMTFFT(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                                dt_min, dt_step, use_box_smearing, mode,
                                make_exec(backend, nthreads, device), nbeams,
                                fractional_delays, mask, max_memory_bytes);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
             "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1,
             "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
             "nbeams"_a = 1, py::kw_only(), "backend"_a = "cpu", "device"_a = 0,
             "fractional_delays"_a = true, "kill_mask"_a = py::none(),
             "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans,
                        SizeType nsamps, float tsamp, const py::object& dt_grid,
                        const py::object& dt_arr, const py::object& dm_grid,
                        const py::object& dm_arr, bool use_box_smearing,
                        std::string_view mode, int nthreads, SizeType nbeams,
                        std::string_view backend, int device,
                        bool fractional_delays, const py::object& kill_mask,
                        SizeType max_memory_bytes) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto exec = make_exec(backend, nthreads, device);
                const auto mask = extract_kill_mask(kill_mask);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    // Pure C++ from here: other Python threads run meanwhile.
                    const py::gil_scoped_release release;
                    return std::make_unique<FDMTFFT>(
                        f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                        use_box_smearing, mode, exec, nbeams, fractional_delays,
                        mask, max_memory_bytes);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return std::make_unique<FDMTFFT>(
                    f_min, f_max, nchans, nsamps, tsamp, dm_grid_v,
                    use_box_smearing, mode, exec, nbeams, fractional_delays,
                    mask, max_memory_bytes);
            }),
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("fractional_delays") = true,
            py::arg("kill_mask")         = py::none(),
            py::arg("max_memory_bytes")  = algorithms::kFDMTDefaultMaxMemory)
        .def(py::init([](const FDMTPlan& plan, bool use_box_smearing,
                         int nthreads, SizeType nbeams,
                         std::string_view backend, int device,
                         bool fractional_delays, const py::object& kill_mask,
                         SizeType max_memory_bytes) {
                 const auto mask = extract_kill_mask(kill_mask);
                 // Pure C++ from here: other Python threads run meanwhile.
                 const py::gil_scoped_release release;
                 return std::make_unique<FDMTFFT>(
                     plan, use_box_smearing,
                     make_exec(backend, nthreads, device), nbeams,
                     fractional_delays, mask, max_memory_bytes);
             }),
             "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
             "nthreads"_a = 1, "nbeams"_a = 1, "backend"_a = "cpu",
             "device"_a = 0, "fractional_delays"_a = true,
             "kill_mask"_a        = py::none(),
             "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory,
             "Build from a prepared :class:`FDMTPlan` (its mode and, for "
             "``subband_depth > 0``, its staggered subbands, which the "
             "stepper's ``num_subbands``/``view_subband`` then include).")
        .def_static(
            "estimate_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, IndexType dt_max, IndexType dt_min,
               SizeType dt_step, bool use_box_smearing, std::string_view mode,
               int nthreads, SizeType nbeams, std::string_view backend,
               int device, bool fractional_delays, const py::object& kill_mask,
               SizeType max_memory_bytes) {
                const auto mask = extract_kill_mask(kill_mask);
                // Pure C++ from here: other Python threads run meanwhile.
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                    dt_step, use_box_smearing, mode,
                    make_exec(backend, nthreads, device), nbeams,
                    fractional_delays, mask, max_memory_bytes);
            },
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a, "dt_max"_a,
            "dt_min"_a = 0, "dt_step"_a = 1, "use_box_smearing"_a = true,
            "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1, py::kw_only(),
            "backend"_a = "cpu", "device"_a = 0, "fractional_delays"_a = true,
            "kill_mask"_a        = py::none(),
            "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory,
            R"doc(
            Memory an ``FDMTFFT`` built with the same arguments would allocate,
            without allocating it (:class:`FDMTMemoryEstimate`;
            ``chunk_nsamps`` is the output samples per overlap-save segment).

            Exact: the constructor's decisions and tables are computed and
            every working buffer is sized, not allocated. GPU backends make
            their cuFFT plans (for the exact work-area sizes) but allocate no
            buffer or work area; the CUDA context is not counted. One overload
            per constructor, with the same arguments; raises
            :class:`MemoryBudgetError` as the constructor would when nothing
            fits ``max_memory_bytes``.
            )doc")
        .def_static(
            "estimate_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, const py::object& dt_grid, const py::object& dt_arr,
               const py::object& dm_grid, const py::object& dm_arr,
               bool use_box_smearing, std::string_view mode, int nthreads,
               SizeType nbeams, std::string_view backend, int device,
               bool fractional_delays, const py::object& kill_mask,
               SizeType max_memory_bytes) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto exec = make_exec(backend, nthreads, device);
                const auto mask = extract_kill_mask(kill_mask);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    // Pure C++ from here: other Python threads run meanwhile.
                    const py::gil_scoped_release release;
                    return FDMTFFT::estimate_memory(
                        f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                        use_box_smearing, mode, exec, nbeams, fractional_delays,
                        mask, max_memory_bytes);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dm_grid_v,
                    use_box_smearing, mode, exec, nbeams, fractional_delays,
                    mask, max_memory_bytes);
            },
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("fractional_delays") = true,
            py::arg("kill_mask")         = py::none(),
            py::arg("max_memory_bytes")  = algorithms::kFDMTDefaultMaxMemory)
        .def_static(
            "estimate_memory",
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::string_view backend, int device,
               bool fractional_delays, const py::object& kill_mask,
               SizeType max_memory_bytes) {
                const auto mask = extract_kill_mask(kill_mask);
                // Pure C++ from here: other Python threads run meanwhile.
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_memory(
                    plan, use_box_smearing,
                    make_exec(backend, nthreads, device), nbeams,
                    fractional_delays, mask, max_memory_bytes);
            },
            "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
            "nthreads"_a = 1, "nbeams"_a = 1, "backend"_a = "cpu",
            "device"_a = 0, "fractional_delays"_a = true,
            "kill_mask"_a        = py::none(),
            "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory)
        .def_static(
            "estimate_minimum_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, IndexType dt_max, IndexType dt_min,
               SizeType dt_step, bool use_box_smearing, std::string_view mode,
               int nthreads, SizeType nbeams, std::string_view backend,
               int device, bool fractional_delays,
               const py::object& kill_mask) {
                const auto mask = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_minimum_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min,
                    dt_step, use_box_smearing, mode,
                    make_exec(backend, nthreads, device), nbeams,
                    fractional_delays, mask);
            },
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a, "dt_max"_a,
            "dt_min"_a = 0, "dt_step"_a = 1, "use_box_smearing"_a = true,
            "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1, py::kw_only(),
            "backend"_a = "cpu", "device"_a = 0, "fractional_delays"_a = true,
            "kill_mask"_a = py::none(),
            R"doc(
            The smallest configuration of these arguments: what
            :meth:`estimate_memory` returns at the smallest
            ``max_memory_bytes`` an ``FDMTFFT`` can be built with (the
            result's ``max_memory_bytes``; one byte less raises
            :class:`MemoryBudgetError`).
            )doc")
        .def_static(
            "estimate_minimum_memory",
            [](float f_min, float f_max, SizeType nchans, SizeType nsamps,
               float tsamp, const py::object& dt_grid, const py::object& dt_arr,
               const py::object& dm_grid, const py::object& dm_arr,
               bool use_box_smearing, std::string_view mode, int nthreads,
               SizeType nbeams, std::string_view backend, int device,
               bool fractional_delays, const py::object& kill_mask) {
                const auto [type, obj] =
                    resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                const auto exec = make_exec(backend, nthreads, device);
                const auto mask = extract_kill_mask(kill_mask);
                if (type == CustomGridType::kDt) {
                    const auto dt_grid_v = extract_dt_grid(obj);
                    const py::gil_scoped_release release;
                    return FDMTFFT::estimate_minimum_memory(
                        f_min, f_max, nchans, nsamps, tsamp, dt_grid_v,
                        use_box_smearing, mode, exec, nbeams, fractional_delays,
                        mask);
                }
                const auto dm_grid_v = extract_dm_grid(obj);
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_minimum_memory(
                    f_min, f_max, nchans, nsamps, tsamp, dm_grid_v,
                    use_box_smearing, mode, exec, nbeams, fractional_delays,
                    mask);
            },
            py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
            py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
            py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
            py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
            py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
            py::arg("nthreads") = 1, py::arg("nbeams") = 1,
            py::arg("backend") = "cpu", py::arg("device") = 0,
            py::arg("fractional_delays") = true,
            py::arg("kill_mask")         = py::none())
        .def_static(
            "estimate_minimum_memory",
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::string_view backend, int device,
               bool fractional_delays, const py::object& kill_mask) {
                const auto mask = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return FDMTFFT::estimate_minimum_memory(
                    plan, use_box_smearing,
                    make_exec(backend, nthreads, device), nbeams,
                    fractional_delays, mask);
            },
            "plan"_a, py::kw_only(), "use_box_smearing"_a = true,
            "nthreads"_a = 1, "nbeams"_a = 1, "backend"_a = "cpu",
            "device"_a = 0, "fractional_delays"_a = true,
            "kill_mask"_a = py::none())
        .def_property_readonly(
            "memory_usage", &FDMTFFT::get_memory_usage,
            "Engine-owned buffers in bytes (:class:`FDMTMemoryUsage`), "
            "excluding the caller's input and DM-time output.")
        .def_property_readonly(
            "max_memory_bytes", &FDMTFFT::get_max_memory_bytes,
            "Memory budget this instance was constructed with (0 = unlimited).")
        .def_property_readonly(
            "chunk_nsamps", &FDMTFFT::get_chunk_nsamps,
            "Output samples per overlap-save segment of execute().")
        .def_property_readonly("selected_path", &FDMTFFT::selected_path,
                               "Transform path chosen for this instance.")
        .def_property_readonly(
            "backend",
            [](const FDMTFFT& fdmt) {
                return std::string(to_string(fdmt.backend()));
            },
            "Backend this instance runs on ('cpu', 'cuda', ...).")
        .def_property_readonly("nthreads", &FDMTFFT::nthreads)
        .def_property_readonly("device", &FDMTFFT::device)
        .def_property_readonly("fractional_delays", &FDMTFFT::fractional_delays,
                               "True if merges use real-valued (least-squares) "
                               "delays (the default; False is the "
                               "FDMT-equivalence test mode).")
        .def_property_readonly(
            "output_latency", &FDMTFFT::get_output_latency,
            "Samples the output lags the input (the fractional-delay "
            "look-ahead in valid mode, else 0).")
        .def_property_readonly(
            "suggested_nsamps", &FDMTFFT::get_suggested_nsamps,
            "Valid mode: block length keeping >= 80% of every transform as "
            "output (else the plan's nsamps).")
        .def("summary", &FDMTFFT::summary,
             "Human-readable summary: plan, engine configuration and memory.")
        .def_property_readonly(
            "startup_samples", &FDMTFFT::get_startup_samples,
            "Leading outputs after construction or reset_history() whose "
            "input history is incomplete (zero-filled), including the "
            "fractional-delay guard and output latency. Discard or mask "
            "them.")
        .def_property_readonly("plan", &FDMTFFT::get_plan)
        .def_property_readonly("nbeams", &FDMTFFT::get_nbeams)
        .def_property_readonly("dt_grid_final",
                               [](FDMTFFT& fdmt) {
                                   return as_pyarray(
                                       fdmt.get_plan().get_dt_grid_final());
                               })
        .def_property_readonly("dm_grid_final",
                               [](FDMTFFT& fdmt) {
                                   return as_pyarray(
                                       fdmt.get_plan().get_dm_grid_final());
                               })
        .def("get_dt_grid_final",
             [](FDMTFFT& fdmt) {
                 return as_pyarray(fdmt.get_plan().get_dt_grid_final());
             })
        .def("get_dm_grid_final",
             [](FDMTFFT& fdmt) {
                 return as_pyarray(fdmt.get_plan().get_dm_grid_final());
             })
        .def("get_effective_variance", &FDMTFFT::get_effective_variance,
             py::arg("dm_idx"), py::arg("boxcar_width") = 1)
        .def("get_effective_sigma", &FDMTFFT::get_effective_sigma,
             py::arg("dm_idx"), py::arg("boxcar_width") = 1)
        .def(
            "get_effective_variance_grid",
            [](const FDMTFFT& fdmt, SizeType boxcar_width) {
                return as_pyarray(
                    fdmt.get_effective_variance_grid(boxcar_width));
            },
            py::arg("boxcar_width") = 1)
        .def(
            "get_effective_sigma_grid",
            [](const FDMTFFT& fdmt, SizeType boxcar_width) {
                return as_pyarray(fdmt.get_effective_sigma_grid(boxcar_width));
            },
            py::arg("boxcar_width") = 1)
        .def(
            "get_subband_variance_grid",
            [](const FDMTFFT& fdmt, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(fdmt.get_subband_variance_grid(level, subband,
                                                                 boxcar_width));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            "Noise variance of every row of stepper subband ``subband`` at "
            "merge ``level``, with this engine's box smearing and kill mask "
            "(:meth:`FDMTPlan.get_subband_variance_grid`).")
        .def(
            "get_subband_sigma_grid",
            [](const FDMTFFT& fdmt, SizeType level, SizeType subband,
               SizeType boxcar_width) {
                return as_pyarray(
                    fdmt.get_subband_sigma_grid(level, subband, boxcar_width));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            "Square root of :meth:`get_subband_variance_grid`: divide a "
            "subband view's rows by it for S/N.")
        .def(
            "execute",
            [](FDMTFFT& fdmt, const py::array& packed_obj, SizeType nbits,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMTFFT.execute");
                const auto packed = require_contiguous_array<uint8_t>(
                    packed_obj, "FDMTFFT.execute", "uint8");
                check_packed_waterfall(fdmt, "FDMTFFT.execute", packed, nbits);
                const std::span<const uint8_t> in_span(packed.data(),
                                                       packed.size());
                return fdmt_execute_to_array(
                    fdmt, "FDMTFFT", packed.ndim() == 3,
                    static_cast<SizeType>(packed.size()),
                    fdmt.get_nbeams() * fdmt.get_plan().get_nchans() *
                        (((fdmt.get_plan().get_nsamps() * nbits) + 7) / 8),
                    in_span.data(), in_span.size_bytes(), out,
                    [&](std::span<float> dmt) {
                        if (state != nullptr) {
                            fdmt.execute(in_span, nbits, dmt, *state);
                        } else {
                            fdmt.execute(in_span, nbits, dmt);
                        }
                    });
            },
            py::arg("waterfall_packed").noconvert(), py::kw_only(),
            py::arg("nbits"), py::arg("out") = py::none(),
            py::arg("state") = py::none(),
            "Run the transform on packed low-bit unsigned input.")
        .def(
            "execute_time_major",
            [](FDMTFFT& fdmt, const py::array& packed_obj, SizeType nbits,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state = extract_optional_beam_state(
                    state_obj, "FDMTFFT.execute_time_major");
                const auto packed = require_contiguous_array<uint8_t>(
                    packed_obj, "FDMTFFT.execute_time_major", "uint8");
                check_input_shape(
                    "FDMTFFT.execute_time_major", "filterbank_packed", packed,
                    fdmt.get_nbeams(), fdmt.get_plan().get_nsamps(),
                    packed_bytes(fdmt.get_plan().get_nchans(), nbits),
                    "nsamps, sample_bytes");
                const std::span<const uint8_t> in_span(packed.data(),
                                                       packed.size());
                return fdmt_execute_to_array(
                    fdmt, "FDMTFFT", packed.ndim() == 3,
                    static_cast<SizeType>(packed.size()),
                    fdmt.get_nbeams() * fdmt.get_plan().get_nsamps() *
                        (((fdmt.get_plan().get_nchans() * nbits) + 7) / 8),
                    in_span.data(), in_span.size_bytes(), out,
                    [&](std::span<float> dmt) {
                        if (state != nullptr) {
                            fdmt.execute_time_major(in_span, nbits, dmt,
                                                    *state);
                        } else {
                            fdmt.execute_time_major(in_span, nbits, dmt);
                        }
                    },
                    "execute_time_major");
            },
            py::arg("filterbank_packed").noconvert(), py::kw_only(),
            py::arg("nbits"), py::arg("out") = py::none(),
            py::arg("state") = py::none(),
            "Run the transform on a time-major packed filterbank.")
        .def(
            "execute_time_major",
            [](FDMTFFT& fdmt, const DeviceArray& filterbank_packed,
               SizeType nbits, const py::object& out, const py::object& stream,
               const py::object& state_obj) {
                BeamState* state = extract_optional_beam_state(
                    state_obj, "FDMTFFT.execute_time_major");
                const DeviceCall call =
                    device_call("FDMTFFT.execute_time_major", fdmt.backend(),
                                fdmt.device(), filterbank_packed, stream);
                const auto input = call.consume<uint8_t>(
                    filterbank_packed.obj, "filterbank_packed", false);
                const auto& dl   = input.tensor();
                const auto& plan = fdmt.get_plan();
                check_input_shape("FDMTFFT.execute_time_major",
                                  "filterbank_packed",
                                  std::span<const int64_t>(
                                      dl.shape, static_cast<SizeType>(dl.ndim)),
                                  fdmt.get_nbeams(), plan.get_nsamps(),
                                  packed_bytes(plan.get_nchans(), nbits),
                                  "nsamps, sample_bytes");
                std::vector<SizeType> shape{plan.get_dmt_ndms(),
                                            plan.get_dmt_nsamps()};
                if (dl.ndim == 3) {
                    shape.insert(shape.begin(), fdmt.get_nbeams());
                }
                auto result = device_output<float>(call, filterbank_packed.obj,
                                                   out, shape);
                check_disjoint_device(input, result.tensor,
                                      "FDMTFFT.execute_time_major");
                {
                    const py::gil_scoped_release release;
                    if (state != nullptr) {
                        fdmt.execute_time_major(call.span<const uint8_t>(input),
                                                nbits,
                                                call.span<float>(result.tensor),
                                                *state, call.native_stream());
                    } else {
                        fdmt.execute_time_major(call.span<const uint8_t>(input),
                                                nbits,
                                                call.span<float>(result.tensor),
                                                call.native_stream());
                    }
                }
                return result.array;
            },
            py::arg("filterbank_packed"), py::kw_only(), py::arg("nbits"),
            py::arg("out") = py::none(), py::arg("stream") = py::none(),
            py::arg("state") = py::none(),
            "Device-memory overload of :meth:`execute_time_major` (GPU "
            "backends).")
        .def(
            "reset",
            [](const py::object& self, const py::array& packed_obj,
               SizeType nbits, const std::optional<py::array>& dmt_opt) {
                auto& fdmt        = self.cast<FDMTFFT&>();
                const auto packed = require_contiguous_array<uint8_t>(
                    packed_obj, "FDMTFFT.reset", "uint8");
                check_packed_waterfall(fdmt, "FDMTFFT.reset", packed, nbits);
                auto dmt = stepper_dmt_buffer(fdmt, "FDMTFFT.reset", dmt_opt);
                const std::span<const uint8_t> in_span(packed.data(),
                                                       packed.size());
                const std::span<float> dmt_span(dmt.mutable_data(), dmt.size());
                check_disjoint_bytes(in_span.data(), in_span.size_bytes(),
                                     dmt_span.data(), dmt_span.size_bytes(),
                                     "FDMTFFT.reset");
                {
                    const py::gil_scoped_release release;
                    fdmt.reset(in_span, nbits, dmt_span);
                }
                // Kept alive for finalize() only once reset() has
                // succeeded: a rejected reset() leaves the running
                // block's buffers in place.
                self.attr("_waterfall_buffer") = packed;
                self.attr("_dmt_buffer")       = dmt;
            },
            py::arg("waterfall_packed").noconvert(), py::kw_only(),
            py::arg("nbits"), py::arg("dmt").noconvert() = py::none(),
            "Initialize the stepper with a packed low-bit waterfall (see the "
            "packed execute()).")
        .def(
            "execute",
            [](FDMTFFT& fdmt, const py::array& waterfall_obj,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMTFFT.execute");
                const auto waterfall = require_float_waterfall(
                    fdmt, "FDMTFFT.execute", waterfall_obj);
                const auto& plan = fdmt.get_plan();
                const auto expected =
                    fdmt.get_nbeams() * plan.get_nchans() * plan.get_nsamps();
                const std::span<const float> in_span(waterfall.data(),
                                                     waterfall.size());
                return fdmt_execute_to_array(
                    fdmt, "FDMTFFT", waterfall.ndim() == 3,
                    static_cast<SizeType>(waterfall.size()), expected,
                    in_span.data(), in_span.size_bytes(), out,
                    [&](std::span<float> dmt) {
                        if (state != nullptr) {
                            fdmt.execute(in_span, dmt, *state);
                        } else {
                            fdmt.execute(in_span, dmt);
                        }
                    });
            },
            py::arg("waterfall").noconvert(), py::kw_only(),
            py::arg("out") = py::none(), py::arg("state") = py::none(),
            "Run the FFT-domain FDMT transform on float32 or packed input.")
        .def(
            "execute",
            [](FDMTFFT& fdmt, const DeviceArray& waterfall_packed,
               SizeType nbits, const py::object& out, const py::object& stream,
               const py::object& state_obj) {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMTFFT.execute");
                return fdmt_execute_device(fdmt, "FDMTFFT.execute",
                                           waterfall_packed, nbits, out, stream,
                                           std::nullopt, state);
            },
            py::arg("waterfall_packed"), py::kw_only(), py::arg("nbits"),
            py::arg("out") = py::none(), py::arg("stream") = py::none(),
            py::arg("state") = py::none(),
            "Packed overload of the device-memory execute() below.")
        .def(
            "execute",
            [](FDMTFFT& fdmt, const DeviceArray& waterfall,
               const py::object& out, const py::object& stream,
               const py::object& state_obj) {
                BeamState* state =
                    extract_optional_beam_state(state_obj, "FDMTFFT.execute");
                return fdmt_execute_device(fdmt, "FDMTFFT.execute", waterfall,
                                           std::nullopt, out, stream,
                                           std::nullopt, state);
            },
            py::arg("waterfall"), py::kw_only(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(), py::arg("state") = py::none(),
            "Run the transform on device memory (GPU backends).")
        .def(
            "execute_batch",
            [](FDMTFFT& fdmt, const py::array& waterfalls,
               const py::sequence& states, std::optional<SizeType> nbits,
               const std::optional<py::array>& out) -> py::object {
                return fdmt_execute_batch_host(fdmt, "FDMTFFT", waterfalls,
                                               states, nbits, out);
            },
            py::arg("waterfalls").noconvert(), py::arg("states"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            "Run FDMTFFT on a batch of waterfalls using external BeamState "
            "objects.")
        .def(
            "execute_batch",
            [](FDMTFFT& fdmt, const DeviceArray& waterfalls,
               const py::sequence& states, std::optional<SizeType> nbits,
               const py::object& out, const py::object& stream) {
                return fdmt_execute_batch_device(fdmt, "FDMTFFT.execute_batch",
                                                 waterfalls, states, nbits, out,
                                                 stream);
            },
            py::arg("waterfalls"), py::arg("states"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(),
            "Device-memory execute_batch() for FDMTFFT.")
        .def(
            "execute_batch_time_major",
            [](FDMTFFT& fdmt, const py::array& fb_obj,
               const py::sequence& states_seq, SizeType nbits,
               const std::optional<py::array>& out) -> py::object {
                const auto fb = require_contiguous_array<uint8_t>(
                    fb_obj, "FDMTFFT.execute_batch_time_major", "uint8");
                auto ex = extract_beam_states(
                    states_seq, "FDMTFFT.execute_batch_time_major");
                const SizeType n      = ex.ptrs.size();
                const auto& plan      = fdmt.get_plan();
                const SizeType sbytes = packed_bytes(plan.get_nchans(), nbits);
                if (fb.ndim() != 3 || std::cmp_not_equal(fb.shape(0), n) ||
                    std::cmp_not_equal(fb.shape(1), plan.get_nsamps()) ||
                    std::cmp_not_equal(fb.shape(2), sbytes)) {
                    throw std::invalid_argument(fmt::format(
                        "FDMTFFT.execute_batch_time_major: filterbanks_packed "
                        "must have shape ({}, {}, {})",
                        n, plan.get_nsamps(), sbytes));
                }
                const auto ndms = static_cast<py::ssize_t>(plan.get_dmt_ndms());
                const auto dmt_ns =
                    static_cast<py::ssize_t>(plan.get_dmt_nsamps());
                const auto buf_size =
                    static_cast<py::ssize_t>(plan.get_dmt_size());
                const SizeType needed = n * plan.get_dmt_size();
                auto dmt = float_output_buffer(needed, "FDMTFFT",
                                               "len(states) * plan.dmt_size",
                                               out, "execute_batch_time_major");
                const std::span<const uint8_t> in_span(fb.data(), fb.size());
                const std::span<float> dmt_span(dmt.mutable_data(), needed);
                check_disjoint_bytes(in_span.data(), in_span.size_bytes(),
                                     dmt_span.data(), dmt_span.size_bytes(),
                                     "FDMTFFT.execute_batch_time_major");
                {
                    const py::gil_scoped_release release;
                    fdmt.execute_batch_time_major(in_span, nbits, dmt_span,
                                                  ex.ptrs);
                }
                const auto fsize = static_cast<py::ssize_t>(sizeof(float));
                return py::array_t<float>(
                    {static_cast<py::ssize_t>(n), ndms, dmt_ns},
                    {buf_size * fsize, dmt_ns * fsize, fsize},
                    dmt.mutable_data(), dmt);
            },
            py::arg("filterbanks_packed").noconvert(), py::arg("states"),
            py::kw_only(), py::arg("nbits"), py::arg("out") = py::none(),
            "Run FDMTFFT on a batch of time-major packed filterbanks using "
            "BeamState objects.")
        .def(
            "execute_batch_time_major",
            [](FDMTFFT& fdmt, const DeviceArray& fb,
               const py::sequence& states_seq, SizeType nbits,
               const py::object& out, const py::object& stream) {
                const DeviceCall call =
                    device_call("FDMTFFT.execute_batch_time_major",
                                fdmt.backend(), fdmt.device(), fb, stream);
                auto ex = extract_beam_states(
                    states_seq, "FDMTFFT.execute_batch_time_major");
                const SizeType n      = ex.ptrs.size();
                const auto& plan      = fdmt.get_plan();
                const SizeType sbytes = packed_bytes(plan.get_nchans(), nbits);
                auto input =
                    call.consume<uint8_t>(fb.obj, "filterbanks_packed", false);
                const auto& dl = input.tensor();
                if (dl.ndim != 3 || std::cmp_not_equal(dl.shape[0], n) ||
                    std::cmp_not_equal(dl.shape[1], plan.get_nsamps()) ||
                    std::cmp_not_equal(dl.shape[2], sbytes)) {
                    throw std::invalid_argument(fmt::format(
                        "FDMTFFT.execute_batch_time_major: filterbanks_packed "
                        "must have shape ({}, {}, {})",
                        n, plan.get_nsamps(), sbytes));
                }
                auto result = device_output<float>(
                    call, fb.obj, out,
                    {n, plan.get_dmt_ndms(), plan.get_dmt_nsamps()});
                check_disjoint_device(input, result.tensor, call.what);
                {
                    const py::gil_scoped_release release;
                    fdmt.execute_batch_time_major(
                        call.span<const uint8_t>(input), nbits,
                        call.span<float>(result.tensor), ex.ptrs,
                        call.native_stream());
                }
                return result.array;
            },
            py::arg("filterbanks_packed"), py::arg("states"), py::kw_only(),
            py::arg("nbits"), py::arg("out") = py::none(),
            py::arg("stream") = py::none(),
            "Device-memory execute_batch_time_major() for FDMTFFT.")
        .def(
            "execute_tail",
            [](FDMTFFT& fdmt, const py::array& waterfall, SizeType n_tail,
               const std::optional<SizeType> nbits,
               const std::optional<py::array>& out,
               const py::object& state_obj) -> py::object {
                BeamState* state = extract_optional_beam_state(
                    state_obj, "FDMTFFT.execute_tail");
                return fdmt_execute_tail_host(fdmt, "FDMTFFT", waterfall,
                                              n_tail, nbits, out, state);
            },
            py::arg("waterfall").noconvert(), py::arg("n_tail"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("state") = py::none(),
            "The stream's last, short block (mode ``\"valid\"``).")
        .def(
            "execute_tail",
            [](FDMTFFT& fdmt, const DeviceArray& waterfall, SizeType n_tail,
               const std::optional<SizeType> nbits, const py::object& out,
               const py::object& stream, const py::object& state_obj) {
                BeamState* state = extract_optional_beam_state(
                    state_obj, "FDMTFFT.execute_tail");
                return fdmt_execute_device(fdmt, "FDMTFFT.execute_tail",
                                           waterfall, nbits, out, stream,
                                           n_tail, state);
            },
            py::arg("waterfall"), py::arg("n_tail"), py::kw_only(),
            py::arg("nbits") = py::none(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(), py::arg("state") = py::none(),
            "Device-memory overload of :meth:`execute_tail` (GPU backends).")
        .def(
            "reset",
            [](const py::object& self, const DeviceArray& waterfall_packed,
               SizeType nbits, const py::object& dmt,
               const py::object& stream) {
                fdmt_reset_device<FDMTFFT>(self, "FDMTFFT.reset",
                                           waterfall_packed, nbits, dmt,
                                           stream);
            },
            py::arg("waterfall_packed"), py::kw_only(), py::arg("nbits"),
            py::arg("dmt") = py::none(), py::arg("stream") = py::none())
        .def(
            "reset",
            [](const py::object& self, const DeviceArray& waterfall,
               const py::object& dmt, const py::object& stream) {
                fdmt_reset_device<FDMTFFT>(self, "FDMTFFT.reset", waterfall,
                                           std::nullopt, dmt, stream);
            },
            py::arg("waterfall"), py::kw_only(), py::arg("dmt") = py::none(),
            py::arg("stream") = py::none(),
            "Initialize the stepper from device arrays (GPU backends), as "
            ":meth:`FDMT.reset`.")
        .def(
            "reset",
            [](const py::object& self, const py::array& waterfall_obj,
               const std::optional<py::array>& dmt_opt) {
                auto& fdmt           = self.cast<FDMTFFT&>();
                const auto waterfall = require_float_waterfall(
                    fdmt, "FDMTFFT.reset", waterfall_obj);
                auto dmt = stepper_dmt_buffer(fdmt, "FDMTFFT.reset", dmt_opt);
                const std::span<const float> in_span(waterfall.data(),
                                                     waterfall.size());
                const std::span<float> dmt_span(dmt.mutable_data(), dmt.size());
                check_disjoint_bytes(in_span.data(), in_span.size_bytes(),
                                     dmt_span.data(), dmt_span.size_bytes(),
                                     "FDMTFFT.reset");
                {
                    const py::gil_scoped_release release;
                    fdmt.reset(in_span, dmt_span);
                }
                // Kept alive for finalize() only once reset() has
                // succeeded: a rejected reset() leaves the running
                // block's buffers in place.
                self.attr("_waterfall_buffer") = waterfall;
                self.attr("_dmt_buffer")       = dmt;
            },
            py::arg("waterfall").noconvert(), py::kw_only(),
            py::arg("dmt").noconvert() = py::none())
        .def(
            "advance",
            [](FDMTFFT& fdmt, SizeType levels, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                fdmt.advance(levels, s);
            },
            py::arg("levels") = 1, py::kw_only(),
            py::arg("stream") = py::none())
        .def(
            "advance_until_remaining",
            [](FDMTFFT& fdmt, SizeType remaining, const py::object& stream) {
                const auto s = stepper_stream(stream);
                const py::gil_scoped_release release;
                fdmt.advance_until_remaining(remaining, s);
            },
            py::arg("remaining_levels"), py::kw_only(),
            py::arg("stream") = py::none())
        .def("view_level_data",
             [](const py::object& self) {
                 auto& fdmt = self.cast<FDMTFFT&>();
                 std::span<const float> span;
                 {
                     const py::gil_scoped_release release;
                     span = fdmt.view_level_data();
                 }
                 return stepper_view_array(
                     self, fdmt, span, {static_cast<py::ssize_t>(span.size())});
             })
        .def(
            "view_subband_data",
            [](const py::object& self, SizeType subband_idx) {
                auto& fdmt = self.cast<FDMTFFT&>();
                algorithms::FDMTSubbandView sub_view;
                {
                    const py::gil_scoped_release release;
                    sub_view = fdmt.view_subband(subband_idx);
                }
                return stepper_view_array(
                    self, fdmt, sub_view.data,
                    {static_cast<py::ssize_t>(sub_view.ndt),
                     static_cast<py::ssize_t>(sub_view.nsamps)});
            },
            py::arg("subband_idx"))
        .def(
            "view_subband",
            [](const py::object& self, SizeType subband_idx) {
                return stepper_view_subband(self, self.cast<FDMTFFT&>(),
                                            subband_idx);
            },
            py::arg("subband_idx"))
        .def(
            "finalize",
            [](const py::object& self, const py::object& stream) -> py::object {
                auto& fdmt   = self.cast<FDMTFFT&>();
                const auto s = stepper_stream(stream);
                {
                    const py::gil_scoped_release release;
                    fdmt.finalize(s);
                }
                const py::object buffer = self.attr("_dmt_buffer");
                if (!py::isinstance<py::array>(buffer)) {
                    return fdmt_device_result(fdmt, buffer);
                }
                return fdmt_finalize_host(fdmt, buffer);
            },
            py::kw_only(), py::arg("stream") = py::none())
        .def_property_readonly("current_level", &FDMTFFT::current_level)
        .def_property_readonly("total_levels", &FDMTFFT::total_levels)
        .def_property_readonly("remaining_levels", &FDMTFFT::remaining_levels)
        .def_property_readonly("num_subbands", &FDMTFFT::num_subbands)
        .def_property_readonly("is_finished", &FDMTFFT::is_finished)
        .def(
            "reset_history", [](FDMTFFT& fdmt) { fdmt.reset_history(); },
            py::call_guard<py::gil_scoped_release>())
        .def("history_state_size", &FDMTFFT::history_state_size,
             "Floats of the valid-mode streaming history (16-float validated "
             "header + nbeams * nchans * overlap; 0 in full and roll mode). "
             "Portable across backends.")
        .def(
            "save_history",
            [](const FDMTFFT& fdmt) {
                py::array_t<float, py::array::c_style> hist(
                    static_cast<py::ssize_t>(fdmt.history_state_size()));
                const std::span<float> out(hist.mutable_data(), hist.size());
                {
                    const py::gil_scoped_release release;
                    fdmt.save_history(out);
                }
                return hist;
            },
            "Save the streaming history into a 1D float32 array.")
        .def(
            "load_history",
            [](FDMTFFT& fdmt, const py::array& hist_obj) {
                const auto hist = require_contiguous_array<float>(
                    hist_obj, "FDMTFFT.load_history", "float32");
                const std::span<const float> hist_span(hist.data(),
                                                       hist.size());
                const py::gil_scoped_release release;
                fdmt.load_history(hist_span);
            },
            py::arg("history").noconvert(),
            "Restore a streaming history saved by save_history().")
        .def(
            "save_history",
            [](const FDMTFFT& fdmt, const DeviceArray& out,
               const py::object& stream) {
                return save_history_device<float>(fdmt, "FDMTFFT.save_history",
                                                  out, stream);
            },
            py::arg("out"), py::kw_only(), py::arg("stream") = py::none(),
            "Save the streaming history into a float32 device array (GPU "
            "backends; asynchronous on ``stream``). Returns ``out``.")
        .def(
            "load_history",
            [](FDMTFFT& fdmt, const DeviceArray& history,
               const py::object& stream) {
                load_history_device<float>(fdmt, "FDMTFFT.load_history",
                                           history, stream);
            },
            py::arg("history"), py::kw_only(), py::arg("stream") = py::none(),
            "Restore the streaming history from a float32 device array (GPU "
            "backends; asynchronous on ``stream``).");
    bind_beam_state_factory<FDMTFFT>(fdmt_fft_cls);

    mod.def(
        "compute_fdmt_fft",
        [](const py::array& waterfall_obj, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp, IndexType dt_max,
           IndexType dt_min, SizeType dt_step, bool use_box_smearing,
           std::string_view mode, int nthreads, SizeType nbeams,
           std::string_view backend, int device, bool fractional_delays) {
            const auto waterfall = require_contiguous_array<float>(
                waterfall_obj, "compute_fdmt_fft", "float32");
            const auto exec = make_exec(backend, nthreads, device);
            const std::span<const float> in_span(waterfall.data(),
                                                 waterfall.size());
            auto [dmt, fdmt_plan] = [&] {
                const py::gil_scoped_release release;
                return algorithms::compute_fdmt_fft(
                    in_span, f_min, f_max, nchans, nsamps, tsamp, dt_max,
                    dt_min, dt_step, use_box_smearing, mode, exec, nbeams,
                    fractional_delays);
            }();
            return std::make_tuple(as_pyarray(std::move(dmt)),
                                   std::move(fdmt_plan));
        },
        py::arg("waterfall").noconvert(), py::arg("f_min"), py::arg("f_max"),
        py::arg("nchans"), py::arg("nsamps"), py::arg("tsamp"),
        py::arg("dt_max"), py::arg("dt_min") = 0, py::arg("dt_step") = 1,
        py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
        py::arg("nthreads") = 1, py::arg("nbeams") = 1, py::kw_only(),
        py::arg("backend") = "cpu", py::arg("device") = 0,
        py::arg("fractional_delays") = true,
        R"doc(
        One-shot FFT-domain FDMT.

        Runs the FFT-domain FDMT on an input waterfall array of shape (nchans, nsamps),
        returning a tuple (dmt_matrix, plan). ``fractional_delays`` is True by
        default (see :class:`FDMTFFT`); False only for FDMT-equivalence tests.
        )doc");

    mod.def(
        "compute_fdmt_fft",
        [](const py::array& waterfall_obj, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp,
           const py::object& dt_grid, const py::object& dt_arr,
           const py::object& dm_grid, const py::object& dm_arr,
           bool use_box_smearing, std::string_view mode, int nthreads,
           SizeType nbeams, std::string_view backend, int device,
           bool fractional_delays) {
            const auto waterfall = require_contiguous_array<float>(
                waterfall_obj, "compute_fdmt_fft", "float32");
            const auto exec = make_exec(backend, nthreads, device);
            const std::span<const float> in_span(waterfall.data(),
                                                 waterfall.size());
            const auto [type, obj] =
                resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
            if (type == CustomGridType::kDt) {
                const auto grid       = extract_dt_grid(obj);
                auto [dmt, fdmt_plan] = [&] {
                    const py::gil_scoped_release release;
                    return algorithms::compute_fdmt_fft(
                        in_span, f_min, f_max, nchans, nsamps, tsamp, grid,
                        use_box_smearing, mode, exec, nbeams,
                        fractional_delays);
                }();
                return std::make_tuple(as_pyarray(std::move(dmt)),
                                       std::move(fdmt_plan));
            }
            const auto grid       = extract_dm_grid(obj);
            auto [dmt, fdmt_plan] = [&] {
                const py::gil_scoped_release release;
                return algorithms::compute_fdmt_fft(
                    in_span, f_min, f_max, nchans, nsamps, tsamp, grid,
                    use_box_smearing, mode, exec, nbeams, fractional_delays);
            }();
            return std::make_tuple(as_pyarray(std::move(dmt)),
                                   std::move(fdmt_plan));
        },
        py::arg("waterfall").noconvert(), py::arg("f_min"), py::arg("f_max"),
        py::arg("nchans"), py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
        py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
        py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
        py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
        py::arg("nthreads") = 1, py::arg("nbeams") = 1,
        py::arg("backend") = "cpu", py::arg("device") = 0,
        py::arg("fractional_delays") = true);

    mod.def(

        "compute_fdmt",
        [](const py::array& waterfall_obj, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp, IndexType dt_max,
           IndexType dt_min, SizeType dt_step, bool use_box_smearing,
           std::string_view mode, int nthreads, SizeType nbeams,
           std::string_view backend, int device) {
            const auto waterfall = require_contiguous_array<float>(
                waterfall_obj, "compute_fdmt", "float32");
            const auto exec = make_exec(backend, nthreads, device);
            const std::span<const float> in_span(waterfall.data(),
                                                 waterfall.size());
            auto [dmt, fdmt_plan] = [&] {
                const py::gil_scoped_release release;
                return algorithms::compute_fdmt(
                    in_span, f_min, f_max, nchans, nsamps, tsamp, dt_max,
                    dt_min, dt_step, use_box_smearing, mode, exec, nbeams);
            }();
            return std::make_tuple(as_pyarray(std::move(dmt)),
                                   std::move(fdmt_plan));
        },
        py::arg("waterfall").noconvert(), py::arg("f_min"), py::arg("f_max"),
        py::arg("nchans"), py::arg("nsamps"), py::arg("tsamp"),
        py::arg("dt_max"), py::arg("dt_min") = 0, py::arg("dt_step") = 1,
        py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
        py::arg("nthreads") = 1, py::arg("nbeams") = 1, py::kw_only(),
        py::arg("backend") = "cpu", py::arg("device") = 0,
        R"doc(
        One-shot incoherent FDMT.

        Runs the time-domain FDMT on an input waterfall array of shape (nchans, nsamps),
        returning a tuple (dmt_matrix, plan).
        )doc");

    mod.def(
        "compute_fdmt",
        [](const py::array& waterfall_obj, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp,
           const py::object& dt_grid, const py::object& dt_arr,
           const py::object& dm_grid, const py::object& dm_arr,
           bool use_box_smearing, std::string_view mode, int nthreads,
           SizeType nbeams, std::string_view backend, int device) {
            const auto waterfall = require_contiguous_array<float>(
                waterfall_obj, "compute_fdmt", "float32");
            const auto exec = make_exec(backend, nthreads, device);
            const std::span<const float> in_span(waterfall.data(),
                                                 waterfall.size());
            const auto [type, obj] =
                resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
            if (type == CustomGridType::kDt) {
                const auto grid       = extract_dt_grid(obj);
                auto [dmt, fdmt_plan] = [&] {
                    const py::gil_scoped_release release;
                    return algorithms::compute_fdmt(
                        in_span, f_min, f_max, nchans, nsamps, tsamp, grid,
                        use_box_smearing, mode, exec, nbeams);
                }();
                return std::make_tuple(as_pyarray(std::move(dmt)),
                                       std::move(fdmt_plan));
            }
            const auto grid       = extract_dm_grid(obj);
            auto [dmt, fdmt_plan] = [&] {
                const py::gil_scoped_release release;
                return algorithms::compute_fdmt(
                    in_span, f_min, f_max, nchans, nsamps, tsamp, grid,
                    use_box_smearing, mode, exec, nbeams);
            }();
            return std::make_tuple(as_pyarray(std::move(dmt)),
                                   std::move(fdmt_plan));
        },
        py::arg("waterfall").noconvert(), py::arg("f_min"), py::arg("f_max"),
        py::arg("nchans"), py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
        py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
        py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
        py::arg("use_box_smearing") = true, py::arg("mode") = "valid",
        py::arg("nthreads") = 1, py::arg("nbeams") = 1,
        py::arg("backend") = "cpu", py::arg("device") = 0);

    mod.def(
        "add_frb_track",
        [](py::array& waterfall, const FDMTPlan& plan, SizeType dm_idx,
           float amplitude, IndexType toffset, SizeType width) {
            auto wf = require_contiguous_array<float>(
                waterfall, "add_frb_track", "float32");
            if (!wf.writeable()) {
                throw py::value_error(
                    "add_frb_track: waterfall must be writeable");
            }
            algorithms::add_frb_track(
                std::span<float>(wf.mutable_data(),
                                 static_cast<SizeType>(wf.size())),
                plan, dm_idx, amplitude, toffset, width);
        },
        py::arg("waterfall").noconvert(), py::arg("plan"), py::arg("dm_idx"),
        py::arg("amplitude") = 1.0F, py::arg("toffset") = 0,
        py::arg("width") = 1,
        R"doc(
        Injects a synthetic dispersed pulse ("FRB track") into a waterfall
        array in place, so that it lands exactly on a given final DM/dt
        trial at a chosen time sample after running the FDMT transform.

        Parameters
        ----------
        waterfall : np.ndarray, shape (nchans, nsamps)
            Modified in place (amplitude is added, not overwritten).
        plan : FDMTPlan
            The plan whose trial grid and channel layout to target.
        dm_idx : int
            Index into the plan's final DM/dt trial grid.
        amplitude : float
            Amplitude added per channel, per injected sample.
        toffset : int
            Reference-channel time sample at which the pulse should peak.
        width : int
            Number of consecutive samples per channel to inject (>=1).
        )doc");
}

} // namespace dmt
