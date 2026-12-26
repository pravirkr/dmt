#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/algorithms/ddmt.hpp"
#include "dmt/algorithms/sdmt.hpp"
#include "dmt/common/plans.hpp"

#include "bindings/bind.hpp"
#include "bindings/bind_ddmt_common.hpp"
#include "dlpack_utils.hpp"
#include "pybind_utils.hpp"

namespace dmt {
using algorithms::DDMT;
using algorithms::DDMTMemoryEstimate;
using algorithms::DDMTMemoryUsage;
using algorithms::SDMT;
using plans::DDMTPlan;
using plans::LevinConfig;

namespace py = pybind11;
using namespace pybind11::literals; // NOLINT

namespace {

/// Binds the constructor set shared by DDMT and SDMT.
template <typename T, typename Cls> void def_ddmt_inits(Cls& cls) {
    cls.def(py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                        float dm_max, float dm_step, float dm_min, int nthreads,
                        SizeType nbits, const py::object& kill_mask,
                        SizeType nbeams, std::string_view backend, int device,
                        std::optional<float> f_ref, SizeType max_memory_bytes) {
                const auto km_vec = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return T(f_min, f_max, nchans, tsamp, dm_max, dm_step, dm_min,
                         make_exec(backend, nthreads, device), nbits, km_vec,
                         nbeams, f_ref, max_memory_bytes);
            }),
            "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_max"_a,
            "dm_step"_a, py::kw_only(), "dm_min"_a = 0.0F, "nthreads"_a = 1,
            "nbits"_a = 32, "kill_mask"_a = py::none(), "nbeams"_a = 1,
            "backend"_a = "cpu", "device"_a = 0, "f_ref"_a = py::none(),
            "max_memory_bytes"_a = algorithms::kDDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                        const py::array_t<float>& dm_grid, int nthreads,
                        SizeType nbits, const py::object& kill_mask,
                        SizeType nbeams, std::string_view backend, int device,
                        std::optional<float> f_ref, SizeType max_memory_bytes) {
                const auto km_vec = extract_kill_mask(kill_mask);
                const auto dms    = extract_grid<float>(dm_grid, "dm_grid");
                const py::gil_scoped_release release;
                return T(f_min, f_max, nchans, tsamp,
                         std::span<const float>(dms.data(), dms.size()),
                         make_exec(backend, nthreads, device), nbits, km_vec,
                         nbeams, f_ref, max_memory_bytes);
            }),
            "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_grid"_a,
            py::kw_only(), "nthreads"_a = 1, "nbits"_a = 32,
            "kill_mask"_a = py::none(), "nbeams"_a = 1, "backend"_a = "cpu",
            "device"_a = 0, "f_ref"_a = py::none(),
            "max_memory_bytes"_a = algorithms::kDDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                        const LevinConfig& levin, int nthreads, SizeType nbits,
                        const py::object& kill_mask, SizeType nbeams,
                        std::string_view backend, int device,
                        std::optional<float> f_ref, SizeType max_memory_bytes) {
                const auto km_vec = extract_kill_mask(kill_mask);
                const py::gil_scoped_release release;
                return T(f_min, f_max, nchans, tsamp, levin,
                         make_exec(backend, nthreads, device), nbits, km_vec,
                         nbeams, f_ref, max_memory_bytes);
            }),
            "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "levin"_a,
            py::kw_only(), "nthreads"_a = 1, "nbits"_a = 32,
            "kill_mask"_a = py::none(), "nbeams"_a = 1, "backend"_a = "cpu",
            "device"_a = 0, "f_ref"_a = py::none(),
            "max_memory_bytes"_a = algorithms::kDDMTDefaultMaxMemory)
        .def(py::init([](const DDMTPlan& plan, int nthreads, SizeType nbeams,
                         std::string_view backend, int device,
                         SizeType max_memory_bytes) {
                 const py::gil_scoped_release release;
                 return T(plan, make_exec(backend, nthreads, device), nbeams,
                          max_memory_bytes);
             }),
             "plan"_a, py::kw_only(), "nthreads"_a = 1, "nbeams"_a = 1,
             "backend"_a = "cpu", "device"_a = 0,
             "max_memory_bytes"_a = algorithms::kDDMTDefaultMaxMemory);
    cls.def_static(
        "estimate_memory",
        [](const DDMTPlan& plan, SizeType nsamps, int nthreads, SizeType nbeams,
           SizeType gulp_size, std::string_view backend, int device,
           SizeType max_memory_bytes) {
            const py::gil_scoped_release release;
            return T::estimate_memory(plan, nsamps,
                                      make_exec(backend, nthreads, device),
                                      nbeams, gulp_size, max_memory_bytes);
        },
        "plan"_a, "nsamps"_a, "nthreads"_a = 1, "nbeams"_a = 1,
        "gulp_size"_a = 0, py::kw_only(), "backend"_a = "cpu", "device"_a = 0,
        "max_memory_bytes"_a = algorithms::kDDMTDefaultMaxMemory,
        R"doc(
        Memory an instance built from ``plan`` with these arguments (and
        ``set_gulp_size(gulp_size)``) holds when making calls of ``nsamps``
        input samples, without allocating it (:class:`DDMTMemoryEstimate`).

        Exact: ``memory_usage`` of such an instance equals ``usage`` plus the
        staging fields of the kind of call made. On the CPU nothing depends
        on ``nsamps``; a GPU backend allocates nothing. Raises
        :class:`MemoryBudgetError` when ``max_memory_bytes`` is positive and
        exceeded.
        )doc");
    cls.def_static(
        "estimate_minimum_memory",
        [](const DDMTPlan& plan, SizeType nsamps, int nthreads, SizeType nbeams,
           std::string_view backend, int device) {
            const py::gil_scoped_release release;
            return T::estimate_minimum_memory(
                plan, nsamps, make_exec(backend, nthreads, device), nbeams);
        },
        "plan"_a, "nsamps"_a, "nthreads"_a = 1, "nbeams"_a = 1, py::kw_only(),
        "backend"_a = "cpu", "device"_a = 0,
        R"doc(
        Memory of the smallest configuration that builds for these arguments
        (:class:`DDMTMemoryEstimate`): ``usage.total`` is the minimum
        ``max_memory_bytes`` that succeeds (one byte less raises
        :class:`MemoryBudgetError`).
        )doc");
}

} // namespace

void bind_ddmt(py::module_& mod) {
    py::class_<DDMTMemoryUsage>(mod, "DDMTMemoryUsage", R"doc(
        Memory a DDMT or SDMT instance holds, in bytes (host memory on the
        CPU backend, device memory on a GPU backend; ``pinned`` is host
        memory and not in ``total``). Plan tables and history are made at
        construction; on a GPU the staging of host-memory and time-major
        calls is made by the first such call and kept. Not counted: input
        and output arrays and per-call temporaries.
        )doc")
        .def_readonly("plan", &DDMTMemoryUsage::plan)
        .def_readonly("history", &DDMTMemoryUsage::history)
        .def_readonly("staging", &DDMTMemoryUsage::staging)
        .def_readonly("pinned", &DDMTMemoryUsage::pinned)
        .def_property_readonly("total", &DDMTMemoryUsage::total)
        .def("__repr__", [](const DDMTMemoryUsage& m) {
            return fmt::format("DDMTMemoryUsage(plan={}, history={}, "
                               "staging={}, pinned={}, total={})",
                               m.plan, m.history, m.staging, m.pinned,
                               m.total());
        });

    py::class_<DDMTMemoryEstimate>(mod, "DDMTMemoryEstimate", R"doc(
        What a DDMT or SDMT making calls of one length would hold, from
        ``estimate_memory`` (computed without allocating it).

        ``usage`` equals that instance's ``memory_usage`` after
        construction, and after any calls on the CPU or with channel-major
        device arrays on a GPU. On a GPU, host-array calls add
        ``host_staging`` device and ``host_pinned`` pinned bytes;
        ``execute_time_major`` with host arrays adds ``time_major_staging``
        and ``time_major_pinned``, with device arrays
        ``device_time_major_staging`` (packed plans).
        )doc")
        .def_readonly("usage", &DDMTMemoryEstimate::usage)
        .def_readonly("host_staging", &DDMTMemoryEstimate::host_staging)
        .def_readonly("host_pinned", &DDMTMemoryEstimate::host_pinned)
        .def_readonly("time_major_staging",
                      &DDMTMemoryEstimate::time_major_staging)
        .def_readonly("time_major_pinned",
                      &DDMTMemoryEstimate::time_major_pinned)
        .def_readonly("device_time_major_staging",
                      &DDMTMemoryEstimate::device_time_major_staging)
        .def_readonly("beam_state_bytes", &DDMTMemoryEstimate::beam_state_bytes)
        .def_readonly("beam_swap_slots_bytes",
                      &DDMTMemoryEstimate::beam_swap_slots_bytes)
        .def_readonly("selected_path", &DDMTMemoryEstimate::selected_path)
        .def_readonly("max_memory_bytes", &DDMTMemoryEstimate::max_memory_bytes)
        .def("__repr__", [](const DDMTMemoryEstimate& e) {
            return fmt::format("DDMTMemoryEstimate(total={}, host_staging={}, "
                               "host_pinned={}, time_major_staging={}, "
                               "time_major_pinned={}, "
                               "device_time_major_staging={}, "
                               "selected_path='{}', max_memory_bytes={})",
                               e.usage.total(), e.host_staging, e.host_pinned,
                               e.time_major_staging, e.time_major_pinned,
                               e.device_time_major_staging, e.selected_path,
                               e.max_memory_bytes);
        });

    py::class_<DDMT> ddmt_cls(mod, "DDMT",
                              R"doc(
        Direct Dispersion Measure Transform (DDMT) incoherent dedispersion.

        Supports float32 waterfalls, packed low-bit integers (1, 2, 4, 8, 16 bits),
        channel kill masks, streaming history across consecutive chunks, and both
        channel-major and time-major filterbank layouts.

        Parameters
        ----------
        f_min, f_max : float
            Band edges in MHz. Channel ``c`` is centred at
            ``f_min + (c + 0.5) * df``, ``df = (f_max - f_min) / nchans``, and
            is sampled at that centre frequency. Output sample ``t`` (from
            the start of the stream) is the sum for a signal arriving at
            ``plan.f_ref`` at input sample ``t + plan.time_offset``. Rows must be ascending in
            frequency; for a SIGPROC header (``fch1`` a channel centre,
            usually ``foff < 0``) use :func:`dmtlib.sigproc_band` to get the
            edges and flip the waterfall.
        nchans : int
            Number of frequency channels.
        tsamp : float
            Sampling interval in seconds.
        dm_max, dm_step : float
            Linear DM trial grid specification.
        dm_min : float, optional
            Lowest DM trial (default 0). Keyword-only, as everything after
            the grid, ``levin`` or ``plan``.
        dm_grid : numpy.ndarray, optional
            Explicit DM trials, instead of ``dm_max, dm_step``.
        levin : LevinConfig, optional
            Lina Levin pulse-broadening tolerance DM grid parameters.
        plan : DDMTPlan, optional
            Pre-configured DDMT plan.
        nthreads : int, optional
            OpenMP threads on the CPU backend (default 1); GPU backends
            ignore it.
        nbits : int, optional
            Bit precision per sample (32 for float, or 1, 2, 4, 8, 16 for packed integer).
        kill_mask : array_like, optional
            Per-channel mask of bool or any integer dtype (1 = keep,
            0 = drop). Any other nonzero value is kept and stored as 1;
            floats raise ``TypeError``. A non-contiguous view is read in
            logical order.
        nbeams : int, optional
            Number of independent beams batched through this instance
            (default 1). At nbeams > 1, execute()/execute_time_major() take
            beam-major arrays (nbeams, nchans, nsamps) and return
            (nbeams, n_dm, output_nsamps); at nbeams == 1 the plain 2D
            shapes still work.
        backend : {'cpu', 'cuda', 'hip'}, optional
            Keyword-only. Where to run (default ``'cpu'``); see
            :func:`available_backends`.
        device : int, optional
            Keyword-only. Device ordinal on a GPU backend (default 0).
        f_ref : float, optional
            Keyword-only. Reference frequency of the output times in MHz
            (default ``None``: ``f_min``, the bottom band edge, as for FDMT;
            best for real-time triggering) or ``f_max``, the top band edge;
            any other value raises ``ValueError``. ``f_max`` gives
            ``plan.time_offset == 0`` (the SIGPROC/PRESTO convention of
            series that start at the file's first sample), so output sample
            ``t`` refers to input sample ``t`` and the incomplete samples are
            at the end. Only the delay table changes; speed and history are
            the same.
        max_memory_bytes : int, optional
            Keyword-only. Budget for the plan tables and the history, device
            memory on a GPU (default 10 GiB, 0 = unlimited). Staging of host
            and time-major calls on a GPU is outside it. Raises
            :class:`MemoryBudgetError` when exceeded.

        Notes
        -----
        NumPy (host) arrays work on every backend; a GPU backend pipelines
        the host transfers and blocks until the result is on the host. On a
        GPU backend the execute and history methods also take device arrays
        (PyTorch, CuPy, Numba, or any other ``__dlpack__`` or
        ``__cuda_array_interface__`` array on this instance's device)
        without a copy, asynchronously on ``stream``, as for
        :meth:`FDMT.execute`.

        Transform methods release the GIL during C++/GPU execution; a single
        instance holds mutable streaming history and staging buffers and is
        not safe for concurrent calls from multiple threads.
        )doc");
    def_ddmt_inits<DDMT>(ddmt_cls);
    ddmt_cls.def_property_readonly("plan", &DDMT::get_plan)
        .def_property_readonly("max_delay", &DDMT::get_max_delay,
                               "Largest integer sample delay of the plan.")
        .def_property_readonly(
            "dm_grid_final",
            [](const DDMT& ddmt) {
                return as_pyarray(ddmt.get_dm_grid_final());
            },
            "Trial DM grid in pc cm^-3.")
        .def_property_readonly("max_memory_bytes", &DDMT::get_max_memory_bytes,
                               "Memory budget in bytes (0 = unlimited).")
        .def_property_readonly(
            "selected_path", &DDMT::selected_path,
            "Execution path chosen for this engine ('direct', "
            "'tiled_bitslice', 'tiled_wide', 'tiled_narrow', or "
            "'shared_sums').")
        .def_property_readonly("nbeams", &DDMT::get_nbeams)
        .def_property_readonly(
            "memory_usage", &DDMT::get_memory_usage,
            "DDMTMemoryUsage: bytes held now (see estimate_memory).")
        .def("summary", &DDMT::summary,
             "Human-readable summary: plan, engine (DDMT or SDMT) and memory.")
        .def("set_gulp_size", &DDMT::set_gulp_size, "gulp_size"_a,
             R"doc(
            Set the chunk length (input samples) that host-memory calls on a
            GPU backend stream through the device. 0 restores the default.
            Results do not depend on it; the CPU backend ignores it.
            )doc")
        .def_property_readonly("gulp_size", &DDMT::get_gulp_size);
    bind_ddmt_common<DDMT, int32_t>(ddmt_cls, "DDMT");

    py::class_<SDMT, DDMT> sdmt_cls(mod, "SDMT",
                                    R"doc(
        Subband-shared Dispersion Measure Transform (SDMT).

        Computes exactly the DDMT sums, with the same delay table, DM grid
        and kill mask, but shares partial sums between DM trials: within
        16-channel subbands, trials whose integer delays agree (relative to
        a per-trial base) have identical partial sums, computed once.
        Nothing is approximated. Integer output is bit-identical to DDMT;
        float32 output differs only by rounding (order of additions).
        Dense DM grids save the most additions; coarse or sparse grids fall
        back to direct sums per subband (where DDMT's uninterpreted loop has
        lower overhead). Inspect ``selected_path`` or ``summary()`` to see
        which path was chosen.

        Same parameters, methods, backends and streaming behaviour as
        :class:`DDMT`. On a GPU, grids that share too little (sparse or
        coarse) run the DDMT kernel instead, with the same result.
        )doc");
    def_ddmt_inits<SDMT>(sdmt_cls);
}

} // namespace dmt
