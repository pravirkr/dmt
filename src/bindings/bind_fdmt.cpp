#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/dmt.hpp"

#include "bindings/bind.hpp"
#include "bindings/bind_fdmt_common.hpp"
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

/// A one-shot transform, `transform(span)` -> (dmt, plan), as a Python tuple.
template <typename Transform>
auto one_shot(std::string_view what,
              const py::array& waterfall_obj,
              SizeType nbeams,
              SizeType nchans,
              SizeType nsamps,
              Transform&& transform) {
    const auto waterfall = require_contiguous_array<float>(waterfall_obj, what);
    check_input_shape(what, "waterfall", waterfall, nbeams, nchans, nsamps,
                      "nchans, nsamps");
    const std::span<const float> in(waterfall.data(),
                                    static_cast<SizeType>(waterfall.size()));
    auto [dmt, plan] = [&] {
        const py::gil_scoped_release release;
        return transform(in);
    }();
    return std::make_tuple(dmt_as_pyarray(std::move(dmt), plan, waterfall),
                           std::move(plan));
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
        .def_readonly("stepper_state", &FDMTMemoryEstimate::stepper_state)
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
            history kept across calls (equal to one long call; see
            ``fuse_levels`` for when bit for bit).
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
            CPU). On a GPU in ``mode='valid'`` with many delays per channel
            the default computes the lowest and highest levels directly; see
            the notes on exactness.
        int_tree : bool, optional
            Performance parameter: packed input stores tree levels as
            uint8/uint16 where the exact bound allows (default True). Set
            False to inspect every level of a packed stepper run.
        chunk_nsamps : int or None, optional
            Memory parameter (``mode='valid'`` only): ``execute`` runs each
            block in chunks of this many samples, so the tree state is two
            levels of ``rows x chunk`` instead of ``rows x nsamps`` (tens of
            GB at high DM for a block of a few hundred MB); see the notes on
            exactness. Each chunk costs a little cross-block history traffic.
            ``None`` (default) picks the longest power of
            two >= 2048 whose state fits 2 GiB, capped at ``nsamps`` (GPU:
            the longest power of two >= 512 whose state fits a fixed 96 MiB
            cache target when one does; see :attr:`chunk_nsamps`); other values are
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
        dt_grid, dm_grid : array_like, optional
            Keyword-only custom trial grid. Provide exactly one.

        Notes
        -----
        NumPy (host) arrays work on every backend; a GPU backend copies the
        input to the device and the result back, and blocks until it is on
        the host. On a GPU backend :meth:`execute`, :meth:`reset` and the
        history methods also take device arrays (PyTorch, CuPy, Numba, or
        any other ``__dlpack__`` or ``__cuda_array_interface__`` array on
        this instance's device) without a copy: the call is asynchronous on
        ``stream`` and the result is a device array of the input's library.

        Exactness: results are bit-identical for any ``fuse_levels`` and
        ``chunk_nsamps`` on the CPU, and on a GPU with an explicit
        ``fuse_levels``, integer-valued input, or packed input (on direct
        levels while its integer sums stay below 2^24 units). The automatic
        GPU direct levels on other input agree within float rounding, also
        between chunk lengths.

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
                 const py::gil_scoped_release release;
                 return FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                             dt_min, dt_step, use_box_smearing, mode,
                             make_exec(backend, nthreads, device), nbeams,
                             fuse_levels.value_or(kFDMTAutoFuse), int_tree,
                             chunk_nsamps.value_or(0), max_memory_bytes);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
             "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1, py::kw_only(),
             "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
             "nbeams"_a = 1, "fuse_levels"_a = py::none(), "int_tree"_a = true,
             "backend"_a = "cpu", "device"_a = 0, "chunk_nsamps"_a = py::none(),
             "max_memory_bytes"_a = kFDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans,
                        SizeType nsamps, float tsamp, const py::object& dt_grid,
                        const py::object& dm_grid, bool use_box_smearing,
                        std::string_view mode, int nthreads, SizeType nbeams,
                        std::optional<SizeType> fuse_levels, bool int_tree,
                        std::string_view backend, int device,
                        std::optional<SizeType> chunk_nsamps,
                        SizeType max_memory_bytes) {
                const auto fuse  = fuse_levels.value_or(kFDMTAutoFuse);
                const auto exec  = make_exec(backend, nthreads, device);
                const auto chunk = chunk_nsamps.value_or(0);
                const auto build = [&](const auto& grid) {
                    const py::gil_scoped_release release;
                    return FDMT(f_min, f_max, nchans, nsamps, tsamp, grid,
                                use_box_smearing, mode, exec, nbeams, fuse,
                                int_tree, chunk, max_memory_bytes);
                };
                return with_custom_grid(dt_grid, dm_grid, build);
            }),
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
            py::kw_only(), "dt_grid"_a = py::none(), "dm_grid"_a = py::none(),
            "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
            "nbeams"_a = 1, "fuse_levels"_a = py::none(), "int_tree"_a = true,
            "backend"_a = "cpu", "device"_a = 0, "chunk_nsamps"_a = py::none(),
            "max_memory_bytes"_a = kFDMTDefaultMaxMemory)
        .def(py::init([](const FDMTPlan& plan, bool use_box_smearing,
                         int nthreads, SizeType nbeams,
                         std::optional<SizeType> fuse_levels, bool int_tree,
                         std::string_view backend, int device,
                         std::optional<SizeType> chunk_nsamps,
                         SizeType max_memory_bytes) {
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
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::optional<SizeType> fuse_levels,
               bool int_tree, std::string_view backend, int device,
               std::optional<SizeType> chunk_nsamps,
               SizeType max_memory_bytes) {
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
            "max_memory_bytes"_a = kFDMTDefaultMaxMemory,
            R"doc(
            Memory an ``FDMT`` built from ``plan`` would allocate,
            and its chunk, without allocating it (:class:`FDMTMemoryEstimate`).

            Exact: the constructor's decisions and tables are computed and
            every working buffer is sized, not allocated. Raises as the
            constructor would when nothing fits ``max_memory_bytes``. GPU
            backends read the device's limits (no device memory is allocated;
            the CUDA context is not counted). For band arguments pass
            ``FDMTPlan(...)``.
            )doc")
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
            "chunk_nsamps"_a = py::none(),
            R"doc(
            Smallest ``max_memory_bytes`` an ``FDMT`` instance can be built
            with (:attr:`FDMTMemoryEstimate.max_memory_bytes`; one byte less
            raises :class:`MemoryBudgetError`), and that configuration's exact
            memory estimate.
            )doc")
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
            "selected_path", &FDMT::selected_path,
            "Transform path chosen for this instance ('tree', 'fused 0-F', "
            "'direct levels ...', or 'skewed ...').")
        .def_property_readonly(
            "direct_levels", &FDMT::direct_levels,
            "Number of lowest tree levels computed directly from level-0 sums "
            "(0 on the plain or fused tree path).")
        .def("history_state_size", &FDMT::history_state_size,
             R"doc(
             Size (in float32 elements) of this instance's streaming history state.
             Zero for "full" or "roll" modes. On the CPU skewed-window path the
             size follows the input seen so far: smaller while only packed
             (8- or 16-bit) blocks have arrived, the float size after a float
             block. save_history() always returns the current size.
             )doc");
    bind_fdmt_common<FDMT>(fdmt_cls, "FDMT",
                           {.execute_tail = R"doc(
            The stream's last, short block (mode ``"valid"``): a whole block
            (as :meth:`execute`; packed with ``nbits=``) whose first
            ``n_tail`` samples per channel are data and the rest padding
            (e.g. zeros). Only outputs ``0 .. n_tail - 1`` are valid; the
            stream then ends and :meth:`execute`, :meth:`execute_tail`,
            :meth:`reset` and :meth:`save_history` raise ``RuntimeError``
            until :meth:`reset_history` or :meth:`load_history`. NumPy or
            device arrays (GPU backends; then asynchronous on keyword-only
            ``stream``). Pass keyword-only ``state`` to end an external
            :class:`BeamState`.
            )doc",
                            .save_history = R"doc(
        Save the internal streaming history state into a 1D float32 NumPy array.
        Enables time-multiplexing multiple beams or sub-streams on a single FDMT instance.
        Off the skewed-window path the layout is the same on every backend:
        a 16-word header (magic, version, layout hash, stream position), then
        the level-0 input history and the tree history.
        )doc",
                            .load_history = R"doc(
        Restore previously saved streaming history state from a 1D float32 NumPy array.
        Raises ValueError when the header shows a different configuration (DM
        grid or tree, nbeams, use_box_smearing), the skewed-window path, or no
        header (a zeroed array is not a history: use reset_history()).
        )doc"});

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
            Default ``True``: level-0 box smearing, as for :class:`FDMT`.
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
        dt_grid, dm_grid : array_like, optional
            Keyword-only custom trial grid. Provide exactly one.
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

        Notes
        -----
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
                 const py::gil_scoped_release release;
                 return FDMTFFT(f_min, f_max, nchans, nsamps, tsamp, dt_max,
                                dt_min, dt_step, use_box_smearing, mode,
                                make_exec(backend, nthreads, device), nbeams,
                                fractional_delays, mask, max_memory_bytes);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
             "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1, py::kw_only(),
             "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
             "nbeams"_a = 1, "backend"_a = "cpu", "device"_a = 0,
             "fractional_delays"_a = true, "kill_mask"_a = py::none(),
             "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory)
        .def(
            py::init([](float f_min, float f_max, SizeType nchans,
                        SizeType nsamps, float tsamp, const py::object& dt_grid,
                        const py::object& dm_grid, bool use_box_smearing,
                        std::string_view mode, int nthreads, SizeType nbeams,
                        std::string_view backend, int device,
                        bool fractional_delays, const py::object& kill_mask,
                        SizeType max_memory_bytes) {
                const auto exec  = make_exec(backend, nthreads, device);
                const auto mask  = extract_kill_mask(kill_mask);
                const auto build = [&](const auto& grid) {
                    const py::gil_scoped_release release;
                    return FDMTFFT(f_min, f_max, nchans, nsamps, tsamp, grid,
                                   use_box_smearing, mode, exec, nbeams,
                                   fractional_delays, mask, max_memory_bytes);
                };
                return with_custom_grid(dt_grid, dm_grid, build);
            }),
            "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
            py::kw_only(), "dt_grid"_a = py::none(), "dm_grid"_a = py::none(),
            "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
            "nbeams"_a = 1, "backend"_a = "cpu", "device"_a = 0,
            "fractional_delays"_a = true, "kill_mask"_a = py::none(),
            "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory)
        .def(py::init([](const FDMTPlan& plan, bool use_box_smearing,
                         int nthreads, SizeType nbeams,
                         std::string_view backend, int device,
                         bool fractional_delays, const py::object& kill_mask,
                         SizeType max_memory_bytes) {
                 const auto mask = extract_kill_mask(kill_mask);
                 const py::gil_scoped_release release;
                 return FDMTFFT(plan, use_box_smearing,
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
            [](const FDMTPlan& plan, bool use_box_smearing, int nthreads,
               SizeType nbeams, std::string_view backend, int device,
               bool fractional_delays, const py::object& kill_mask,
               SizeType max_memory_bytes) {
                const auto mask = extract_kill_mask(kill_mask);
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
            "max_memory_bytes"_a = algorithms::kFDMTDefaultMaxMemory,
            R"doc(
            Memory an ``FDMTFFT`` built from ``plan`` would allocate,
            without allocating it (:class:`FDMTMemoryEstimate`;
            ``chunk_nsamps`` is the output samples per overlap-save segment).

            Exact: the constructor's decisions and tables are computed and
            every working buffer is sized, not allocated. GPU backends make
            their cuFFT plans (for the exact work-area sizes) but allocate no
            buffer or work area; the CUDA context is not counted. For band
            arguments pass ``FDMTPlan(...)``. Raises :class:`MemoryBudgetError`
            as the constructor would when nothing fits ``max_memory_bytes``.
            )doc")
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
            "kill_mask"_a = py::none(),
            R"doc(
            The smallest configuration of these arguments: what
            :meth:`estimate_memory` returns at the smallest
            ``max_memory_bytes`` an ``FDMTFFT`` can be built with (the
            result's ``max_memory_bytes``; one byte less raises
            :class:`MemoryBudgetError`).
            )doc")
        .def_property_readonly(
            "memory_usage", &FDMTFFT::get_memory_usage,
            "Engine-owned buffers in bytes (:class:`FDMTMemoryUsage`), "
            "excluding the caller's input and DM-time output.")
        .def_property_readonly(
            "chunk_nsamps", &FDMTFFT::get_chunk_nsamps,
            "Output samples per overlap-save segment of execute().")
        .def_property_readonly("selected_path", &FDMTFFT::selected_path,
                               "Transform path chosen for this instance.")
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
        .def_property_readonly(
            "startup_samples", &FDMTFFT::get_startup_samples,
            "Leading outputs after construction or reset_history() whose "
            "input history is incomplete (zero-filled), including the "
            "fractional-delay guard and output latency. Discard or mask "
            "them.")
        .def("history_state_size", &FDMTFFT::history_state_size,
             "Floats of the valid-mode streaming history (16-float validated "
             "header + nbeams * nchans * overlap; 0 in full and roll mode). "
             "Portable across backends.")
        .def(
            "execute_time_major",
            [](FDMTFFT& fdmt, const py::array& filterbank_packed,
               SizeType nbits, const std::optional<py::array>& out,
               const py::object& state) {
                return fdmt_host(
                    fdmt, "FDMTFFT.execute_time_major", filterbank_packed,
                    {.nbits = nbits, .time_major = true}, out, state);
            },
            "filterbank_packed"_a.noconvert(), py::kw_only(), "nbits"_a,
            "out"_a = py::none(), "state"_a = py::none(),
            "Run the transform on a time-major packed filterbank.")
        .def(
            "execute_time_major",
            [](FDMTFFT& fdmt, const DeviceArray& filterbank_packed,
               SizeType nbits, const py::object& out, const py::object& stream,
               const py::object& state) {
                return fdmt_device(
                    fdmt, "FDMTFFT.execute_time_major", filterbank_packed,
                    {.nbits = nbits, .time_major = true}, out, stream, state);
            },
            "filterbank_packed"_a, py::kw_only(), "nbits"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "state"_a = py::none(),
            "Device-memory overload of :meth:`execute_time_major` (GPU "
            "backends).")
        .def(
            "execute_batch_time_major",
            [](FDMTFFT& fdmt, const py::array& filterbanks_packed,
               const py::sequence& states, SizeType nbits,
               const std::optional<py::array>& out) {
                return fdmt_batch_host(fdmt, "FDMTFFT.execute_batch_time_major",
                                       filterbanks_packed, states,
                                       {.nbits = nbits, .time_major = true},
                                       out);
            },
            "filterbanks_packed"_a.noconvert(), "states"_a, py::kw_only(),
            "nbits"_a, "out"_a = py::none(),
            "Transform a batch of time-major packed filterbanks using "
            "external :class:`BeamState` objects.")
        .def(
            "execute_batch_time_major",
            [](FDMTFFT& fdmt, const DeviceArray& filterbanks_packed,
               const py::sequence& states, SizeType nbits,
               const py::object& out, const py::object& stream) {
                return fdmt_batch_device(
                    fdmt, "FDMTFFT.execute_batch_time_major",
                    filterbanks_packed, states,
                    {.nbits = nbits, .time_major = true}, out, stream);
            },
            "filterbanks_packed"_a, "states"_a, py::kw_only(), "nbits"_a,
            "out"_a = py::none(), "stream"_a = py::none(),
            "Device-memory execute_batch_time_major() (GPU backends).");
    bind_fdmt_common<FDMTFFT>(
        fdmt_fft_cls, "FDMTFFT",
        {.execute_tail = R"doc(
            The stream's last, short block (mode ``"valid"``): a whole block
            (as :meth:`execute`; packed with ``nbits=``) whose first
            ``n_tail`` samples per channel are data and the rest padding.
            Valid outputs are ``o < n_tail + output_latency``; if
            ``n_tail + output_latency > nsamps``, follow with a second
            ``execute_tail`` of a zero block and
            ``n_tail = n_tail + output_latency - nsamps``. The stream then
            ends: :meth:`execute`, :meth:`execute_time_major`,
            :meth:`execute_tail`, :meth:`reset` and :meth:`save_history`
            raise ``RuntimeError`` until :meth:`reset_history` or
            :meth:`load_history`. NumPy or device arrays (GPU backends; then
            asynchronous on keyword-only ``stream``). Pass keyword-only
            ``state`` to end an external :class:`BeamState`.
            )doc",
         .save_history = "Save the streaming history into a 1D float32 array.",
         .load_history =
             "Restore a streaming history saved by save_history()."});

    mod.def(
        "compute_fdmt_fft",
        [](const py::array& waterfall, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp, IndexType dt_max,
           IndexType dt_min, SizeType dt_step, bool use_box_smearing,
           std::string_view mode, int nthreads, SizeType nbeams,
           std::string_view backend, int device, bool fractional_delays) {
            const auto exec = make_exec(backend, nthreads, device);
            return one_shot("compute_fdmt_fft", waterfall, nbeams, nchans,
                            nsamps, [&](std::span<const float> in) {
                                return algorithms::compute_fdmt_fft(
                                    in, f_min, f_max, nchans, nsamps, tsamp,
                                    dt_max, dt_min, dt_step, use_box_smearing,
                                    mode, exec, nbeams, fractional_delays);
                            });
        },
        "waterfall"_a.noconvert(), "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a,
        "tsamp"_a, "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1, py::kw_only(),
        "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
        "nbeams"_a = 1, "backend"_a = "cpu", "device"_a = 0,
        "fractional_delays"_a = true,
        R"doc(
        One-shot FFT-domain FDMT.

        Runs the FFT-domain FDMT on an input waterfall array of shape
        ``(nchans, nsamps)`` or ``(nbeams, nchans, nsamps)``, returning a tuple
        ``(dmt, plan)`` where ``dmt`` is a float32 array of shape
        ``(n_delays, n_times)``, or ``(nbeams, n_delays, n_times)`` for a 3-D
        input. ``fractional_delays`` is True by default (see
        :class:`FDMTFFT`); False only for FDMT-equivalence tests.
        )doc");

    mod.def(
        "compute_fdmt_fft",
        [](const py::array& waterfall, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp,
           const py::object& dt_grid, const py::object& dm_grid,
           bool use_box_smearing, std::string_view mode, int nthreads,
           SizeType nbeams, std::string_view backend, int device,
           bool fractional_delays) {
            const auto exec = make_exec(backend, nthreads, device);
            const auto run  = [&](const auto& grid) {
                return one_shot("compute_fdmt_fft", waterfall, nbeams, nchans,
                                nsamps, [&](std::span<const float> in) {
                                    return algorithms::compute_fdmt_fft(
                                        in, f_min, f_max, nchans, nsamps, tsamp,
                                        grid, use_box_smearing, mode, exec,
                                        nbeams, fractional_delays);
                                });
            };
            return with_custom_grid(dt_grid, dm_grid, run);
        },
        "waterfall"_a.noconvert(), "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a,
        "tsamp"_a, py::kw_only(), "dt_grid"_a = py::none(),
        "dm_grid"_a = py::none(), "use_box_smearing"_a = true,
        "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1,
        "backend"_a = "cpu", "device"_a = 0, "fractional_delays"_a = true);

    mod.def(
        "compute_fdmt",
        [](const py::array& waterfall, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp, IndexType dt_max,
           IndexType dt_min, SizeType dt_step, bool use_box_smearing,
           std::string_view mode, int nthreads, SizeType nbeams,
           std::string_view backend, int device) {
            const auto exec = make_exec(backend, nthreads, device);
            return one_shot("compute_fdmt", waterfall, nbeams, nchans, nsamps,
                            [&](std::span<const float> in) {
                                return algorithms::compute_fdmt(
                                    in, f_min, f_max, nchans, nsamps, tsamp,
                                    dt_max, dt_min, dt_step, use_box_smearing,
                                    mode, exec, nbeams);
                            });
        },
        "waterfall"_a.noconvert(), "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a,
        "tsamp"_a, "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1, py::kw_only(),
        "use_box_smearing"_a = true, "mode"_a = "valid", "nthreads"_a = 1,
        "nbeams"_a = 1, "backend"_a = "cpu", "device"_a = 0,
        R"doc(
        One-shot incoherent FDMT.

        Runs the time-domain FDMT on an input waterfall array of shape
        ``(nchans, nsamps)`` or ``(nbeams, nchans, nsamps)``, returning a tuple
        ``(dmt, plan)`` where ``dmt`` is a float32 array of shape
        ``(n_delays, n_times)``, or ``(nbeams, n_delays, n_times)`` for a 3-D
        input.
        )doc");

    mod.def(
        "compute_fdmt",
        [](const py::array& waterfall, float f_min, float f_max,
           SizeType nchans, SizeType nsamps, float tsamp,
           const py::object& dt_grid, const py::object& dm_grid,
           bool use_box_smearing, std::string_view mode, int nthreads,
           SizeType nbeams, std::string_view backend, int device) {
            const auto exec = make_exec(backend, nthreads, device);
            const auto run  = [&](const auto& grid) {
                return one_shot("compute_fdmt", waterfall, nbeams, nchans,
                                nsamps, [&](std::span<const float> in) {
                                    return algorithms::compute_fdmt(
                                        in, f_min, f_max, nchans, nsamps, tsamp,
                                        grid, use_box_smearing, mode, exec,
                                        nbeams);
                                });
            };
            return with_custom_grid(dt_grid, dm_grid, run);
        },
        "waterfall"_a.noconvert(), "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a,
        "tsamp"_a, py::kw_only(), "dt_grid"_a = py::none(),
        "dm_grid"_a = py::none(), "use_box_smearing"_a = true,
        "mode"_a = "valid", "nthreads"_a = 1, "nbeams"_a = 1,
        "backend"_a = "cpu", "device"_a = 0);

    mod.def(
        "add_frb_track",
        [](py::array& waterfall, const FDMTPlan& plan, SizeType dm_idx,
           float amplitude, IndexType toffset, SizeType width) {
            auto wf =
                require_contiguous_array<float>(waterfall, "add_frb_track");
            if (!wf.writeable()) {
                throw py::value_error(
                    "add_frb_track: waterfall must be writeable");
            }
            check_input_shape("add_frb_track", "waterfall", wf, 1,
                              plan.get_nchans(), plan.get_nsamps(),
                              "nchans, nsamps");
            algorithms::add_frb_track(
                std::span<float>(wf.mutable_data(),
                                 static_cast<SizeType>(wf.size())),
                plan, dm_idx, amplitude, toffset, width);
        },
        "waterfall"_a.noconvert(), "plan"_a, "dm_idx"_a, "amplitude"_a = 1.0F,
        "toffset"_a = 0, "width"_a = 1,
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
