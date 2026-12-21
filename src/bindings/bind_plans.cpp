#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dmt/dmt.hpp"

#include "bindings/bind.hpp"
#include "pybind_utils.hpp"

namespace dmt {
using algorithms::FDMTSubbandView;
using plans::CohFDMTPlan;
using plans::DDMTPlan;
using plans::FDMTComplexity;
using plans::FDMTCoord;
using plans::FDMTCoordGrid;
using plans::FDMTPlan;
using plans::FDMTPlanContainer;
using plans::FDMTShape;
using plans::LevinConfig;

namespace py = pybind11;
using namespace pybind11::literals; // NOLINT

void bind_plans(py::module_& mod) {
    PYBIND11_NUMPY_DTYPE(FDMTShape, nchans, nstaggered, ndt_min, ndt_max,
                         ncoords, ncoords_sum, ncoords_copy, nsamps, nelements,
                         dt_max);
    PYBIND11_NUMPY_DTYPE(FDMTCoord, i_sub, i_dt, nsamps, buf_offset,
                         i_coord_tail, i_coord_head, delay, tail_buf_offset,
                         tail_nsamps, head_buf_offset, head_nsamps,
                         hist_offset);
    py::class_<FDMTComplexity>(mod, "FDMTComplexity")
        .def_readonly("n_dt", &FDMTComplexity::n_dt)
        .def_readonly("n_chans", &FDMTComplexity::n_chans)
        .def_readonly("brute_force_ops", &FDMTComplexity::brute_force_ops)
        .def_readonly("total_tree_nodes", &FDMTComplexity::total_tree_nodes)
        .def_readonly("sum_additions", &FDMTComplexity::sum_additions)
        .def_readonly("copy_nodes", &FDMTComplexity::copy_nodes)
        .def_readonly("ops_ratio", &FDMTComplexity::ops_ratio)
        .def_readonly("operations_by_iteration", &FDMTComplexity::ops_by_iter)
        .def_readonly("nodes_by_iteration", &FDMTComplexity::nodes_by_iter)
        .def("to_string", &FDMTComplexity::to_string)
        .def("__repr__", &FDMTComplexity::to_string);
    py::class_<FDMTCoordGrid>(mod, "FDMTSubDTGrid")
        .def_readonly("dt_grid", &FDMTCoordGrid::dt_grid)
        .def_readonly("ndt", &FDMTCoordGrid::ndt)
        .def_readonly("grid_offset", &FDMTCoordGrid::coord_offset)
        .def_readonly("f_start", &FDMTCoordGrid::f_start)
        .def_readonly("f_end", &FDMTCoordGrid::f_end)
        .def_readonly("chan_begin", &FDMTCoordGrid::chan_begin)
        .def_readonly("chan_end", &FDMTCoordGrid::chan_end)
        .def_readonly("search_rows", &FDMTCoordGrid::search_rows)
        .def_property_readonly("i_sub_tail",
                               [](const FDMTCoordGrid& g) -> py::object {
                                   if (g.i_sub_tail == SIZE_MAX) {
                                       return py::none();
                                   }
                                   return py::int_(g.i_sub_tail);
                               })
        .def_property_readonly("i_sub_head",
                               [](const FDMTCoordGrid& g) -> py::object {
                                   if (g.i_sub_head == SIZE_MAX) {
                                       return py::none();
                                   }
                                   return py::int_(g.i_sub_head);
                               })
        .def_readonly("staggered", &FDMTCoordGrid::staggered);
    py::class_<FDMTSubbandView>(mod, "FDMTSubbandView")
        .def_property_readonly(
            "data",
            [](const py::object& self) {
                const auto& v = self.cast<const FDMTSubbandView&>();
                return py::array_t<float>(
                    {v.ndt, v.nsamps},
                    {v.nsamps * sizeof(float), sizeof(float)}, v.data.data(),
                    self);
            })
        .def_readonly("subband_idx", &FDMTSubbandView::subband_idx)
        .def_readonly("ndt", &FDMTSubbandView::ndt)
        .def_readonly("nsamps", &FDMTSubbandView::nsamps)
        .def_readonly("f_start", &FDMTSubbandView::f_start)
        .def_readonly("f_end", &FDMTSubbandView::f_end)
        .def_readonly("chan_begin", &FDMTSubbandView::chan_begin)
        .def_readonly("chan_end", &FDMTSubbandView::chan_end)
        .def_readonly("staggered", &FDMTSubbandView::staggered)
        .def_property_readonly("dt_grid", [](const FDMTSubbandView& v) {
            return std::vector<IndexType>(v.dt_grid.begin(), v.dt_grid.end());
        });
    py::class_<FDMTPlanContainer>(mod, "FDMTPlanContainer")
        .def_property_readonly("state_shape",
                               [](const FDMTPlanContainer& plan_c) {
                                   return as_pyarray_ref(plan_c.state_shape);
                               })
        .def_property_readonly("coordinates",
                               [](const FDMTPlanContainer& plan_c) {
                                   return as_listof_pyarray(plan_c.coordinates);
                               })
        .def_property_readonly("coordinates_sum",
                               [](const FDMTPlanContainer& plan_c) {
                                   return as_listof_pyarray(
                                       plan_c.coordinates_sum);
                               })
        .def_property_readonly("coordinates_copy",
                               [](const FDMTPlanContainer& plan_c) {
                                   return as_listof_pyarray(
                                       plan_c.coordinates_copy);
                               })
        .def_readonly("dt_grids", &FDMTPlanContainer::grids)
        .def_property_readonly("dt_grid_sub_top",
                               [](const FDMTPlanContainer& plan_c) {
                                   return as_listof_pyarray(
                                       plan_c.dt_grid_sub_top);
                               })
        .def_property_readonly("memory_usage",
                               &FDMTPlanContainer::get_memory_usage);
    py::class_<FDMTPlan>(mod, "FDMTPlan",
                         R"doc(
        Plan for an incoherent Fast Dispersion Measure Transform (FDMT).

        Encodes the delay/DM trial grid, tree geometry, buffer sizes, and
        per-trial variance used by :class:`FDMT` and :class:`FDMTFFT`.

        Parameters
        ----------
        f_min, f_max : float
            Band edges in MHz.
        nchans, nsamps : int
            Number of frequency channels and time samples in each block.
        tsamp : float
            Sampling interval in seconds.
        dt_max, dt_min : int, optional
            Inclusive delay-trial range in samples. ``dt_min`` may be negative.
        dt_step : int, optional
            Spacing of the regular delay grid (default 1).
        mode : {'valid', 'full', 'roll'}, optional
            Output time alignment. ``valid`` is streaming-safe.
        subband_depth : int, optional
            Subband search depth (default 0, full band only). Depth ``d``
            adds, at each depth ``k = 1..d``, the ``2**k - 1`` staggered
            subbands that straddle the boundaries between that depth's
            ``2**k`` tree subbands. At most ``niters - 1``. Engines built
            from the plan (``FDMT(plan)``, ``FDMTFFT(plan)``,
            :class:`FDMTBoxcar`) compute these merges on every block:
            ``execute()`` pays for them and then discards them (only the
            stepper's ``view_subband`` and :class:`FDMTBoxcar` read them),
            and they cap level fusion at ``max_fuse_levels``. Use depth 0
            for plain dedispersion.
        chan_dm : float, optional
            DM (pc cm^-3) the channels were coherently dedispersed to
            (default 0, ordinary filterbank data). Each level-0 box then
            covers only the residual intra-channel sweep at the trial DM,
            centred on the channel's arrival, in every engine built from
            the plan, and outputs lag by :attr:`level0_causal_delay`
            samples. Needs ``mode='valid'``.
        subband_max_snr_loss : float, optional
            Subband DM grids for the subband search (``subband_depth`` > 0).
            0 (default) keeps every subband trial the tree needs. A loss in
            (0, 1) gives each staggered subband its own
            :func:`~dmtlib.grid.generate_dm_grid` trials at that loss (one-sample
            pulses), and has :class:`FDMTBoxcar` score only the tree-subband
            trials nearest such a grid
            (``container.dt_grids[l][i].search_rows``). The full band is never
            pruned. The worst pulses can lose up to about 1.5 times this loss.
        dt_grid, dt_arr, dm_grid, dm_arr : array_like, optional
            Keyword-only custom trial grid. Provide exactly one of these.

        Notes
        -----
        Custom grids are keyword-only so a float DM array is not mistaken
        for ``dt_max``. Unsorted or duplicate trials are sorted and uniqued.
        The tree halves the band top-down, so subbands at any depth differ in
        width by at most one channel (any ``nchans >= 2``).
        :meth:`get_subband_sigma_grid` gives the noise sigma of every row of
        any tree or staggered subband, for S/N on stepper views.
        )doc")
        .def(py::init<float, float, SizeType, SizeType, float, IndexType,
                      IndexType, SizeType, std::string_view, SizeType, double,
                      float>(),
             "f_min"_a, "f_max"_a, "nchans"_a, "nsamps"_a, "tsamp"_a,
             "dt_max"_a, "dt_min"_a = 0, "dt_step"_a = 1, "mode"_a = "valid",
             "subband_depth"_a = 0, "chan_dm"_a = 0.0,
             "subband_max_snr_loss"_a = 0.0F)
        .def(py::init([](float f_min, float f_max, SizeType nchans,
                         SizeType nsamps, float tsamp,
                         const py::object& dt_grid, const py::object& dt_arr,
                         const py::object& dm_grid, const py::object& dm_arr,
                         std::string_view mode, SizeType subband_depth,
                         double chan_dm, float subband_max_snr_loss) {
                 const auto [type, obj] =
                     resolve_custom_grid(dt_grid, dt_arr, dm_grid, dm_arr);
                 if (type == CustomGridType::kDt) {
                     return FDMTPlan(f_min, f_max, nchans, nsamps, tsamp,
                                     extract_dt_grid(obj), mode, subband_depth,
                                     chan_dm, subband_max_snr_loss);
                 }
                 return FDMTPlan(f_min, f_max, nchans, nsamps, tsamp,
                                 extract_dm_grid(obj), mode, subband_depth,
                                 chan_dm, subband_max_snr_loss);
             }),
             py::arg("f_min"), py::arg("f_max"), py::arg("nchans"),
             py::arg("nsamps"), py::arg("tsamp"), py::kw_only(),
             py::arg("dt_grid") = py::none(), py::arg("dt_arr") = py::none(),
             py::arg("dm_grid") = py::none(), py::arg("dm_arr") = py::none(),
             py::arg("mode") = "valid", py::arg("subband_depth") = 0,
             py::arg("chan_dm") = 0.0, py::arg("subband_max_snr_loss") = 0.0F)
        .def_property_readonly("f_min", &FDMTPlan::get_f_min)
        .def_property_readonly("f_max", &FDMTPlan::get_f_max)
        .def_property_readonly(
            "f_ref", &FDMTPlan::get_f_ref,
            "Reference frequency of output times (MHz): f_min, the band's "
            "bottom edge.")
        .def_property_readonly(
            "startup_samples", &FDMTPlan::get_startup_samples,
            "Leading outputs after a cold start (construction or "
            "reset_history) whose input history is incomplete (zero-filled). "
            "They are written; discard or mask them.")
        .def_property_readonly("nchans", &FDMTPlan::get_nchans)
        .def_property_readonly("nsamps", &FDMTPlan::get_nsamps)
        .def_property_readonly("tsamp", &FDMTPlan::get_tsamp)
        .def_property_readonly("dt_max", &FDMTPlan::get_dt_max)
        .def_property_readonly("dt_min", &FDMTPlan::get_dt_min)
        .def_property_readonly("dt_step", &FDMTPlan::get_dt_step)
        .def_property_readonly("mode", &FDMTPlan::get_mode)
        .def_property_readonly("is_custom_grid", &FDMTPlan::is_custom_grid)
        .def_property_readonly("df", &FDMTPlan::get_df)
        .def_property_readonly("niters", &FDMTPlan::get_niters)
        .def_property_readonly("subband_depth", &FDMTPlan::get_subband_depth)
        .def_property_readonly(
            "subband_max_snr_loss", &FDMTPlan::get_subband_max_snr_loss,
            "Target S/N loss of the subband DM grids (0: not pruned).")
        .def_property_readonly(
            "chan_dm", &FDMTPlan::get_chan_dm,
            "DM the channels were coherently dedispersed to (0: ordinary "
            "filterbank data).")
        .def_property_readonly(
            "level0_causal_delay", &FDMTPlan::get_level0_causal_delay,
            "Samples every FDMT output row lags the bottom-edge arrival (0 "
            "unless chan_dm != 0). FDMTBoxcar and FDMTFFTBoxcar subtract it "
            "from candidate times, which give the arrival.")
        .def_property_readonly(
            "level0_boxes",
            [](const FDMTPlan& plan) {
                const auto& boxes = plan.get_level0_boxes();
                py::array_t<int32_t> out(
                    {static_cast<py::ssize_t>(boxes.size()), py::ssize_t{3}});
                auto v = out.mutable_unchecked<2>();
                for (py::ssize_t i = 0; i < v.shape(0); ++i) {
                    const auto& b = boxes[static_cast<SizeType>(i)];
                    v(i, 0)       = b.lag;
                    v(i, 1)       = b.s;
                    v(i, 2)       = b.point;
                }
                return out;
            },
            "chan_dm != 0: (lag, s, point) of every level-0 coordinate; the "
            "row reads input t - lag - s .. t - lag (box smearing) or t - "
            "point (none). Empty (0, 3) when chan_dm == 0.")
        .def_property_readonly("max_fuse_levels",
                               &FDMTPlan::get_max_fuse_levels)
        .def_property_readonly(
            "memory_usage",
            [](const FDMTPlan& plan) {
                return plan.get_container().get_memory_usage();
            },
            "Host memory held by this plan's coordinate and grid tables, in "
            "bytes.")
        .def_property_readonly("container", &FDMTPlan::get_container)
        .def_property_readonly(
            "dt_grid_final",
            [](FDMTPlan& plan) { return as_pyarray(plan.get_dt_grid_final()); })
        .def_property_readonly(
            "dm_grid_final",
            [](FDMTPlan& plan) { return as_pyarray(plan.get_dm_grid_final()); })
        .def(
            "get_dt_grid_final",
            [](FDMTPlan& plan) { return as_pyarray(plan.get_dt_grid_final()); })
        .def(
            "get_dm_grid_final",
            [](FDMTPlan& plan) { return as_pyarray(plan.get_dm_grid_final()); })
        .def_property_readonly("smearing_grid_final",
                               [](FDMTPlan& plan) {
                                   return as_pyarray(
                                       plan.get_smearing_grid_final());
                               })
        .def(
            "trace_dm",
            [](const FDMTPlan& plan, SizeType dm_idx) {
                return as_pyarray(plan.trace_dm(dm_idx));
            },
            py::arg("dm_idx"),
            R"doc(
            Per-channel time shifts (samples) for one DM/dt trial.

            Parameters
            ----------
            dm_idx : int
                Index into the final DM/dt trial grid.

            Returns
            -------
            numpy.ndarray
                Integer shifts of length ``nchans``, relative to the
                unshifted reference channel. Used by :func:`add_frb_track`.
                With ``chan_dm`` set they are each level-0 box's start;
                engines without box smearing read about half a box later
                (:attr:`level0_boxes`).
            )doc")
        .def(
            "get_effective_variance",
            [](const FDMTPlan& plan, SizeType dm_idx, SizeType boxcar_width,
               bool use_box_smearing, const py::object& kill_mask) {
                return plan.get_effective_variance(
                    dm_idx, boxcar_width, use_box_smearing,
                    extract_kill_mask(kill_mask));
            },
            py::arg("dm_idx"), py::arg("boxcar_width") = 1,
            py::arg("use_box_smearing") = true, py::kw_only(),
            py::arg("kill_mask")        = py::none(),
            R"doc(
             Effective noise variance for one DM trial after a boxcar of width W.

             Parameters
             ----------
             dm_idx : int
                 Index into the final trial grid.
             boxcar_width : int, optional
                 Boxcar width in samples (default 1).
             use_box_smearing : bool, optional
                 Include intra-channel smearing in the variance.
             kill_mask : array_like, optional
                 Keyword-only. Per-channel mask as given to the engine
                 (nonzero = keep, 0 = killed). Killed channels read as zero
                 and add no noise. Default ``None``: every channel.

             Returns
             -------
             float
                 Variance of the FDMT output at that trial, for unit-variance
                 input noise.
             )doc")
        .def(
            "get_effective_sigma",
            [](const FDMTPlan& plan, SizeType dm_idx, SizeType boxcar_width,
               bool use_box_smearing, const py::object& kill_mask) {
                return plan.get_effective_sigma(dm_idx, boxcar_width,
                                                use_box_smearing,
                                                extract_kill_mask(kill_mask));
            },
            py::arg("dm_idx"), py::arg("boxcar_width") = 1,
            py::arg("use_box_smearing") = true, py::kw_only(),
            py::arg("kill_mask")        = py::none(),
            "Square root of :meth:`get_effective_variance`.")
        .def(
            "get_effective_variance_grid",
            [](const FDMTPlan& plan, SizeType boxcar_width,
               bool use_box_smearing, const py::object& kill_mask) {
                return as_pyarray(plan.get_effective_variance_grid(
                    boxcar_width, use_box_smearing,
                    extract_kill_mask(kill_mask)));
            },
            py::arg("boxcar_width") = 1, py::arg("use_box_smearing") = true,
            py::kw_only(), py::arg("kill_mask") = py::none(),
            "Noise variance of every DM trial; ``kill_mask`` as for "
            ":meth:`get_effective_variance`.")
        .def(
            "get_effective_sigma_grid",
            [](const FDMTPlan& plan, SizeType boxcar_width,
               bool use_box_smearing, const py::object& kill_mask) {
                return as_pyarray(plan.get_effective_sigma_grid(
                    boxcar_width, use_box_smearing,
                    extract_kill_mask(kill_mask)));
            },
            py::arg("boxcar_width") = 1, py::arg("use_box_smearing") = true,
            py::kw_only(), py::arg("kill_mask") = py::none(),
            "Square root of :meth:`get_effective_variance_grid`.")
        .def(
            "get_subband_variance_grid",
            [](const FDMTPlan& plan, SizeType level, SizeType subband,
               SizeType boxcar_width, bool use_box_smearing,
               const py::object& kill_mask) {
                return as_pyarray(plan.get_subband_variance_grid(
                    level, subband, boxcar_width, use_box_smearing,
                    extract_kill_mask(kill_mask)));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            py::arg("use_box_smearing") = true, py::kw_only(),
            py::arg("kill_mask")        = py::none(),
            R"doc(
            Noise variance of every row of one subband (unit Gaussian input).

            ``level`` and ``subband`` index ``plan.container.dt_grids`` and
            ``FDMT.view_subband()``: tree subbands first, then staggered ones.
            The root (``level=plan.niters, subband=0``) equals
            :meth:`get_effective_variance_grid`. ``kill_mask`` (keyword-only)
            leaves killed channels out, as for
            :meth:`get_effective_variance`; ``FDMT.get_subband_sigma_grid`` and
            ``FDMTFFT.get_subband_sigma_grid`` apply the engine's own box
            smearing (and, on ``FDMTFFT``, its mask).
            )doc")
        .def(
            "get_subband_sigma_grid",
            [](const FDMTPlan& plan, SizeType level, SizeType subband,
               SizeType boxcar_width, bool use_box_smearing,
               const py::object& kill_mask) {
                return as_pyarray(plan.get_subband_sigma_grid(
                    level, subband, boxcar_width, use_box_smearing,
                    extract_kill_mask(kill_mask)));
            },
            py::arg("level"), py::arg("subband"), py::arg("boxcar_width") = 1,
            py::arg("use_box_smearing") = true, py::kw_only(),
            py::arg("kill_mask")        = py::none(),
            "Square root of :meth:`get_subband_variance_grid`: divide a "
            "stepper subband view's rows by it for S/N.")
        .def("get_complexity", &FDMTPlan::get_complexity,
             py::arg("use_box_smearing") = true)
        .def_property_readonly(
            "complexity",
            [](const FDMTPlan& plan) { return plan.get_complexity(true); })
        .def("get_operations_by_iteration",
             &FDMTPlan::get_operations_by_iteration,
             py::arg("use_box_smearing") = true)
        .def_property_readonly("operations_by_iteration",
                               [](const FDMTPlan& plan) {
                                   return plan.get_operations_by_iteration(
                                       true);
                               })
        .def_property_readonly("nodes_by_iteration",
                               &FDMTPlan::get_nodes_by_iteration)
        .def_property_readonly("state_shapes",
                               [](const FDMTPlan& plan) {
                                   return as_pyarray_ref(
                                       plan.get_state_shapes());
                               })
        .def("get_total_operations", &FDMTPlan::get_total_operations,
             py::arg("use_box_smearing") = true)
        .def_property_readonly("total_operations",
                               [](const FDMTPlan& plan) {
                                   return plan.get_total_operations(true);
                               })
        .def("get_total_flops", &FDMTPlan::get_total_flops,
             py::arg("use_box_smearing") = true)
        .def_property_readonly(
            "total_flops",
            [](const FDMTPlan& plan) { return plan.get_total_flops(true); })
        .def("get_theoretical_gflops", &FDMTPlan::get_theoretical_gflops,
             py::arg("use_box_smearing") = true)
        .def_property_readonly("theoretical_gflops",
                               [](const FDMTPlan& plan) {
                                   return plan.get_theoretical_gflops(true);
                               })
        .def_property_readonly("dmt_ndms", &FDMTPlan::get_dmt_ndms)
        .def_property_readonly("dmt_nsamps", &FDMTPlan::get_dmt_nsamps)
        .def_property_readonly("dmt_size", &FDMTPlan::get_dmt_size)
        .def_property_readonly("buffer_size", &FDMTPlan::get_buffer_size)
        .def_property_readonly("history_size", &FDMTPlan::get_history_size)
        .def_property_readonly("tree_history_size",
                               &FDMTPlan::get_tree_history_size)
        .def_property_readonly("box_fraction_bits",
                               &FDMTPlan::get_box_fraction_bits,
                               R"doc(
            Common scale ``B`` of the level-0 box-mean weights
            (``use_box_smearing=True``): ``B = ceil(log2(L_max)) + 2``, with
            ``L_max`` the widest level-0 box. See :attr:`box_weights`.
            )doc")
        .def_property_readonly(
            "box_weights",
            [](const FDMTPlan& plan) {
                return as_pyarray(plan.get_box_weights());
            },
            R"doc(
            Integer box-mean weights for box lengths ``L = 1 .. L_max``
            (entry ``L - 1``), on the common scale ``2**-B``
            (``B = box_fraction_bits``).

            With box smearing each level-0 box of ``L`` samples is averaged:
            its sum times ``box_weights[L - 1] * 2**-B = round(2**b / L) * 2**-b`` with
            ``b = ceil(log2(L)) + 2``: within 1/8 of ``1/L``, so every channel
            contributes its box *mean*, the matched filter for its
            intra-channel smearing (under 0.15% of S/N from the exact mean).
            The weight depends on ``L`` alone, and the integer form keeps
            ``int_tree`` exact.
            )doc")
        .def_property_readonly("box_mean_bits", &FDMTPlan::get_box_mean_bits,
                               R"doc(
            Common fixed-point scale ``F`` of the rounded box means of packed
            low-bit input (``use_box_smearing=True``).

            Packed input holds exact integers, and its level-0 box means are
            kept as integers: the dyadic mean of a box of ``L`` samples (see
            :attr:`box_weights`) is rounded half up to ``f(L)`` fractional
            bits, the smallest ``f`` with ``3 * 4**f >= 50 * L``, and stored in
            units of ``2**-F``, ``F = f(L_max)``. The rounding noise is at most
            2% of the box-mean noise for input with ``sigma >= 0.5`` LSB (S/N
            loss <= 0.5%), and the integer tree (``int_tree``) stays narrow.
            Packed results are bit-identical with ``int_tree`` on and off, and
            within ``2**-(f + 1)`` per channel of float input with the same
            values. Float input (and FDMT-FFT) uses the exact dyadic mean.
            )doc")
        .def("summary", &FDMTPlan::summary, "prefix"_a = "",
             "Human-readable summary of the plan (dimensions, memory, "
             "per-level shapes); each line starts with ``prefix``.");
    py::class_<CohFDMTPlan>(mod, "CohFDMTPlan",
                            R"doc(
        Geometry of a CohFDMT (hybrid coherent + FDMT) search.

        Built from a :class:`CohFDMTConfig`. The coarse coherent DM step is
        the largest for which the residual intra-channel smearing of the
        bottom channel stays below ``smear_tol`` output samples, counting all
        ``nsub * n_p`` channels. Blocks are stateless: advance the read
        position by ``stride_nsamps`` between blocks of ``block_nsamps``
        samples per subband; output sample j of a block starting at raw
        sample s0 is the arrival time at ``f_ref`` of ``s0 * tbin +
        output_time_offset + j * tsamp``.

        Parameters
        ----------
        config : CohFDMTConfig
            The search parameters.
        )doc")
        .def(py::init<const CohFDMTConfig&>(), "config"_a)
        .def_property_readonly("config", &CohFDMTPlan::get_config)
        .def_property_readonly("format", &CohFDMTPlan::get_format)
        .def_property_readonly("f_center", &CohFDMTPlan::get_f_center)
        .def_property_readonly("bw_sub", &CohFDMTPlan::get_bw_sub)
        .def_property_readonly("nsub", &CohFDMTPlan::get_nsub)
        .def_property_readonly("subband_groups",
                               &CohFDMTPlan::get_subband_groups)
        .def_property_readonly("bw", &CohFDMTPlan::get_bw)
        .def_property_readonly("f_min", &CohFDMTPlan::get_f_min)
        .def_property_readonly("f_max", &CohFDMTPlan::get_f_max)
        .def_property_readonly("tbin", &CohFDMTPlan::get_tbin)
        .def_property_readonly("dm_min", &CohFDMTPlan::get_dm_min)
        .def_property_readonly("dm_max", &CohFDMTPlan::get_dm_max)
        .def_property_readonly("n_p", &CohFDMTPlan::get_n_p)
        .def_property_readonly("nchans", &CohFDMTPlan::get_nchans)
        .def_property_readonly("bw_chan", &CohFDMTPlan::get_bw_chan)
        .def_property_readonly(
            "channel_frequencies",
            [](const CohFDMTPlan& p) {
                return as_pyarray(p.get_channel_frequencies());
            },
            "Centre frequency of every fine channel in MHz, ascending "
            "(float64 array of length ``nchans``).")
        .def_property_readonly("tsamp", &CohFDMTPlan::get_tsamp)
        .def_property_readonly("f_ref", &CohFDMTPlan::get_f_ref)
        .def_property_readonly("nbin", &CohFDMTPlan::get_nbin)
        .def_property_readonly("mbin", &CohFDMTPlan::get_mbin)
        .def_property_readonly("noverlap", &CohFDMTPlan::get_noverlap)
        .def_property_readonly("nfft", &CohFDMTPlan::get_nfft)
        .def_property_readonly("block_nsamps", &CohFDMTPlan::get_block_nsamps)
        .def_property_readonly("stride_nsamps", &CohFDMTPlan::get_stride_nsamps)
        .def_property_readonly("overlap_nsamps",
                               &CohFDMTPlan::get_overlap_nsamps)
        .def_property_readonly("msamp", &CohFDMTPlan::get_msamp)
        .def_property_readonly("output_nsamps", &CohFDMTPlan::get_output_nsamps)
        .def_property_readonly(
            "lead_in_nsamps", &CohFDMTPlan::get_lead_in_nsamps,
            "Output samples each block repeats from the previous one (0 on a "
            "plain plan; ``max_boxcar - 1`` on ``CohFDMTBoxcar.plan``).")
        .def_property_readonly(
            "useful_fraction", &CohFDMTPlan::get_useful_fraction,
            "Share of the block (excluding any extra FFT blocks added for the "
            "search lead-in) that is valid output: the quantity checked "
            "against ``CohFDMTConfig.min_useful_fraction``.")
        .def_property_readonly("output_time_offset",
                               &CohFDMTPlan::get_output_time_offset)
        .def_property_readonly(
            "subband_read_offsets",
            [](const CohFDMTPlan& p) {
                return as_pyarray_ref(p.get_subband_read_offsets());
            },
            "Raw samples by which each subband's read position follows the "
            "block start, in input order (0 for the earliest-read subband; "
            "all 0 without ``skewed_input``).")
        .def("input_size", &CohFDMTPlan::get_input_size, "igroup"_a = 0,
             "Bytes of subband group ``igroup`` per block.")
        .def_property_readonly("dm_grid_coh",
                               [](const CohFDMTPlan& p) {
                                   return as_pyarray_ref(p.get_dm_grid_coh());
                               })
        .def_property_readonly("dm_step_coh", &CohFDMTPlan::get_dm_step_coh)
        .def_property_readonly("ndm_coh", &CohFDMTPlan::get_ndm_coh)
        .def_property_readonly("ndm_fine", &CohFDMTPlan::get_ndm_fine)
        .def_property_readonly("fine_dt_max", &CohFDMTPlan::get_fine_dt_max)
        .def_property_readonly("fdmt_nsamps", &CohFDMTPlan::get_fdmt_nsamps,
                               "Time samples of the fine FDMT's input window.")
        .def_property_readonly(
            "fdmt_window_start", &CohFDMTPlan::get_fdmt_window_start,
            "Aligned-frame sample where the fine FDMT's input window starts "
            "(negative: samples before the block are zero).")
        .def_property_readonly(
            "row_offsets",
            [](const CohFDMTPlan& p) {
                return as_pyarray_ref(p.get_row_offsets());
            },
            "Start of each fine row's output in its FDMT output row.")
        .def_property_readonly(
            "channel_taper",
            [](const CohFDMTPlan& p) {
                return as_pyarray_ref(p.get_channel_taper());
            },
            "Channel response ``|H(f)|`` on the ``mbin`` bins of a channel "
            "(DC-centred).")
        .def_property_readonly(
            "dm_grid_final",
            [](const CohFDMTPlan& p) {
                return as_pyarray_ref(p.get_dm_grid_final());
            },
            "DM of every output row: ``ndm_coh`` blocks of ``ndm_fine`` rows, "
            "coarse-major. Each block spans its coarse trial's fine window, "
            "and neighbouring windows overlap, so the grid increases within a "
            "block and steps back at the next one (piecewise monotonic): "
            "sort, or search per block, where one increasing DM axis is "
            "needed.")
        .def_property_readonly(
            "row_owned",
            [](const CohFDMTPlan& p) {
                return as_pyarray_ref(p.get_row_owned());
            },
            "uint8 flag of every output row (``dm_grid_final`` order): 1 if "
            "the row owns its DM. Neighbouring coarse windows overlap; trial "
            "k owns its fine rows of delay dt with -h < dt <= h (h = half "
            "the coarse step in fine delay samples; trial 0 also owns "
            "dt = -h), so each DM in [dm_min, dm_max] has one owner. Every "
            "row is searched; use the flag to sift candidates.")
        .def("get_dm", &CohFDMTPlan::get_dm, "idm_coh"_a, "idm_fine"_a,
             "DM of output row (``idm_coh``, ``idm_fine``) in double "
             "precision: ``dm_grid_final[idm_coh * ndm_fine + idm_fine]`` "
             "without its float32 rounding. Raises ``IndexError`` for a row "
             "outside the grid.")
        .def_property_readonly("ndm", &CohFDMTPlan::get_ndm)
        .def_property_readonly("max_delay", &CohFDMTPlan::get_max_delay)
        .def_property_readonly("intra_channel_smear",
                               &CohFDMTPlan::get_intra_channel_smear)
        .def_property_readonly("dmt_ndms", &CohFDMTPlan::get_dmt_ndms)
        .def_property_readonly("dmt_nsamps", &CohFDMTPlan::get_dmt_nsamps)
        .def_property_readonly("dmt_size", &CohFDMTPlan::get_dmt_size)
        .def_property_readonly("buffer_size", &CohFDMTPlan::get_buffer_size)
        .def_property_readonly("fdmt_plan", &CohFDMTPlan::get_fdmt_plan,
                               py::return_value_policy::reference_internal)
        .def(
            "get_channel_shifts",
            [](const CohFDMTPlan& p, SizeType idm_coh) {
                const auto s = p.get_channel_shifts(idm_coh);
                return as_pyarray(std::vector<IndexType>(s.begin(), s.end()));
            },
            "idm_coh"_a,
            "Inter-channel shifts (samples) of every channel at a coarse "
            "trial.")
        .def(
            "get_effective_variance_grid",
            [](const CohFDMTPlan& plan, SizeType boxcar_width,
               const py::object& live) {
                return as_pyarray(plan.get_effective_variance_grid(
                    boxcar_width, extract_kill_mask(live)));
            },
            "boxcar_width"_a = 1, "live"_a = py::none(),
            "Output noise variance of every row after a boxcar of "
            "``boxcar_width`` samples (Gaussian noise, normalize=True), "
            "including the channel filter's lag correlation, summed over "
            "the ``live`` channels (None: all; e.g. "
            "``CohFDMT.block_stats()['live']``).")
        .def(
            "get_effective_sigma_grid",
            [](const CohFDMTPlan& plan, SizeType boxcar_width,
               const py::object& live) {
                return as_pyarray(plan.get_effective_sigma_grid(
                    boxcar_width, extract_kill_mask(live)));
            },
            "boxcar_width"_a = 1, "live"_a = py::none(),
            "Square root of :meth:`get_effective_variance_grid`.")
        .def(
            "get_cumulative_count_grid",
            [](const CohFDMTPlan& plan) {
                return as_pyarray(plan.get_cumulative_count_grid());
            },
            "DC gain of every row: the output for a unit constant input, the "
            "sum over channels of box-mean weight times box length (about "
            "``nchans``).")
        .def(
            "get_lag_correlation",
            [](const CohFDMTPlan& plan, SizeType max_lag) {
                return as_pyarray(plan.get_lag_correlation(max_lag));
            },
            "max_lag"_a,
            "Correlation coefficient of detected noise within a channel at "
            "lags 0..max_lag.")
        .def("memory_estimate", &CohFDMTPlan::get_memory_estimate,
             "Rough engine memory in bytes, by kind "
             "(:class:`CohFDMTMemoryUsage`), "
             "from the plan alone: a lower bound. "
             "``CohFDMT.estimate_memory(config)`` gives the exact figure for a "
             "backend.")
        .def("summary", &CohFDMTPlan::summary,
             "Human-readable summary of the CohFDMT plan.");

    py::class_<plans::CohFDMTMemoryUsage>(mod, "CohFDMTMemoryUsage", R"doc(
        Memory of a :class:`CohFDMT` engine, in bytes
        (:attr:`CohFDMT.memory_usage`, :meth:`CohFDMT.estimate_memory`,
        :attr:`CohFDMTPlanEstimate.memory`,
        :attr:`CohFDMTBoxcarMemoryUsage.transform`).

        ``output`` (the caller-side result buffer), ``pinned``, ``host_pinned``
        and ``host_staging`` are reported alongside ``total`` and are not part
        of ``total``.
        )doc")
        .def_readonly("spectrum", &plans::CohFDMTMemoryUsage::spectrum)
        .def_readonly("waterfall", &plans::CohFDMTMemoryUsage::waterfall)
        .def_readonly("fdmt", &plans::CohFDMTMemoryUsage::fdmt)
        .def_readonly("workspace", &plans::CohFDMTMemoryUsage::workspace)
        .def_readonly("output", &plans::CohFDMTMemoryUsage::output)
        .def_readonly("pinned", &plans::CohFDMTMemoryUsage::pinned)
        .def_readonly("host_pinned", &plans::CohFDMTMemoryUsage::host_pinned)
        .def_readonly("host_staging", &plans::CohFDMTMemoryUsage::host_staging)
        .def_property_readonly("total", &plans::CohFDMTMemoryUsage::total)
        .def(
            "__eq__",
            [](const plans::CohFDMTMemoryUsage& a,
               const plans::CohFDMTMemoryUsage& b) {
                return a.spectrum == b.spectrum && a.waterfall == b.waterfall &&
                       a.fdmt == b.fdmt && a.workspace == b.workspace &&
                       a.output == b.output && a.pinned == b.pinned &&
                       a.host_pinned == b.host_pinned &&
                       a.host_staging == b.host_staging;
            },
            py::is_operator())
        .def("__repr__", [](const plans::CohFDMTMemoryUsage& m) {
            return fmt::format(
                "CohFDMTMemoryUsage(spectrum={}, waterfall={}, fdmt={}, "
                "workspace={}, total={}, output={}, pinned={}, "
                "host_pinned={}, host_staging={})",
                m.spectrum, m.waterfall, m.fdmt, m.workspace, m.total(),
                m.output, m.pinned, m.host_pinned, m.host_staging);
        });

    py::class_<LevinConfig>(mod, "LevinConfig",
                            R"doc(
        Configuration parameters for generating an optimal Lina Levin DM trial grid.

        Parameters
        ----------
        dm_start : float
            Minimum DM trial (pc cm^-3).
        dm_end : float
            Maximum DM trial (pc cm^-3).
        pulse_width : float
            Intrinsic pulse width in seconds.
        tol : float
            Pulse-broadening tolerance factor (> 1.0, typically 1.10 - 1.25).
        piecewise_uniform : bool, optional
            Use the DDplan-style piecewise-uniform grid
            (:meth:`DDMTPlan.generate_levin_dm_grid_piecewise`): uniform
            segments where the Levin step doubles, never coarser than Levin.
            Lets :class:`DDMTFFT` run its NUFFT on every segment. Default
            False.
        )doc")
        .def(py::init([](float dm_start, float dm_end, float pulse_width,
                         float tol, bool piecewise_uniform) {
                 return LevinConfig{.dm_start          = dm_start,
                                    .dm_end            = dm_end,
                                    .pulse_width       = pulse_width,
                                    .tol               = tol,
                                    .piecewise_uniform = piecewise_uniform};
             }),
             "dm_start"_a, "dm_end"_a, "pulse_width"_a, "tol"_a = 1.25F,
             "piecewise_uniform"_a = false)
        .def_readwrite("dm_start", &LevinConfig::dm_start)
        .def_readwrite("dm_end", &LevinConfig::dm_end)
        .def_readwrite("pulse_width", &LevinConfig::pulse_width)
        .def_readwrite("tol", &LevinConfig::tol)
        .def_readwrite("piecewise_uniform", &LevinConfig::piecewise_uniform);

    py::class_<DDMTPlan>(mod, "DDMTPlan",
                         R"doc(
        Plan for brute-force incoherent dedispersion (DDMT).

        Stores the DM trial list and the per-channel delay table used by
        :class:`DDMT`.

        Parameters
        ----------
        f_min, f_max : float
            Band edges in MHz.
        nchans : int
            Number of frequency channels.
        tsamp : float
            Sampling interval in seconds.
        dm_max, dm_step : float
            Regular DM grid (pc cm^-3). Ignored when ``dm_arr`` or ``levin`` is given.
        dm_min : float, optional
            Lowest DM trial (default 0).
        dm_arr : numpy.ndarray, optional
            Explicit DM trial list.
        levin : LevinConfig, optional
            Lina Levin optimal grid configuration.
        f_ref : float, optional
            Keyword-only. Reference frequency of the output times in MHz
            (default ``None``: ``f_min``); see :class:`DDMT`.
        kill_mask : array_like, optional
            Keyword-only. One bool/integer per channel (0 = killed), as on
            :class:`DDMT`.
        )doc")
        .def(py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                         float dm_max, float dm_step, float dm_min,
                         SizeType nbits, std::optional<float> f_ref,
                         const py::object& kill_mask) {
                 const auto mask = extract_kill_mask(kill_mask);
                 return DDMTPlan(f_min, f_max, nchans, tsamp, dm_max, dm_step,
                                 dm_min, nbits, mask, f_ref);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_max"_a,
             "dm_step"_a, "dm_min"_a = 0.0F, "nbits"_a = 32, py::kw_only(),
             "f_ref"_a = py::none(), "kill_mask"_a = py::none())
        .def(py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                         const py::array_t<float>& dm_arr, SizeType nbits,
                         std::optional<float> f_ref,
                         const py::object& kill_mask) {
                 const auto dms  = copy_native_1d<float>(dm_arr, "dm_arr");
                 const auto mask = extract_kill_mask(kill_mask);
                 return DDMTPlan(f_min, f_max, nchans, tsamp, dms, nbits, mask,
                                 f_ref);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_arr"_a,
             "nbits"_a = 32, py::kw_only(), "f_ref"_a = py::none(),
             "kill_mask"_a = py::none())
        .def(py::init([](float f_min, float f_max, SizeType nchans, float tsamp,
                         const LevinConfig& levin, SizeType nbits,
                         std::optional<float> f_ref,
                         const py::object& kill_mask) {
                 const auto mask = extract_kill_mask(kill_mask);
                 return DDMTPlan(f_min, f_max, nchans, tsamp, levin, nbits,
                                 mask, f_ref);
             }),
             "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "levin"_a,
             "nbits"_a = 32, py::kw_only(), "f_ref"_a = py::none(),
             "kill_mask"_a = py::none())
        .def("summary", &DDMTPlan::summary,
             "Human-readable summary of the DDMT plan.")
        .def_static(
            "generate_levin_dm_grid",
            [](float dm_start, float dm_end, float tsamp, float pulse_width,
               float f_min, float f_max, SizeType nchans, float tol) {
                return as_pyarray(DDMTPlan::generate_levin_dm_grid(
                    dm_start, dm_end, tsamp, pulse_width, f_min, f_max, nchans,
                    tol));
            },
            "dm_start"_a, "dm_end"_a, "tsamp"_a, "pulse_width"_a, "f_min"_a,
            "f_max"_a, "nchans"_a, "tol"_a = 1.25F)
        .def_static(
            "generate_levin_dm_grid_piecewise",
            [](float dm_start, float dm_end, float tsamp, float pulse_width,
               float f_min, float f_max, SizeType nchans, float tol,
               SizeType min_run) {
                return as_pyarray(DDMTPlan::generate_levin_dm_grid_piecewise(
                    dm_start, dm_end, tsamp, pulse_width, f_min, f_max, nchans,
                    tol, min_run));
            },
            "dm_start"_a, "dm_end"_a, "tsamp"_a, "pulse_width"_a, "f_min"_a,
            "f_max"_a, "nchans"_a, "tol"_a = 1.25F, "min_run"_a = 32,
            R"doc(
            DDplan-style piecewise-uniform Levin grid.

            The DM range is split where the Levin step doubles; each segment
            is uniformly spaced at the smallest Levin step inside it (never
            coarser than :meth:`generate_levin_dm_grid`, typically 1.2-1.4x
            its trials) and holds at least ``min_run`` trials.
            :class:`DDMTFFT` detects the segments and runs one NUFFT per
            segment instead of the brute-force sum.
            )doc")
        .def_property_readonly("f_min", &DDMTPlan::get_f_min)
        .def_property_readonly("f_max", &DDMTPlan::get_f_max)
        .def_property_readonly(
            "f_ref", &DDMTPlan::get_f_ref,
            "Reference frequency of output times (MHz): the constructor's "
            "f_ref: f_min (the default, the bottom band edge, as for FDMT) or "
            "f_max (the top band edge). Channels are sampled at their "
            "centres.")
        .def_property_readonly(
            "time_offset", &DDMTPlan::get_time_offset,
            "Input-sample offset of the output times: output sample k (from "
            "the start of the stream) is the sum for f_ref arrival at input "
            "sample k + time_offset; 0 when f_ref == f_max. Shared by DDMT, "
            "SDMT and DDMTFFT; independent of the kill mask.")
        .def_property_readonly("nchans", &DDMTPlan::get_nchans)
        .def_property_readonly("tsamp", &DDMTPlan::get_tsamp)
        .def_property_readonly("nbits", &DDMTPlan::get_nbits)
        .def_property_readonly(
            "max_delay", &DDMTPlan::get_max_delay,
            "Largest integer sample delay across all (DM, channel) pairs "
            "(streaming warm-up length; independent of kill_mask).")
        .def("delay", &DDMTPlan::delay, "idm"_a, "chan"_a,
             "Integer sample delay for trial index ``idm`` and channel "
             "``chan``.")
        .def_property_readonly(
            "delay_table",
            [](const DDMTPlan& plan) {
                const auto ndm    = plan.get_container().dm_arr.size();
                const auto nchans = plan.get_nchans();
                auto table        = plan.compute_delay_table();
                py::array_t<SizeType> arr({static_cast<py::ssize_t>(ndm),
                                           static_cast<py::ssize_t>(nchans)});
                if (!table.empty()) {
                    std::memcpy(arr.mutable_data(), table.data(),
                                table.size() * sizeof(SizeType));
                }
                return arr;
            },
            "On-demand 2-D uint64 delay table of shape ``(ndm, nchans)``. "
            "Computed on access; engines do not store this table on host.")
        .def_property_readonly(
            "dm_arr",
            [](const DDMTPlan& plan) { return as_pyarray(plan.get_dm_arr()); })
        .def_property_readonly(
            "dm_grid",
            [](const DDMTPlan& plan) { return as_pyarray(plan.get_dm_grid()); })
        .def_property_readonly(
            "fractional_delay_table",
            [](const DDMTPlan& plan) {
                return as_pyarray(plan.get_fractional_delay_table());
            },
            "Per-channel d(delay)/d(DM) in samples per pc cm^-3: "
            "K (f_c^-2 - f_ref^-2) / tsamp, negative above f_ref. The "
            "integer delay of trial dm is time_offset + round(dm * rate).")
        .def_property(
            "kill_mask",
            [](const DDMTPlan& plan) {
                return as_pyarray(plan.get_kill_mask());
            },
            [](DDMTPlan& plan, const py::object& mask) {
                if (mask.is_none()) {
                    throw py::type_error(
                        "kill_mask must be a 1-D bool or integer array");
                }
                plan.set_kill_mask(extract_kill_mask(mask));
            },
            "Per-channel mask (bool or any integer dtype; stored as uint8). "
            "0 drops the channel; any nonzero value is kept and stored as 1. "
            "Floats raise TypeError. A plan owned by an engine rejects "
            "changes. Non-contiguous views are read in logical order.")
        .def_property_readonly("effective_variance",
                               &DDMTPlan::get_effective_variance)
        .def_property_readonly("effective_sigma",
                               &DDMTPlan::get_effective_sigma)
        .def_property_readonly("effective_variance_grid",
                               [](const DDMTPlan& plan) {
                                   return as_pyarray(
                                       plan.get_effective_variance_grid());
                               })
        .def_property_readonly(
            "effective_sigma_grid", [](const DDMTPlan& plan) {
                return as_pyarray(plan.get_effective_sigma_grid());
            });

    // Trial grids (dmt/common/dm_grids.hpp).
    const auto grid_config = [](double f_min, double f_max, SizeType nchans,
                                double tsamp, double pulse_width) {
        plans::DMGridConfig c;
        c.f_min       = f_min;
        c.f_max       = f_max;
        c.nchans      = nchans;
        c.tsamp       = tsamp;
        c.pulse_width = pulse_width;
        return c;
    };
    mod.def(
        "generate_dm_grid",
        [grid_config](double f_min, double f_max, SizeType nchans, double tsamp,
                      double dm_min, double dm_max, double pulse_width,
                      double max_snr_loss, std::optional<double> tol,
                      double chan_dm, const py::object& kill_mask,
                      bool piecewise, SizeType min_run, bool box_smearing) {
            auto c = grid_config(f_min, f_max, nchans, tsamp, pulse_width);
            c.max_snr_loss = max_snr_loss;
            c.tol          = tol.value_or(0.0);
            c.chan_dm      = chan_dm;
            c.kill_mask    = extract_kill_mask(kill_mask);
            c.piecewise    = piecewise;
            c.min_run      = min_run;
            c.box_smearing = box_smearing;
            return as_pyarray(plans::generate_dm_grid(c, dm_min, dm_max));
        },
        "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_min"_a, "dm_max"_a,
        py::kw_only(), "pulse_width"_a = 0.0, "max_snr_loss"_a = 0.05,
        "tol"_a = py::none(), "chan_dm"_a = 0.0, "kill_mask"_a = py::none(),
        "piecewise"_a = false, "min_run"_a = 32, "box_smearing"_a = true,
        R"doc(
        Trial DMs (pc cm^-3) from ``dm_min`` to ``dm_max``, ascending, by
        dmt's S/N-loss rule (``dmt::plans::generate_dm_grid``).

        Trials are spaced so a pulse halfway between two keeps
        ``1 - max_snr_loss`` of its S/N after the boxcar search, modelled over
        every channel: dispersion misalignment, intra-channel and FDMT box
        smearing at ``|DM - chan_dm|``, sampling, the boxcar widths and the
        noise they add.

        Parameters
        ----------
        f_min, f_max : float
            Band edges (MHz).
        nchans : int
            Number of channels.
        tsamp : float
            Sampling interval (s).
        dm_min, dm_max : float
            DM range (pc cm^-3). Negative DMs are allowed; with ``chan_dm``
            0 they mirror the positive trials.
        pulse_width : float, optional
            Intrinsic pulse width (s); 0 (default): only the sampling time
            broadens the pulse.
        max_snr_loss : float, optional
            Largest fractional S/N loss between trials, in (0, 1) (default
            0.05).
        tol : float, optional
            Broadening tolerance (> 1); when given,
            ``max_snr_loss = 1 - 1 / tol``.
        chan_dm : float, optional
            DM the channels were coherently dedispersed to (default 0, none);
            trials get denser around it.
        kill_mask : array_like, optional
            Channels in use (nonzero keep, 0 dead), ``nchans`` long.
        piecewise : bool, optional
            Piecewise-uniform segments for :class:`DDMTFFT` (split where the
            step halves or doubles, never coarser than the plain grid).
        min_run : int, optional
            Shortest uniform segment when ``piecewise`` (default 32).
        box_smearing : bool, optional
            Model FDMT's level-0 box smearing (default ``True``). Set
            ``False`` for DDMT, SDMT, DDMTFFT, or FDMT without box smearing.

        Returns
        -------
        numpy.ndarray
            float64 trial DMs from ``dm_min`` to ``dm_max`` (a piecewise grid
            may end just past ``dm_max``).
        )doc");
    mod.def(
        "generate_levin_dm_grid",
        [grid_config](double f_min, double f_max, SizeType nchans, double tsamp,
                      double dm_min, double dm_max, double pulse_width,
                      double tol, bool piecewise, SizeType min_run) {
            auto c      = grid_config(f_min, f_max, nchans, tsamp, pulse_width);
            c.tol       = tol;
            c.piecewise = piecewise;
            c.min_run   = min_run;
            return as_pyarray(plans::generate_levin_dm_grid(c, dm_min, dm_max));
        },
        "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a, "dm_min"_a, "dm_max"_a,
        py::kw_only(), "pulse_width"_a = 0.0, "tol"_a = 1.25,
        "piecewise"_a = false, "min_run"_a = 32,
        R"doc(
        Trial DMs from ``dm_min`` (>= 0) to ``dm_max`` by the Levin (2012)
        rule, as in Heimdall (``dmt::plans::generate_levin_dm_grid``).

        Smearing and sweep from the band centre (a straight-line sweep, so
        too sparse on very wide bands), broadening bounded by ``tol``
        (default 1.25). Computed in float like
        :meth:`DDMTPlan.generate_levin_dm_grid` (``piecewise``:
        :meth:`DDMTPlan.generate_levin_dm_grid_piecewise`, at least
        ``min_run`` trials per segment), and ends at the first trial at or
        past ``dm_max``. Units as :func:`~dmtlib.grid.generate_dm_grid`.

        Parameters
        ----------
        f_min, f_max : float
            Band edges (MHz).
        nchans : int
            Number of channels.
        tsamp : float
            Sampling interval (s).
        dm_min, dm_max : float
            DM range (pc cm^-3), with ``dm_min >= 0``.
        pulse_width : float, optional
            Intrinsic pulse width (s); 0 (default): only the sampling time
            broadens the pulse.
        tol : float, optional
            Broadening tolerance (> 1, default 1.25).
        piecewise : bool, optional
            Piecewise-uniform segments for :class:`DDMTFFT`.
        min_run : int, optional
            Shortest uniform segment when ``piecewise`` (default 32).

        Returns
        -------
        numpy.ndarray
            float64 trial DMs by the Levin (2012) rule.
        )doc");
    mod.def(
        "calculate_snr_loss",
        [grid_config](const py::object& trial_dms, const py::object& dm_test,
                      double f_min, double f_max, SizeType nchans, double tsamp,
                      double pulse_width, double chan_dm,
                      const py::object& kill_mask,
                      bool box_smearing) -> py::object {
            auto c      = grid_config(f_min, f_max, nchans, tsamp, pulse_width);
            c.chan_dm   = chan_dm;
            c.kill_mask = extract_kill_mask(kill_mask);
            c.box_smearing = box_smearing;
            using Arr =
                py::array_t<double, py::array::c_style | py::array::forcecast>;
            const auto trials = Arr::ensure(trial_dms);
            const auto tests  = Arr::ensure(dm_test);
            if (!trials || trials.ndim() != 1 || !tests) {
                throw py::type_error(
                    "calculate_snr_loss: trial_dms must be a 1-D array and "
                    "dm_test a number or array of numbers");
            }
            const auto loss = plans::calculate_snr_loss(
                c, {trials.data(), static_cast<SizeType>(trials.size())},
                {tests.data(), static_cast<SizeType>(tests.size())});
            if (tests.ndim() == 0) {
                return py::float_(loss.front());
            }
            std::vector<py::ssize_t> shape(tests.shape(),
                                           tests.shape() + tests.ndim());
            Arr out(shape);
            std::ranges::copy(loss, out.mutable_data());
            return out;
        },
        "trial_dms"_a, "dm_test"_a, "f_min"_a, "f_max"_a, "nchans"_a, "tsamp"_a,
        py::kw_only(), "pulse_width"_a = 0.0, "chan_dm"_a = 0.0,
        "kill_mask"_a = py::none(), "box_smearing"_a = true,
        R"doc(
        Expected fractional S/N loss of pulses at ``dm_test`` searched with
        the trials ``trial_dms`` (sorted ascending), on the model of
        :func:`generate_dm_grid` (``dmt::plans::calculate_snr_loss``):
        ``1 - S/N at the nearest trial / S/N on a trial``.

        Parameters
        ----------
        trial_dms : array_like
            Sorted 1-D trial DMs.
        dm_test : float or array_like
            True DM(s) of the pulse (pc cm^-3).
        f_min, f_max, nchans, tsamp
            Band (MHz) and sampling (s), as :func:`generate_dm_grid`.
        pulse_width : float, optional
            Intrinsic pulse width (s); 0 (default): only the sampling time
            broadens the pulse.
        chan_dm : float, optional
            DM the channels were coherently dedispersed to (default 0).
        kill_mask : array_like, optional
            Channels in use (nonzero keep, 0 dead).
        box_smearing : bool, optional
            Model FDMT's level-0 box smearing (default ``True``). Set
            ``False`` for DDMT, SDMT, DDMTFFT, or FDMT without box smearing.

        Returns
        -------
        float or numpy.ndarray
            Loss in [0, 1) per test DM (0: no loss), shaped like ``dm_test``.
        )doc");
}

} // namespace dmt
