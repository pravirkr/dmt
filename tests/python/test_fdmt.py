import numpy as np
import pytest

from dmtlib import libdmt

from ._helpers import check_tail_matches_one_pass, pack_lsb_first

from ._dispersed_pulse import make_dispersed_pulse


class TestFDMT:
    def test_initialise_ones(self) -> None:
        nchans = 500
        nsamples = 1024
        dt_max = 512
        thefdmt = libdmt.FDMT(1000, 1500, nchans, nsamples, 0.001, dt_max)
        waterfall = np.ones((nchans, nsamples), dtype=np.float32)
        dmt_output = thefdmt.execute(waterfall)
        np.testing.assert_equal(
            dmt_output.shape,
            (thefdmt.dt_grid_final.size, thefdmt.plan.dmt_nsamps),
        )
        assert float(np.sum(dmt_output)) > 0.0
        np.testing.assert_allclose(dmt_output[0, 0], nchans, rtol=0, atol=1e-4)

    def test_stepper_bit_exact(self) -> None:
        nchans = 128
        nsamples = 512
        dt_max = 64
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(42)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Synchronous execution
        sync_output = thefdmt.execute(waterfall)

        # Stepper execution (cold history so valid-mode matches one-shot)
        thefdmt.reset_history()
        thefdmt.reset(waterfall)
        thefdmt.advance_until_remaining(0)
        assert thefdmt.is_finished
        step_output = thefdmt.finalize()

        np.testing.assert_allclose(step_output, sync_output, rtol=1e-6, atol=1e-6)

    def test_subband_views_one_level_remaining(self) -> None:
        nchans = 256
        nsamples = 1024
        dt_max = 128
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(123)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        thefdmt.reset(waterfall)
        assert thefdmt.current_level == 0
        assert thefdmt.remaining_levels == thefdmt.total_levels - 1

        # Advance until 1 level before root -> 2 children subbands
        thefdmt.advance_until_remaining(1)
        assert thefdmt.remaining_levels == 1
        assert thefdmt.current_level == thefdmt.total_levels - 2
        assert thefdmt.num_subbands == 2
        assert not thefdmt.is_finished

        sub0 = thefdmt.view_subband(0)
        sub1 = thefdmt.view_subband(1)

        # Verify subband metadata
        assert sub0.subband_idx == 0
        assert sub1.subband_idx == 1
        assert np.isclose(sub0.f_start, 1000.0)
        assert np.isclose(sub0.f_end, sub1.f_start)
        assert np.isclose(sub1.f_end, 1500.0)

        assert sub0.ndt > 0
        assert sub1.ndt > 0
        assert sub0.nsamps == sub1.nsamps

        # Check 2D data views
        assert sub0.data.shape == (sub0.ndt, sub0.nsamps)
        assert sub1.data.shape == (sub1.ndt, sub1.nsamps)

        # Check view_subband_data matches view_subband(s).data
        sub0_data = thefdmt.view_subband_data(0)
        np.testing.assert_array_equal(sub0_data, sub0.data)

        # Resume and finalize
        res = thefdmt.finalize()
        thefdmt.reset_history()
        sync = thefdmt.execute(waterfall)
        np.testing.assert_allclose(res, sync, rtol=1e-6, atol=1e-6)

    def test_custom_dmt_buffer(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 32
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(999)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Allocate custom buffer matching buffer_size
        custom_buf = np.zeros(thefdmt.plan.buffer_size, dtype=np.float32)
        thefdmt.reset(waterfall, dmt=custom_buf)
        thefdmt.advance_until_remaining(1)
        res = thefdmt.finalize()

        thefdmt.reset_history()
        sync = thefdmt.execute(waterfall)
        np.testing.assert_allclose(res, sync, rtol=1e-6, atol=1e-6)
        # Verify that the final result is in custom_buf directly
        np.testing.assert_array_equal(res.ravel(), custom_buf[: res.size])

    def test_stepper_error_handling(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 32
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(101)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Calling advance or view before reset should raise
        with pytest.raises(RuntimeError):
            thefdmt.advance()
        with pytest.raises(RuntimeError):
            thefdmt.view_subband(0)

        # Buffer too small
        undersized_buf = np.zeros(10, dtype=np.float32)
        with pytest.raises(ValueError):
            thefdmt.reset(waterfall, dmt=undersized_buf)

        # Invalid waterfall dimension
        with pytest.raises(ValueError, match="shape"):
            thefdmt.reset(waterfall.ravel())

        # Subband index out of range
        thefdmt.reset(waterfall)
        with pytest.raises(IndexError):
            thefdmt.view_subband(9999)

        # Advancing beyond remaining levels clamps cleanly at root
        thefdmt.advance(100)
        assert thefdmt.is_finished
        assert thefdmt.remaining_levels == 0
        res = thefdmt.finalize()
        thefdmt.reset_history()
        sync = thefdmt.execute(waterfall)
        np.testing.assert_allclose(res, sync, rtol=1e-6, atol=1e-6)

    def test_compute_fdmt_function(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 64
        dt_min = 16
        dt_step = 4

        rng = np.random.default_rng(2025)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        dmt, plan = libdmt.compute_fdmt(
            waterfall,
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_max=dt_max,
            dt_min=dt_min,
            dt_step=dt_step,
        )
        assert plan.dt_min == dt_min
        assert plan.dt_max == dt_max
        assert plan.dt_step == dt_step
        assert dmt.shape == (plan.dt_grid_final.size, plan.dmt_nsamps)

        fdmt_sparse = libdmt.FDMT(
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_max=dt_max,
            dt_min=dt_min,
            dt_step=dt_step,
        )
        sync_sparse = fdmt_sparse.execute(waterfall)
        np.testing.assert_allclose(dmt, sync_sparse, rtol=1e-5, atol=1e-5)

    def test_compute_fdmt_custom_grid(self) -> None:
        nchans = 64
        nsamples = 256

        rng = np.random.default_rng(999)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Test compute_fdmt with dt_grid
        dt_grid = np.array([10, 25, 40, 55], dtype=np.uint64)
        dmt, plan = libdmt.compute_fdmt(
            waterfall, 1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=dt_grid
        )
        assert plan.is_custom_grid
        np.testing.assert_array_equal(plan.dt_grid_final, dt_grid)

        fdmt_dt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=dt_grid)
        sync_dt = fdmt_dt.execute(waterfall)
        np.testing.assert_allclose(dmt, sync_dt, rtol=1e-5, atol=1e-5)

        # Test compute_fdmt with dm_grid
        dm_grid = np.array([5.0, 15.0, 30.0], dtype=np.float32)
        dmt_dm, plan_dm = libdmt.compute_fdmt(
            waterfall, 1000.0, 1500.0, nchans, nsamples, 0.001, dm_grid=dm_grid
        )
        assert plan_dm.is_custom_grid

        fdmt_dm = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dm_grid=dm_grid)
        sync_dm = fdmt_dm.execute(waterfall)
        np.testing.assert_allclose(dmt_dm, sync_dm, rtol=1e-5, atol=1e-5)

    def test_add_frb_track_width(self) -> None:
        # A width-N boxcar dedisperses to a width-N plateau at the target
        # DM, not a taller single spike -- amplitude is per-sample, not
        # accumulated across the width.
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamples, tsamp, dt_max = 64, 512, 0.001, 32
        toffset, width = 150, 3

        plan = libdmt.FDMTPlan(f_min, f_max, nchans, nsamples, tsamp, dt_max, 0)
        grid = plan.dt_grid_final
        dm_idx = int(np.where(grid == 5)[0][0])

        waterfall = np.zeros((nchans, nsamples), dtype=np.float32)
        libdmt.add_frb_track(
            waterfall,
            plan,
            dm_idx,
            amplitude=1.0,
            toffset=toffset,
            width=width,
        )
        fdmt = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            0,
            use_box_smearing=False,
        )
        dmt = fdmt.execute(waterfall)
        np.testing.assert_allclose(
            dmt[dm_idx, toffset : toffset + width],
            float(nchans),
        )
        assert dmt[dm_idx, toffset - 1] == 0.0
        assert dmt[dm_idx, toffset + width] == 0.0

    def test_save_and_load_history(self) -> None:
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamps, tsamp = 16, 64, 0.001
        dt_max = 16

        engine = libdmt.FDMT(
            f_min, f_max, nchans, nsamps, tsamp, dt_max=dt_max, mode="valid"
        )
        assert engine.history_state_size() > engine.plan.tree_history_size > 0

        rng = np.random.default_rng(42)
        wf_a1 = rng.standard_normal((nchans, nsamps)).astype(np.float32)
        wf_a2 = rng.standard_normal((nchans, nsamps)).astype(np.float32)

        # Stream A block 1
        engine.reset_history()
        engine.execute(wf_a1)

        # Save state of stream A
        hist_a = engine.save_history()
        assert isinstance(hist_a, np.ndarray)
        assert hist_a.dtype == np.float32
        assert hist_a.size == engine.history_state_size()

        # Reset engine and run dummy stream B
        engine.reset_history()
        wf_b = rng.standard_normal((nchans, nsamps)).astype(np.float32)
        engine.execute(wf_b)

        # Restore state of stream A and execute block 2
        engine.load_history(hist_a)
        res_interrupted = engine.execute(wf_a2)

        # Compare with unbroken stream A execution
        engine.reset_history()
        engine.execute(wf_a1)
        res_continuous = engine.execute(wf_a2)

        np.testing.assert_allclose(
            res_interrupted, res_continuous, rtol=1e-5, atol=1e-5
        )


class TestFDMTPerformanceParams:
    nchans = 64
    nsamps = 203
    dt_max = 40

    def _make(self, mode: str = "valid", **perf: object) -> libdmt.FDMT:
        return libdmt.FDMT(
            1000.0,
            1500.0,
            self.nchans,
            self.nsamps,
            0.001,
            self.dt_max,
            mode=mode,
            **perf,
        )

    def _make_ref(self, mode: str = "valid") -> libdmt.FDMT:
        # The original unfused, all-float path every variant is checked against.
        return self._make(mode, fuse_levels=0, int_tree=False)

    def test_defaults_and_memory_usage(self) -> None:
        fdmt = self._make()
        assert fdmt.int_tree
        assert 0 <= fdmt.fuse_levels <= fdmt.plan.niters
        ref = self._make_ref()
        assert ref.fuse_levels == 0
        assert not ref.int_tree
        assert self._make(fuse_levels=99).fuse_levels == fdmt.plan.niters
        mem = self._make(fuse_levels=3).memory_usage
        assert mem.total == mem.plan + mem.state + mem.history + mem.workspace
        # Two state halves of the largest level below the root; the root goes
        # straight to the output, which needs exactly dmt_size floats.
        shapes = fdmt.plan.state_shapes
        largest = max(
            int(shapes[level]["nelements"]) for level in range(fdmt.plan.niters)
        )
        assert mem.state == 2 * largest * 4
        assert mem.output == fdmt.plan.dmt_size * 4
        assert mem.workspace > ref.memory_usage.workspace
        assert "workspace=" in repr(mem)

    def test_dm_grid_constructor_accepts_perf_params(self) -> None:
        fdmt = libdmt.FDMT(
            1000.0,
            1500.0,
            self.nchans,
            self.nsamps,
            0.001,
            dt_grid=[0, 2, 5, 9],
            fuse_levels=2,
            int_tree=False,
        )
        assert fdmt.fuse_levels == 2
        assert not fdmt.int_tree

    @pytest.mark.parametrize("nbits", [1, 2, 4, 8, 16])
    @pytest.mark.parametrize("int_tree", [False, True])
    @pytest.mark.parametrize("dt_max", [40, 600])
    def test_packed_matches_float(
        self, nbits: int, int_tree: bool, dt_max: int
    ) -> None:
        # Packed input rounds every level-0 box mean of L samples to f(L)
        # fractional bits (plan.box_mean_bits documents the rule): within
        # sum_c 2**-(f(L_c) + 1) of float input with the same values, and
        # bit-identical with int_tree on or off (dt_max=600 makes boxes long
        # enough to round).
        rng = np.random.default_rng(nbits)
        values = rng.integers(
            0, 2**nbits, size=(self.nchans, self.nsamps), dtype=np.uint32
        )
        packed = pack_lsb_first(values, nbits)
        assert packed.shape == (self.nchans, (self.nsamps * nbits + 7) // 8)

        def make(**perf: object) -> libdmt.FDMT:
            return libdmt.FDMT(
                1000.0, 1500.0, self.nchans, self.nsamps, 0.001, dt_max, **perf
            )

        ref = make(fuse_levels=0, int_tree=False)
        expected = np.array(ref.execute(values.astype(np.float32)))
        ref.reset_history()
        expected_pk = np.array(ref.execute(packed, nbits=nbits))
        got = np.array(make(int_tree=int_tree).execute(packed, nbits=nbits))
        np.testing.assert_array_equal(got, expected_pk)

        plan = ref.plan
        smearing = np.asarray(plan.smearing_grid_final).reshape(-1, self.nchans)
        length = np.abs(smearing).astype(np.int64) + 1
        f = np.zeros_like(length)
        while np.any(3 * 4**f < 50 * length):
            f += (3 * 4**f < 50 * length).astype(np.int64)
        bound = np.sum(2.0 ** -(f + 1.0), axis=1)[:, None]
        assert np.all(np.abs(got - expected) <= bound + 1e-5 * np.abs(expected) + 1e-6)
        assert plan.box_mean_bits == int(f.max())

    def test_uint8_without_nbits_is_rejected(self) -> None:
        fdmt = self._make()
        packed = np.zeros((self.nchans, self.nsamps), dtype=np.uint8)
        with pytest.raises(TypeError):
            fdmt.execute(packed)
        with pytest.raises(TypeError):
            fdmt.execute(packed, 8)
        with pytest.raises(TypeError):
            fdmt.execute(packed.astype(np.float32), nbits=8)
        with pytest.raises(ValueError):
            fdmt.execute(packed, nbits=3)


class TestFDMTUsageContract:
    """Output-buffer reuse, zero-copy views and hard fails for misuse."""

    nchans = 32
    nsamps = 128

    def _make(self, mode: str = "valid", nbeams: int = 1) -> libdmt.FDMT:
        return libdmt.FDMT(
            1000.0,
            1500.0,
            self.nchans,
            self.nsamps,
            0.001,
            32,
            mode=mode,
            nbeams=nbeams,
        )

    def test_out_buffer_is_reused(self) -> None:
        rng = np.random.default_rng(3)
        wf = rng.standard_normal((self.nchans, self.nsamps), dtype=np.float32)
        ref = self._make().execute(wf)
        fdmt = self._make()
        out = np.empty(fdmt.plan.dmt_size, dtype=np.float32)
        got = fdmt.execute(wf, out=out)
        np.testing.assert_array_equal(got, ref)
        assert got.base is out or np.shares_memory(got, out)
        with pytest.raises(ValueError):
            fdmt.execute(wf, out=np.empty(fdmt.plan.dmt_size - 1, np.float32))
        with pytest.raises(TypeError, match="out must have dtype"):
            fdmt.execute(wf, out=np.empty(fdmt.plan.dmt_size, np.float64))

    def test_batched_result_is_a_strided_view(self) -> None:
        nbeams = 3
        rng = np.random.default_rng(4)
        wf = rng.standard_normal((nbeams, self.nchans, self.nsamps), dtype=np.float32)
        fdmt = self._make(nbeams=nbeams)
        assert (self._make().nbeams, fdmt.nbeams) == (1, nbeams)
        out = np.empty(nbeams * fdmt.plan.dmt_size, dtype=np.float32)
        got = fdmt.execute(wf, out=out)
        assert got.shape == (nbeams, fdmt.plan.dmt_ndms, fdmt.plan.dmt_nsamps)
        assert np.shares_memory(got, out)
        for b in range(nbeams):
            np.testing.assert_array_equal(got[b], self._make().execute(wf[b]))

    def test_reset_rejects_unpacked_uint8(self) -> None:
        fdmt = self._make()
        with pytest.raises(TypeError):
            fdmt.reset(np.zeros((self.nchans, self.nsamps), dtype=np.uint8))

    def test_valid_mode_block_must_be_finalized(self) -> None:
        wf = np.ones((self.nchans, self.nsamps), dtype=np.float32)
        fdmt = self._make("valid")
        fdmt.reset(wf)
        fdmt.advance_until_remaining(2)
        with pytest.raises(RuntimeError):  # std::logic_error
            fdmt.reset(wf)
        with pytest.raises(RuntimeError):
            fdmt.execute(wf)
        fdmt.reset_history()
        fdmt.reset(wf)
        fdmt.finalize()
        fdmt.execute(wf)

    @pytest.mark.parametrize("mode", ["full", "roll"])
    def test_modes_without_history_allow_restart(self, mode: str) -> None:
        wf = np.ones((self.nchans, self.nsamps), dtype=np.float32)
        fdmt = self._make(mode)
        fdmt.reset(wf)
        fdmt.advance_until_remaining(2)
        fdmt.reset(wf)
        out = fdmt.finalize()
        assert out.shape == (33, self.nsamps + (32 if mode == "full" else 0))


def test_offgrid_pulse_recovery() -> None:
    """A pulse between DM trials and samples keeps half its matched-filter S/N
    (the lowest here is about 0.66)."""
    f_min, f_max, nchans, dt_max = 1000.0, 1500.0, 64, 64
    nsamps = 4 * dt_max
    fdmt = libdmt.FDMT(f_min, f_max, nchans, nsamps, 1.0, dt_max)
    sigma = fdmt.get_effective_sigma_grid(1)
    for dt in np.linspace(1.0, dt_max - 1.0, 12):
        for phase in np.linspace(0.0, 0.9, 5):
            pulse = make_dispersed_pulse(
                nchans, nsamps, f_min, f_max, dt, nsamps / 2 + phase
            )
            out = fdmt.execute(pulse)
            row = np.unravel_index(np.argmax(out), out.shape)[0]
            ceiling = np.sqrt(np.sum(pulse.astype(np.float64) ** 2))
            recovered = out.max() / sigma[row] / ceiling
            assert 0.5 <= recovered <= 1.0 + 1e-6, (dt, phase)


def test_plan_constructor_exposes_staggered_subbands() -> None:
    nchans, nsamps = 12, 64
    plan = libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, 20, subband_depth=1)
    assert plan.subband_depth == 1
    assert plan.max_fuse_levels == plan.niters - 2
    fdmt = libdmt.FDMT(plan)
    assert fdmt.plan.subband_depth == 1
    rng = np.random.default_rng(3)
    wf = rng.integers(0, 8, (nchans, nsamps)).astype(np.float32)
    fdmt.reset(wf)
    fdmt.advance_until_remaining(1)
    # Two halves of 6 channels, then the staggered central half [3, 9).
    assert fdmt.num_subbands == 3
    views = [fdmt.view_subband(s) for s in range(3)]
    assert [(v.chan_begin, v.chan_end, v.staggered) for v in views] == [
        (0, 6, False),
        (6, 12, False),
        (3, 9, True),
    ]
    dmt = fdmt.finalize()
    reference = libdmt.FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 20)
    np.testing.assert_array_equal(dmt, reference.execute(wf))


def test_fdmt_fft_plan_constructor_exposes_staggered_subbands() -> None:
    nchans, nsamps = 12, 64
    plan = libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, 20, subband_depth=1)
    fft = libdmt.FDMTFFT(plan, use_box_smearing=False, fractional_delays=False)
    assert fft.plan.subband_depth == 1
    rng = np.random.default_rng(4)
    wf = rng.integers(0, 8, (nchans, nsamps)).astype(np.float32)
    fft.reset(wf)
    fft.advance_until_remaining(1)
    assert fft.num_subbands == 3
    views = [fft.view_subband(s) for s in range(3)]
    assert [(v.chan_begin, v.chan_end, v.staggered) for v in views] == [
        (0, 6, False),
        (6, 12, False),
        (3, 9, True),
    ]
    # Rounded delays: the same nodes as the time-domain stepper.
    ref = libdmt.FDMT(plan, use_box_smearing=False)
    ref.reset(wf)
    ref.advance_until_remaining(1)
    for s in range(3):
        np.testing.assert_allclose(
            np.asarray(views[s].data), np.asarray(ref.view_subband(s).data), atol=1e-3
        )


def test_subband_sigma_grid() -> None:
    plan = libdmt.FDMTPlan(1000.0, 1500.0, 12, 64, 0.001, 20, subband_depth=1)
    root = plan.niters
    np.testing.assert_array_equal(
        plan.get_subband_sigma_grid(root, 0, boxcar_width=2),
        plan.get_effective_sigma_grid(2),
    )
    # Staggered subband [3, 9) of six channels, no smearing: sqrt(6 * w).
    level = root - 1
    stag = plan.get_subband_sigma_grid(level, 2, boxcar_width=2, use_box_smearing=False)
    np.testing.assert_allclose(stag, np.sqrt(12.0))
    with pytest.raises(IndexError):
        plan.get_subband_sigma_grid(level, 3)
    # The engine's grids are the plan's, with its own box smearing.
    for smear in (True, False):
        eng = libdmt.FDMT(plan, use_box_smearing=smear)
        for lvl in range(plan.niters + 1):
            for band in range(len(plan.container.dt_grids[lvl])):
                np.testing.assert_array_equal(
                    eng.get_subband_variance_grid(lvl, band, 2),
                    plan.get_subband_variance_grid(lvl, band, 2, smear),
                )
                np.testing.assert_array_equal(
                    eng.get_subband_sigma_grid(lvl, band, 2),
                    plan.get_subband_sigma_grid(lvl, band, 2, smear),
                )


def _usage(u: libdmt.FDMTMemoryUsage) -> tuple:
    return (u.plan, u.state, u.history, u.workspace, u.output)


def test_estimate_memory_matches_instance(backend: str) -> None:
    """FDMT.estimate_memory equals the built instance."""
    args = (1100.0, 1500.0, 128, 1024, 0.001, 100)
    est = libdmt.FDMT.estimate_memory(
        libdmt.FDMTPlan(*args), backend=backend, nbeams=2
    )
    fdmt = libdmt.FDMT(*args, backend=backend, nbeams=2)
    assert _usage(est.usage) == _usage(fdmt.memory_usage)
    assert est.chunk_nsamps == fdmt.chunk_nsamps
    assert (est.host_staging == 0) == (backend == "cpu")

    plan = libdmt.FDMTPlan(1100.0, 1714.0, 1152, 4096, 455.6e-6, 2700)
    full_est = libdmt.FDMT.estimate_memory(plan, backend=backend)
    budget = full_est.usage.total // 2
    est = libdmt.FDMT.estimate_memory(plan, backend=backend, max_memory_bytes=budget)
    fdmt = libdmt.FDMT(plan, backend=backend, max_memory_bytes=budget)
    assert _usage(est.usage) == _usage(fdmt.memory_usage)
    assert est.chunk_nsamps == fdmt.chunk_nsamps < plan.nsamps
    assert est.usage.total <= budget

    dms = np.linspace(0.0, 50.0, 40, dtype=np.float32)
    est = libdmt.FDMT.estimate_memory(
        libdmt.FDMTPlan(1100.0, 1500.0, 128, 1024, 0.001, dm_grid=dms), backend=backend
    )
    fdmt = libdmt.FDMT(1100.0, 1500.0, 128, 1024, 0.001, dm_grid=dms, backend=backend)
    assert _usage(est.usage) == _usage(fdmt.memory_usage)

    with pytest.raises(ValueError, match="max_memory_bytes"):
        libdmt.FDMT.estimate_memory(
            libdmt.FDMTPlan(*args), backend=backend, max_memory_bytes=1024
        )


def test_add_frb_track_and_dt_grid_input_validation() -> None:
    plan = libdmt.FDMTPlan(700.0, 1200.0, 8, 64, 0.001, 16)
    with pytest.raises(TypeError, match="float32"):
        libdmt.add_frb_track(np.zeros((8, 64), dtype=np.float64), plan, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        libdmt.add_frb_track(np.zeros((8, 64), dtype=np.float32, order="F"), plan, 0)
    ro = np.zeros((8, 64), dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        libdmt.add_frb_track(ro, plan, 0)
    with pytest.raises(ValueError, match="integer"):
        libdmt.FDMTPlan(
            700.0, 1200.0, 8, 64, 0.001, dt_grid=np.array([0.5, 1.5], dtype=np.float32)
        )


@pytest.mark.parametrize("nbits", [None, 8])
def test_execute_tail_matches_one_pass(nbits: int | None) -> None:
    check_tail_matches_one_pass(
        lambda n: libdmt.FDMT(1200.0, 1600.0, 16, n, 0.001, 24),
        nsamps=64,
        nbits=nbits,
        rtol=1e-6,
        atol=1e-3,
    )


def test_observability_and_min_memory(backend: str) -> None:
    plan = libdmt.FDMTPlan(700.0, 1400.0, 128, 512, 0.001, 600, mode="valid")
    assert plan.memory_usage > 0
    min_est = libdmt.FDMT.estimate_minimum_memory(plan, backend=backend)
    assert min_est.max_memory_bytes == min_est.usage.total
    assert min_est.max_memory_bytes > 0
    assert isinstance(min_est.selected_path, str) and min_est.selected_path
    fdmt = libdmt.FDMT(plan, backend=backend, max_memory_bytes=min_est.max_memory_bytes)
    assert fdmt.selected_path == min_est.selected_path
    assert isinstance(fdmt.direct_levels, int) and fdmt.direct_levels >= 0
    assert fdmt.max_memory_bytes == min_est.max_memory_bytes
    assert f"Path: {fdmt.selected_path}" in fdmt.summary()
    with pytest.raises(libdmt.MemoryBudgetError):
        libdmt.FDMT(
            plan, backend=backend, max_memory_bytes=min_est.max_memory_bytes - 1
        )
    assert issubclass(libdmt.MemoryBudgetError, ValueError)
