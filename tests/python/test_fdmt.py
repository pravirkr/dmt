import numpy as np
import pytest

from dmtlib import libdmt

try:
    from ._helpers import pack_lsb_first
except ImportError:
    from _helpers import pack_lsb_first


def frb_track_gain(plan: libdmt.FDMTPlan, dm_idx: int, use_box_smearing: bool) -> float:
    """FDMT output of add_frb_track's unit impulses: each channel adds its
    level-0 box-mean weight (``plan.box_weights``), or 1 without smearing."""
    nchans = plan.nchans
    if not use_box_smearing:
        return float(nchans)
    smearing = np.asarray(plan.smearing_grid_final).reshape(-1, nchans)[dm_idx]
    length = np.abs(smearing).astype(np.int64) + 1
    table = np.asarray(plan.box_weights, dtype=np.float64)
    return float(np.sum(table[length - 1]) * 2.0**-plan.box_fraction_bits)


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

    def test_subband_views_two_levels_remaining(self) -> None:
        nchans = 256
        nsamples = 1024
        dt_max = 128
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(456)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        thefdmt.reset(waterfall)
        thefdmt.advance_until_remaining(2)

        assert thefdmt.remaining_levels == 2
        assert thefdmt.num_subbands == 4

        # Verify contiguous frequency coverage across the 4 subbands
        subbands = [thefdmt.view_subband(s) for s in range(4)]
        assert np.isclose(subbands[0].f_start, 1000.0)
        for s in range(3):
            assert np.isclose(subbands[s].f_end, subbands[s + 1].f_start)
        assert np.isclose(subbands[3].f_end, 1500.0)

        # Check shapes
        for s in range(4):
            assert subbands[s].data.shape == (subbands[s].ndt, subbands[s].nsamps)

        # Finalize and verify exact match
        res = thefdmt.finalize()
        thefdmt.reset_history()
        sync = thefdmt.execute(waterfall)
        np.testing.assert_allclose(res, sync, rtol=1e-6, atol=1e-6)

    def test_step_by_step_advance(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 32
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)

        rng = np.random.default_rng(789)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        thefdmt.reset(waterfall)
        levels_stepped = 0
        while not thefdmt.is_finished:
            thefdmt.advance(1)
            levels_stepped += 1
            assert thefdmt.current_level == levels_stepped

        assert thefdmt.remaining_levels == 0
        assert thefdmt.is_finished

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

    @pytest.mark.parametrize("mode", ["full", "roll", "valid"])
    @pytest.mark.parametrize("use_box_smearing", [True, False])
    def test_modes_and_smearing_matrix(self, mode: str, use_box_smearing: bool) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 32
        fdmt_sync = libdmt.FDMT(
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_max,
            dt_min=0,
            use_box_smearing=use_box_smearing,
            mode=mode,
        )
        if mode == "full":
            assert fdmt_sync.plan.dmt_nsamps == nsamples + dt_max
        else:
            assert fdmt_sync.plan.dmt_nsamps == nsamples

        rng = np.random.default_rng(42)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        sync_output = fdmt_sync.execute(waterfall)

        fdmt_step = libdmt.FDMT(
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_max,
            dt_min=0,
            use_box_smearing=use_box_smearing,
            mode=mode,
        )
        fdmt_step.reset(waterfall)
        fdmt_step.advance_until_remaining(0)
        assert fdmt_step.is_finished
        step_output = fdmt_step.finalize()

        np.testing.assert_allclose(step_output, sync_output, rtol=1e-5, atol=1e-5)

    def test_valid_mode_streaming_history(self) -> None:
        nchans = 32
        nsamples = 256
        dt_max = 32
        thefdmt = libdmt.FDMT(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_max, mode="valid"
        )
        block1 = np.ones((nchans, nsamples), dtype=np.float32)
        block2 = np.full((nchans, nsamples), 2.0, dtype=np.float32)

        dmt1 = thefdmt.execute(block1)
        dmt2 = thefdmt.execute(block2)

        assert dmt1.shape == (thefdmt.dt_grid_final.size, nsamples)
        assert dmt2.shape == (thefdmt.dt_grid_final.size, nsamples)
        assert np.sum(dmt2) > np.sum(dmt1)

    def test_fdmt_cpu_sparse_execution(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 64
        dt_min = 16
        dt_step = 4

        fdmt_dense = libdmt.FDMT(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_max=dt_max, dt_min=0, dt_step=1
        )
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

        rng = np.random.default_rng(2024)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        sync_dense = fdmt_dense.execute(waterfall)
        sync_sparse = fdmt_sparse.execute(waterfall)

        assert sync_sparse.shape == (
            fdmt_sparse.dt_grid_final.size,
            fdmt_sparse.plan.dmt_nsamps,
        )

        for s_idx, dt in enumerate(fdmt_sparse.dt_grid_final):
            d_idx = np.where(fdmt_dense.dt_grid_final == dt)[0][0]
            np.testing.assert_allclose(
                sync_sparse[s_idx],
                sync_dense[d_idx],
                rtol=1e-5,
                atol=2e-5,  # Release -ffast-math on Linux can differ slightly at trail samples
            )

    def test_compute_fdmt_function(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 64
        dt_min = 16
        dt_step = 4

        rng = np.random.default_rng(2025)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        dmt_buf, plan = libdmt.compute_fdmt(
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
        dmt = dmt_buf[: plan.dmt_size].reshape(plan.dt_grid_final.size, plan.dmt_nsamps)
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

    def test_fdmt_cpu_arbitrary_grid(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 64

        dt_arr = np.array([12, 24, 36, 48, 64], dtype=np.uint64)

        fdmt_dense = libdmt.FDMT(
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_max=dt_max,
            dt_min=0,
            dt_step=1,
            use_box_smearing=False,
        )
        fdmt_custom = libdmt.FDMT(
            1000.0,
            1500.0,
            nchans,
            nsamples,
            0.001,
            dt_arr=dt_arr,
            use_box_smearing=False,
        )

        assert fdmt_custom.plan.is_custom_grid

        rng = np.random.default_rng(4242)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        sync_dense = fdmt_dense.execute(waterfall)
        sync_custom = fdmt_custom.execute(waterfall)

        assert sync_custom.shape == (
            fdmt_custom.dt_grid_final.size,
            fdmt_custom.plan.dmt_nsamps,
        )

        for c_idx, dt in enumerate(fdmt_custom.dt_grid_final):
            d_idx = np.where(fdmt_dense.dt_grid_final == dt)[0][0]
            np.testing.assert_allclose(
                sync_custom[c_idx], sync_dense[d_idx], rtol=1e-5, atol=1e-5
            )

    def test_compute_fdmt_custom_grid(self) -> None:
        nchans = 64
        nsamples = 256

        rng = np.random.default_rng(999)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Test compute_fdmt with dt_arr
        dt_arr = np.array([10, 25, 40, 55], dtype=np.uint64)
        dmt_buf, plan = libdmt.compute_fdmt(
            waterfall, 1000.0, 1500.0, nchans, nsamples, 0.001, dt_arr=dt_arr
        )
        assert plan.is_custom_grid
        np.testing.assert_array_equal(plan.dt_grid_final, dt_arr)
        dmt = dmt_buf[: plan.dmt_size].reshape(plan.dt_grid_final.size, plan.dmt_nsamps)

        fdmt_dt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_arr=dt_arr)
        sync_dt = fdmt_dt.execute(waterfall)
        np.testing.assert_allclose(dmt, sync_dt, rtol=1e-5, atol=1e-5)

        # Test compute_fdmt with dm_arr
        dm_arr = np.array([5.0, 15.0, 30.0], dtype=np.float32)
        dmt_buf_dm, plan_dm = libdmt.compute_fdmt(
            waterfall, 1000.0, 1500.0, nchans, nsamples, 0.001, dm_arr=dm_arr
        )
        assert plan_dm.is_custom_grid
        dmt_dm = dmt_buf_dm[: plan_dm.dmt_size].reshape(
            plan_dm.dt_grid_final.size, plan_dm.dmt_nsamps
        )

        fdmt_dm = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dm_arr=dm_arr)
        sync_dm = fdmt_dm.execute(waterfall)
        np.testing.assert_allclose(dmt_dm, sync_dm, rtol=1e-5, atol=1e-5)

    def test_negative_and_symmetric_dispersion(self) -> None:
        nchans = 64
        nsamples = 512
        f_min = 1000.0
        f_max = 1500.0
        tsamp = 0.001
        dt_max = 32
        dt_min = -32

        # 1. Symmetric range construction
        fdmt = libdmt.FDMT(f_min, f_max, nchans, nsamples, tsamp, dt_max, dt_min)
        assert fdmt.plan.dt_min == -32
        assert fdmt.plan.dt_max == 32
        grid = fdmt.dt_grid_final
        assert len(grid) == 65
        assert grid[0] == -32
        assert grid[-1] == 32

        # 2. Execution on constant input and symmetry check
        waterfall = np.ones((nchans, nsamples), dtype=np.float32)
        dmt = fdmt.execute(waterfall)
        assert dmt.shape == (65, fdmt.plan.dmt_nsamps)

        # In steady-state central region (e.g. t = 200), +dt and -dt should be equal by symmetry
        for i in range(len(grid) // 2):
            opp_i = len(grid) - 1 - i
            assert grid[i] == -grid[opp_i]
            np.testing.assert_allclose(dmt[i, 200], dmt[opp_i, 200], rtol=1e-5)

        # Without smearing, steady-state central value is strictly nchans
        fdmt_nosmear = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
        )
        dmt_nosmear = fdmt_nosmear.execute(waterfall)
        for i in range(len(grid)):
            np.testing.assert_allclose(dmt_nosmear[i, 200], float(nchans), rtol=1e-5)

        # 3. Custom signed dt_grid
        signed_dts = [-20, -10, 0, 10, 20]
        fdmt_custom = libdmt.FDMT(
            f_min, f_max, nchans, nsamples, tsamp, dt_grid=signed_dts
        )
        assert fdmt_custom.plan.is_custom_grid
        np.testing.assert_array_equal(fdmt_custom.dt_grid_final, signed_dts)
        dmt_custom = fdmt_custom.execute(waterfall)
        assert dmt_custom.shape[0] == 5

        # 4. Negative DM pulse recovery
        target_dt = -16
        t0 = 150
        df = (f_max - f_min) / nchans
        f_min_inv2 = f_min**-2
        f_max_inv2 = f_max**-2

        wf_pulse = np.zeros((nchans, nsamples), dtype=np.float32)
        for c in range(nchans):
            fc = f_min + (c + 0.5) * df
            tau = int(
                round(target_dt * (fc**-2 - f_max_inv2) / (f_min_inv2 - f_max_inv2))
            )
            t = t0 + tau
            if 0 <= t < nsamples:
                wf_pulse[c, t] = 10.0

        dmt_pulse = fdmt.execute(wf_pulse)
        best_dm_idx, best_t = np.unravel_index(np.argmax(dmt_pulse), dmt_pulse.shape)
        recovered_dt = grid[best_dm_idx]
        assert abs(recovered_dt - target_dt) <= 1
        assert abs(best_t - t0) <= 1
        assert dmt_pulse[best_dm_idx, best_t] >= nchans * 7.0

    def test_purely_negative_dt_range(self) -> None:
        # Regression test for a range with no positive/zero trials at all --
        # promised in the original implementation plan but never delivered.
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamples, tsamp = 64, 256, 0.001
        dt_max, dt_min = -10, -50

        fdmt = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
        )
        assert fdmt.plan.dt_min == -50
        assert fdmt.plan.dt_max == -10
        grid = fdmt.dt_grid_final
        assert len(grid) == 41
        assert grid[0] == -50
        assert grid[-1] == -10
        assert np.all(grid <= 0)

        waterfall = np.ones((nchans, nsamples), dtype=np.float32)
        dmt = fdmt.execute(waterfall)
        np.testing.assert_allclose(dmt[:, 200], float(nchans), rtol=1e-5)

    @pytest.mark.parametrize("nchans", [2, 3, 4, 5, 7])
    def test_box_smearing_false_coarse_channelization(self, nchans: int) -> None:
        # Regression test: with few channels relative to dt_max, a single
        # channel's own bandwidth induces a level-0 dt range spanning more
        # than one row. An earlier refactor of the level-0 init dispatcher
        # accidentally copied the *unshifted* raw waterfall into every such
        # row when use_box_smearing=False, instead of shifting each row by
        # its own |dt| samples -- this exercises exactly that path via
        # add_frb_track's exact-recovery check.
        f_min, f_max = 1000.0, 1500.0
        nsamples, tsamp, dt_max = 256, 0.001, 16

        plan = libdmt.FDMTPlan(f_min, f_max, nchans, nsamples, tsamp, dt_max, 0)
        ndms = plan.dmt_ndms
        assert ndms > 1
        target_idx = ndms // 2
        toffset = 150

        waterfall = np.zeros((nchans, nsamples), dtype=np.float32)
        libdmt.add_frb_track(
            waterfall, plan, target_idx, amplitude=1.0, toffset=toffset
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
        assert dmt[target_idx, toffset] == pytest.approx(float(nchans))

    @pytest.mark.parametrize(
        ("nchans", "dt_max", "dt_min", "target_dt"),
        [
            (2, 16, 0, 1),
            (8, 16, 0, 4),
            (64, 32, 0, 10),
            (65, 32, 0, 10),
            (64, 32, -32, -16),
            (64, 32, -32, 16),
            (64, 32, -32, 0),
            (64, 32, -32, -32),
            (64, 32, -32, 32),
        ],
    )
    @pytest.mark.parametrize("use_box_smearing", [False, True])
    def test_add_frb_track_and_trace_dm_exact_recovery(
        self,
        nchans: int,
        dt_max: int,
        dt_min: int,
        target_dt: int,
        use_box_smearing: bool,
    ) -> None:
        # add_frb_track places a unit impulse in every channel at exactly
        # the sample trace_dm computes; running FDMT on that waterfall must
        # reproduce exactly the sum of the channels' level-0 weights (all
        # channels combining constructively, no partial/rounding loss) at
        # (dm_idx, toffset): nchans without box smearing.
        f_min, f_max = 1000.0, 1500.0
        nsamples, tsamp, toffset = 512, 0.001, 150

        plan = libdmt.FDMTPlan(f_min, f_max, nchans, nsamples, tsamp, dt_max, dt_min)
        grid = plan.dt_grid_final
        dm_idx = int(np.where(grid == target_dt)[0][0])

        waterfall = np.zeros((nchans, nsamples), dtype=np.float32)
        libdmt.add_frb_track(waterfall, plan, dm_idx, amplitude=1.0, toffset=toffset)

        fdmt = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=use_box_smearing,
        )
        dmt = fdmt.execute(waterfall)
        assert dmt[dm_idx, toffset] == pytest.approx(
            frb_track_gain(fdmt.plan, dm_idx, use_box_smearing)
        )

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

    def test_valid_mode_seamless_streaming(self) -> None:
        # Seamless cross-block streaming in mode="valid": m_tree_history caches
        # trailing samples at each tree merge node, enabling bit-exact match
        # with monolithic continuous execution across consecutive blocks.
        f_min, f_max = 1000.0, 1500.0
        nchans, tsamp = 32, 0.001
        dt_max, dt_min = 32, -32
        block_size, n_blocks = 128, 5
        total = block_size * n_blocks

        rng = np.random.default_rng(7)
        waterfall = rng.uniform(1.0, 24.0, size=(nchans, total)).astype(np.float32)

        fdmt_full = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            total,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
            mode="full",
        )
        dmt_full = fdmt_full.execute(waterfall)

        fdmt_valid = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            block_size,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
            mode="valid",
        )
        assert fdmt_valid.plan.tree_history_size > 0
        ndms = fdmt_valid.plan.dmt_ndms
        streamed = np.zeros((ndms, total), dtype=np.float32)
        for b in range(n_blocks):
            block = np.ascontiguousarray(
                waterfall[:, b * block_size : (b + 1) * block_size]
            )
            streamed[:, b * block_size : (b + 1) * block_size] = fdmt_valid.execute(
                block
            )

        abs_dt_max = max(abs(dt_min), abs(dt_max))
        np.testing.assert_allclose(
            streamed[:, abs_dt_max:],
            dmt_full[:, abs_dt_max:total],
            rtol=1e-5,
            atol=1e-5,
        )

        # Test reset_history(): re-running block 0 reproduces the cold first block.
        fdmt_valid.reset_history()
        first_block = np.ascontiguousarray(waterfall[:, :block_size])
        np.testing.assert_array_equal(
            fdmt_valid.execute(first_block), streamed[:, :block_size]
        )

    @staticmethod
    def _stream_blocks(fdmt, waterfall, block_size, n_blocks):
        ndms = fdmt.plan.dmt_ndms
        total = block_size * n_blocks
        streamed = np.zeros((ndms, total), dtype=np.float32)
        for b in range(n_blocks):
            block = np.ascontiguousarray(
                waterfall[:, b * block_size : (b + 1) * block_size]
            )
            streamed[:, b * block_size : (b + 1) * block_size] = fdmt.execute(block)
        return streamed

    @pytest.mark.parametrize(
        ("nchans", "block_size", "n_blocks"),
        [
            (32, 128, 5),  # box smearing + tree history combined (baseline)
            (13, 128, 8),  # odd nchans
            (63, 100, 10),  # odd nchans, non-round block size
            (32, 128, 20),  # long chain
            (32, 40, 15),  # many small blocks
            # block_size < dt_max=32: exercises the ring-buffer FIFO history
            (32, 8, 30),  # block_size << dt_max
            (32, 4, 40),  # block_size << dt_max, many blocks
            (13, 3, 25),  # odd nchans with block_size << dt_max
        ],
    )
    def test_valid_mode_streaming_stress(
        self,
        nchans: int,
        block_size: int,
        n_blocks: int,
    ) -> None:
        f_min, f_max, tsamp = 1000.0, 1500.0, 0.001
        dt_max, dt_min = 32, -32
        total = block_size * n_blocks

        rng = np.random.default_rng(7)
        waterfall = rng.uniform(1.0, 24.0, size=(nchans, total)).astype(np.float32)

        fdmt_full = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            total,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="full",
        )
        dmt_full = fdmt_full.execute(waterfall)

        fdmt_valid = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            block_size,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="valid",
        )
        streamed = self._stream_blocks(fdmt_valid, waterfall, block_size, n_blocks)

        abs_dt_max = max(abs(dt_min), abs(dt_max))
        np.testing.assert_allclose(
            streamed[:, abs_dt_max:],
            dmt_full[:, abs_dt_max:total],
            rtol=1e-5,
            atol=1e-3,
        )

    def test_valid_mode_streaming_multi_beam_small_block(self) -> None:
        # Multi-beam 3D streaming in small block regime (block_size < dt_max)
        nbeams = 4
        nchans = 32
        dt_max = 32
        block_size = 8
        n_blocks = 10
        total = block_size * n_blocks

        rng = np.random.default_rng(123)
        wf = rng.standard_normal((nbeams, nchans, total)).astype(np.float32)

        full_engine = libdmt.FDMT(
            1200.0, 1600.0, nchans, total, 1e-3, dt_max, 0, mode="full", nbeams=nbeams
        )
        res_mono = full_engine.execute(wf)

        valid_engine = libdmt.FDMT(
            1200.0,
            1600.0,
            nchans,
            block_size,
            1e-3,
            dt_max,
            0,
            mode="valid",
            nbeams=nbeams,
        )
        res_valid = np.zeros_like(res_mono)
        for b in range(n_blocks):
            block = np.ascontiguousarray(
                wf[:, :, b * block_size : (b + 1) * block_size]
            )
            res_valid[:, :, b * block_size : (b + 1) * block_size] = (
                valid_engine.execute(block)
            )

        valid_slice = slice(dt_max, (n_blocks - 1) * block_size)
        diff = np.abs(res_mono[:, :, valid_slice] - res_valid[:, :, valid_slice])
        assert np.max(diff) < 1e-4
        assert np.sum(diff > 1e-4) == 0

    def test_reset_history_matches_fresh_instance(self) -> None:

        f_min, f_max = 1000.0, 1500.0
        nchans, nsamps, tsamp = 32, 128, 0.001
        dt_max, dt_min = 32, -32

        rng = np.random.default_rng(3)
        block1 = rng.uniform(1.0, 24.0, size=(nchans, nsamps)).astype(np.float32)
        block2 = rng.uniform(1.0, 24.0, size=(nchans, nsamps)).astype(np.float32)

        fdmt = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamps,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="valid",
        )
        fdmt.execute(block1)
        out_with_history = fdmt.execute(block2).copy()

        fdmt.reset_history()
        out_after_reset = fdmt.execute(block2)

        fdmt_fresh = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamps,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="valid",
        )
        out_fresh = fdmt_fresh.execute(block2)

        np.testing.assert_allclose(out_after_reset, out_fresh)
        # History must have actually been doing something (else this test
        # can't distinguish a working reset from a no-op history).
        assert not np.allclose(out_with_history, out_after_reset)

    @pytest.mark.parametrize("target_dt", [16, -16, 0, 32, -32])
    @pytest.mark.parametrize("toffset_delta", [-5, 0, 5, 125])
    def test_add_frb_track_across_valid_mode_block_boundary(
        self,
        target_dt: int,
        toffset_delta: int,
    ) -> None:
        f_min, f_max = 1000.0, 1500.0
        nchans, tsamp = 64, 0.001
        dt_max, dt_min = 32, -32
        block_size, n_blocks = 128, 4
        total = block_size * n_blocks
        toffset = block_size + toffset_delta

        plan = libdmt.FDMTPlan(f_min, f_max, nchans, total, tsamp, dt_max, dt_min)
        grid = plan.dt_grid_final
        dm_idx = int(np.where(grid == target_dt)[0][0])

        waterfall = np.zeros((nchans, total), dtype=np.float32)
        libdmt.add_frb_track(waterfall, plan, dm_idx, amplitude=1.0, toffset=toffset)

        fdmt_valid = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            block_size,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
            mode="valid",
        )
        streamed = self._stream_blocks(fdmt_valid, waterfall, block_size, n_blocks)
        assert streamed[dm_idx, toffset] == pytest.approx(float(nchans))

    def test_stepper_partial_advance_across_streamed_blocks(self) -> None:
        # "Stop 1-2 levels before root to inspect sub-bands" must not break
        # cross-block tree history, as long as finalize() always completes
        # the block before the next reset().
        f_min, f_max = 1000.0, 1500.0
        nchans, tsamp = 32, 0.001
        dt_max, dt_min = 32, -32
        block_size, n_blocks = 128, 6
        total = block_size * n_blocks

        rng = np.random.default_rng(11)
        waterfall = rng.uniform(1.0, 24.0, size=(nchans, total)).astype(np.float32)

        fdmt_full = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            total,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="full",
        )
        dmt_full = fdmt_full.execute(waterfall)

        fdmt_valid = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            block_size,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=True,
            mode="valid",
        )
        ndms = fdmt_valid.plan.dmt_ndms
        streamed = np.zeros((ndms, total), dtype=np.float32)
        for b in range(n_blocks):
            block = np.ascontiguousarray(
                waterfall[:, b * block_size : (b + 1) * block_size]
            )
            dmt_buf = np.zeros(fdmt_valid.plan.buffer_size, dtype=np.float32)
            fdmt_valid.reset(block, dmt=dmt_buf)
            fdmt_valid.advance_until_remaining(2)
            assert fdmt_valid.num_subbands == 4
            for s in range(4):
                _ = fdmt_valid.view_subband(s)
            fdmt_valid.finalize()
            streamed[:, b * block_size : (b + 1) * block_size] = dmt_buf[
                : ndms * block_size
            ].reshape(ndms, block_size)

        abs_dt_max = max(abs(dt_min), abs(dt_max))
        np.testing.assert_allclose(
            streamed[:, abs_dt_max:],
            dmt_full[:, abs_dt_max:total],
            rtol=1e-5,
            atol=1e-3,
        )

    def test_nbeams_kwarg_defaults_to_one(self) -> None:
        # nbeams is a new trailing keyword argument; default construction
        # (and explicit nbeams=1) must both report nbeams=1 and produce
        # identical output.
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamps, tsamp = 32, 128, 0.001
        dt_max, dt_min = 32, 0

        fdmt_default = libdmt.FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min)
        fdmt_explicit = libdmt.FDMT(
            f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, nbeams=1
        )
        assert fdmt_default.nbeams == 1
        assert fdmt_explicit.nbeams == 1

        waterfall = np.ones((nchans, nsamps), dtype=np.float32)
        np.testing.assert_array_equal(
            fdmt_default.execute(waterfall), fdmt_explicit.execute(waterfall)
        )

    def test_nbeams_greater_than_one_reports_correctly(self) -> None:
        # nbeams>1 is fully supported at the C++/span level (see the C++
        # multi-beam test suite), but the convenience execute() wrapper in
        # this Python binding still allocates a single-beam-sized output
        # buffer and doesn't reshape a beam-major input -- so it must fail
        # loudly (via the underlying C++ size check) on a single-beam-sized
        # array rather than silently misinterpret it, until the binding is
        # extended for beam-major numpy shapes.
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamps, tsamp = 16, 64, 0.001
        dt_max, dt_min = 16, 0
        nbeams = 3

        fdmt_multi = libdmt.FDMT(
            f_min, f_max, nchans, nsamps, tsamp, dt_max, dt_min, nbeams=nbeams
        )
        assert fdmt_multi.nbeams == nbeams

        waterfall_single_beam_sized = np.ones((nchans, nsamps), dtype=np.float32)
        with pytest.raises(ValueError, match="shape"):
            fdmt_multi.execute(waterfall_single_beam_sized)

    def test_save_and_load_history(self) -> None:
        f_min, f_max = 1000.0, 1500.0
        nchans, nsamps, tsamp = 16, 64, 0.001
        dt_max = 16

        engine = libdmt.FDMT(
            f_min, f_max, nchans, nsamps, tsamp, dt_max=dt_max, mode="valid"
        )
        assert engine.history_state_size() > 0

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

    @pytest.mark.parametrize("mode", ["full", "roll", "valid"])
    @pytest.mark.parametrize("fuse_levels", [1, 3, None])
    def test_fused_levels_match_unfused(
        self, mode: str, fuse_levels: int | None
    ) -> None:
        rng = np.random.default_rng(11)
        waterfall = rng.standard_normal((self.nchans, self.nsamps), dtype=np.float32)
        ref = self._make_ref(mode).execute(waterfall)
        fdmt = self._make(mode, fuse_levels=fuse_levels)
        assert fdmt.fuse_levels <= fdmt.plan.niters
        np.testing.assert_array_equal(fdmt.execute(waterfall), ref)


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
        fdmt.finalize()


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


def _check_estimate(backend: str) -> None:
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


def test_estimate_memory_matches_instance_cpu() -> None:
    _check_estimate("cpu")


def test_estimate_memory_matches_instance_gpu(gpu_backend: str) -> None:
    _check_estimate(gpu_backend)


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
    """Whole blocks then a short tail give the single pass's samples."""
    nchans, nsamps, tail, nblocks = 16, 64, 23, 3
    total = nblocks * nsamps + tail
    rng = np.random.default_rng(5)
    values = rng.integers(0, 256, (nchans, total)).astype(np.uint8)
    data = values if nbits else values.astype(np.float32)
    kw = {"nbits": nbits} if nbits else {}
    whole = libdmt.FDMT(1200.0, 1600.0, nchans, total, 0.001, 24)
    want = whole.execute(data, **kw)
    stream = libdmt.FDMT(1200.0, 1600.0, nchans, nsamps, 0.001, 24)
    parts = [
        stream.execute(
            np.ascontiguousarray(data[:, k * nsamps : (k + 1) * nsamps]), **kw
        )
        for k in range(nblocks)
    ]
    block = np.full((nchans, nsamps), 255, dtype=data.dtype)  # padding
    block[:, :tail] = data[:, nblocks * nsamps :]
    last = stream.execute_tail(block, tail, **kw)
    got = np.concatenate([*parts, last[:, :tail]], axis=1)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-3)
    with pytest.raises(RuntimeError, match="execute_tail"):
        stream.execute(block, **kw)
    stream.reset_history()
    with pytest.raises(ValueError, match="n_tail"):
        stream.execute_tail(block, 0, **kw)


def _check_observability_and_min_memory(backend: str) -> None:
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


def test_observability_and_min_memory_cpu() -> None:
    _check_observability_and_min_memory("cpu")


def test_observability_and_min_memory_gpu(gpu_backend: str) -> None:
    _check_observability_and_min_memory(gpu_backend)
