import numpy as np
import pytest

import dmtlib
from dmtlib import libdmt


class TestPlans:
    def test_smearing_grid_final(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 32
        thefdmt = libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max)
        smearing_grid = thefdmt.plan.smearing_grid_final
        assert smearing_grid.size == thefdmt.plan.dmt_ndms * nchans
        assert np.all(smearing_grid >= 0.0)

    def test_plan_dt_min_and_dt_step(self) -> None:
        nchans = 64
        nsamples = 256
        dt_max = 64
        dt_min = 16
        dt_step = 4
        plan = libdmt.FDMTPlan(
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

        expected_grid = np.arange(dt_min, dt_max + 1, dt_step)
        np.testing.assert_array_equal(plan.dt_grid_final, expected_grid)

        comp = plan.complexity
        assert comp.n_dt == len(expected_grid)
        assert comp.n_chans == nchans
        assert comp.brute_force_ops == len(expected_grid) * nchans
        assert comp.sum_additions > 0
        assert comp.total_tree_nodes >= comp.sum_additions
        assert comp.ops_ratio > 1.0
        assert "FDMT Complexity:" in repr(comp)
        assert "Theoretical Speedup Factor" in comp.to_string()

    def test_plan_arbitrary_dt_and_dm_grids(self) -> None:
        nchans = 64
        nsamples = 256

        # Arbitrary dt_grid
        dt_grid = np.array([15, 30, 45, 60], dtype=np.uint64)
        plan_dt = libdmt.FDMTPlan(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=dt_grid
        )
        assert plan_dt.is_custom_grid
        assert plan_dt.dt_min == 15
        assert plan_dt.dt_max == 60
        np.testing.assert_array_equal(plan_dt.dt_grid_final, dt_grid)

        # Standard plan is not custom grid
        plan_std = libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max=60)
        assert not plan_std.is_custom_grid

        # Arbitrary dm_grid
        dm_grid = np.array([5.0, 15.0, 30.0], dtype=np.float32)
        plan_dm = libdmt.FDMTPlan(
            1000.0, 1500.0, nchans, nsamples, 0.001, dm_grid=dm_grid
        )
        assert plan_dm.is_custom_grid
        assert len(plan_dm.dt_grid_final) > 0
        assert len(plan_dm.dm_grid_final) > 0

    def test_keyword_only_disambiguation_and_auto_sort(self) -> None:
        nchans = 64
        nsamples = 256

        # 1. Positional calling with grid must raise TypeError
        with pytest.raises(TypeError):
            libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamples, 0.001, [5.0, 15.5, 30.0])

        with pytest.raises(TypeError):
            libdmt.FDMT(1000.0, 1500.0, nchans, nsamples, 0.001, [5.0, 15.5, 30.0])

        # 2. dt_grid is a keyword
        plan_dt_grid = libdmt.FDMTPlan(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=[60, 15, 45, 30]
        )
        assert plan_dt_grid.is_custom_grid
        np.testing.assert_array_equal(plan_dt_grid.dt_grid_final, [15, 30, 45, 60])

        # 3. Auto-sorting and deduplication for dt_grid
        plan_unsorted = libdmt.FDMTPlan(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=[50, 20, 100, 20]
        )
        np.testing.assert_array_equal(plan_unsorted.dt_grid_final, [20, 50, 100])
        assert plan_unsorted.dt_min == 20
        assert plan_unsorted.dt_max == 100

        # 4. Integer DM grid must be treated as DM, not dt
        # For 1000-1500 MHz, tsamp=0.001s: dm_conv is approx 0.435 -> dt for DM=10 is ~23, DM=30 is ~69
        plan_dm_int = libdmt.FDMTPlan(
            1000.0, 1500.0, nchans, nsamples, 0.001, dm_grid=[30, 10, 20]
        )
        assert plan_dm_int.is_custom_grid
        # Verify it was converted from DM to dt (dt_min is around 23, NOT 10)
        assert plan_dm_int.dt_min > 15
        assert len(plan_dm_int.dt_grid_final) == 3
        # Monotonically increasing
        assert np.all(np.diff(plan_dm_int.dt_grid_final) > 0)
        assert np.all(np.diff(plan_dm_int.dm_grid_final) > 0)

        # 5. FDMT getters for dt and dm truth grids
        fdmt_cpu = libdmt.FDMT(
            1000.0, 1500.0, nchans, nsamples, 0.001, dt_grid=[60, 15, 45, 30]
        )
        np.testing.assert_array_equal(fdmt_cpu.dt_grid_final, [15, 30, 45, 60])
        assert len(fdmt_cpu.dm_grid_final) == 4

        # 6. Error handling: conflicting options
        with pytest.raises(ValueError, match="Cannot provide both dt_grid and dm_grid"):
            libdmt.FDMTPlan(
                1000.0,
                1500.0,
                nchans,
                nsamples,
                0.001,
                dt_grid=[10, 20],
                dm_grid=[10.0, 20.0],
            )

        with pytest.raises(ValueError, match="Either dt_grid or dm_grid"):
            libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamples, 0.001)

        # 7. Non-finite DM grid entries and Levin parameters must raise ValueError
        for bad_dm in (np.nan, np.inf, -np.inf, 1e35):
            with pytest.raises(ValueError):
                libdmt.FDMTPlan(
                    1000.0, 1500.0, nchans, nsamples, 0.001, dm_grid=[10.0, bad_dm]
                )
        for bad_val in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError):
                libdmt.generate_levin_dm_grid(
                    1000.0, 1500.0, 64, 0.001, bad_val, 100.0, tol=1.15
                )
        # 8. A Levin grid needs a band of at least two channels.
        for piecewise in (False, True):
            with pytest.raises(ValueError, match="nchans"):
                libdmt.generate_levin_dm_grid(
                    1000.0, 1500.0, 1, 0.001, 0.0, 100.0, piecewise=piecewise
                )

    def test_effective_variance_and_sigma(self) -> None:
        nchans = 64
        nsamples = 512
        f_min = 1000.0
        f_max = 1500.0
        tsamp = 0.001
        dt_max = 32
        dt_min = -32

        plan = libdmt.FDMTPlan(f_min, f_max, nchans, nsamples, tsamp, dt_max, dt_min)

        # 1. Un-smeared case (use_box_smearing=False)
        assert plan.get_effective_variance(
            0, 4, use_box_smearing=False
        ) == pytest.approx(nchans * 4)
        assert plan.get_effective_sigma(0, 4, use_box_smearing=False) == pytest.approx(
            np.sqrt(nchans * 4)
        )
        var_grid = plan.get_effective_variance_grid(4, use_box_smearing=False)
        assert var_grid.shape == (plan.dmt_ndms,)
        np.testing.assert_allclose(var_grid, nchans * 4)

        # FDMT forwarding with use_box_smearing=False
        fdmt_no_smear = libdmt.FDMT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            dt_min,
            use_box_smearing=False,
        )
        assert fdmt_no_smear.get_effective_variance(0, 4) == pytest.approx(
            float(nchans * 4)
        )
        np.testing.assert_allclose(
            fdmt_no_smear.get_effective_variance_grid(4), float(nchans * 4)
        )

        # 2. Box smearing lowers the variance of a dispersed trial.
        assert plan.get_effective_variance(0, 1, use_box_smearing=True) < nchans

        # 3. Noise through both delay signs has the variance of the model
        fdmt_smeared = libdmt.FDMT(
            f_min, f_max, nchans, nsamples, tsamp, dt_max, dt_min, use_box_smearing=True
        )
        rng = np.random.default_rng(12345)
        num_trials = 30
        emp_vars = []
        for _ in range(num_trials):
            noise = rng.standard_normal((nchans, nsamples), dtype=np.float32)
            out = fdmt_smeared.execute(noise)
            emp_vars.append(np.var(out[:, 100:400], axis=1))
        empirical_var = np.mean(emp_vars, axis=0)
        analytical_var = np.array(fdmt_smeared.get_effective_variance_grid(1))
        ratio = empirical_var / analytical_var
        np.testing.assert_allclose(ratio, 1.0, rtol=0.05)

        # 4. Error handling
        with pytest.raises((ValueError, RuntimeError)):
            plan.get_effective_variance(0, 0)
        with pytest.raises((ValueError, RuntimeError)):
            plan.get_effective_sigma(0, 0)
        with pytest.raises((IndexError, RuntimeError)):
            plan.get_effective_variance(1000, 1)
        with pytest.raises((IndexError, RuntimeError)):
            plan.get_effective_sigma(1000, 1)

    def test_plan_introspection_and_complexity(self) -> None:
        nchans = 64
        nsamples = 1024
        tsamp = 0.001
        dt_max = 64
        plan = libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamples, tsamp, dt_max)

        # 1. Iteration breakdowns
        ops_by_iter = plan.operations_by_iteration
        nodes_by_iter = plan.nodes_by_iteration
        assert len(ops_by_iter) == plan.niters + 1
        assert len(nodes_by_iter) == plan.niters + 1
        assert all(op >= 0 for op in ops_by_iter)
        assert all(node >= 0 for node in nodes_by_iter)

        # 2. Total operations and FLOPs
        assert plan.total_operations == sum(ops_by_iter)
        assert plan.total_flops == plan.total_operations * plan.nsamps
        expected_gflops = plan.total_operations / (plan.tsamp * 1e9)
        assert plan.theoretical_gflops == pytest.approx(expected_gflops, rel=1e-4)

        # 3. Box smearing toggle
        ops_no_smear = plan.get_operations_by_iteration(use_box_smearing=False)
        assert ops_no_smear[0] == 0
        assert plan.get_total_operations(use_box_smearing=False) == sum(ops_no_smear)

        # 4. State shapes
        shapes = plan.state_shapes
        assert len(shapes) == plan.niters + 1
        assert shapes[0]["nchans"] == nchans
        assert shapes[-1]["nchans"] == 1
        assert shapes[-1]["nsamps"] == nsamples

        # 5. Complexity struct
        comp = plan.complexity
        assert len(comp.operations_by_iteration) == plan.niters + 1
        assert len(comp.nodes_by_iteration) == plan.niters + 1
        assert "Operations by iteration" in comp.to_string()
        assert comp.sum_additions > 0
        assert comp.ops_ratio > 1.0

    def test_plan_introspection_level0_ops_with_nonzero_dt_min(self) -> None:
        # Level 0 costs ndt_c - 1 additions per channel, plus 2 (sliding sum)
        # when its dt grid does not start at 0.
        nchans = 64
        nsamples = 256
        dt_max = 64
        dt_min = 16
        plan = libdmt.FDMTPlan(1000.0, 1500.0, nchans, nsamples, 0.001, dt_max, dt_min)

        expected_lvl0_ops = 0
        any_nonzero_front = False
        for grid in plan.container.dt_grids[0]:
            dt_grid = grid.dt_grid
            if len(dt_grid) == 0:
                continue
            front = dt_grid[0]
            any_nonzero_front |= front != 0
            expected_lvl0_ops += (len(dt_grid) - 1) + (2 if front != 0 else 0)

        assert any_nonzero_front

        ops_by_iter = plan.get_operations_by_iteration(use_box_smearing=True)
        assert ops_by_iter[0] == expected_lvl0_ops
        assert plan.get_total_operations(use_box_smearing=True) == sum(ops_by_iter)


class TestLoggingAndSummary:
    def test_log_level_round_trip(self) -> None:
        assert dmtlib.get_log_level() == "off"
        try:
            for level in ("debug", "off"):
                dmtlib.set_log_level(level)
                assert dmtlib.get_log_level() == level
        finally:
            dmtlib.set_log_level("off")
        with pytest.raises(ValueError):
            dmtlib.set_log_level("warn")

    def test_summaries(self) -> None:
        fdmt = libdmt.FDMT(1000.0, 1500.0, 64, 256, 0.001, 32)
        plan_text = fdmt.plan.summary()
        assert "FDMT Plan Summary" in plan_text
        assert fdmt.plan.summary(prefix="  ").startswith("  ")
        engine_text = fdmt.summary()
        assert engine_text.startswith(plan_text)
        assert "FDMT (cpu)" in engine_text
        assert "Host memory" in engine_text
        ddmt = libdmt.DDMTPlan(1000.0, 1500.0, 64, 0.001, 10.0, 1.0)
        assert "DDMT Plan Summary" in ddmt.summary()
