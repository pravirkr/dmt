from __future__ import annotations

import numpy as np
import pytest

import dmtlib
import dmtlib.sensitivity
from dmtlib import (
    FDMT,
    DDMTPlan,
    FDMTPlan,
    LevinConfig,
    calculate_snr_loss,
    generate_dm_grid,
    generate_levin_dm_grid,
    grid,
)

LBAND = (1100.0, 1714.0, 1152, 455.6e-6)
HALF_BAND = np.arange(LBAND[2]) >= LBAND[2] // 2


class TestGenerateDmGrid:
    def test_endpoints_and_monotonic(self) -> None:
        grid = generate_dm_grid(*LBAND, 0.0, 1000.0)
        assert grid.dtype == np.float64
        assert grid[0] == 0.0
        assert grid[-1] == 1000.0
        assert np.all(np.diff(grid) > 0)

    def test_single_point(self) -> None:
        np.testing.assert_array_equal(generate_dm_grid(*LBAND, 5.0, 5.0), [5.0])

    def test_wider_pulses_need_fewer_trials(self) -> None:
        narrow = generate_dm_grid(*LBAND, 0.0, 1000.0)
        wide = generate_dm_grid(*LBAND, 0.0, 1000.0, pulse_width=5e-3)
        assert wide.size < narrow.size

    @pytest.mark.parametrize(
        "kw",
        [
            {"max_snr_loss": 0.2},
            {"tol": 1.5},
            {"chan_dm": 413.0},
            {"box_smearing": False},
            {"kill_mask": HALF_BAND},
            {"piecewise": True},
            {"min_run": 5000},
        ],
        ids=lambda kw: next(iter(kw)),
    )
    def test_every_keyword_reaches_the_generator(self, kw: dict) -> None:
        base = {"piecewise": True} if "min_run" in kw else {}
        plain = generate_dm_grid(*LBAND, 0.0, 1000.0, **base)
        got = generate_dm_grid(*LBAND, 0.0, 1000.0, **base, **kw)
        assert not np.array_equal(got, plain)

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(ValueError):
            generate_dm_grid(*LBAND, 10.0, 5.0)
        with pytest.raises(TypeError):
            generate_dm_grid(*LBAND, 0.0, 10.0, 1e-3)  # pulse_width is keyword-only

    def test_fdmt_runs_on_the_grid(self) -> None:
        f_min, f_max, nchans, tsamp = 1000.0, 1500.0, 64, 1e-3
        dms = generate_dm_grid(f_min, f_max, nchans, tsamp, 0.0, 80.0)
        plan = FDMTPlan(f_min, f_max, nchans, 512, tsamp, dm_grid=dms)
        assert plan.is_custom_grid
        fdmt = FDMT(plan)
        wf = np.random.default_rng(1).standard_normal((nchans, 512), dtype=np.float32)
        out = fdmt.execute(wf)
        assert out.shape == (plan.dt_grid_final.size, plan.dmt_nsamps)
        assert np.all(np.isfinite(out))


class TestGenerateLevinDmGrid:
    @pytest.mark.parametrize("piecewise", [False, True])
    def test_matches_ddmt_plan(self, piecewise: bool) -> None:
        levin = LevinConfig(0.0, 2000.0, 1e-4, 1.2, piecewise_uniform=piecewise)
        want = DDMTPlan(1100.0, 1500.0, 1024, 6.4e-5, levin).dm_grid
        got = generate_levin_dm_grid(
            1100.0,
            1500.0,
            1024,
            6.4e-5,
            0.0,
            2000.0,
            pulse_width=1e-4,
            tol=1.2,
            piecewise=piecewise,
        )
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, np.asarray(want, dtype=np.float64))

    def test_default_tol_and_limits(self) -> None:
        grid = generate_levin_dm_grid(*LBAND, 0.0, 500.0)
        np.testing.assert_array_equal(
            grid, generate_levin_dm_grid(*LBAND, 0.0, 500.0, tol=1.25)
        )
        assert grid[-1] >= 500.0
        assert generate_levin_dm_grid(*LBAND, 0.0, 500.0, tol=1.1).size > grid.size
        with pytest.raises(ValueError):
            generate_levin_dm_grid(*LBAND, -5.0, 500.0)


class TestCalculateSnrLoss:
    def test_scalar_and_array(self) -> None:
        trials = np.array([100.0, 110.0])
        assert calculate_snr_loss(trials, 100.0, *LBAND) == 0.0
        loss = calculate_snr_loss(trials, 105.0, *LBAND)
        assert isinstance(loss, float)
        assert 0.0 < loss < 1.0
        arr = calculate_snr_loss(
            trials, np.array([[101.0, 103.0], [105.0, 107.0]]), *LBAND
        )
        assert arr.shape == (2, 2)
        assert arr[0, 0] < arr[0, 1] < arr[1, 0]
        assert arr[1, 1] == pytest.approx(arr[0, 1], abs=1e-3)

    def test_wider_pulses_lose_less(self) -> None:
        trials = np.array([100.0, 110.0])
        narrow = calculate_snr_loss(trials, 105.0, *LBAND)
        wide = calculate_snr_loss(trials, 105.0, *LBAND, pulse_width=5e-3)
        assert wide < narrow

    @pytest.mark.parametrize("kw", [{"chan_dm": 413.0}, {"box_smearing": False}])
    def test_keywords_change_the_loss(self, kw: dict) -> None:
        trials = np.array([400.0, 410.0])
        plain = calculate_snr_loss(trials, 405.0, *LBAND)
        assert calculate_snr_loss(trials, 405.0, *LBAND, **kw) != plain

    def test_invalid(self) -> None:
        with pytest.raises(ValueError):
            calculate_snr_loss(np.array([110.0, 100.0]), 105.0, *LBAND)
        with pytest.raises(ValueError):
            calculate_snr_loss(np.array([100.0]), 105.0, 1100.0, 1714.0, 1, 455.6e-6)
        with pytest.raises(ValueError):
            calculate_snr_loss(
                np.array([100.0]),
                105.0,
                1100.0,
                1714.0,
                4,
                455.6e-6,
                kill_mask=[0, 1, 0, 0],
            )
        with pytest.raises(TypeError):
            calculate_snr_loss(np.array([100.0]), 105.0, *LBAND, 1.0)  # keyword-only


def test_alignment_error_needs_chan_dm_zero() -> None:
    plan_coh = FDMTPlan(1100.0, 1714.0, 32, 512, 455.6e-6, 32, 0, 1, "valid", 0, 100.0)
    with pytest.raises(ValueError, match="chan_dm == 0"):
        dmtlib.sensitivity.fdmt_alignment_error(plan_coh, 0)


def test_grid_module() -> None:
    assert grid.generate_dm_grid is generate_dm_grid
    assert grid.generate_levin_dm_grid is generate_levin_dm_grid
    assert grid.calculate_snr_loss is calculate_snr_loss
    assert pytest.approx(1 / 2.41e-4) == grid.DM_CONSTANT
