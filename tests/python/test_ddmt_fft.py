import numpy as np
import pytest

import dmtlib

F_MIN, F_MAX, NCHANS, TSAMP = 1200.0, 1600.0, 16, 1e-3


def _noise(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_method_resolution_and_properties():
    lin = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 30.0, 0.5)
    assert lin.method == "nufft"
    assert lin.guard == 64
    assert lin.tolerance == pytest.approx(1e-6)
    assert lin.max_delay > lin.guard
    assert lin.get_output_nsamps(lin.max_delay + 5) == 5

    uneven = dmtlib.DDMTFFT(
        F_MIN, F_MAX, NCHANS, TSAMP, np.array([0.0, 1.0, 3.0, 7.0], np.float32)
    )
    assert uneven.method == "brute"
    with pytest.raises(ValueError, match="uniformly spaced"):
        dmtlib.DDMTFFT(
            F_MIN,
            F_MAX,
            NCHANS,
            TSAMP,
            np.array([0.0, 1.0, 3.0], np.float32),
            method="nufft",
        )
    with pytest.raises(ValueError, match="unknown method"):
        dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 10.0, 1.0, method="x")


def test_nufft_matches_brute_and_shapes():
    kw = dict(dm_min=0.0, nthreads=1, guard=16)
    brute = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 40.0, 0.5, method="brute", **kw)
    nufft = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 40.0, 0.5, method="nufft", **kw)
    wf = _noise((NCHANS, 1500))
    cold = brute.get_output_nsamps(1500)  # before the stream warms up
    a = brute.execute(wf)
    b = nufft.execute(wf)
    assert a.shape == (81, cold)
    assert brute.get_output_nsamps(1500) == 1500
    assert a.dtype == np.float32
    np.testing.assert_allclose(b, a, atol=1e-5 * np.abs(a).max())


def test_packed_history_and_beams():
    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, size=(NCHANS, 900), dtype=np.uint8)
    p8 = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 20.0, 0.5, nbits=8)
    pf = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 20.0, 0.5)
    np.testing.assert_array_equal(
        p8.execute(packed, nsamps=900), pf.execute(packed.astype(np.float32))
    )

    a = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 20.0, 0.5)
    b = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 20.0, 0.5)
    for seed in range(2):
        a.execute(_noise((NCHANS, 700), seed))
    hist = a.save_history()
    assert hist.size == a.history_state_size()
    b.load_history(hist)
    wf = _noise((NCHANS, 700), 9)
    np.testing.assert_array_equal(a.execute(wf), b.execute(wf))
    with pytest.raises(TypeError, match="float32"):
        b.load_history(hist.astype(np.float64))

    multi = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 20.0, 0.5, nbeams=2)
    out = multi.execute(_noise((2, NCHANS, 800), 4))
    assert out.shape[0] == 2


def test_fft_planner_and_wisdom(tmp_path):
    saved = dmtlib.get_fft_planner()
    dmtlib.set_fft_planner(dmtlib.FFTPlanner.MEASURE)
    assert dmtlib.get_fft_planner() == dmtlib.FFTPlanner.MEASURE
    dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 10.0, 1.0).execute(
        _noise((NCHANS, 600))
    )
    path = tmp_path / "wisdom.txt"
    exported = dmtlib.export_fft_wisdom(str(path))
    dmtlib.set_fft_planner(saved)
    if not exported:
        # Another library loaded first (e.g. NumPy linked to MKL) can export
        # FFTW-compatible symbols whose wisdom functions are no-ops.
        pytest.skip("FFTW symbols are provided by a non-FFTW library")
    dmtlib.forget_fft_wisdom()
    assert dmtlib.import_fft_wisdom(str(path))


def test_fdmt_fft_fractional_flag():
    exact = dmtlib.FDMTFFT(1100.0, 1500.0, 32, 512, TSAMP, 40)  # the default
    plain = dmtlib.FDMTFFT(1100.0, 1500.0, 32, 512, TSAMP, 40, fractional_delays=False)
    assert exact.fractional_delays and not plain.fractional_delays
    wf = _noise((32, 512), 2)
    a = exact.execute(wf)
    b = plain.execute(wf)
    assert a.shape == b.shape
    assert not np.allclose(a, b)
    dmt, _ = dmtlib.compute_fdmt_fft(
        wf, 1100.0, 1500.0, 32, 512, TSAMP, 40, fractional_delays=True
    )
    np.testing.assert_allclose(dmt, a, rtol=1e-5, atol=1e-4)


def test_fdmt_fft_latency_and_suggested_block():
    exact = dmtlib.FDMTFFT(1100.0, 1500.0, 32, 512, TSAMP, 40)  # the default
    plain = dmtlib.FDMTFFT(1100.0, 1500.0, 32, 512, TSAMP, 40, fractional_delays=False)
    assert exact.output_latency == 64  # the interpolation look-ahead
    assert plain.output_latency == 0
    assert plain.suggested_nsamps >= 4 * 40


def test_piecewise_grid_and_method_used():
    lin = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, 30.0, 0.5)
    assert lin.method_used == "nufft"
    assert lin.suggested_nsamps >= 4 * lin.max_delay
    dms = np.concatenate(
        [
            0.5 * np.arange(40),
            [20.3, 21.7, 23.0],
            24.0 + 0.75 * np.arange(64),
        ]
    ).astype(np.float32)
    mixed = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, dms, guard=16)
    brute = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, dms, guard=16, method="brute")
    assert mixed.method_used == "piecewise_nufft"
    assert brute.method_used == "brute"
    wf = _noise((NCHANS, 1500), 3)
    a = brute.execute(wf)
    b = mixed.execute(wf)
    np.testing.assert_allclose(b, a, atol=1e-5 * np.abs(a).max())

    # DDplan-style Levin grid: uniform segments, never coarser than Levin.
    args = (F_MIN, F_MAX, 1024, 6.4e-5, 0.0, 2000.0)
    kw = dict(pulse_width=1e-4, tol=1.2)
    levin = dmtlib.generate_levin_dm_grid(*args, **kw)
    pw = dmtlib.generate_levin_dm_grid(*args, **kw, piecewise=True)
    assert len(levin) <= len(pw) < 2 * len(levin)
    assert pw[-1] >= 2000.0
    steps = np.diff(pw)
    idx = np.clip(np.searchsorted(levin, pw[:-1], side="right") - 1, 0, len(levin) - 2)
    assert np.all(steps <= np.diff(levin)[idx] * 1.0001)
    grid = dmtlib.generate_levin_dm_grid(
        F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 30.0, tol=1.2, piecewise=True
    )
    assert np.all(np.diff(grid) > 0)
    cfg = dmtlib.LevinConfig(0.0, 2000.0, 1e-4, 1.2, piecewise_uniform=True)
    assert cfg.piecewise_uniform
    eng = dmtlib.DDMTFFT(F_MIN, F_MAX, 1024, 6.4e-5, cfg)
    assert eng.method_used == "piecewise_nufft"
    assert eng.plan.dm_grid.size == pw.size


def _check_estimate(backend: str) -> None:
    # A cold stream of equal calls, run until warm, holds the estimate (plus
    # the host-call staging); short calls take several warm-up calls.
    for dm_max, nbits, nsamps in ((20.0, 32, 800), (200.0, 32, 100), (20.0, 8, 700)):
        plan = dmtlib.DDMTPlan(F_MIN, F_MAX, NCHANS, TSAMP, dm_max, 0.5, nbits=nbits)
        kw = dict(nthreads=1, guard=16, backend=backend)
        est = dmtlib.DDMTFFT.estimate_memory(plan, nsamps, **kw)
        eng = dmtlib.DDMTFFT(plan, **kw)
        dtype = np.float32 if nbits == 32 else np.uint8
        block = np.zeros((NCHANS, nsamps), dtype)
        exec_kw = {} if nbits == 32 else {"nsamps": nsamps}
        while True:
            warm = eng.get_output_nsamps(nsamps) == nsamps
            eng.execute(block, **exec_kw)
            if warm:
                break
        got, want = eng.memory_usage, est.usage
        fields = ("plan", "history", "transform", "workspace")
        assert [getattr(got, f) for f in fields] == [getattr(want, f) for f in fields]
        assert want.staging == 0
        assert got.staging == est.host_staging
        assert want.total > 0


def test_estimate_memory_matches_warm_stream_cpu() -> None:
    _check_estimate("cpu")


def test_estimate_memory_matches_warm_stream_gpu(gpu_backend: str) -> None:
    _check_estimate(gpu_backend)


def test_dm_grid_final_and_dedisperse() -> None:
    # Uniform grid -> NUFFT exposes float64 arithmetic progression via
    # dm_grid_final, and dmtlib.dedisperse() wires it.
    dms = np.linspace(0.0, 10.0, 48, dtype=np.float32)
    eng = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, dm_grid=dms)
    assert eng.method_used == "nufft"
    got = eng.dm_grid_final
    assert got.dtype == np.float64
    assert got.shape == dms.shape

    wf = np.ones((NCHANS, 512), dtype=np.float32)
    res = dmtlib.dedisperse(
        wf, F_MIN, F_MAX, TSAMP, dms, engine="ddmt_fft", use_box_smearing=False
    )
    np.testing.assert_array_equal(res.dms, got)

    # Brute force never mutates requested DMs.
    brute = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, dm_grid=dms, method="brute")
    np.testing.assert_array_equal(brute.dm_grid_final, dms.astype(np.float64))


def test_budget_and_kill_mask() -> None:
    cls = dmtlib.DDMTFFT
    plan = dmtlib.DDMTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 30.0, 0.5)
    least = cls.estimate_minimum_memory(plan, 512)
    budget = least.max_memory_bytes
    est = cls.estimate_memory(plan, 512, max_memory_bytes=budget)
    assert least.usage.total <= est.max_memory_bytes == budget
    assert cls(plan, max_memory_bytes=budget).max_memory_bytes == budget
    with pytest.raises(dmtlib.MemoryBudgetError):
        cls.estimate_memory(plan, 512, max_memory_bytes=budget - 1)
    with pytest.raises(dmtlib.MemoryBudgetError):
        cls(plan, max_memory_bytes=1)

    # A killed channel adds nothing, whatever it holds.
    wf = _noise((NCHANS, 512))
    mask = np.ones(NCHANS, dtype=bool)
    mask[3] = False
    zeroed = wf.copy()
    zeroed[3] = 0.0
    band = (F_MIN, F_MAX, NCHANS, TSAMP, 30.0, 0.5)
    got = cls(*band, kill_mask=mask).execute(wf)
    np.testing.assert_allclose(got, cls(*band).execute(zeroed), atol=1e-4)
    with pytest.raises(TypeError, match="bool or integer"):
        cls(*band, kill_mask=mask * 1.0)
