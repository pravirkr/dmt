import numpy as np
import pytest

from dmtlib import (
    DDMT,
    SDMT,
    DDMTPlan,
    LevinConfig,
    MemoryBudgetError,
    generate_levin_dm_grid,
)

from ._helpers import pack_lsb_first


class TestDDMT:
    def test_execute_ones(self) -> None:
        nchans = 8
        nsamps = 64
        ddmt = DDMT(1000.0, 1500.0, nchans, 0.001, 10.0, 5.0)
        waterfall = np.ones((nchans, nsamps), dtype=np.float32)
        dmt = ddmt.execute(waterfall)
        assert dmt.ndim == 2
        assert dmt.shape[0] >= 1
        assert dmt.shape[1] <= nsamps
        np.testing.assert_allclose(dmt[0], nchans, rtol=0, atol=1e-5)

    def test_custom_dm_grid(self) -> None:
        nchans = 8
        nsamps = 32
        dm_grid = np.array([0.0, 2.5], dtype=np.float32)
        ddmt = DDMT(1000.0, 1500.0, nchans, 0.001, dm_grid)
        waterfall = np.ones((nchans, nsamps), dtype=np.float32)
        dmt = ddmt.execute(waterfall)
        assert dmt.shape[0] == 2

    def test_levin_grid_generation_and_plan(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 16
        tsamp = 0.001
        dm_start = 0.0
        dm_end = 50.0
        pw = 0.001
        tol = 1.25

        grid = generate_levin_dm_grid(
            f_min, f_max, nchans, tsamp, dm_start, dm_end, pulse_width=pw, tol=tol
        )
        assert len(grid) > 1
        assert grid[0] == 0.0
        assert grid[-1] >= dm_end
        assert np.all(np.diff(grid) > 0)

        levin = LevinConfig(dm_start, dm_end, pw, tol)
        plan = DDMTPlan(f_min, f_max, nchans, tsamp, levin)
        np.testing.assert_allclose(plan.dm_grid, grid, rtol=1e-5)

        ddmt = DDMT(f_min, f_max, nchans, tsamp, levin)
        np.testing.assert_allclose(ddmt.plan.dm_grid, grid, rtol=1e-5)

    def test_kill_mask(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 64
        tsamp = 0.001

        mask = np.ones(nchans, dtype=np.uint8)
        mask[0] = 0
        mask[2] = 0

        ddmt = DDMT(f_min, f_max, nchans, tsamp, 10.0, 5.0, kill_mask=mask)
        waterfall = np.ones((nchans, nsamps), dtype=np.float32)
        dmt = ddmt.execute(waterfall)
        # DM=0 sums unmasked channels only (8 - 2 = 6)
        np.testing.assert_allclose(dmt[0], nchans - 2, rtol=0, atol=1e-5)

    @pytest.mark.parametrize("nbits", [1, 2, 4, 8, 16])
    def test_multi_beam_packed_and_time_major(self, nbits: int) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 48
        nbeams = 2
        tsamp = 0.001
        dms = np.array([0.0, 4.0], dtype=np.float32)

        plan = DDMTPlan(f_min, f_max, nchans, tsamp, dms, nbits=nbits)
        ddmt_multi = DDMT(plan, nbeams=nbeams)
        assert ddmt_multi.nbeams == nbeams

        codes = np.random.default_rng(3).integers(
            0, 1 << nbits, (nbeams, nchans, nsamps)
        )
        chan_major = pack_lsb_first(codes, nbits)
        time_major = pack_lsb_first(codes.transpose(0, 2, 1), nbits)

        out_chan = ddmt_multi.execute(chan_major, nsamps=nsamps)
        ddmt_multi.reset_history()  # shared stream history
        out_time = ddmt_multi.execute_time_major(time_major, nsamps=nsamps)
        np.testing.assert_array_equal(out_time, out_chan)
        assert out_chan.shape == (nbeams, 2, nsamps - plan.max_delay)

        values = codes.astype(np.float32)
        out_float = DDMT(f_min, f_max, nchans, tsamp, dms, nbeams=nbeams).execute(
            values
        )
        np.testing.assert_array_equal(out_float, out_chan)
        for b in range(nbeams):
            want = DDMT(f_min, f_max, nchans, tsamp, dms).execute(values[b])
            np.testing.assert_array_equal(out_chan[b], want)

    def test_time_major_streaming_matches_monolithic(self) -> None:
        nchans = 16
        nsamps = 200
        dms = np.array([0.0, 3.0, 8.0, 15.0], dtype=np.float32)
        plan = DDMTPlan(1000.0, 1500.0, nchans, 0.001, dms, nbits=8)
        rng = np.random.default_rng(7)
        chan_major = rng.integers(0, 256, (nchans, nsamps), dtype=np.uint8)
        time_major = np.ascontiguousarray(chan_major.T)

        expected = DDMT(plan).execute(chan_major, nsamps=nsamps)

        ddmt = DDMT(plan)
        bounds = [0, 3, 40, 41, 130, nsamps]
        parts = [
            ddmt.execute_time_major(np.ascontiguousarray(time_major[a:b]), nsamps=b - a)
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
        np.testing.assert_array_equal(np.concatenate(parts, axis=1), expected)

    def test_gulp_size(self) -> None:
        ddmt = DDMT(1000.0, 1500.0, 8, 0.001, 10.0, 5.0)
        default = ddmt.gulp_size
        assert default > 0
        ddmt.set_gulp_size(1024)
        assert ddmt.gulp_size == 1024
        ddmt.set_gulp_size(0)
        assert ddmt.gulp_size == default


class TestSDMT:
    # Dense grid: consecutive trials differ by about one sample across the
    # band, so most partial sums are shared.
    F_MIN, F_MAX, NCHANS, TSAMP = 1000.0, 1500.0, 256, 0.001
    DMS = (0.4 * np.arange(400)).astype(np.float32)

    def test_is_a_ddmt(self) -> None:
        sdmt = SDMT(self.F_MIN, self.F_MAX, self.NCHANS, self.TSAMP, self.DMS)
        assert isinstance(sdmt, DDMT)
        assert sdmt.backend == "cpu"

    def test_float_matches_ddmt_and_streams(self) -> None:
        nsamps = 2000
        rng = np.random.default_rng(4)
        wf = rng.standard_normal((self.NCHANS, nsamps)).astype(np.float32)
        args = (self.F_MIN, self.F_MAX, self.NCHANS, self.TSAMP, self.DMS)
        expected = DDMT(*args).execute(wf)

        sdmt = SDMT(*args, nthreads=1)
        out1 = sdmt.execute(np.ascontiguousarray(wf[:, :900]))
        out2 = sdmt.execute(np.ascontiguousarray(wf[:, 900:]))
        got = np.concatenate([out1, out2], axis=1)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)

        hist = sdmt.save_history()
        assert len(hist) == sdmt.history_state_size()
        sdmt.reset_history()
        sdmt.load_history(hist)
        assert sdmt.execute(np.ascontiguousarray(wf[:, :64])).shape[1] == 64

    def test_time_major_matches_channel_major(self) -> None:
        nsamps = 1500
        rng = np.random.default_rng(5)
        data = rng.integers(0, 256, (self.NCHANS, nsamps), dtype=np.uint8)
        sdmt = SDMT(self.F_MIN, self.F_MAX, self.NCHANS, self.TSAMP, self.DMS, nbits=8)
        out_chan = sdmt.execute(data, nsamps=nsamps)
        sdmt.reset_history()
        out_time = sdmt.execute_time_major(np.ascontiguousarray(data.T), nsamps=nsamps)
        np.testing.assert_array_equal(out_time, out_chan)


def test_strided_dm_grid_and_kill_mask_follow_logical_order() -> None:
    f_min, f_max, tsamp = 1000.0, 1500.0, 0.001
    raw = np.array([0.0, 100.0, 1.0, 101.0], dtype=np.float32)
    plan = DDMTPlan(f_min, f_max, 4, tsamp, raw[::2])
    np.testing.assert_allclose(plan.dm_grid, [0.0, 1.0])

    reversed_grid = np.array([0.0, 5.0, 10.0], dtype=np.float32)[::-1]
    reversed_plan = DDMTPlan(f_min, f_max, 4, tsamp, reversed_grid)
    np.testing.assert_allclose(reversed_plan.dm_grid, [10.0, 5.0, 0.0])

    mask = np.array([0, 9, 2, 9, 0, 9, 255, 9], dtype=np.uint8)[::2]
    plan.kill_mask = mask
    np.testing.assert_array_equal(plan.kill_mask, [0, 1, 0, 1])
    assert plan.effective_variance == pytest.approx(2.0)


def test_bound_plan_rejects_mask_changes_and_bad_inputs() -> None:
    nchans, nsamps = 4, 32
    engine = DDMT(1000.0, 1500.0, nchans, 0.001, 10.0, 5.0)
    waterfall = np.ones((nchans, nsamps), dtype=np.float32)
    before = engine.execute(waterfall)
    with pytest.raises(ValueError, match="bound"):
        engine.plan.kill_mask = np.zeros(nchans, dtype=np.uint8)
    engine.reset_history()
    np.testing.assert_allclose(engine.execute(waterfall), before)

    standalone = DDMTPlan(1000.0, 1500.0, nchans, 0.001, 10.0, 5.0)
    standalone.kill_mask = np.array([2, 2, 2, 2], dtype=np.uint8)
    np.testing.assert_array_equal(standalone.kill_mask, [1, 1, 1, 1])
    assert standalone.effective_variance == pytest.approx(nchans)

    with pytest.raises(ValueError):
        DDMTPlan(-1500.0, -1000.0, nchans, 0.001, 10.0, 5.0)
    with pytest.raises(ValueError):
        DDMTPlan(
            1000.0,
            1500.0,
            nchans,
            0.001,
            np.array([np.nan], dtype=np.float32),
        )
    with pytest.raises(ValueError):
        DDMTPlan(1000.0, 1500.0, nchans, 0.001, np.array([-1.0], dtype=np.float32))
    with pytest.raises(ValueError):
        DDMT(1000.0, 1500.0, nchans, 0.001, 10.0, 5.0, nbeams=0)
    with pytest.raises(ValueError, match="shape"):
        engine.execute(np.ones((nchans - 1, nsamps), dtype=np.float32))
    with pytest.raises(TypeError, match="bool or integer"):
        DDMT(
            1000.0,
            1500.0,
            nchans,
            0.001,
            10.0,
            5.0,
            kill_mask=np.array([1.0, 0.5, 0.0, 1.0], dtype=np.float32),
        )


def test_kill_mask_takes_bool_and_any_integer_dtype() -> None:
    args = (1000.0, 1500.0, 4, 0.001, 10.0, 5.0)
    # Nonzero keeps a channel. The test runs before any narrowing to uint8,
    # so 256 and -1 cannot wrap around to 0 (a killed channel).
    for mask in (
        np.array([1, 0, 1, 1]),  # int64, NumPy's default integer dtype
        np.array([1, 0, 1, 1], dtype=np.int32),
        np.array([1, 0, 2**40, 1], dtype=np.uint64),
        np.array([1, 0, 256, -1]),
        np.array([True, False, True, True]),
        np.array([9, 9, 0, 0, 9, 9, 9, 9], dtype=np.uint8)[1::2],
        [1, 0, 300, 1],
        (True, False, True, True),
    ):
        engine = DDMT(*args, kill_mask=mask)
        np.testing.assert_array_equal(engine.plan.kill_mask, [1, 0, 1, 1])
    assert DDMT(*args, kill_mask=[]).plan.effective_variance == pytest.approx(4.0)

    plan = DDMTPlan(*args)
    plan.kill_mask = np.array([0, 1, 0, 7])
    np.testing.assert_array_equal(plan.kill_mask, [0, 1, 0, 1])
    for bad in (
        np.array([1.0, 0.0, 1.0, 1.0]),
        [1.0, 0.0, 1.0, 1.0],
        [1, 0, 0.5, 1],
        np.array([1, 0, 1, 1], dtype=np.complex64),
        np.array([1, 0, 1, 1], dtype=object),
        "1011",
    ):
        with pytest.raises(TypeError, match="bool or integer"):
            DDMT(*args, kill_mask=bad)
        with pytest.raises(TypeError, match="bool or integer"):
            plan.kill_mask = bad
    with pytest.raises(TypeError, match="bool or integer"):
        plan.kill_mask = None
    with pytest.raises(ValueError, match="1-D"):
        DDMT(*args, kill_mask=np.ones((2, 2), dtype=np.uint8))


def test_estimate_memory_matches_instance(backend: str) -> None:
    # After every call of a stream of equal calls, an instance holds the
    # estimate plus the host-call staging (explicit gulp below the call).
    for cls in (DDMT, SDMT):
        for nbits, gulp in ((32, 0), (4, 300)):
            plan = DDMTPlan(1200.0, 1600.0, 16, 1e-3, 20.0, 0.5, nbits=nbits)
            est = cls.estimate_memory(plan, 1000, 2, gulp_size=gulp, backend=backend)
            eng = cls(plan, nthreads=2, backend=backend)
            eng.set_gulp_size(gulp)
            dtype = np.float32 if nbits == 32 else np.uint8
            nbytes = 1000 if nbits == 32 else 500
            block = np.zeros((16, nbytes), dtype)
            exec_kw = {} if nbits == 32 else {"nsamps": 1000}
            for _ in range(2):
                eng.execute(block, **exec_kw)
                got, want = eng.memory_usage, est.usage
                assert (got.plan, got.history) == (want.plan, want.history)
                assert (got.staging, got.pinned) == (est.host_staging, est.host_pinned)
            assert want.total > 0


def test_lazy_plan_and_observability_getters() -> None:
    dms = np.array([15.0, 0.0, 7.5], dtype=np.float32)
    plan = DDMTPlan(1000.0, 1500.0, 16, 0.001, dms)
    table = plan.delay_table
    assert table.shape == (3, 16)
    assert plan.max_delay == int(table.max())
    for idm in range(3):
        for ch in range(16):
            assert plan.delay(idm, ch) == int(table[idm, ch])

    eng = DDMT(plan)
    assert eng.max_delay == plan.max_delay
    assert eng.max_memory_bytes == 10 * 1024**3
    assert eng.selected_path == "direct"
    np.testing.assert_array_equal(eng.dm_grid_final, dms)
    assert "path direct" in eng.summary()

    with pytest.raises(MemoryBudgetError):
        DDMT(plan, max_memory_bytes=64)
    with pytest.raises(MemoryBudgetError):
        SDMT.estimate_memory(plan, 1000, max_memory_bytes=64)


@pytest.mark.parametrize("nbits", [2, 32])
def test_partial_warmup_and_header_validation_python(nbits: int) -> None:
    dms = np.array([0.0, 5.0, 10.0, 20.0], dtype=np.float32)
    plan = DDMTPlan(1000.0, 1500.0, 16, 0.001, dms, nbits=nbits)
    max_d = plan.max_delay
    b1 = max_d // 2
    b2 = max_d + 16
    rng = np.random.default_rng(123)
    if nbits == 32:
        wf = rng.standard_normal((16, b1 + b2)).astype(np.float32)
    else:
        wf = rng.integers(0, 1 << nbits, (16, b1 + b2))

    def run(engine: DDMT, x: np.ndarray) -> np.ndarray:
        if nbits == 32:
            return engine.execute(np.ascontiguousarray(x))
        return engine.execute(pack_lsb_first(x, nbits), nsamps=x.shape[1])

    expected = run(DDMT(plan), wf)
    a = DDMT(plan)
    cold = a.save_history()
    assert cold.size == a.history_state_size()
    a.load_history(cold)
    assert run(a, wf[:, :b1]).shape[1] == 0
    partial = a.save_history()

    b = SDMT(plan)
    b.load_history(partial)
    assert b.get_output_nsamps(b2) == expected.shape[1]
    got = run(b, wf[:, b1:])
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)

    with pytest.raises(ValueError):
        b.load_history(np.zeros_like(partial))


def test_gpu_unsorted_dms_and_cross_backend_history(gpu_backend: str) -> None:
    rng = np.random.default_rng(55)
    dms = rng.permutation(np.arange(128, dtype=np.float32) * 0.5)
    plan = DDMTPlan(1000.0, 1500.0, 64, 0.001, dms, nbits=8)
    gpu_d = DDMT(plan, backend=gpu_backend)
    gpu_s = SDMT(plan, backend=gpu_backend)
    assert gpu_d.selected_path != "direct"
    assert gpu_s.selected_path != "direct"

    max_d = plan.max_delay
    b1 = max_d // 2
    b2 = max_d + 32
    wf = rng.integers(0, 256, (64, b1 + b2), dtype=np.uint8)
    expected = DDMT(plan).execute(wf, nsamps=b1 + b2)

    gpu_d.execute(np.ascontiguousarray(wf[:, :b1]), nsamps=b1)
    snap = gpu_d.save_history()
    cpu_s = SDMT(plan, backend="cpu")
    cpu_s.load_history(snap)
    got = cpu_s.execute(np.ascontiguousarray(wf[:, b1:]), nsamps=b2)
    np.testing.assert_array_equal(got, expected)
