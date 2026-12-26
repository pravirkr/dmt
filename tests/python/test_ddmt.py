import numpy as np
import pytest

from dmtlib import (
    DDMT,
    SDMT,
    DDMTPlan,
    LevinConfig,
    MemoryBudgetError,
    available_backends,
    generate_levin_dm_grid,
)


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
    def test_packed_and_time_major_execution(self, nbits: int) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 16
        nsamps = 64
        tsamp = 0.001
        dm_grid = np.array([0.0, 5.0, 15.0], dtype=np.float32)

        plan = DDMTPlan(f_min, f_max, nchans, tsamp, dm_grid, nbits=nbits)
        ddmt = DDMT(plan)

        mask = (1 << nbits) - 1
        raw = (np.arange(nchans * nsamps, dtype=np.uint64) * 37 + 11) & mask
        raw = raw.reshape((nchans, nsamps))

        # Channel-major packing
        chan_row_bytes = (nsamps * nbits + 7) // 8
        chan_major = np.zeros((nchans, chan_row_bytes), dtype=np.uint8)
        if nbits == 16:
            chan_major.view(np.uint16)[:] = raw
        elif nbits == 8:
            chan_major[:] = raw.astype(np.uint8)
        else:
            for c in range(nchans):
                for s in range(nsamps):
                    val = int(raw[c, s])
                    bit_off = s * nbits
                    byte_idx = bit_off // 8
                    bit_sub = bit_off % 8
                    chan_major[c, byte_idx] |= val << bit_sub

        # Time-major packing
        time_samp_bytes = (nchans * nbits + 7) // 8
        time_major = np.zeros((nsamps, time_samp_bytes), dtype=np.uint8)
        if nbits == 16:
            time_major.view(np.uint16)[:] = raw.T
        elif nbits == 8:
            time_major[:] = raw.T.astype(np.uint8)
        else:
            for s in range(nsamps):
                for c in range(nchans):
                    val = int(raw[c, s])
                    bit_off = c * nbits
                    byte_idx = bit_off // 8
                    bit_sub = bit_off % 8
                    time_major[s, byte_idx] |= val << bit_sub

        out_chan = ddmt.execute(chan_major, nsamps=nsamps)
        ddmt.reset_history()  # shared stream history
        out_time = ddmt.execute_time_major(time_major, nsamps=nsamps)

        np.testing.assert_array_equal(out_time, out_chan)

    def test_streaming_history(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        tsamp = 0.001
        dms = np.array([0.0, 4.0], dtype=np.float32)

        ddmt = DDMT(f_min, f_max, nchans, tsamp, dms)

        total_nsamps = 256
        rng = np.random.default_rng(42)
        full_waterfall = rng.standard_normal((nchans, total_nsamps)).astype(np.float32)

        # 1. Monolithic one-shot execute
        ddmt_mono = DDMT(f_min, f_max, nchans, tsamp, dms)
        dmt_expected = ddmt_mono.execute(full_waterfall)

        # 2. Streamed execution across two chunks
        chunk1_samps = 100
        chunk1 = np.ascontiguousarray(full_waterfall[:, :chunk1_samps])
        chunk2 = np.ascontiguousarray(full_waterfall[:, chunk1_samps:])

        ddmt.reset_history()
        out1 = ddmt.execute(chunk1)
        out2 = ddmt.execute(chunk2)

        dmt_streamed = np.concatenate([out1, out2], axis=1)
        np.testing.assert_allclose(dmt_streamed, dmt_expected, rtol=1e-5, atol=1e-5)

        # 3. Save / load history
        hist = ddmt.save_history()
        assert len(hist) == ddmt.history_state_size()

        ddmt.reset_history()
        ddmt.load_history(hist)
        chunk3 = rng.standard_normal((nchans, 32)).astype(np.float32)
        out3 = ddmt.execute(chunk3)
        assert out3.shape[1] == 32

    def test_multi_beam_float(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 64
        nbeams = 3
        tsamp = 0.001
        dms = np.array([0.0, 5.0, 10.0], dtype=np.float32)

        ddmt_multi = DDMT(f_min, f_max, nchans, tsamp, dms, nbeams=nbeams)
        assert ddmt_multi.nbeams == nbeams

        rng = np.random.default_rng(123)
        waterfall = rng.standard_normal((nbeams, nchans, nsamps)).astype(np.float32)

        out_multi = ddmt_multi.execute(waterfall)
        assert out_multi.ndim == 3
        assert out_multi.shape[0] == nbeams
        assert out_multi.shape[1] == len(dms)

        # Compare each beam against single-beam DDMT
        for b in range(nbeams):
            ddmt_single = DDMT(f_min, f_max, nchans, tsamp, dms)
            out_single = ddmt_single.execute(waterfall[b])
            np.testing.assert_allclose(out_multi[b], out_single, rtol=1e-5, atol=1e-5)

    def test_multi_beam_packed_and_time_major(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 48
        nbeams = 2
        tsamp = 0.001
        dms = np.array([0.0, 4.0], dtype=np.float32)

        plan = DDMTPlan(f_min, f_max, nchans, tsamp, dms, nbits=8)
        ddmt_multi = DDMT(plan, nbeams=nbeams)

        raw = (
            (np.arange(nbeams * nchans * nsamps, dtype=np.uint64) * 17 + 3) % 256
        ).astype(np.uint8)
        chan_major = raw.reshape((nbeams, nchans, nsamps))
        time_major = np.ascontiguousarray(
            chan_major.transpose((0, 2, 1))  # (nbeams, nsamps, nchans)
        )

        out_chan = ddmt_multi.execute(chan_major, nsamps=nsamps)
        ddmt_multi.reset_history()  # shared stream history
        out_time = ddmt_multi.execute_time_major(time_major, nsamps=nsamps)
        np.testing.assert_array_equal(out_time, out_chan)
        assert out_chan.shape[0] == nbeams

    def test_multi_beam_streaming(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 128
        nbeams = 2
        tsamp = 0.001
        dms = np.array([0.0, 3.0, 6.0], dtype=np.float32)

        rng = np.random.default_rng(999)
        waterfall = rng.standard_normal((nbeams, nchans, nsamps)).astype(np.float32)

        mono = DDMT(f_min, f_max, nchans, tsamp, dms, nbeams=nbeams)
        out_expected = mono.execute(waterfall)

        streamed = DDMT(f_min, f_max, nchans, tsamp, dms, nbeams=nbeams)
        split = 50
        out1 = streamed.execute(np.ascontiguousarray(waterfall[:, :, :split]))
        out2 = streamed.execute(np.ascontiguousarray(waterfall[:, :, split:]))

        out_cat = np.concatenate([out1, out2], axis=2)
        np.testing.assert_allclose(out_cat, out_expected, rtol=1e-5, atol=1e-5)

        # Multi-beam save / load history
        hist = streamed.save_history()
        assert len(hist) == streamed.history_state_size()
        streamed.reset_history()
        streamed.load_history(hist)
        out3 = streamed.execute(np.ascontiguousarray(waterfall[:, :, :30]))
        assert out3.shape[2] == 30

    @pytest.mark.parametrize("nbits", [1, 2, 4, 8, 16])
    def test_packed_streaming(self, nbits: int) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 8
        nsamps = 120
        split = 67  # unaligned sub-byte boundary
        tsamp = 0.001
        dm_grid = np.array([0.0, 5.0, 10.0], dtype=np.float32)

        plan = DDMTPlan(f_min, f_max, nchans, tsamp, dm_grid, nbits=nbits)
        mono = DDMT(plan)

        mask = (1 << nbits) - 1
        raw = (np.arange(nchans * nsamps, dtype=np.uint64) * 31 + 7) & mask
        raw = raw.reshape((nchans, nsamps))

        # Helper to pack 2D array (nchans, count)
        def pack_data(arr: np.ndarray) -> np.ndarray:
            c_cnt, s_cnt = arr.shape
            r_bytes = (s_cnt * nbits + 7) // 8 if nbits < 8 else s_cnt * (nbits // 8)
            buf = np.zeros((c_cnt, r_bytes), dtype=np.uint8)
            if nbits == 16:
                buf.view(np.uint16)[:] = arr.astype(np.uint16)
            elif nbits == 8:
                buf[:] = arr.astype(np.uint8)
            else:
                for c in range(c_cnt):
                    for s in range(s_cnt):
                        val = int(arr[c, s])
                        bit_off = s * nbits
                        byte_idx = bit_off // 8
                        bit_sub = bit_off % 8
                        buf[c, byte_idx] |= (val & mask) << bit_sub
            return buf

        mono_packed = pack_data(raw)
        out_mono = mono.execute(mono_packed, nsamps=nsamps)

        streamed = DDMT(plan)
        c1_packed = pack_data(raw[:, :split])
        c2_packed = pack_data(raw[:, split:])

        out1 = streamed.execute(c1_packed, nsamps=split)
        out2 = streamed.execute(c2_packed, nsamps=nsamps - split)

        out_streamed = np.concatenate([out1, out2], axis=1)
        np.testing.assert_array_equal(out_streamed, out_mono)

    def test_packed_history_save_load(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 4
        nbits = 2
        tsamp = 0.001
        dms = np.array([0.0, 5.0], dtype=np.float32)

        plan = DDMTPlan(f_min, f_max, nchans, tsamp, dms, nbits=nbits)
        ddmt1 = DDMT(plan)
        state_sz = ddmt1.history_state_size()

        # Cold save succeeds (validated header records hist_len = 0), while
        # loading an all-zero buffer is rejected.
        with pytest.raises(ValueError):
            ddmt1.load_history(np.zeros(state_sz, dtype=np.uint8))
        cold_hist = ddmt1.save_history()
        assert cold_hist.dtype == np.uint8
        assert cold_hist.size == state_sz
        ddmt1.load_history(cold_hist)
        assert ddmt1.get_output_nsamps(32) < 32

        chunk1_samps = 64
        mask = (1 << nbits) - 1
        raw1 = (
            (np.arange(nchans * chunk1_samps, dtype=np.uint64) * 11 + 3) & mask
        ).reshape((nchans, chunk1_samps))
        r_bytes1 = (chunk1_samps * nbits + 7) // 8
        c1 = np.zeros((nchans, r_bytes1), dtype=np.uint8)
        for c in range(nchans):
            for s in range(chunk1_samps):
                val = int(raw1[c, s])
                bit_off = s * nbits
                c1[c, bit_off // 8] |= (val & mask) << (bit_off % 8)

        ddmt1.execute(c1, nsamps=chunk1_samps)

        # Save history
        hist = ddmt1.save_history()
        assert hist.dtype == np.uint8
        assert hist.size == state_sz

        # Load into fresh ddmt2
        ddmt2 = DDMT(plan)
        assert ddmt2.get_output_nsamps(32) < 32  # cold
        ddmt2.load_history(hist)
        assert ddmt2.get_output_nsamps(32) == 32  # warm

        # Feed chunk2 to both
        chunk2_samps = 48
        raw2 = (
            (np.arange(nchans * chunk2_samps, dtype=np.uint64) * 19 + 5) & mask
        ).reshape((nchans, chunk2_samps))
        r_bytes2 = (chunk2_samps * nbits + 7) // 8
        c2 = np.zeros((nchans, r_bytes2), dtype=np.uint8)
        for c in range(nchans):
            for s in range(chunk2_samps):
                val = int(raw2[c, s])
                bit_off = s * nbits
                c2[c, bit_off // 8] |= (val & mask) << (bit_off % 8)

        out1 = ddmt1.execute(c2, nsamps=chunk2_samps)
        out2 = ddmt2.execute(c2, nsamps=chunk2_samps)
        np.testing.assert_array_equal(out1, out2)

        # reset_history clears state
        ddmt2.reset_history()
        assert ddmt2.get_output_nsamps(32) < 32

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

    @pytest.mark.parametrize("nbits", [1, 2, 4, 8, 16])
    def test_packed_matches_ddmt_exactly(self, nbits: int) -> None:
        nsamps = 2000
        mask = (1 << nbits) - 1
        rng = np.random.default_rng(3)
        raw = rng.integers(0, 1 << nbits, (self.NCHANS, nsamps), dtype=np.uint64) & mask
        chan_row_bytes = (
            (nsamps * nbits + 7) // 8 if nbits < 8 else nsamps * (nbits // 8)
        )
        data = np.zeros((self.NCHANS, chan_row_bytes), dtype=np.uint8)
        if nbits == 16:
            data.view(np.uint16)[:] = raw
        elif nbits == 8:
            data[:] = raw.astype(np.uint8)
        else:
            for c in range(self.NCHANS):
                for s in range(nsamps):
                    val = int(raw[c, s])
                    bit_off = s * nbits
                    data[c, bit_off // 8] |= val << (bit_off % 8)

        args = (self.F_MIN, self.F_MAX, self.NCHANS, self.TSAMP, self.DMS)
        ddmt = DDMT(*args, nthreads=1, nbits=nbits)
        sdmt = SDMT(*args, nthreads=1, nbits=nbits)
        np.testing.assert_array_equal(
            sdmt.execute(data, nsamps=nsamps), ddmt.execute(data, nsamps=nsamps)
        )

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

    def test_unavailable_backend_raises(self) -> None:
        missing = [b for b in ("cuda", "hip") if b not in available_backends()]
        if not missing:
            pytest.skip("every GPU backend is available in this build")
        with pytest.raises(ValueError):
            SDMT(
                self.F_MIN,
                self.F_MAX,
                self.NCHANS,
                self.TSAMP,
                self.DMS,
                backend=missing[0],
            )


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


def _check_estimate(backend: str) -> None:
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


def test_estimate_memory_matches_instance_cpu() -> None:
    _check_estimate("cpu")


def test_estimate_memory_matches_instance_gpu(gpu_backend: str) -> None:
    _check_estimate(gpu_backend)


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


def test_partial_warmup_and_header_validation_python() -> None:
    dms = np.array([0.0, 5.0, 10.0, 20.0], dtype=np.float32)
    plan = DDMTPlan(1000.0, 1500.0, 16, 0.001, dms)
    max_d = plan.max_delay
    b1 = max_d // 2
    b2 = max_d + 16
    rng = np.random.default_rng(123)
    wf = rng.standard_normal((16, b1 + b2)).astype(np.float32)

    expected = DDMT(plan).execute(wf)
    a = DDMT(plan)
    cold = a.save_history()
    assert cold.size == a.history_state_size()
    a.load_history(cold)
    assert a.execute(np.ascontiguousarray(wf[:, :b1])).shape[1] == 0
    partial = a.save_history()

    b = SDMT(plan)
    b.load_history(partial)
    got = b.execute(np.ascontiguousarray(wf[:, b1:]))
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
