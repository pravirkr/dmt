import numpy as np
import pytest

from dmtlib import FDMT, FDMTFFT, compute_fdmt_fft, libdmt

try:
    from ._helpers import pack_lsb_first
except ImportError:
    from _helpers import pack_lsb_first


class TestFDMTFFT:
    def test_fdmt_fft_initialise_shape(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 128
        nsamples = 512
        tsamp = 0.001
        dt_max = 64

        thefdmt = FDMTFFT(f_min, f_max, nchans, nsamples, tsamp, dt_max)
        waterfall = np.ones((nchans, nsamples), dtype=np.float32)
        dmt_output = thefdmt.execute(waterfall)

        assert dmt_output.shape == (thefdmt.dt_grid_final.size, nsamples)
        assert thefdmt.nbeams == 1
        assert thefdmt.plan.nsamps == nsamples
        assert thefdmt.plan.mode == "valid"

    def test_fdmt_fft_numerical_equivalence_roll(self) -> None:
        f_min = 1200.0
        f_max = 1600.0
        nchans = 64
        nsamples = 256
        tsamp = 0.0005
        dt_max = 48
        dt_min = 0

        rng = np.random.default_rng(42)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        # Integer delays: the FDMT-equivalence mode.
        fdmt_fft = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            dt_min,
            mode="roll",
            fractional_delays=False,
        )
        fdmt_roll = FDMT(
            f_min, f_max, nchans, nsamples, tsamp, dt_max, dt_min, mode="roll"
        )

        dmt_fft = fdmt_fft.execute(waterfall)
        dmt_roll = fdmt_roll.execute(waterfall)

        assert dmt_fft.shape == dmt_roll.shape
        np.testing.assert_allclose(dmt_fft, dmt_roll, rtol=1e-3, atol=1e-3)

    def test_fdmt_fft_full_mode(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 32
        nsamples = 256
        tsamp = 0.001
        dt_max = 32
        rng = np.random.default_rng(7)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        fdmt_fft = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            mode="full",
            fractional_delays=False,
        )
        fdmt = FDMT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="full")
        a = fdmt_fft.execute(waterfall)
        b = fdmt.execute(waterfall)
        np.testing.assert_allclose(
            a[:, :nsamples], b[:, :nsamples], rtol=1e-4, atol=1e-4
        )

    def test_fdmt_fft_valid_streaming(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 16
        nsamples = 128
        tsamp = 0.001
        dt_max = 24
        rng = np.random.default_rng(3)

        fdmt_fft = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            mode="valid",
            fractional_delays=False,
        )
        fdmt = FDMT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="valid")
        fdmt_fft.reset_history()
        fdmt.reset_history()
        for i in range(3):
            waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)
            np.testing.assert_allclose(
                fdmt_fft.execute(waterfall),
                fdmt.execute(waterfall),
                rtol=3e-3,
                atol=3e-3,
            )

    def test_fdmt_fft_odd_channels(self) -> None:
        f_min = 800.0
        f_max = 1200.0
        nchans = 37
        nsamples = 256
        tsamp = 0.001
        dt_max = 32

        rng = np.random.default_rng(123)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        fdmt_fft = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            mode="roll",
            fractional_delays=False,
        )
        fdmt_roll = FDMT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="roll")

        np.testing.assert_allclose(
            fdmt_fft.execute(waterfall),
            fdmt_roll.execute(waterfall),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_fdmt_fft_multibeam(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 32
        nsamples = 128
        tsamp = 0.001
        dt_max = 20
        nbeams = 2

        rng = np.random.default_rng(999)
        waterfall_beam0 = rng.standard_normal((nchans, nsamples), dtype=np.float32)
        waterfall_beam1 = rng.standard_normal((nchans, nsamples), dtype=np.float32)
        waterfall_multi = np.stack([waterfall_beam0, waterfall_beam1], axis=0)

        fdmt_multi = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            nbeams=nbeams,
            mode="roll",
        )
        fdmt_single = FDMTFFT(
            f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="roll"
        )

        dmt_multi = fdmt_multi.execute(waterfall_multi)
        dmt_single0 = fdmt_single.execute(waterfall_beam0)
        dmt_single1 = fdmt_single.execute(waterfall_beam1)

        assert dmt_multi.shape == (nbeams, fdmt_multi.dt_grid_final.size, nsamples)
        np.testing.assert_allclose(dmt_multi[0], dmt_single0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dmt_multi[1], dmt_single1, rtol=1e-5, atol=1e-5)

    def test_fdmt_fft_convenience_function(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 32
        nsamples = 128
        tsamp = 0.001
        dt_max = 20

        rng = np.random.default_rng(777)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        dmt_conv, plan = compute_fdmt_fft(
            waterfall, f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="valid"
        )
        dmt_conv = dmt_conv[: plan.dmt_ndms * plan.dmt_nsamps].reshape(
            plan.dmt_ndms, plan.dmt_nsamps
        )
        fdmt = FDMTFFT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="valid")
        dmt_direct = fdmt.execute(waterfall)

        assert dmt_conv.shape == (plan.dmt_ndms, plan.dmt_nsamps)
        np.testing.assert_allclose(dmt_conv, dmt_direct, rtol=1e-5, atol=1e-5)

    def test_fdmt_fft_frb_track_detection(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 64
        nsamples = 512
        tsamp = 0.001
        dt_max = 100

        fdmt = FDMTFFT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="roll")
        waterfall = np.zeros((nchans, nsamples), dtype=np.float32)

        target_dm_idx = len(fdmt.dt_grid_final) // 2
        target_toffset = 200
        libdmt.add_frb_track(
            waterfall,
            fdmt.plan,
            dm_idx=target_dm_idx,
            amplitude=10.0,
            toffset=target_toffset,
            width=1,
        )

        dmt = fdmt.execute(waterfall)
        peak_dm, peak_t = np.unravel_index(np.argmax(dmt), dmt.shape)

        assert peak_dm == target_dm_idx
        assert peak_t == target_toffset

    def test_fdmt_fft_custom_grids(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 64
        nsamples = 256
        tsamp = 0.001

        dt_arr = np.array([0, 5, 10, 20, 30, 45], dtype=np.int32)
        fdmt_dt = FDMTFFT(
            f_min, f_max, nchans, nsamples, tsamp, dt_arr=dt_arr, mode="roll"
        )
        waterfall = np.ones((nchans, nsamples), dtype=np.float32)
        dmt = fdmt_dt.execute(waterfall)
        assert dmt.shape[0] == len(dt_arr)
        assert dmt.shape[1] == nsamples

    def test_fdmt_fft_stepper(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 32
        nsamples = 128
        tsamp = 0.001
        dt_max = 16
        rng = np.random.default_rng(1)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)

        fdmt = FDMTFFT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="roll")
        oneshot = fdmt.execute(waterfall)
        fdmt.reset(waterfall)
        fdmt.advance_until_remaining(1)
        assert fdmt.num_subbands == 2
        fdmt.advance_until_remaining(0)
        stepped = fdmt.finalize()
        np.testing.assert_allclose(stepped, oneshot, rtol=1e-5, atol=1e-5)

    def test_fdmt_fft_valid_small_blocks(self) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 16
        nsamples = 8
        tsamp = 0.001
        dt_max = 24
        rng = np.random.default_rng(4)
        fdmt_fft = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            mode="valid",
            fractional_delays=False,
        )
        fdmt = FDMT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="valid")
        fdmt_fft.reset_history()
        fdmt.reset_history()
        for _ in range(4):
            waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)
            np.testing.assert_allclose(
                fdmt_fft.execute(waterfall),
                fdmt.execute(waterfall),
                rtol=5e-3,
                atol=5e-3,
            )

    def test_fdmt_fft_gpu_optional(self, gpu_backend: str) -> None:
        f_min = 1000.0
        f_max = 1500.0
        nchans = 16
        nsamples = 64
        tsamp = 0.001
        dt_max = 8
        rng = np.random.default_rng(2)
        waterfall = rng.standard_normal((nchans, nsamples), dtype=np.float32)
        cpu = FDMTFFT(f_min, f_max, nchans, nsamples, tsamp, dt_max, mode="roll")
        gpu = FDMTFFT(
            f_min,
            f_max,
            nchans,
            nsamples,
            tsamp,
            dt_max,
            mode="roll",
            backend=gpu_backend,
        )
        np.testing.assert_allclose(
            gpu.execute(waterfall), cpu.execute(waterfall), rtol=2e-3, atol=2e-3
        )


class TestFDMTFFTInputs:
    args = (1100.0, 1500.0, 64, 512, 0.001, 48)

    @pytest.mark.parametrize("nbits", [1, 2, 4, 8, 16])
    def test_packed_and_time_major_match_float(self, nbits: int) -> None:
        rng = np.random.default_rng(nbits)
        vals = rng.integers(0, 2**nbits, size=(64, 512))
        ref = FDMTFFT(*self.args).execute(vals.astype(np.float32))
        packed = FDMTFFT(*self.args).execute(pack_lsb_first(vals, nbits), nbits=nbits)
        tm = FDMTFFT(*self.args).execute_time_major(
            pack_lsb_first(vals.T.copy(), nbits), nbits=nbits
        )
        np.testing.assert_allclose(packed, ref, rtol=0, atol=1e-5 * np.abs(ref).max())
        np.testing.assert_allclose(tm, ref, rtol=0, atol=1e-5 * np.abs(ref).max())

    def test_kill_mask(self) -> None:
        rng = np.random.default_rng(1)
        waterfall = rng.standard_normal((64, 512), dtype=np.float32)
        mask = np.ones(64, dtype=np.uint8)
        mask[[0, 9, 63]] = 0
        zeroed = waterfall.copy()
        zeroed[mask == 0] = 0.0
        np.testing.assert_allclose(
            FDMTFFT(*self.args, kill_mask=mask).execute(waterfall),
            FDMTFFT(*self.args).execute(zeroed),
            atol=1e-5,
        )
        with pytest.raises(ValueError):
            FDMTFFT(*self.args, kill_mask=np.ones(3, dtype=np.uint8))
        with pytest.raises(TypeError, match="bool or integer"):
            FDMTFFT(*self.args, kill_mask=np.ones(64, dtype=np.float32))
        # NumPy's default int64 (and bool) masks act like the uint8 one.
        for same in (mask.astype(np.int64), mask.astype(bool)):
            np.testing.assert_allclose(
                FDMTFFT(*self.args, kill_mask=same).execute(waterfall),
                FDMTFFT(*self.args).execute(zeroed),
                atol=1e-5,
            )

        masked_nosmear = FDMTFFT(*self.args, use_box_smearing=False, kill_mask=mask)
        assert masked_nosmear.get_effective_variance(0, 1) == pytest.approx(61.0)
        assert masked_nosmear.get_effective_sigma(0, 1) == pytest.approx(np.sqrt(61.0))
        np.testing.assert_allclose(
            masked_nosmear.get_effective_variance_grid(2), 61.0 * 2.0
        )

        masked_smear = FDMTFFT(*self.args, use_box_smearing=True, kill_mask=mask)
        unmasked_smear = FDMTFFT(*self.args, use_box_smearing=True)
        assert masked_smear.get_effective_variance(
            0, 1
        ) < unmasked_smear.get_effective_variance(0, 1)
        np.testing.assert_allclose(
            masked_smear.get_effective_sigma_grid(1),
            np.sqrt(masked_smear.get_effective_variance_grid(1)),
            rtol=1e-6,
        )

    @pytest.mark.parametrize("smear", [True, False])
    def test_kill_mask_noise_matches_the_plan(self, smear: bool) -> None:
        mask = np.ones(64, dtype=np.uint8)
        mask[[0, 9, 63]] = 0
        engine = FDMTFFT(*self.args, use_box_smearing=smear, kill_mask=mask)
        plan = engine.plan
        np.testing.assert_array_equal(
            engine.get_effective_variance_grid(3),
            plan.get_effective_variance_grid(3, smear, kill_mask=mask),
        )
        assert engine.get_effective_sigma(5, 2) == plan.get_effective_sigma(
            5, 2, smear, kill_mask=mask
        )
        # Any accepted mask form gives the same noise.
        np.testing.assert_array_equal(
            plan.get_effective_variance_grid(3, smear, kill_mask=mask.astype(bool)),
            plan.get_effective_variance_grid(3, smear, kill_mask=list(mask)),
        )
        with pytest.raises(ValueError, match="kill_mask"):
            plan.get_effective_variance_grid(1, kill_mask=np.ones(3, np.uint8))

        # Stepper subband views: the engine's subband sigma carries its mask.
        sub = libdmt.FDMTPlan(1100.0, 1500.0, 64, 512, 0.001, 48, subband_depth=2)
        stepper = FDMTFFT(sub, use_box_smearing=smear, kill_mask=mask)
        for level in range(sub.niters + 1):
            for band in range(len(sub.container.dt_grids[level])):
                np.testing.assert_array_equal(
                    stepper.get_subband_sigma_grid(level, band, 2),
                    sub.get_subband_sigma_grid(level, band, 2, smear, kill_mask=mask),
                )
        # Level 0 holds the channels: a killed channel has no noise.
        assert np.all(stepper.get_subband_variance_grid(0, 0) == 0)
        assert np.all(stepper.get_subband_variance_grid(0, 1) > 0)

    def test_history_round_trip(self) -> None:
        rng = np.random.default_rng(2)
        a = FDMTFFT(*self.args)
        b = FDMTFFT(*self.args)
        a.execute(rng.standard_normal((64, 512), dtype=np.float32))
        hist = a.save_history()
        assert hist.size == a.history_state_size() > 0
        b.load_history(hist)
        block = rng.standard_normal((64, 512), dtype=np.float32)
        np.testing.assert_array_equal(a.execute(block), b.execute(block))
        assert FDMTFFT(*self.args, mode="roll").history_state_size() == 0


def _fft_usage(u: libdmt.FDMTMemoryUsage) -> tuple:
    return (u.plan, u.state, u.history, u.workspace, u.output)


def _check_fft_estimate(backend: str) -> None:
    """FDMTFFT.estimate_memory equals the built instance."""
    args = (1000.0, 1500.0, 64, 1024, 0.001, 80)
    for mode in ("valid", "full", "roll"):
        est = FDMTFFT.estimate_memory(
            libdmt.FDMTPlan(*args, mode=mode), nbeams=2, backend=backend
        )
        fft = FDMTFFT(*args, mode=mode, nbeams=2, backend=backend)
        assert _fft_usage(est.usage) == _fft_usage(fft.memory_usage)
        assert est.chunk_nsamps > 0
        assert (est.host_staging == 0) == (backend == "cpu")
    dms = np.linspace(0.0, 50.0, 20, dtype=np.float32)
    est = FDMTFFT.estimate_memory(
        libdmt.FDMTPlan(*args[:5], dm_grid=dms), backend=backend
    )
    fft = FDMTFFT(*args[:5], dm_grid=dms, backend=backend)
    assert _fft_usage(est.usage) == _fft_usage(fft.memory_usage)
    plan = libdmt.FDMTPlan(*args)
    est = FDMTFFT.estimate_memory(plan, backend=backend, fractional_delays=False)
    fft = FDMTFFT(plan, backend=backend, fractional_delays=False)
    assert _fft_usage(est.usage) == _fft_usage(fft.memory_usage)


def test_estimate_memory_matches_instance_cpu() -> None:
    _check_fft_estimate("cpu")


def test_estimate_memory_matches_instance_gpu(gpu_backend: str) -> None:
    _check_fft_estimate(gpu_backend)


def test_fdmt_fft_finalize_preserves_nbeams() -> None:
    rng = np.random.default_rng(19)
    nbeams, nchans, nsamps = 2, 8, 256
    wf = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
    eng = FDMTFFT(700.0, 1200.0, nchans, nsamps, 0.001, 16, nbeams=nbeams)
    expected = eng.execute(wf)
    eng.reset_history()
    dmt_buf = np.empty_like(expected)
    eng.reset(wf, dmt=dmt_buf)
    got = eng.finalize()
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_fdmt_fft_valid_mode_block_must_be_finalized() -> None:
    nchans, nsamps = 16, 128
    rng = np.random.default_rng(20)
    wf = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    eng = FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 16, mode="valid")
    ref = FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 16, mode="valid")
    eng.reset(wf.copy())
    with pytest.raises(RuntimeError):  # std::logic_error
        eng.execute(wf)
    with pytest.raises(RuntimeError):
        eng.reset(wf)
    got = eng.finalize()
    np.testing.assert_allclose(got, ref.execute(wf), rtol=1e-5, atol=1e-5)
    # The history committed by finalize() continues the stream.
    wf2 = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    np.testing.assert_allclose(eng.execute(wf2), ref.execute(wf2), rtol=1e-5, atol=1e-5)
    eng.reset(wf2)
    eng.reset_history()
    eng.execute(wf2)


def test_fdmt_fft_execute_out_buffer() -> None:
    rng = np.random.default_rng(23)
    nchans, nsamps = 16, 128
    eng = FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 16, mode="roll")
    wf = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    out = np.empty(eng.plan.dmt_size, dtype=np.float32)
    ref = eng.execute(wf)
    got = eng.execute(wf, out=out)
    assert np.shares_memory(got, out)
    np.testing.assert_array_equal(got, ref)

    vals = rng.integers(0, 256, size=(nchans, nsamps))
    packed = pack_lsb_first(vals, 8)
    tm = pack_lsb_first(vals.T.copy(), 8)
    ref_p = eng.execute(packed, nbits=8)
    got_p = eng.execute(packed, nbits=8, out=out)
    assert np.shares_memory(got_p, out)
    np.testing.assert_array_equal(got_p, ref_p)

    got_tm = eng.execute_time_major(tm, nbits=8, out=out)
    assert np.shares_memory(got_tm, out)
    np.testing.assert_array_equal(got_tm, ref_p)

    with pytest.raises(ValueError, match="elements"):
        eng.execute(wf, out=np.empty(eng.plan.dmt_size - 1, dtype=np.float32))


@pytest.mark.parametrize("nbits", [None, 8])
def test_execute_tail_matches_one_pass(nbits: int | None) -> None:
    """Integer delays: whole blocks then a short tail give the single pass."""
    nchans, nsamps, tail, nblocks = 16, 128, 23, 3
    total = nblocks * nsamps + tail
    rng = np.random.default_rng(5)
    values = rng.integers(0, 256, (nchans, total)).astype(np.uint8)
    data = values if nbits else values.astype(np.float32)
    kw = {"nbits": nbits} if nbits else {}
    args = (1200.0, 1600.0, nchans)
    whole = FDMTFFT(*args, total, 0.001, 24, fractional_delays=False)
    want = whole.execute(data, **kw)
    stream = FDMTFFT(*args, nsamps, 0.001, 24, fractional_delays=False)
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
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-2)
    with pytest.raises(RuntimeError, match="execute_tail"):
        stream.execute(block, **kw)
    with pytest.raises(RuntimeError, match="execute_tail"):
        stream.save_history()
    stream.reset_history()
    with pytest.raises(ValueError, match="n_tail"):
        stream.execute_tail(block, 0, **kw)


def _check_tail_padding(backend: str) -> None:
    """Fractional delays read ahead: the padding reads as zero."""
    rng = np.random.default_rng(6)
    args = (1000.0, 1500.0, 64, 512, 0.001, 40)
    block = rng.standard_normal((64, 512), dtype=np.float32)
    padded = block.copy()
    padded[:, 200:] = 0.0
    block[:, 200:] = 1.0e4
    want = FDMTFFT(*args, backend=backend).execute(padded)
    eng = FDMTFFT(*args, backend=backend)
    got = eng.execute_tail(block, 200)
    np.testing.assert_array_equal(got, want)
    assert eng.output_latency == 64


def test_execute_tail_padding_cpu() -> None:
    _check_tail_padding("cpu")


def test_execute_tail_padding_gpu(gpu_backend: str) -> None:
    _check_tail_padding(gpu_backend)


def _check_budget(backend: str) -> None:
    """max_memory_bytes shortens the segments; estimate equals instance."""
    args = (1000.0, 1500.0, 64, 4096, 0.001, 80)
    plan = libdmt.FDMTPlan(*args)
    est = FDMTFFT.estimate_memory(plan, backend=backend)
    tight = est.usage.total - 1
    capped = FDMTFFT.estimate_memory(plan, backend=backend, max_memory_bytes=tight)
    assert capped.usage.total <= tight
    assert capped.chunk_nsamps < est.chunk_nsamps
    fft = FDMTFFT(*args, backend=backend, max_memory_bytes=tight)
    assert _fft_usage(capped.usage) == _fft_usage(fft.memory_usage)
    with pytest.raises(ValueError, match="over max_memory_bytes"):
        FDMTFFT(*args, backend=backend, max_memory_bytes=est.usage.history)
    with pytest.raises(ValueError, match="mode 'roll'"):
        FDMTFFT(*args, mode="roll", backend=backend, max_memory_bytes=1 << 20)
    assert "FDMTFFT (" + backend + ")" in fft.summary()


def test_max_memory_bytes_cpu() -> None:
    _check_budget("cpu")


def test_max_memory_bytes_gpu(gpu_backend: str) -> None:
    _check_budget(gpu_backend)
