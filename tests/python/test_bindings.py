import math
import subprocess
import sys

import numpy as np
import pytest

import dmtlib
from dmtlib import libdmt


def test_generate_pure_frb_binding() -> None:
    nchans = 8
    nsamps = 32
    arr, n_disp = libdmt.generate_pure_frb(nchans, nsamps, 1000.0, 1500.0, 0, 10.0, 2.0)
    assert n_disp > 0
    flat = np.asarray(arr).reshape(-1)
    assert flat.size == nchans * nsamps
    assert float(np.sum(flat)) > 0.0


def test_trace_dm_and_add_frb_track() -> None:
    plan = libdmt.FDMTPlan(1000.0, 1500.0, 16, 64, 0.001, 8)
    shifts = plan.trace_dm(0)
    assert np.asarray(shifts).shape[0] == 16
    np.testing.assert_array_equal(np.asarray(shifts), 0)

    waterfall = np.zeros((16, 64), dtype=np.float32)
    libdmt.add_frb_track(waterfall, plan, 0, 1.0, 8, 1)
    np.testing.assert_allclose(waterfall[:, 8], 1.0)


def test_simulate_python_helpers() -> None:
    from dmtlib import simulate  # noqa: PLC0415 - numba is optional

    delays = simulate.get_dmdelays(10.0, 1000.0, 1500.0, 0.001, 8)
    assert delays.shape == (8,)
    assert delays[-1] >= delays[0]
    # Channel centres (the library's convention), referenced to f_min.
    centres = 1000.0 + (np.arange(8) + 0.5) * 62.5
    expected = simulate.DM_CONSTANT * 10.0 * (1000.0**-2 - centres**-2) / 0.001
    np.testing.assert_array_equal(delays, np.round(expected).astype(np.int32))
    assert delays[0] > 0  # the half-channel delay of channel 0

    cases = [
        (8, 32, 0.0, 20.0, 1.0),
        (8, 32, 12.375, 20.0, 1.0),
        (64, 128, 40.5, 90.25, 2.0),
        (16, 64, 30.0, 10.5, 1.0),  # the top channels start before sample 0
        (16, 64, 50.3, 70.1, 1.0),  # the bottom channels end after the block
        (16, 64, 30.0, 0.5, 1.0),  # most channels sweep wholly before sample 0
        (16, 64, 30.0, -0.25, 1.0),  # every sweep ends in (-1, 0) or earlier
        (4, 16, 400.0, 40.0, 1.0),  # the bottom sweep covers the whole block
    ]
    for nchans, nsamps, dt, toa, amp in cases:
        arr, n_disp = simulate.generate_pure_frb(
            nchans, nsamps, 1000.0, 1500.0, dt, toa, amp
        )
        assert arr.shape == (nchans, nsamps)
        assert arr.dtype == np.float32
        expected, expected_disp = _pure_frb_reference(
            nchans, nsamps, 1000.0, 1500.0, dt, toa, amp
        )
        assert isinstance(n_disp, int)
        assert n_disp == expected_disp
        assert np.all(arr >= 0.0)
        np.testing.assert_allclose(arr, expected, rtol=1e-6, atol=1e-7 * amp)


def _pure_frb_reference(
    nchans: int,
    nsamps: int,
    f_min: float,
    f_max: float,
    dt: float,
    toa: float,
    amp: float,
) -> tuple[np.ndarray, int]:
    """Channel-edge integration of a dispersed pulse in float64.

    Channel c spans [f_lo, f_hi]; its sweep starts at toa - dt * k(f_min, f_lo)
    and lasts dt * k(f_lo, f_hi) samples (k: the ratio of dispersion delays to
    the full band's), spread evenly over the samples it covers, with the first
    and last sample weighted by the fraction covered. Sample indices floor the
    sweep times, and samples outside the block are dropped.
    """
    # The C++ simulator takes float32 arguments and computes in double.
    f_min, f_max, dt, toa, amp = (
        float(np.float32(v)) for v in (f_min, f_max, dt, toa, amp)
    )

    def k(a: float, b: float) -> float:
        return (a**-2 - b**-2) / (f_min**-2 - f_max**-2)

    arr = np.zeros((nchans, nsamps))
    foff = (f_max - f_min) / nchans
    ndisp = 0
    for c in range(nchans):
        lo, hi = f_min + c * foff, f_min + (c + 1) * foff
        tstart = toa - dt * k(f_min, lo)
        sweep = dt * k(lo, hi)
        tend = tstart - sweep
        s, e = math.floor(tstart), math.floor(tend)
        if s < 0 or e >= nsamps:
            continue
        if e == s:
            arr[c, s] = amp
            ndisp += 1
            continue
        row = np.zeros(s - e + 1)
        row[:] = amp / sweep
        row[0] *= 1.0 - (tend - e)
        row[-1] *= tstart - s
        first, last = max(e, 0), min(s, nsamps - 1)
        arr[c, first : last + 1] = row[first - e : last - e + 1]
        ndisp += last - first + 1
    return arr, ndisp


def _engines(backend: str) -> list[tuple[str, str, object]]:
    band = (1100.0, 1500.0, 64)
    coh = dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
    return [
        ("FDMT", "FDMTFFT", dmtlib.FDMTFFT(*band, 512, 0.001, 40, backend=backend)),
        ("DDMT", "DDMT", dmtlib.DDMT(*band, 0.001, 50.0, 1.0, backend=backend)),
        ("DDMT", "SDMT", dmtlib.SDMT(*band, 0.001, 50.0, 1.0, backend=backend)),
        ("DDMT", "DDMTFFT", dmtlib.DDMTFFT(*band, 0.001, 50.0, 1.0, backend=backend)),
        ("CohFDMT", "CohFDMT", dmtlib.CohFDMT(coh, backend=backend)),
    ]


def _check_summaries(backend: str) -> None:
    """summary(): the plan, the engine line with its backend, the memory."""
    for plan, name, eng in _engines(backend):
        text = eng.summary()
        assert f"*** {plan} Plan Summary ***" in text
        assert f"*** {name} ({backend}) ***" in text
        assert ("threads" if backend == "cpu" else "device 0") in text
        assert "Memory: " in text


def test_summaries_cpu() -> None:
    _check_summaries("cpu")


def test_summaries_gpu(gpu_backend: str) -> None:
    _check_summaries(gpu_backend)


class TestBackends:
    def test_available_backends(self) -> None:
        avail = dmtlib.available_backends()
        assert avail[0] == "cpu"
        assert set(avail) <= {"cpu", "cuda", "hip"}

    def test_build_info(self) -> None:
        info = dmtlib.build_info()
        assert set(info) >= {"version", "git_sha", "git_dirty", "compiler", "gpu"}
        assert info["git_sha"] == "unknown" or len(info["git_sha"]) == 40
        assert isinstance(info["git_dirty"], bool)
        assert info["fftw"]
        assert (info["gpu"] == "none") == (dmtlib.available_backends() == ["cpu"])

    @pytest.mark.parametrize(
        "cls", [dmtlib.FDMT, dmtlib.FDMTFFT], ids=["FDMT", "FDMTFFT"]
    )
    def test_default_backend_is_cpu(self, cls: type) -> None:
        engine = cls(1000.0, 1500.0, 16, 64, 0.001, 8, nthreads=1)
        assert engine.backend == "cpu"
        assert engine.nthreads == 1
        assert engine.device == -1

    def test_gpu_backends_ignore_nthreads(self, gpu_backend: str) -> None:
        engine = dmtlib.FDMT(
            1000.0, 1500.0, 16, 64, 0.001, 8, nthreads=8, backend=gpu_backend
        )
        assert engine.nthreads == 1

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown backend"):
            dmtlib.FDMT(1000.0, 1500.0, 16, 64, 0.001, 8, backend="opencl")

    def test_missing_backend_raises(self) -> None:
        missing = [b for b in ("cuda", "hip") if b not in dmtlib.available_backends()]
        for backend in missing:
            with pytest.raises(ValueError, match="not available"):
                dmtlib.FDMT(1000.0, 1500.0, 16, 64, 0.001, 8, backend=backend)
            with pytest.raises(ValueError, match="not available"):
                dmtlib.DDMT(1000.0, 1500.0, 16, 0.001, 10.0, 1.0, backend=backend)

    def test_options_are_keyword_only(self) -> None:
        band = (1000.0, 1500.0, 16)
        wf = np.zeros((16, 64), dtype=np.float32)
        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            with pytest.raises(TypeError, match="incompatible"):
                cls(*band, 64, 0.001, 8, 0, 1, True)
        for fn in (dmtlib.compute_fdmt, dmtlib.compute_fdmt_fft):
            with pytest.raises(TypeError, match="incompatible"):
                fn(wf, *band, 64, 0.001, 8, 0, 1, True)
        plan = dmtlib.FDMTPlan(*band, 64, 0.001, 8)
        cfg = dmtlib.BoxcarConfig(8)
        for cls in (dmtlib.FDMTBoxcar, dmtlib.FDMTFFTBoxcar):
            for fn in (cls, cls.estimate_memory, cls.estimate_minimum_memory):
                with pytest.raises(TypeError, match="incompatible"):
                    fn(plan, cfg, 8)
        # An FDMT-ordered (max, min, step) grid must not swap step and minimum.
        grid = np.array([0.0, 5.0], dtype=np.float32)
        ddmt_plan = dmtlib.DDMTPlan(*band, 0.001, grid)
        for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT, dmtlib.DDMTPlan):
            with pytest.raises(TypeError, match="incompatible"):
                cls(*band, 0.001, 10.0, 5.0, 0.0)
            with pytest.raises(TypeError, match="incompatible"):
                cls(*band, 0.001, grid, 1)
        for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
            with pytest.raises(TypeError, match="incompatible"):
                cls(ddmt_plan, 1)

    def test_compute_fdmt_returns_the_shape_of_execute(self) -> None:
        args = (1000.0, 1500.0, 16, 64, 0.001)
        wf = np.random.default_rng(1).normal(size=(2, 16, 64)).astype(np.float32)
        for fn, cls in (
            (dmtlib.compute_fdmt, dmtlib.FDMT),
            (dmtlib.compute_fdmt_fft, dmtlib.FDMTFFT),
        ):
            for data, nbeams in ((wf, 2), (wf[0], 1), (wf[:1], 1)):
                for grid in ({"dt_max": 8}, {"dt_grid": [0, 4, 8]}):
                    dmt, plan = fn(data, *args, nbeams=nbeams, **grid)
                    want = cls(*args, nbeams=nbeams, **grid).execute(data)
                    assert dmt.shape == want.shape
                    assert dmt.shape[-2:] == (plan.dmt_ndms, plan.dmt_nsamps)
                    np.testing.assert_array_equal(dmt, want)


class TestStrictWaterfallInput:
    """Every waterfall binding requires exact dtype and C-contiguous layout."""

    def test_fdmt_and_fdmt_fft_reject_wrong_dtype_and_non_contiguous(self) -> None:
        nchans, nsamps = 16, 64
        wf_f64 = np.zeros((nchans, nsamps), dtype=np.float64)
        wf_noncontig = np.zeros((nchans, nsamps * 2), dtype=np.float32)[:, :nsamps]

        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            engine = cls(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
            with pytest.raises(TypeError, match="dtype float32"):
                engine.execute(wf_f64)
            with pytest.raises(ValueError, match="C-contiguous"):
                engine.execute(wf_noncontig)

            out = np.zeros(engine.plan.buffer_size, dtype=np.float32)
            with pytest.raises(TypeError, match="dtype float32"):
                engine.reset(wf_f64, dmt=out)
            with pytest.raises(ValueError, match="C-contiguous"):
                engine.reset(wf_noncontig, dmt=out)

        fdmt_packed = dmtlib.FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
        packed_u16 = np.zeros((nchans, nsamps), dtype=np.uint16)
        packed_noncontig = np.zeros((nchans, nsamps * 2), dtype=np.uint8)[:, :nsamps]
        with pytest.raises(TypeError, match="dtype uint8"):
            fdmt_packed.execute(packed_u16, nbits=8)
        with pytest.raises(ValueError, match="C-contiguous"):
            fdmt_packed.execute(packed_noncontig, nbits=8)
        with pytest.raises(TypeError, match="dtype uint8"):
            fdmt_packed.reset(packed_u16, nbits=8)
        with pytest.raises(ValueError, match="C-contiguous"):
            fdmt_packed.reset(packed_noncontig, nbits=8)

        fft_eng = dmtlib.FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
        tm_u16 = np.zeros((nsamps, nchans), dtype=np.uint16)
        tm_noncontig = np.zeros((nsamps, nchans * 2), dtype=np.uint8)[:, :nchans]
        with pytest.raises(TypeError, match="dtype uint8"):
            fft_eng.execute(packed_u16, nbits=8)
        with pytest.raises(ValueError, match="C-contiguous"):
            fft_eng.execute(packed_noncontig, nbits=8)
        with pytest.raises(TypeError, match="dtype uint8"):
            fft_eng.execute_time_major(tm_u16, nbits=8)
        with pytest.raises(ValueError, match="C-contiguous"):
            fft_eng.execute_time_major(tm_noncontig, nbits=8)
        with pytest.raises(TypeError, match="dtype uint8"):
            fft_eng.reset(packed_u16, nbits=8)
        with pytest.raises(ValueError, match="C-contiguous"):
            fft_eng.reset(packed_noncontig, nbits=8)

        hist_f64 = np.zeros(fft_eng.history_state_size(), dtype=np.float64)
        hist_noncontig = np.zeros(fft_eng.history_state_size() * 2, dtype=np.float32)[
            ::2
        ]
        with pytest.raises(TypeError, match="dtype float32"):
            fft_eng.load_history(hist_f64)
        with pytest.raises(ValueError, match="C-contiguous"):
            fft_eng.load_history(hist_noncontig)

    def test_transposed_waterfalls_are_rejected(self) -> None:
        """A time-major (nsamps, nchans) array has the right element count but
        is not a channel-major waterfall: every host binding raises."""
        nchans, nsamps, nbits = 16, 64, 8
        dms = np.linspace(0.0, 50.0, 8, dtype=np.float32)
        wf = np.zeros((nchans, nsamps), dtype=np.float32)
        packed = np.zeros((nchans, nsamps), dtype=np.uint8)
        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            engine = cls(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
            for call in (engine.execute, engine.reset):
                with pytest.raises(ValueError, match="shape"):
                    call(np.ascontiguousarray(wf.T))
                with pytest.raises(ValueError, match="shape"):
                    call(np.ascontiguousarray(packed.T), nbits=nbits)
                with pytest.raises(ValueError, match="shape"):
                    call(wf.ravel())
                with pytest.raises(ValueError, match="shape"):
                    call(wf[None, None])
            # (1, nchans, nsamps) is one beam.
            engine.execute(wf[None])
        fft = dmtlib.FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
        fft.execute_time_major(np.zeros((nsamps, nchans), np.uint8), nbits=nbits)
        with pytest.raises(ValueError, match="shape"):
            fft.execute_time_major(np.zeros((nchans, nsamps), np.uint8), nbits=nbits)
        beams = dmtlib.FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nbeams=2)
        with pytest.raises(ValueError, match="shape"):
            beams.execute(wf)
        with pytest.raises(ValueError, match="shape"):
            beams.execute(np.zeros((3, nchans, nsamps), np.float32))

        for cls in (dmtlib.DDMT, dmtlib.SDMT):
            engine = cls(1000.0, 1500.0, nchans, 0.001, dms)
            with pytest.raises(ValueError, match="channels|shape"):
                engine.execute(np.ascontiguousarray(wf.T))
            packed_engine = cls(1000.0, 1500.0, nchans, 0.001, dms, nbits=nbits)
            with pytest.raises(ValueError, match="shape"):
                packed_engine.execute(np.ascontiguousarray(packed.T), nsamps=nsamps)
            with pytest.raises(ValueError, match="shape"):
                packed_engine.execute_time_major(packed, nsamps=nsamps)
            packed_engine.execute(packed, nsamps=nsamps)
            packed_engine.execute_time_major(
                np.ascontiguousarray(packed.T), nsamps=nsamps
            )
        fft_dd = dmtlib.DDMTFFT(1000.0, 1500.0, nchans, 0.001, dms)
        with pytest.raises(ValueError, match="shape"):
            fft_dd.execute(np.ascontiguousarray(wf.T))
        packed_fft = dmtlib.DDMTFFT(1000.0, 1500.0, nchans, 0.001, dms, nbits=nbits)
        with pytest.raises(ValueError, match="shape"):
            packed_fft.execute(np.ascontiguousarray(packed.T), nsamps=nsamps)
        with pytest.raises(ValueError, match="shape"):
            packed_fft.execute_time_major(packed, nsamps=nsamps)
        packed_fft.execute(packed, nsamps=nsamps)

    def test_host_load_history_rejects_wrong_dtype_and_non_contiguous(self) -> None:
        """Host load_history takes exact dtype, C order (FDMT, DDMT, DDMTFFT)."""
        nchans, nsamps = 16, 64
        dms = np.linspace(0.0, 50.0, 8, dtype=np.float32)
        engines = [
            (dmtlib.FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 8), np.float32),
            (dmtlib.DDMT(1000.0, 1500.0, nchans, 0.001, dms), np.float32),
            (dmtlib.DDMT(1000.0, 1500.0, nchans, 0.001, dms, nbits=8), np.uint8),
            (dmtlib.DDMTFFT(1000.0, 1500.0, nchans, 0.001, dms), np.float32),
        ]
        for engine, dtype in engines:
            size = engine.history_state_size()
            assert size > 0
            wrong = np.float64 if dtype == np.float32 else np.float32
            name = "float32" if dtype == np.float32 else "uint8"
            noncontig = np.zeros(2 * size, dtype=dtype)[::2]
            with pytest.raises(TypeError, match=f"dtype {name}"):
                engine.load_history(np.zeros(size, dtype=wrong))
            with pytest.raises(ValueError, match="C-contiguous"):
                engine.load_history(noncontig)
            # save_history needs a warmed-up stream (DDMT, DDMTFFT).
            if isinstance(engine, dmtlib.FDMT):
                engine.execute(np.zeros((nchans, nsamps), dtype=dtype))
            elif dtype == np.uint8:
                engine.execute(np.zeros((nchans, 256), dtype=dtype), nsamps=256)
            else:
                engine.execute(np.zeros((nchans, 256), dtype=dtype))
            saved = engine.save_history()
            assert saved.dtype == dtype
            assert saved.size == size
            engine.load_history(saved)

    def test_stepper_dmt_buffer_rejects_bad_dtype_layout_and_readonly(self) -> None:
        nchans, nsamps = 16, 64
        wf = np.zeros((nchans, nsamps), dtype=np.float32)
        packed = np.zeros((nchans, nsamps), dtype=np.uint8)

        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            engine = cls(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
            needed = engine.plan.buffer_size
            bad_dtype = np.zeros(needed, dtype=np.float64)
            bad_stride = np.zeros(needed * 2, dtype=np.float32)[::2]
            readonly = np.zeros(needed, dtype=np.float32)
            readonly.setflags(write=False)

            for call in (
                lambda buf, e=engine: e.reset(wf, dmt=buf),
                lambda buf, e=engine: e.reset(packed, nbits=8, dmt=buf),
            ):
                with pytest.raises(TypeError, match="dtype float32"):
                    call(bad_dtype)
                with pytest.raises(ValueError, match="C-contiguous"):
                    call(bad_stride)
                with pytest.raises(ValueError, match="writeable"):
                    call(readonly)

    def test_compute_fdmt_one_shots_reject_wrong_dtype_and_non_contiguous(self) -> None:
        nchans, nsamps = 16, 64
        wf_f64 = np.zeros((nchans, nsamps), dtype=np.float64)
        wf_noncontig = np.zeros((nchans, nsamps * 2), dtype=np.float32)[:, :nsamps]

        for fn in (libdmt.compute_fdmt, libdmt.compute_fdmt_fft):
            with pytest.raises(TypeError, match="dtype float32"):
                fn(wf_f64, 1000.0, 1500.0, nchans, nsamps, 0.001, 8)
            with pytest.raises(ValueError, match="C-contiguous"):
                fn(wf_noncontig, 1000.0, 1500.0, nchans, nsamps, 0.001, 8)
            with pytest.raises(TypeError, match="dtype float32"):
                fn(wf_f64, 1000.0, 1500.0, nchans, nsamps, 0.001, dt_grid=[0, 4, 8])
            with pytest.raises(ValueError, match="C-contiguous"):
                fn(
                    wf_noncontig,
                    1000.0,
                    1500.0,
                    nchans,
                    nsamps,
                    0.001,
                    dt_grid=[0, 4, 8],
                )

    def test_ddmt_and_ddmt_fft_reject_wrong_dtype_and_non_contiguous(self) -> None:
        nchans, nsamps = 16, 64
        dms = np.array([0.0, 5.0], dtype=np.float32)
        wf_f64 = np.zeros((nchans, nsamps), dtype=np.float64)
        wf_noncontig = np.zeros((nchans, nsamps * 2), dtype=np.float32)[:, :nsamps]
        packed_u16 = np.zeros((nchans, nsamps), dtype=np.uint16)
        packed_noncontig = np.zeros((nchans, nsamps * 2), dtype=np.uint8)[:, :nsamps]
        tm_u16 = np.zeros((nsamps, nchans), dtype=np.uint16)
        tm_noncontig = np.zeros((nsamps, nchans * 2), dtype=np.uint8)[:, :nchans]

        for cls in (dmtlib.DDMT, dmtlib.DDMTFFT):
            eng_f32 = cls(1000.0, 1500.0, nchans, 0.001, dms, nthreads=1)
            with pytest.raises(TypeError, match="dtype float32"):
                eng_f32.execute(wf_f64)
            with pytest.raises(ValueError, match="C-contiguous"):
                eng_f32.execute(wf_noncontig)

            eng_u8 = cls(1000.0, 1500.0, nchans, 0.001, dms, nbits=8, nthreads=1)
            with pytest.raises(TypeError, match="dtype uint8"):
                eng_u8.execute(packed_u16, nsamps=nsamps)
            with pytest.raises(ValueError, match="C-contiguous"):
                eng_u8.execute(packed_noncontig, nsamps=nsamps)
            with pytest.raises(TypeError, match="dtype uint8"):
                eng_u8.execute_time_major(tm_u16, nsamps=nsamps)
            with pytest.raises(ValueError, match="C-contiguous"):
                eng_u8.execute_time_major(tm_noncontig, nsamps=nsamps)

    def test_packed_second_argument_is_keyword_only(self) -> None:
        nchans, nsamps = 16, 64
        packed = np.zeros((nchans, nsamps), dtype=np.uint8)
        tm = np.zeros((nsamps, nchans), dtype=np.uint8)
        dms = np.array([0.0, 5.0], dtype=np.float32)

        fdmt = dmtlib.FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
        with pytest.raises(TypeError):
            fdmt.execute(packed, 8)
        with pytest.raises(TypeError):
            fdmt.reset(packed, 8)

        fdmt_fft = dmtlib.FDMTFFT(1000.0, 1500.0, nchans, nsamps, 0.001, 8, nthreads=1)
        with pytest.raises(TypeError):
            fdmt_fft.execute(packed, 8)
        with pytest.raises(TypeError):
            fdmt_fft.execute_time_major(tm, 8)
        with pytest.raises(TypeError):
            fdmt_fft.reset(packed, 8)

        # dmt= is keyword-only on the float overloads too.
        wf = np.zeros((nchans, nsamps), dtype=np.float32)
        for eng in (fdmt, fdmt_fft):
            with pytest.raises(TypeError):
                eng.reset(wf, np.zeros((nchans, nsamps), dtype=np.float32))

        for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
            eng = cls(1000.0, 1500.0, nchans, 0.001, dms, nbits=8, nthreads=1)
            with pytest.raises(TypeError):
                eng.execute(packed, nsamps)
            with pytest.raises(TypeError):
                eng.execute_time_major(tm, nsamps)

    def test_pack_baseband_rejects_wrong_dtype_and_non_contiguous(self) -> None:
        v_c128 = np.zeros((2, 4, 16), dtype=np.complex128)
        v_noncontig = np.zeros((2, 4, 32), dtype=np.complex64)[:, :, :16]
        with pytest.raises(TypeError, match="dtype complex64"):
            libdmt.pack_baseband(v_c128)
        with pytest.raises(ValueError, match="C-contiguous"):
            libdmt.pack_baseband(v_noncontig)

    def test_boxcar_execute_rejects_sequences_without_silent_copy(self) -> None:
        plan = dmtlib.FDMTPlan(1000.0, 1500.0, 16, 64, 0.001, 8)
        cfg = dmtlib.BoxcarConfig(8)
        nested = [[0.0] * 64 for _ in range(16)]
        for cls in (dmtlib.FDMTBoxcar, dmtlib.FDMTFFTBoxcar):
            eng = cls(plan, cfg, nthreads=1)
            with pytest.raises(TypeError):
                eng.execute(nested)
            with pytest.raises(TypeError):
                eng.drain(nested, n_tail=32)


class TestPlanAndHostParity:
    """Plan getters, kill masks and out= buffers the C++ API already had."""

    def test_cfdmt_plan_window_getters(self) -> None:
        plan = dmtlib.CohFDMTPlan(
            dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
        )
        assert plan.fdmt_nsamps > plan.output_nsamps
        assert isinstance(plan.fdmt_window_start, int)
        assert plan.row_offsets.shape == (plan.ndm_fine,)
        assert plan.channel_taper.shape == (plan.mbin,)
        assert np.all(plan.channel_taper >= 0.0)

    def test_ddmt_plan_kill_mask(self) -> None:
        mask = np.ones(16, dtype=bool)
        mask[3] = False
        dms = np.array([0.0, 10.0], dtype=np.float32)
        plan = dmtlib.DDMTPlan(1000.0, 1500.0, 16, 0.001, dms, kill_mask=mask)
        wf = np.ones((16, 256), dtype=np.float32)
        out = dmtlib.DDMT(plan).execute(wf)
        np.testing.assert_allclose(out[0], 15.0)

    @pytest.mark.parametrize("cls", [dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT])
    def test_direct_engines_take_out(self, cls: type) -> None:
        dms = np.linspace(0.0, 20.0, 5, dtype=np.float32)
        rng = np.random.default_rng(9)
        wf = rng.standard_normal((16, 512), dtype=np.float32)
        want = cls(1000.0, 1500.0, 16, 0.001, dms).execute(wf)
        out = np.full(want.size + 3, -1.0, dtype=np.float32)
        got = cls(1000.0, 1500.0, 16, 0.001, dms).execute(wf, out=out)
        assert got.shape == want.shape
        assert np.shares_memory(got, out)
        np.testing.assert_array_equal(got, want)
        assert out[-1] == -1.0
        with pytest.raises(TypeError, match="out must have dtype"):
            cls(1000.0, 1500.0, 16, 0.001, dms).execute(
                wf, out=np.empty(want.size, np.float64)
            )
        with pytest.raises(ValueError, match="out has"):
            cls(1000.0, 1500.0, 16, 0.001, dms).execute(
                wf, out=np.empty(want.size - 1, np.float32)
            )
        packed = rng.integers(0, 256, (16, 512)).astype(np.uint8)
        eng = cls(1000.0, 1500.0, 16, 0.001, dms, nbits=8)
        want_p = eng.execute(packed, nsamps=512)
        dtype = np.float32 if cls is dmtlib.DDMTFFT else np.int32
        out_p = np.empty(want_p.size, dtype=dtype)
        eng2 = cls(1000.0, 1500.0, 16, 0.001, dms, nbits=8)
        got_p = eng2.execute(packed, nsamps=512, out=out_p)
        np.testing.assert_array_equal(got_p, want_p)
        tm = np.ascontiguousarray(packed.T)
        eng3 = cls(1000.0, 1500.0, 16, 0.001, dms, nbits=8)
        got_t = eng3.execute_time_major(tm, nsamps=512, out=np.empty_like(out_p))
        np.testing.assert_array_equal(got_t, want_p)

    def test_dedisperse_device_argument(self) -> None:
        wf = np.zeros((16, 512), dtype=np.float32)
        res = dmtlib.dedisperse(
            wf, 1000.0, 1500.0, 0.001, [0.0, 5.0], engine="ddmt", device=0
        )
        assert res.data.shape[0] == 2

    def test_ddmt_rejects_delays_beyond_int(self) -> None:
        dms = np.array([0.0, 1000.0], dtype=np.float32)
        plan = dmtlib.DDMTPlan(1000.0, 1500.0, 4, 1.0e-12, dms)
        for cls in (dmtlib.DDMT, dmtlib.SDMT):
            with pytest.raises(ValueError, match="fit an int"):
                cls(plan)

    def test_levels_2bit_must_be_finite(self) -> None:
        fmt = dmtlib.BasebandFormat(nbits=2, levels_2bit=(-3.0, -1.0, np.inf, 3.0))
        cfg = dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, format=fmt)
        with pytest.raises(ValueError, match="finite"):
            dmtlib.CohFDMTPlan(cfg)

    @pytest.mark.parametrize("cls", [dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT])
    def test_direct_engines_cold_start_empty_output(self, cls: type) -> None:
        eng = cls(1000.0, 1500.0, 64, 0.001, 50.0, 1.0, nthreads=1)
        assert eng.get_output_nsamps(16) == 0
        wf = np.zeros((64, 16), dtype=np.float32)
        got = eng.execute(wf)
        assert got.shape == (51, 0)
        out = np.empty((51, 0), dtype=np.float32)
        got_out = eng.execute(wf, out=out)
        assert got_out.shape == (51, 0)


class TestPhaseEContracts:
    """MemoryBudgetError/=0, UAF/writeable, endianness, 3D packed, BoxcarConfig defaults."""

    def test_unified_memory_budget_contract_all_six_engines(self) -> None:
        plan = dmtlib.FDMTPlan(1000.0, 1500.0, 32, 256, 0.001, 32)
        bcfg = dmtlib.BoxcarConfig(8)
        coh_cfg = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 16
        )
        cbox_cfg = dmtlib.CohFDMTBoxcarConfig(coh_cfg, dmtlib.BoxcarConfig(8))

        # max_memory_bytes=0 means unlimited across all 6 budgeted engines.
        assert dmtlib.FDMT(plan, max_memory_bytes=0).memory_usage.total > 0
        assert dmtlib.FDMTBoxcar(plan, bcfg, max_memory_bytes=0).memory_usage.total > 0
        assert dmtlib.FDMTFFT(plan, max_memory_bytes=0).memory_usage.total > 0
        assert (
            dmtlib.FDMTFFTBoxcar(plan, bcfg, max_memory_bytes=0).memory_usage.total > 0
        )
        coh_zero = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 16, max_memory_bytes=0
        )
        assert dmtlib.CohFDMT(coh_zero).memory_usage.total > 0
        assert (
            dmtlib.CohFDMTBoxcar(
                dmtlib.CohFDMTBoxcarConfig(coh_zero, dmtlib.BoxcarConfig(8))
            ).memory_usage.total
            > 0
        )

        # Tiny positive budget raises MemoryBudgetError (ValueError subclass)
        # with required_bytes > budget_bytes == 1024 on all 6 engines.
        tiny = 1024
        coh_tiny = dmtlib.CohFDMTConfig(
            400.0,
            1.0,
            16,
            4.0e-6,
            10.0,
            11.0,
            block_nsamps=1 << 16,
            max_memory_bytes=tiny,
        )
        calls = [
            lambda: dmtlib.FDMT(plan, max_memory_bytes=tiny),
            lambda: dmtlib.FDMTBoxcar(plan, bcfg, max_memory_bytes=tiny),
            lambda: dmtlib.FDMTFFT(plan, max_memory_bytes=tiny),
            lambda: dmtlib.FDMTFFTBoxcar(plan, bcfg, max_memory_bytes=tiny),
            lambda: dmtlib.CohFDMT(coh_tiny),
            lambda: dmtlib.CohFDMTBoxcar(
                dmtlib.CohFDMTBoxcarConfig(coh_tiny, dmtlib.BoxcarConfig(8))
            ),
        ]
        for make in calls:
            with pytest.raises(dmtlib.MemoryBudgetError) as exc_info:
                make()
            assert isinstance(exc_info.value, ValueError)
            assert exc_info.value.budget_bytes == tiny
            assert exc_info.value.required_bytes > tiny

        # CohFDMTMemoryUsage is typed everywhere.
        coh = dmtlib.CohFDMT(coh_cfg)
        assert isinstance(coh.memory_usage, dmtlib.CohFDMTMemoryUsage)
        assert isinstance(
            dmtlib.CohFDMT.estimate_memory(coh_cfg), dmtlib.CohFDMTMemoryUsage
        )
        assert isinstance(coh.plan.memory_estimate(), dmtlib.CohFDMTMemoryUsage)
        assert isinstance(
            dmtlib.CohFDMT.estimate_plan(coh_cfg).memory, dmtlib.CohFDMTMemoryUsage
        )
        cbox = dmtlib.CohFDMTBoxcar(cbox_cfg)
        assert isinstance(cbox.memory_usage.transform, dmtlib.CohFDMTMemoryUsage)
        assert cbox.candidate_frontier == 0

    def test_finalize_and_view_subband_lifetime_no_uaf(self) -> None:
        import gc  # noqa: PLC0415

        rng = np.random.default_rng(42)
        wf1 = rng.standard_normal((16, 64), dtype=np.float32)
        wf2 = rng.standard_normal((16, 64), dtype=np.float32)
        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            eng = cls(1000.0, 1500.0, 16, 64, 0.001, 8, mode="full", nthreads=1)
            eng.reset(wf1)
            out1 = eng.finalize()
            assert out1.flags.writeable
            snap1 = out1.copy()
            # Replacing internal _dmt_buffer must not free out1's backing array.
            eng.reset(wf2)
            out2 = eng.finalize()
            gc.collect()
            np.testing.assert_array_equal(out1, snap1)
            assert not np.shares_memory(out1, out2)

            # view_subband keeps the engine alive after deleting the caller's ref.
            eng2 = cls(1000.0, 1500.0, 16, 64, 0.001, 8, mode="full", nthreads=1)
            eng2.reset(wf1)
            eng2.advance(1)
            sv = eng2.view_subband(0)
            snap_sv = sv.data.copy()
            del eng2
            gc.collect()
            np.testing.assert_array_equal(sv.data, snap_sv)

            # Root-level views keep the reset() dmt buffer alive across the
            # next reset(), which replaces it.
            eng3 = cls(1000.0, 1500.0, 16, 64, 0.001, 8, mode="full", nthreads=1)
            eng3.reset(wf1)
            eng3.advance_until_remaining(0)
            assert eng3.is_finished
            views = [
                eng3.view_level_data(),
                eng3.view_subband_data(0),
                eng3.view_subband(0).data,
            ]
            snaps = [v.copy() for v in views]
            eng3.reset(wf2)
            eng3.finalize()
            gc.collect()
            for v, snap in zip(views, snaps, strict=True):
                np.testing.assert_array_equal(v, snap)

    def test_canonical_out_reuse_loop_writeable(self) -> None:
        rng = np.random.default_rng(7)
        wf1 = rng.standard_normal((16, 64), dtype=np.float32)
        wf2 = rng.standard_normal((16, 64), dtype=np.float32)
        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            eng = cls(1000.0, 1500.0, 16, 64, 0.001, 8, nthreads=1)
            out = None
            for blk in (wf1, wf2):
                out = eng.execute(blk, out=out)
                assert out.flags.writeable
                out += 0.0  # in-place op succeeds

        coh_cfg = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 15
        )
        coh = dmtlib.CohFDMT(coh_cfg, 1)
        raw1 = rng.integers(0, 256, coh.input_size(), dtype=np.uint8)
        raw2 = rng.integers(0, 256, coh.input_size(), dtype=np.uint8)
        out = None
        for blk in (raw1, raw2):
            out = coh.execute(blk, out=out)
            assert out.flags.writeable

        fb = dmtlib.BasebandFilterbank(
            dmtlib.BasebandFilterbankConfig(400.0, 1.0, 4, 256, n_v=8)
        )
        fb_raw = rng.integers(0, 256, fb.input_size(), dtype=np.uint8)
        out = None
        for _ in range(2):
            out = fb.execute(fb_raw, out=out)
            assert out.flags.writeable

        dc = dmtlib.BasebandDechirp(dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 5.0))
        dc_raw = rng.integers(0, 256, dc.input_size(), dtype=np.uint8)
        out = None
        for _ in range(2):
            out = dc.execute(dc_raw, out=out)
            assert out.flags.writeable

    def test_endianness_rejected_on_host_out_and_complex(self) -> None:
        fdmt = dmtlib.FDMT(1000.0, 1500.0, 16, 64, 0.001, 8, nthreads=1)
        wf = np.zeros((16, 64), dtype=np.float32)
        with pytest.raises(TypeError, match="float32"):
            fdmt.execute(wf.astype(">f4"))
        with pytest.raises(TypeError, match="float32"):
            fdmt.execute(wf, out=np.empty(fdmt.plan.dmt_size, dtype=">f4"))

        coh_cfg = dmtlib.CohFDMTConfig(
            400.0,
            1.0,
            4,
            4.0e-6,
            1.0,
            2.0,
            block_nsamps=1 << 14,
            format=dmtlib.BasebandFormat(nbits=32),
        )
        coh = dmtlib.CohFDMT(coh_cfg, 1)
        with pytest.raises(TypeError):
            coh.execute(np.zeros(coh.input_size() // 8, dtype=">c8"))
        with pytest.raises(TypeError, match="float32"):
            coh.execute(
                np.zeros(coh.input_size() // 8, dtype=np.complex64),
                out=np.empty(coh.dmt_size, dtype=">f4"),
            )

    @pytest.mark.parametrize("cls", [dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT])
    def test_packed_3d_single_beam_preserves_3d_shape(self, cls: type) -> None:
        dms = np.array([0.0, 5.0], dtype=np.float32)
        eng = cls(1000.0, 1500.0, 16, 0.001, dms, nbits=8, nbeams=1, nthreads=1)
        packed = np.zeros((1, 16, 256), dtype=np.uint8)
        got = eng.execute(packed, nsamps=256)
        assert got.ndim == 3
        assert got.shape[0] == 1
        assert got.shape[1] == 2
        eng.reset_history()
        tm = np.zeros((1, 256, 16), dtype=np.uint8)
        got_tm = eng.execute_time_major(tm, nsamps=256)
        assert got_tm.ndim == 3
        assert got_tm.shape == got.shape

    def test_boxcar_config_python_keep_brightest_default_and_reset_stream(self) -> None:
        assert dmtlib.BoxcarConfig().max_cands_per_dm == 4096
        kb = dmtlib.BoxcarConfig(overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST)
        assert kb.max_cands_per_dm == 16
        kbw = dmtlib.BoxcarConfig(
            overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST_BY_WIDTH
        )
        assert kbw.max_cands_per_dm == 16
        explicit = dmtlib.BoxcarConfig(
            overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST, max_cands_per_dm=32
        )
        assert explicit.max_cands_per_dm == 32
        plan = dmtlib.FDMTPlan(1000.0, 1500.0, 16, 64, 0.001, 8)
        # Constructs cleanly without needing explicit max_cands_per_dm!
        for cfg in (kb, kbw):
            s = dmtlib.FDMTBoxcar(plan, cfg, nthreads=1)
            s.reset_history(stream=None)
            with pytest.raises(TypeError, match="bool"):
                s.reset_history(stream=True)
            with pytest.raises(ValueError, match="CPU"):
                s.reset_history(stream=1)

    def test_overlapping_out_buffers_rejected_host(self) -> None:
        """Overlapping input and out= views raise ValueError; adjacent slices work."""
        nchans, nsamps, dt_max = 16, 64, 8
        plan = dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, dt_max)
        in_f32 = nchans * nsamps
        out_f32 = plan.dmt_size
        backing = np.zeros(in_f32 + out_f32, dtype=np.float32)
        wf = backing[:in_f32].reshape(nchans, nsamps)
        out_overlap = backing[in_f32 - 4 : in_f32 - 4 + out_f32]
        out_disjoint = backing[in_f32 : in_f32 + out_f32]

        for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
            eng = cls(plan, nthreads=1)
            with pytest.raises(ValueError, match="out must not overlap input"):
                eng.execute(wf, out=out_overlap)
            with pytest.raises(ValueError, match="out must not overlap input"):
                eng.execute_tail(wf, nsamps // 2, out=out_overlap)
            with pytest.raises(ValueError, match="out must not overlap input"):
                eng.reset(wf, dmt=out_overlap)
            got = eng.execute(wf, out=out_disjoint)
            assert got.shape == (plan.dmt_ndms, plan.dmt_nsamps)

        # Packed host view overlapping float32 out= on FDMT / FDMTFFT.
        raw_bytes = np.zeros(in_f32 + out_f32 * 4, dtype=np.uint8)
        wf_u8 = raw_bytes[:in_f32].reshape(nchans, nsamps)
        out_u8_overlap = raw_bytes[in_f32 - 4 : in_f32 - 4 + out_f32 * 4].view(
            np.float32
        )
        out_u8_disjoint = raw_bytes[in_f32 : in_f32 + out_f32 * 4].view(np.float32)
        ff = dmtlib.FDMTFFT(plan, nthreads=1)
        with pytest.raises(ValueError, match="out must not overlap input"):
            ff.execute(wf_u8, nbits=8, out=out_u8_overlap)
        with pytest.raises(ValueError, match="out must not overlap input"):
            ff.execute_time_major(
                wf_u8.reshape(nsamps, nchans), nbits=8, out=out_u8_overlap
            )
        ff.execute(wf_u8, nbits=8, out=out_u8_disjoint)

        # DDMT, SDMT and DDMTFFT host paths.
        dms = np.array([0.0, 1.0], dtype=np.float32)
        ddmt_nsamps = 256
        ddmt_in = nchans * ddmt_nsamps
        for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
            eng = cls(1000.0, 1500.0, nchans, 0.001, dms, nthreads=1)
            nout = eng.get_output_nsamps(ddmt_nsamps)
            assert nout > 0
            need = len(dms) * nout
            buf = np.zeros(ddmt_in + need, dtype=np.float32)
            x = buf[:ddmt_in].reshape(nchans, ddmt_nsamps)
            with pytest.raises(ValueError, match="out must not overlap input"):
                eng.execute(x, out=buf[ddmt_in - 2 : ddmt_in - 2 + need])
            got = eng.execute(x, out=buf[ddmt_in : ddmt_in + need])
            assert got.shape == (len(dms), nout)

        # CohFDMT, BasebandFilterbank and BasebandDechirp host paths.
        coh_cfg = dmtlib.CohFDMTConfig(
            400.0, 1.0, 4, 4.0e-6, 1.0, 2.0, block_nsamps=1 << 14
        )
        coh = dmtlib.CohFDMT(coh_cfg, nthreads=1)
        in_b = coh.input_size()
        out_b = coh.dmt_size * 4
        cbuf = np.zeros(in_b + out_b, dtype=np.uint8)
        with pytest.raises(ValueError, match="out must not overlap input"):
            coh.execute(
                cbuf[:in_b], out=cbuf[in_b - 4 : in_b - 4 + out_b].view(np.float32)
            )
        coh.execute(cbuf[:in_b], out=cbuf[in_b : in_b + out_b].view(np.float32))

        fb = dmtlib.BasebandFilterbank(
            dmtlib.BasebandFilterbankConfig(400.0, 1.0, 4, 1 << 14, n_v=16),
            nthreads=1,
        )
        fb_in = fb.input_size()
        fb_out = fb.output_size * 4
        fbuf = np.zeros(fb_in + fb_out, dtype=np.uint8)
        with pytest.raises(ValueError, match="out must not overlap input"):
            fb.execute(
                fbuf[:fb_in],
                out=fbuf[fb_in - 4 : fb_in - 4 + fb_out].view(np.float32),
            )
        fb.execute(fbuf[:fb_in], out=fbuf[fb_in : fb_in + fb_out].view(np.float32))

        dc = dmtlib.BasebandDechirp(
            dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 5.0, block_nsamps=1 << 14),
            nthreads=1,
        )
        dc_in = dc.input_size()
        dc_out = dc.nsub * dc.output_nsamps * 2 * 8
        dbuf = np.zeros(dc_in + dc_out, dtype=np.uint8)
        with pytest.raises(ValueError, match="out must not overlap input"):
            dc.execute(
                dbuf[:dc_in],
                out=dbuf[dc_in - 8 : dc_in - 8 + dc_out].view(np.complex64),
            )
        dc.execute(dbuf[:dc_in], out=dbuf[dc_in : dc_in + dc_out].view(np.complex64))


def test_api_and_validation_regressions() -> None:
    """Verify shape validation, memory estimates, and public API properties."""
    # compute_fdmt / compute_fdmt_fft / add_frb_track reject transposed shapes
    nchans, nsamps = 16, 64
    transposed = np.zeros((nsamps, nchans), dtype=np.float32)
    for fn in (libdmt.compute_fdmt, libdmt.compute_fdmt_fft):
        with pytest.raises(ValueError, match="expected"):
            fn(transposed, 1000.0, 1500.0, nchans, nsamps, 0.001, 8)
        with pytest.raises(ValueError, match="expected"):
            fn(transposed, 1000.0, 1500.0, nchans, nsamps, 0.001, dt_grid=[0, 4, 8])
    plan = dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, 8)
    with pytest.raises(ValueError, match="expected"):
        libdmt.add_frb_track(transposed, plan, 0)

    # Bad list items in dt_grid / dm_grid and negative stream raise ValueError
    with pytest.raises(ValueError, match="dt_grid must hold integers"):
        dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, dt_grid=[0.5, 1.5])
    with pytest.raises(ValueError, match="dm_grid must hold numbers"):
        dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, dm_grid=["bad"])
    box = dmtlib.FDMTBoxcar(plan, dmtlib.BoxcarConfig(8))
    with pytest.raises(ValueError, match="non-negative"):
        box.reset_history(stream=-1)

    # DDMT/SDMT estimate_minimum_memory & selected_path
    dplan = dmtlib.DDMTPlan(1200.0, 1500.0, 16, 1e-3, 20.0, 2.0)
    for cls in (dmtlib.DDMT, dmtlib.SDMT):
        emin = cls.estimate_minimum_memory(dplan, 128)
        assert emin.selected_path
        eng = cls(dplan, max_memory_bytes=emin.usage.total)
        assert eng.selected_path == emin.selected_path
        with pytest.raises(dmtlib.MemoryBudgetError):
            cls(dplan, max_memory_bytes=emin.usage.total - 1)

    # selected_path & candidate_frontier property on FDMTBoxcar and FDMTFFTBoxcar
    for cls in (dmtlib.FDMTBoxcar, dmtlib.FDMTFFTBoxcar):
        est = cls.estimate_memory(plan, dmtlib.BoxcarConfig(8))
        assert est.selected_path
        eng = cls(plan, dmtlib.BoxcarConfig(8))
        assert eng.selected_path == est.selected_path
        assert eng.candidate_frontier == 0

    # CohFDMT.config, CohFDMTBoxcarPlanEstimate, and execute_tail error naming
    coh_cfg = dmtlib.CohFDMTConfig(
        400.0, 1.0, 4, 4.0e-6, 1.0, 2.0, block_nsamps=1 << 14
    )
    coh = dmtlib.CohFDMT(coh_cfg, nthreads=1)
    assert coh.config.nsub == 4
    assert coh_cfg.max_memory_bytes > 0
    assert coh.config.max_memory_bytes == coh_cfg.max_memory_bytes
    raw = np.zeros(coh.input_size(), dtype=np.uint8)
    with pytest.raises(ValueError, match="CohFDMT\\.execute_tail"):
        coh.execute_tail(raw, 64, out=np.zeros(3, dtype=np.float32))
    box_est = dmtlib.CohFDMTBoxcar.estimate_plan(
        dmtlib.CohFDMTBoxcarConfig(coh_cfg, dmtlib.BoxcarConfig(8))
    )
    assert isinstance(box_est, dmtlib.CohFDMTBoxcarPlanEstimate)
    assert box_est.plan.config.max_memory_bytes == coh_cfg.max_memory_bytes


def test_import_leaves_sensitivity_and_numba_out() -> None:
    code = (
        "import sys, dmtlib\n"
        "lazy = {'numba', 'dmtlib.simulate', 'dmtlib.sensitivity'}\n"
        "assert not lazy & set(sys.modules)\n"
        "assert dmtlib.sensitivity.CONFIGS\n"
        "assert not hasattr(dmtlib, 'no_such_name')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
