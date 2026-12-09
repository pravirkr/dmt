from __future__ import annotations

import numpy as np
import pytest

import dmtlib


def _reference_filterbank(
    voltages: np.ndarray,
    cfg: dmtlib.BasebandFilterbankConfig,
) -> np.ndarray:
    """Direct NumPy edge-aligned midpoint-Hann STFT reference on (2, nsub, nsamps)."""
    nsub = cfg.nsub
    nsamps = cfg.block_nsamps
    n_v = cfg.n_v
    hop = max(1, n_v // 2)
    nframes = (nsamps - n_v) // hop + 1
    tsc = nframes if cfg.tscrunch == 0 else cfg.tscrunch
    nout = nframes // tsc

    idx = np.arange(n_v, dtype=np.float64)
    w_raw = 0.5 * (1.0 - np.cos(2.0 * np.pi * (idx + 0.5) / n_v))
    hann = (w_raw / np.sqrt(n_v * np.sum(w_raw**2))).astype(np.float64)
    if n_v % 2 == 0:
        win = hann * np.exp(-1j * np.pi * idx / n_v)
    else:
        win = hann.astype(np.complex128)

    npol = 2 if cfg.per_pol else 1
    out = np.zeros((npol, nout, nsub, n_v), dtype=np.float64)
    for t in range(nout):
        for k in range(tsc):
            s0 = (t * tsc + k) * hop
            seg = voltages[:, :, s0 : s0 + n_v].astype(np.complex128) * win
            spec = np.fft.fftshift(np.fft.fft(seg, axis=-1), axes=-1)
            pwr = spec.real**2 + spec.imag**2
            if cfg.per_pol:
                out[:, t, :, :] += pwr
            else:
                out[0, t, :, :] += pwr[0] + pwr[1]
    out /= tsc
    out_f32 = out.astype(np.float32)
    if cfg.per_pol:
        return out_f32.reshape(2, nout, nsub * n_v)
    return out_f32[0].reshape(nout, nsub * n_v)


def _backends() -> list[str]:
    return list(dmtlib.available_backends())


@pytest.mark.parametrize("backend", _backends())
def test_geometry_and_memory_estimate(backend: str) -> None:
    cfg = dmtlib.BasebandFilterbankConfig(
        1400.0, 2.9296875, 4, 512, n_v=32, tscrunch=4, per_pol=False
    )
    est = dmtlib.BasebandFilterbank.estimate_memory(cfg, nthreads=1, backend=backend)
    fb = dmtlib.BasebandFilterbank(cfg, nthreads=1, backend=backend)
    mem = fb.memory_usage

    assert fb.backend == backend
    assert fb.nthreads == 1
    assert fb.nsub == 4
    assert fb.n_v == 32
    assert fb.nchans == 128
    assert fb.npol == 1
    assert fb.hop_nsamps == 16
    assert fb.nframes == (512 - 32) // 16 + 1
    assert fb.tscrunch == 4
    assert fb.output_nsamps == fb.nframes // 4
    assert fb.stride_nsamps == fb.output_nsamps * 4 * 16
    assert fb.output_size == fb.output_nsamps * fb.nchans
    assert fb.f0 == pytest.approx(fb.f_min + 0.5 * fb.df)
    assert fb.df == pytest.approx(2.9296875 / 32.0)
    assert fb.tsamp == pytest.approx(4 * 16 / (2.9296875e6))
    assert fb.output_time_offset == pytest.approx(
        0.5 * ((4 - 1) * 16 + (32 - 1)) * fb.tbin
    )

    freqs = fb.channel_frequencies
    assert freqs.dtype == np.float64
    assert freqs.shape == (fb.nchans,)
    np.testing.assert_allclose(freqs, fb.f0 + np.arange(fb.nchans) * fb.df, rtol=1e-12)
    cplan = dmtlib.CohFDMTPlan(
        dmtlib.CohFDMTConfig(1400.0, 2.9296875, 4, 32 / 2.9296875e6, 0.0, 1.0)
    )
    np.testing.assert_array_equal(freqs, cplan.channel_frequencies)

    assert est.workspace == mem.workspace
    assert est.output == mem.output
    assert est.total == mem.total
    assert est.host_staging == mem.host_staging
    assert "BasebandFilterbank" in fb.summary()
    assert "BasebandFilterbank" in repr(fb)


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("per_pol", [False, True])
@pytest.mark.parametrize("n_v", [1, 2, 3, 5, 8, 15, 32, 100])
def test_matches_numpy_reference(backend: str, per_pol: bool, n_v: int) -> None:
    nsamps = 3 * n_v + 17
    cfg = dmtlib.BasebandFilterbankConfig(
        1400.0,
        4.0,
        3,
        nsamps,
        n_v=n_v,
        tscrunch=2,
        per_pol=per_pol,
        format=dmtlib.BasebandFormat(order="FTPRI", nbits=32),
    )
    v = dmtlib.simulate_baseband(
        1400.0, 4.0, 3, nsamps, noise_sigma=3.0, seed=17, nthreads=1
    )
    raw = dmtlib.pack_baseband(v, cfg.format).view(np.complex64)

    fb = dmtlib.BasebandFilterbank(cfg, nthreads=1, backend=backend)
    got = fb.execute(raw)
    want = _reference_filterbank(v, cfg)

    assert got.dtype == np.float32
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("lower_sideband", [False, True])
def test_tone_placement_and_power_conservation(
    backend: str, descending: bool, lower_sideband: bool
) -> None:
    nsub, n_v, nsamps = 4, 32, 256
    target_sub = 1
    target_u = n_v // 2 - 7
    target_ch = target_sub * n_v + target_u
    freq_bin = target_u + 0.5 - 0.5 * n_v
    amp = 30.0

    t = np.arange(nsamps, dtype=np.float64)
    v = np.zeros((2, nsub, nsamps), dtype=np.complex64)
    v[0, target_sub, :] = (amp * np.exp(2j * np.pi * freq_bin * t / n_v)).astype(
        np.complex64
    )

    fmt = dmtlib.BasebandFormat(
        order="FTPRI", nbits=32, descending=descending, lower_sideband=lower_sideband
    )
    cfg = dmtlib.BasebandFilterbankConfig(
        1400.0, 4.0, nsub, nsamps, n_v=n_v, tscrunch=0, per_pol=True, format=fmt
    )
    raw = dmtlib.pack_baseband(v, fmt).view(np.complex64)

    fb = dmtlib.BasebandFilterbank(cfg, nthreads=1, backend=backend)
    got = fb.execute(raw)
    assert got.shape == (2, 1, nsub * n_v)

    p_total = amp**2
    assert got[0, 0, target_ch] == pytest.approx((2.0 / 3.0) * p_total, rel=1e-4)
    assert got[0, 0, target_ch - 1] == pytest.approx((1.0 / 6.0) * p_total, rel=1e-4)
    assert got[0, 0, target_ch + 1] == pytest.approx((1.0 / 6.0) * p_total, rel=1e-4)
    assert float(got[0, 0].sum()) == pytest.approx(p_total, rel=1e-4)
    assert float(got[1, 0].sum()) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("backend", _backends())
def test_groups_formats_out_buffer_and_line_view(backend: str) -> None:
    nsub, nsamps = 6, 8192
    v = dmtlib.simulate_baseband(
        1400.0, 2.9296875, nsub, nsamps, noise_sigma=8.0, seed=9, nthreads=1
    )
    fmt = dmtlib.BasebandFormat(
        order="FTPRI", nbits=8, is_signed=True, descending=True, lower_sideband=True
    )

    cfg_one = dmtlib.BasebandFilterbankConfig(
        1400.0, 2.9296875, nsub, nsamps, n_v=4096, tscrunch=0, format=fmt
    )
    cfg_grp = dmtlib.BasebandFilterbankConfig(
        1400.0,
        2.9296875,
        nsub,
        nsamps,
        n_v=4096,
        tscrunch=0,
        format=fmt,
        subband_groups=[2, 4],
    )
    raw_all = dmtlib.pack_baseband(v, fmt)
    g0 = dmtlib.pack_baseband(v, fmt, sub_begin=0, sub_count=2)
    g1 = dmtlib.pack_baseband(v, fmt, sub_begin=2, sub_count=4)

    fb_one = dmtlib.BasebandFilterbank(cfg_one, nthreads=1, backend=backend)
    fb_grp = dmtlib.BasebandFilterbank(cfg_grp, nthreads=1, backend=backend)
    out_buf = np.empty(fb_grp.output_size, dtype=np.float32)

    a = fb_one.execute(raw_all)
    b = fb_grp.execute([g0, g1], out=out_buf)
    assert b.shape == (1, nsub * 4096)
    assert np.shares_memory(b, out_buf)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-5 * np.abs(a).max())

    # int8 view of the same bytes works identically.
    c = fb_one.execute(raw_all.view(np.int8))
    np.testing.assert_array_equal(a, c)


def test_errors() -> None:
    with pytest.raises(ValueError, match="n_v"):
        dmtlib.BasebandFilterbank(
            dmtlib.BasebandFilterbankConfig(1400.0, 4.0, 2, 256, n_v=0)
        )
    with pytest.raises(ValueError, match="n_v"):
        dmtlib.BasebandFilterbank(
            dmtlib.BasebandFilterbankConfig(1400.0, 4.0, 2, 256, n_v=4097)
        )
    with pytest.raises(ValueError, match="block_nsamps"):
        dmtlib.BasebandFilterbank(
            dmtlib.BasebandFilterbankConfig(1400.0, 4.0, 2, 16, n_v=32)
        )
    cfg = dmtlib.BasebandFilterbankConfig(1400.0, 4.0, 2, 256, n_v=16, tscrunch=2)
    fb = dmtlib.BasebandFilterbank(cfg, nthreads=1)
    with pytest.raises(ValueError, match="expected"):
        fb.execute(np.zeros(fb.input_size() - 4, dtype=np.uint8))
    with pytest.raises(TypeError, match="stream"):
        fb.execute(np.zeros(fb.input_size(), dtype=np.uint8), stream=0)
    with pytest.raises(ValueError, match="output_size"):
        fb.execute(
            np.zeros(fb.input_size(), dtype=np.uint8),
            out=np.empty(fb.output_size - 1, dtype=np.float32),
        )
