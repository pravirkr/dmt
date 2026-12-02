from __future__ import annotations

import numpy as np
import pytest

import dmtlib


def _backends() -> list[str]:
    return list(dmtlib.available_backends())


@pytest.mark.parametrize("backend", _backends())
def test_geometry_and_memory_estimate(backend: str) -> None:
    cfg = dmtlib.BasebandDechirpConfig(801.46484375, 2.9296875, 8, 50.0)
    est = dmtlib.BasebandDechirp.estimate_memory(cfg, nthreads=1, backend=backend)
    dc = dmtlib.BasebandDechirp(cfg, nthreads=1, backend=backend)
    mem = dc.memory_usage

    assert dc.backend == backend
    assert dc.nthreads == 1
    assert dc.nsub == 8
    assert dc.dm_ref == pytest.approx(50.0)
    assert dc.bw == pytest.approx(8 * 2.9296875)
    assert dc.f_min == pytest.approx(801.46484375 - 0.5 * 8 * 2.9296875)
    assert dc.f_max == pytest.approx(801.46484375 + 0.5 * 8 * 2.9296875)
    assert dc.nbin >= 1024
    assert dc.nbin >= 4 * dc.noverlap
    assert dc.step_nsamps == dc.nbin - 2 * dc.noverlap
    assert dc.block_nsamps == dc.nbin
    assert dc.output_nsamps == dc.step_nsamps
    assert dc.stride_nsamps == dc.output_nsamps
    assert dc.output_size == dc.nsub * dc.output_nsamps * 2
    assert dc.output_time_offset > 0.0

    req = dmtlib.BasebandDechirp.required_block_nsamps(
        cfg.f_center, cfg.bw_sub, cfg.nsub, cfg.dm_ref, 50000
    )
    assert req == 50000 + 2 * dc.noverlap

    offsets = dc.subband_read_offsets
    assert offsets.shape == (8,)
    assert int(offsets[-1]) == 0
    assert np.all(offsets[:-1] >= offsets[1:])

    out_fmt = dmtlib.BasebandDechirp.output_format()
    assert out_fmt.order == "FTPRI"
    assert out_fmt.nbits == 32
    assert not out_fmt.descending
    assert not out_fmt.lower_sideband

    assert est.workspace == mem.workspace
    assert est.output == mem.output
    assert est.total == mem.total
    assert est.host_staging == mem.host_staging
    assert "BasebandDechirp" in dc.summary()
    assert "BasebandDechirp" in repr(dc)


def _pack_skewed_blocks(
    v: np.ndarray,
    in_fmt: dmtlib.BasebandFormat,
    start: int,
    length: int,
    offs: np.ndarray,
    scale: float,
    grouped: bool,
) -> list[np.ndarray] | np.ndarray:
    nsub = v.shape[1]
    v_skew = np.empty((2, nsub, length), dtype=np.complex64)
    for s_in in range(nsub):
        s_asc = (nsub - 1 - s_in) if in_fmt.descending else s_in
        off = start + int(offs[s_in])
        v_skew[:, s_asc, :] = v[:, s_asc, off : off + length]
    if grouped:
        return [
            dmtlib.pack_baseband(v_skew, in_fmt, scale, sub_begin=0, sub_count=3),
            dmtlib.pack_baseband(v_skew, in_fmt, scale, sub_begin=3, sub_count=5),
        ]
    return dmtlib.pack_baseband(v_skew, in_fmt, scale).view(np.complex64)


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize("guppi_packed", [False, True])
def test_two_stage_matches_single_stage_cohfdmt(
    backend: str, guppi_packed: bool
) -> None:
    f_center, bw_sub, nsub, t_p = 400.0, 1.0, 8, 4.0e-6
    dm_ref, delta_dm = 20.0, 1.0
    if guppi_packed:
        in_fmt = dmtlib.BasebandFormat(
            order="FTPRI",
            nbits=8,
            is_signed=True,
            descending=True,
            lower_sideband=True,
        )
        groups = [3, 5]
    else:
        in_fmt = dmtlib.BasebandFormat(order="FTPRI", nbits=32)
        groups = []

    coh_single = dmtlib.CohFDMT(
        dmtlib.CohFDMTConfig(
            f_center,
            bw_sub,
            nsub,
            t_p,
            dm_ref,
            dm_ref + delta_dm,
            normalize=False,
            skewed_input=True,
            format=in_fmt,
            subband_groups=groups,
        ),
        nthreads=1,
        backend=backend,
    )
    coh_stage2 = dmtlib.CohFDMT(
        dmtlib.CohFDMTConfig(
            f_center,
            bw_sub,
            nsub,
            t_p,
            0.0,
            delta_dm,
            normalize=False,
            format=dmtlib.BasebandDechirp.output_format(),
        ),
        nthreads=1,
        backend=backend,
    )
    req_in = dmtlib.BasebandDechirp.required_block_nsamps(
        f_center, bw_sub, nsub, dm_ref, coh_stage2.block_nsamps
    )
    dc = dmtlib.BasebandDechirp(
        dmtlib.BasebandDechirpConfig(
            f_center,
            bw_sub,
            nsub,
            dm_ref,
            block_nsamps=req_in,
            format=in_fmt,
            subband_groups=groups,
        ),
        nthreads=1,
        backend=backend,
    )

    plan_s, plan_2 = coh_single.plan, coh_stage2.plan
    dc_offs, p1_offs = dc.subband_read_offsets, plan_s.subband_read_offsets
    t0_s = plan_s.output_time_offset
    t0_2 = dc.output_time_offset + plan_2.output_time_offset
    p1_start_signed = round((t0_2 - t0_s) / dc.tbin)
    if p1_start_signed < 0:
        shift_out = int(np.ceil((t0_s - t0_2) / plan_s.tsamp))
        p1_start = round((t0_2 + shift_out * plan_s.tsamp - t0_s) / dc.tbin)
    else:
        shift_out, p1_start = 0, int(p1_start_signed)

    total_nsamps = (
        max(
            int(dc_offs.max()) + req_in,
            p1_start + int(p1_offs.max()) + coh_single.block_nsamps,
        )
        + 1024
    )
    dm_true = dm_ref + 0.5 * delta_dm
    t_fmin = t0_2 + 0.5 * plan_2.output_nsamps * plan_2.tsamp
    t_inf = t_fmin - dm_true / 2.41e-4 / (plan_s.f_ref**2)
    v = dmtlib.simulate_baseband(
        f_center,
        bw_sub,
        nsub,
        total_nsamps,
        [(dm_true, t_inf, 1.0e5, 0.0)],
        noise_sigma=2.0,
        seed=123,
        nthreads=1,
    )
    scale = 8.0 / float(np.std(v.real)) if guppi_packed else 1.0
    in_single = _pack_skewed_blocks(
        v, in_fmt, p1_start, coh_single.block_nsamps, p1_offs, scale, guppi_packed
    )
    in_dc = _pack_skewed_blocks(v, in_fmt, 0, req_in, dc_offs, scale, guppi_packed)

    dmt_single = coh_single.execute(in_single)
    dechirped = dc.execute(in_dc)
    assert dechirped.dtype == np.complex64
    assert dechirped.shape == (nsub, coh_stage2.block_nsamps, 2)
    dmt_two = coh_stage2.execute(dechirped)

    ncommon = min(plan_s.output_nsamps, plan_2.output_nsamps - shift_out)
    assert ncommon > 100
    a = dmt_single[:, :ncommon]
    b = dmt_two[:, shift_out : shift_out + ncommon]
    assert np.unravel_index(int(np.argmax(a)), a.shape) == np.unravel_index(
        int(np.argmax(b)), b.shape
    )
    rel_db = 10.0 * np.log10(
        float(np.sum((a - b) ** 2)) / max(float(np.sum(a**2)), 1e-30)
    )
    assert rel_db < -60.0


@pytest.mark.parametrize("backend", _backends())
def test_zero_dm_identity_and_out_buffer(backend: str) -> None:
    cfg = dmtlib.BasebandDechirpConfig(
        1400.0,
        4.0,
        4,
        0.0,
        format=dmtlib.BasebandFormat(order="FTPRI", nbits=32),
    )
    dc = dmtlib.BasebandDechirp(cfg, nthreads=1, backend=backend)
    v = dmtlib.simulate_baseband(
        1400.0, 4.0, 4, dc.block_nsamps, noise_sigma=3.0, seed=7, nthreads=1
    )
    raw = dmtlib.pack_baseband(v, cfg.format).view(np.complex64)
    buf = np.empty(dc.output_size, dtype=np.complex64)
    got = dc.execute(raw, out=buf)

    assert got.shape == (4, dc.output_nsamps, 2)
    assert np.shares_memory(got, buf)

    # Exact interior match to input voltages (transposed to FTPRI).
    want = np.transpose(
        v[:, :, dc.noverlap : dc.noverlap + dc.output_nsamps], (1, 2, 0)
    )
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("backend", _backends())
def test_two_stage_boxcar_detection(backend: str) -> None:
    f_center = 400.0
    bw_sub = 1.0
    nsub = 8
    t_p = 4.0e-6
    dm_ref = 20.0
    delta_dm = 1.0

    box_cfg = dmtlib.CohFDMTBoxcarConfig(
        dmtlib.CohFDMTConfig(
            f_center,
            bw_sub,
            nsub,
            t_p,
            0.0,
            delta_dm,
            format=dmtlib.BasebandDechirp.output_format(),
        ),
        dmtlib.BoxcarConfig(64, detect_thresh=7.0),
    )
    search = dmtlib.CohFDMTBoxcar(box_cfg, nthreads=1, backend=backend)
    req_in = dmtlib.BasebandDechirp.required_block_nsamps(
        f_center, bw_sub, nsub, dm_ref, search.block_nsamps
    )
    dc_cfg = dmtlib.BasebandDechirpConfig(
        f_center, bw_sub, nsub, dm_ref, block_nsamps=req_in
    )
    dc = dmtlib.BasebandDechirp(dc_cfg, nthreads=1, backend=backend)
    offsets = dc.subband_read_offsets
    total_nsamps = req_in + int(offsets.max())

    plan = search.plan
    dm_true = dm_ref + 0.5 * delta_dm
    t_fmin = (
        dc.output_time_offset
        + plan.output_time_offset
        + 0.5 * plan.output_nsamps * plan.tsamp
    )
    t_inf = t_fmin - dm_true / 2.41e-4 / (plan.f_min**2)
    v = dmtlib.simulate_baseband(
        f_center,
        bw_sub,
        nsub,
        total_nsamps,
        [(dm_true, t_inf, 1.5e4, 0.0)],
        noise_sigma=16.0,
        seed=19,
        nthreads=1,
    )
    v_skew = np.empty((2, nsub, req_in), dtype=np.complex64)
    for s in range(nsub):
        off = int(offsets[s])
        v_skew[:, s, :] = v[:, s, off : off + req_in]
    raw = dmtlib.pack_baseband(v_skew, dc_cfg.format, 1.0)

    dechirped = dc.execute(raw)
    res = search.execute(dechirped)
    assert res.candidates.size > 0
    best = res.candidates[int(np.argmax(res.candidates["snr"]))]
    assert float(best["snr"]) > 15.0
    assert abs((dm_ref + float(best["dm"])) - dm_true) < 0.05


def test_errors() -> None:
    with pytest.raises(ValueError, match="dm_ref"):
        dmtlib.BasebandDechirp(dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, -1.0))
    with pytest.raises(ValueError, match="nbin"):
        dmtlib.BasebandDechirp(
            dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 20.0, nbin=32)
        )
    cfg = dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 5.0)
    dc = dmtlib.BasebandDechirp(cfg, nthreads=1)
    with pytest.raises(ValueError, match="Expected"):
        dc.execute(np.zeros(dc.input_size() - 4, dtype=np.uint8))
    with pytest.raises(ValueError, match="Expected"):
        dc.execute(np.zeros(dc.input_size() + 4, dtype=np.uint8))
    with pytest.raises(TypeError, match="stream"):
        dc.execute(np.zeros(dc.input_size(), dtype=np.uint8), stream=0)
    with pytest.raises(ValueError, match="complex64"):
        dc.execute(
            np.zeros(dc.input_size(), dtype=np.uint8),
            out=np.empty(dc.output_size, dtype=np.float32),
        )
    with pytest.raises(ValueError, match="needs at least"):
        dc.execute(
            np.zeros(dc.input_size(), dtype=np.uint8),
            out=np.empty(dc.output_size - 1, dtype=np.complex64),
        )
