"""Pre-v1.0.0 baseband readiness tests: memory budgets, wide boxcars, coupled pipelines,
sanitization, batch overflow replay, bindings parity, and non-default GPU streams."""

from __future__ import annotations

import numpy as np
import pytest

import dmtlib

try:
    from ._helpers import sorted_candidates
except ImportError:
    from _helpers import sorted_candidates

from dmtlib import (
    BasebandDechirp,
    BasebandDechirpConfig,
    BasebandFilterbank,
    BasebandFilterbankConfig,
    BasebandFormat,
    BoxcarConfig,
    CohFDMT,
    CohFDMTBoxcar,
    CohFDMTBoxcarConfig,
    CohFDMTConfig,
    MemoryBudgetError,
    OverflowPolicy,
    PeakFindingMode,
    pack_baseband,
    simulate_baseband,
)


def _check_minimum_memory(backend: str) -> None:
    """estimate_minimum_memory(), MemoryUsage.__eq__, buffer_size, and __repr__."""
    coh_cfg = CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
    assert "CohFDMTConfig" in repr(coh_cfg)
    min_coh = CohFDMT.estimate_minimum_memory(coh_cfg, backend=backend)
    assert min_coh == CohFDMT.estimate_minimum_memory(coh_cfg, backend=backend)
    assert min_coh.total > 0

    # Budget at exact minimum succeeds; 1 byte less raises MemoryBudgetError.
    cfg_ok = CohFDMTConfig(
        400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, max_memory_bytes=min_coh.total
    )
    eng = CohFDMT(cfg_ok, backend=backend)
    assert eng.memory_usage == CohFDMT.estimate_memory(cfg_ok, backend=backend)
    assert eng.buffer_size == eng.dmt_size
    assert "CohFDMT" in repr(eng)

    cfg_fail = CohFDMTConfig(
        400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, max_memory_bytes=min_coh.total - 1
    )
    with pytest.raises(MemoryBudgetError) as exc:
        CohFDMT.estimate_plan(cfg_fail, backend=backend)
    assert exc.value.required_bytes == min_coh.total
    assert exc.value.budget_bytes == min_coh.total - 1

    # Hole-free sweep across several budgets >= min_coh.total.
    for mult in (1.0, 1.05, 1.25, 2.0, 4.0):
        b = int(min_coh.total * mult)
        c = CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, max_memory_bytes=b)
        est = CohFDMT.estimate_plan(c, backend=backend)
        assert est.memory.total <= b

    # CohFDMTBoxcar estimate_minimum_memory & MemoryUsage.__eq__.
    box_cfg = CohFDMTBoxcarConfig(coh_cfg, BoxcarConfig(16, detect_thresh=6.0))
    assert "CohFDMTBoxcarConfig" in repr(box_cfg)
    min_box = CohFDMTBoxcar.estimate_minimum_memory(box_cfg, backend=backend)
    min_box2 = CohFDMTBoxcar.estimate_minimum_memory(box_cfg, backend=backend)
    assert min_box == min_box2
    assert min_box.search == min_box2.search
    assert min_box.transform == min_box2.transform
    assert min_box.budgeted > 0

    box_ok = CohFDMTBoxcarConfig(
        CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, max_memory_bytes=min_box.budgeted
        ),
        BoxcarConfig(16, detect_thresh=6.0),
    )
    s = CohFDMTBoxcar(box_ok, backend=backend)
    assert s.memory_usage == CohFDMTBoxcar.estimate_memory(box_ok, backend=backend)
    box_fail = CohFDMTBoxcarConfig(
        CohFDMTConfig(
            400.0,
            1.0,
            16,
            4.0e-6,
            10.0,
            11.0,
            max_memory_bytes=min_box.budgeted - 1,
        ),
        BoxcarConfig(16, detect_thresh=6.0),
    )
    with pytest.raises(MemoryBudgetError) as exc_b:
        CohFDMTBoxcar.estimate_plan(box_fail, backend=backend)
    assert exc_b.value.required_bytes == min_box.budgeted

    # BasebandDechirp & BasebandFilterbank estimate_minimum_memory & __eq__.
    dc_cfg = BasebandDechirpConfig(400.0, 1.0, 16, 10.0, block_nsamps=4096)
    assert BasebandDechirp.estimate_minimum_memory(
        dc_cfg, backend=backend
    ) == BasebandDechirp.estimate_memory(dc_cfg, backend=backend)
    fb_cfg = BasebandFilterbankConfig(400.0, 1.0, 16, 4096, n_v=32, tscrunch=8)
    assert BasebandFilterbank.estimate_minimum_memory(
        fb_cfg, backend=backend
    ) == BasebandFilterbank.estimate_memory(fb_cfg, backend=backend)


def test_bindings_minimum_memory_eq_and_repr_cpu() -> None:
    _check_minimum_memory("cpu")


def test_bindings_minimum_memory_eq_and_repr_gpu(gpu_backend: str) -> None:
    _check_minimum_memory(gpu_backend)


def test_notch_validation_errors_and_empty() -> None:
    """Bad notch shapes/values raise ValueError; empty [] and (0, 2) succeed."""
    cfg = CohFDMTConfig(400.0, 1.0, 8, 4.0e-6, 5.0, 5.5)
    coh = CohFDMT(cfg, backend="cpu")
    raw = np.zeros(coh.input_size(), dtype=np.uint8)

    # Empty sequence and (0, 2) array are valid no-ops.
    out0 = coh.execute(raw)
    np.testing.assert_array_equal(coh.execute(raw, notch=[]), out0)
    np.testing.assert_array_equal(
        coh.execute(raw, notch=np.empty((0, 2), dtype=np.float64)), out0
    )

    # Bad shapes/ranks raise ValueError.
    for bad in (
        [1.0, 2.0, 3.0],
        np.empty((0, 3), dtype=np.float64),
        np.ones((2, 3), dtype=np.float64),
        [(400.0, float("nan"))],
        [(float("inf"), 401.0)],
        [(401.0, 400.0)],
    ):
        with pytest.raises(ValueError, match="notch"):
            coh.execute(raw, notch=bad)

    # Non-numeric raises TypeError.
    with pytest.raises(TypeError):
        coh.execute(raw, notch=["bad"])


@pytest.mark.parametrize("max_boxcar", [4096, 8192])
def test_cfdmt_boxcar_wide_stateless_parity(gpu_backend: str, max_boxcar: int) -> None:
    """max_boxcar=4096/8192 uses stateless scorer (history==0) with CPU/GPU parity."""
    # Small nsub & narrow DM so test completes quickly even at max_boxcar=8192.
    block_nsamps = (max_boxcar + 4096) * 4
    coh_cfg = CohFDMTConfig(
        400.0,
        1.0,
        4,
        4.0e-6,
        0.0,
        0.05,
        block_nsamps=block_nsamps,
        max_memory_bytes=0,
    )
    box_cfg = CohFDMTBoxcarConfig(
        coh_cfg,
        BoxcarConfig(max_boxcar, wtsp=4.0, detect_thresh=5.0, max_candidates=128),
    )
    cpu = CohFDMTBoxcar(box_cfg, nthreads=1, backend="cpu")
    gpu = CohFDMTBoxcar(box_cfg, backend=gpu_backend)
    # Stateless scorer skips the per-DM carry ring (which would be >= ndm_fine * max_boxcar * 4).
    assert cpu.memory_usage.search.history < max_boxcar * 4
    assert gpu.memory_usage.search.history == 0

    t_mid = 0.5 * cpu.block_nsamps * cpu.plan.tbin
    v = simulate_baseband(
        400.0,
        1.0,
        4,
        cpu.block_nsamps,
        pulses=[(0.02, t_mid, 3000.0, 0.0005)],
        noise_sigma=1.0,
        seed=71,
    )
    raw = pack_baseband(v, BasebandFormat("FTPRI"), scale=4.0)
    rc = cpu.execute(raw)
    rg = gpu.execute(raw)
    assert rc.emitted_count > 0
    assert rg.emitted_count == rc.emitted_count
    np.testing.assert_allclose(
        sorted_candidates([rg.candidates])["snr"],
        sorted_candidates([rc.candidates])["snr"],
        rtol=5e-3,
        atol=1e-2,
    )


def test_cfdmt_boxcar_remove_dc_notch_groups_tail_parity(gpu_backend: str) -> None:
    """remove_dc, min_notch_bw_frac, subband_groups, execute_tail, and mask parity."""
    fmt = BasebandFormat("FTPRI", nbits=8, descending=True, lower_sideband=True)
    coh_cfg = CohFDMTConfig(
        400.0,
        1.0,
        16,
        4.0e-6,
        10.0,
        11.0,
        remove_dc=True,
        min_notch_bw_frac=0.5,
        format=fmt,
        subband_groups=[8, 8],
    )
    box_cfg = CohFDMTBoxcarConfig(coh_cfg, BoxcarConfig(16, detect_thresh=5.0))
    cpu = CohFDMTBoxcar(box_cfg, nthreads=1, backend="cpu")
    gpu = CohFDMTBoxcar(box_cfg, backend=gpu_backend)

    ns = cpu.block_nsamps
    v = simulate_baseband(
        400.0,
        1.0,
        16,
        ns,
        pulses=[(10.5, 0.002, 35.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=88,
    )
    # Add strong DC offset to verify remove_dc kills it on both backends.
    v = v + np.complex64(3.0 - 2.0j)
    g0 = pack_baseband(v, fmt, scale=4.0, sub_begin=0, sub_count=8)
    g1 = pack_baseband(v, fmt, scale=4.0, sub_begin=8, sub_count=8)

    freqs = cpu.plan.channel_frequencies
    bw_c = cpu.plan.bw_chan
    # Notch 80% of channel 10 -> auto-killed by min_notch_bw_frac=0.5.
    notch = [(float(freqs[10] - 0.4 * bw_c), float(freqs[10] + 0.4 * bw_c))]
    mask = np.ones(cpu.plan.nchans, dtype=np.uint8)
    mask[2] = 0

    rc = cpu.execute_tail([g0, g1], ns - 512, mask=mask, notch=notch)
    rg = gpu.execute_tail([g0, g1], ns - 512, mask=mask, notch=notch)
    sc = cpu.block_stats()
    sg = gpu.block_stats()
    np.testing.assert_array_equal(sg["live"], sc["live"])
    assert sc["live"][10] == 0
    assert sc["live"][2] == 0
    assert rg.input_nsamps == rc.input_nsamps
    assert rg.emitted_count == rc.emitted_count
    assert rg.emitted_count > 0


def test_coupled_filterbank_and_dechirp_to_boxcar_parity(gpu_backend: str) -> None:
    """Coupled BasebandFilterbank->mask->CohFDMTBoxcar and BasebandDechirp->CohFDMTBoxcar."""
    f_c, bw_sub, nsub = 400.0, 1.0, 16
    coh_cfg = CohFDMTConfig(f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0)
    box_cfg = CohFDMTBoxcarConfig(coh_cfg, BoxcarConfig(16, detect_thresh=5.0))
    cpu_box = CohFDMTBoxcar(box_cfg, nthreads=1, backend="cpu")
    gpu_box = CohFDMTBoxcar(box_cfg, backend=gpu_backend)
    ns = cpu_box.block_nsamps

    v = simulate_baseband(
        f_c,
        bw_sub,
        nsub,
        ns,
        pulses=[(10.5, 0.002, 40.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=101,
    )
    raw = pack_baseband(v, BasebandFormat("FTPRI"), scale=8.0)

    # Workflow 1: BasebandFilterbank -> channel mask -> CohFDMTBoxcar.
    fb_cfg = BasebandFilterbankConfig(
        f_c, bw_sub, nsub, ns, n_v=cpu_box.plan.n_p, tscrunch=0
    )
    fb_cpu = BasebandFilterbank(fb_cfg, nthreads=1, backend="cpu")
    fb_gpu = BasebandFilterbank(fb_cfg, backend=gpu_backend)
    spec_c = fb_cpu.execute(raw)
    spec_g = fb_gpu.execute(raw)
    np.testing.assert_allclose(spec_g, spec_c, rtol=1e-5, atol=1e-5)

    mask_c = (spec_c[0] < np.percentile(spec_c[0], 95.0)).astype(np.uint8)
    mask_g = (spec_g[0] < np.percentile(spec_g[0], 95.0)).astype(np.uint8)
    np.testing.assert_array_equal(mask_g, mask_c)
    rc1 = cpu_box.execute(raw, mask=mask_c)
    rg1 = gpu_box.execute(raw, mask=mask_g)
    assert rg1.emitted_count == rc1.emitted_count
    assert rg1.emitted_count > 0

    # Workflow 2: BasebandDechirp -> CohFDMTBoxcar (host + GPU parity).
    s2_cfg = CohFDMTBoxcarConfig(
        CohFDMTConfig(
            f_c,
            bw_sub,
            nsub,
            4.0e-6,
            0.0,
            1.0,
            format=BasebandDechirp.output_format(),
        ),
        BoxcarConfig(16, detect_thresh=5.0),
    )
    s2_cpu = CohFDMTBoxcar(s2_cfg, nthreads=1, backend="cpu")
    s2_gpu = CohFDMTBoxcar(s2_cfg, backend=gpu_backend)
    dc_in_ns = BasebandDechirp.required_block_nsamps(
        f_c, bw_sub, nsub, 10.0, s2_cpu.block_nsamps
    )
    dc_cfg = BasebandDechirpConfig(f_c, bw_sub, nsub, 10.0, block_nsamps=dc_in_ns)
    dc_cpu = BasebandDechirp(dc_cfg, nthreads=1, backend="cpu")
    dc_gpu = BasebandDechirp(dc_cfg, backend=gpu_backend)

    offs = dc_cpu.subband_read_offsets
    v2 = simulate_baseband(
        f_c,
        bw_sub,
        nsub,
        dc_in_ns + int(np.max(offs)),
        pulses=[(10.5, 0.004, 40.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=102,
    )
    v2_s = np.empty((2, nsub, dc_in_ns), dtype=np.complex64)
    for s in range(nsub):
        o = int(offs[s])
        v2_s[:, s, :] = v2[:, s, o : o + dc_in_ns]
    raw2 = pack_baseband(v2_s, BasebandFormat("FTPRI"), scale=8.0)

    dec_c = dc_cpu.execute(raw2)
    dec_g = dc_gpu.execute(raw2)
    np.testing.assert_allclose(dec_g, dec_c, rtol=1e-4, atol=1e-4)
    rc2 = s2_cpu.execute(dec_c)
    rg2 = s2_gpu.execute(dec_g)
    assert rg2.emitted_count > 0
    assert rg2.emitted_count == rc2.emitted_count


def test_filterbank_precision_nv1_odd_and_pow2_parity(gpu_backend: str) -> None:
    """BasebandFilterbank kFrame FP64 precision, n_v=1 zero-scratch, odd & pow2 parity."""
    rng = np.random.default_rng(303)
    f_c, bw_sub, nsub, ns = 400.0, 1.0, 8, 8192
    raw = rng.integers(0, 256, size=nsub * ns * 4, dtype=np.uint8)

    for n_v, tscrunch, per_pol in (
        (1, 32, False),
        (1, 32, True),
        (2, 16, False),
        (8, 16, False),
        (8, 16, True),
        (15, 8, False),
        (32, 16, False),
        (256, 4, False),
        (2048, 2, False),
        (4096, 0, False),
    ):
        cfg = BasebandFilterbankConfig(
            f_c, bw_sub, nsub, ns, n_v=n_v, tscrunch=tscrunch, per_pol=per_pol
        )
        fc = BasebandFilterbank(cfg, nthreads=1, backend="cpu")
        fg = BasebandFilterbank(cfg, backend=gpu_backend)
        if n_v == 1:
            assert fg.memory_usage.workspace <= 4096
        oc = fc.execute(raw)
        og = fg.execute(raw)
        np.testing.assert_allclose(og, oc, rtol=1e-5, atol=1e-4)

    # kFrame non-pow2 large tscrunch FP64 accumulator precision check (<= 1e-5 rel).
    fb_kframe = BasebandFilterbankConfig(f_c, bw_sub, 1, 65536, n_v=3000, tscrunch=0)
    raw_kf = rng.integers(0, 256, size=65536 * 4, dtype=np.uint8)
    oc_kf = BasebandFilterbank(fb_kframe, nthreads=1, backend="cpu").execute(raw_kf)
    og_kf = BasebandFilterbank(fb_kframe, backend=gpu_backend).execute(raw_kf)
    rel = np.max(np.abs(og_kf - oc_kf)) / np.max(np.abs(oc_kf))
    assert rel <= 1e-5


@pytest.mark.parametrize(
    "policy",
    [
        OverflowPolicy.DROP_NEW,
        OverflowPolicy.KEEP_BRIGHTEST,
        OverflowPolicy.KEEP_BRIGHTEST_BY_WIDTH,
    ],
)
def test_cfdmt_boxcar_batch_overflow_replay_parity(
    gpu_backend: str, policy: OverflowPolicy
) -> None:
    """Exercise 16-slot GPU trial batching & single-trial overflow replay (>16 trials)."""
    # Enough coarse trials (>20) to cross multiple 16-slot GPU batches, with small
    # max_candidates and low threshold so overflow triggers mid-batch.
    coh_cfg = CohFDMTConfig(400.0, 1.0, 8, 2.0e-6, 0.0, 8.0, block_nsamps=0)
    box_cfg = CohFDMTBoxcarConfig(
        coh_cfg,
        BoxcarConfig(
            8,
            wtsp=1.5,
            detect_thresh=2.0,
            peak_mode=PeakFindingMode.ALL_ABOVE_THRESHOLD,
            max_candidates=32,
            max_cands_per_dm=4,
            overflow_policy=policy,
        ),
    )
    cpu = CohFDMTBoxcar(box_cfg, nthreads=1, backend="cpu")
    gpu = CohFDMTBoxcar(box_cfg, backend=gpu_backend)
    assert cpu.plan.ndm_coh >= 20

    rng = np.random.default_rng(404)
    raw = rng.integers(0, 256, size=cpu.input_size(), dtype=np.uint8)
    rc = cpu.execute(raw)
    rg = gpu.execute(raw)
    assert rg.emitted_count == 32
    assert rc.emitted_count == 32
    assert rg.dropped_global > 0
    assert rg.total_detected > 32
    # For KEEP_BRIGHTEST / KEEP_BRIGHTEST_BY_WIDTH, top SNRs must closely agree.
    if policy != OverflowPolicy.DROP_NEW:
        np.testing.assert_allclose(
            np.sort(rg.candidates["snr"])[::-1][:10],
            np.sort(rc.candidates["snr"])[::-1][:10],
            rtol=1e-3,
            atol=1e-2,
        )


def test_nbits32_nan_inf_sanitization_cpu() -> None:
    """nbits=32 NaN/Inf samples are zeroed and counted on CPU."""
    fmt = BasebandFormat("FTPRI", nbits=32)
    cfg = CohFDMTConfig(400.0, 1.0, 4, 4.0e-6, 5.0, 5.5, format=fmt)
    cpu = CohFDMT(cfg, backend="cpu")

    rng = np.random.default_rng(505)
    c64 = rng.standard_normal((4, cpu.block_nsamps, 2)).astype(
        np.float32
    ) + 1j * rng.standard_normal((4, cpu.block_nsamps, 2)).astype(np.float32)
    c64[1, 10, 0] = np.complex64(complex(float("nan"), 1.0))
    c64[2, 20, 1] = np.complex64(complex(float("inf"), float("-inf")))

    oc = cpu.execute(c64)
    assert np.all(np.isfinite(oc))
    sc = cpu.block_stats()
    assert int(sc["clip_count"][1, 0]) == 1
    assert int(sc["clip_count"][2, 1]) == 2


def test_nbits32_nan_inf_sanitization_parity(gpu_backend: str) -> None:
    """nbits=32 NaN/Inf samples are zeroed and counted identically on CPU & GPU."""
    fmt = BasebandFormat("FTPRI", nbits=32)
    cfg = CohFDMTConfig(400.0, 1.0, 4, 4.0e-6, 5.0, 5.5, format=fmt)
    cpu = CohFDMT(cfg, backend="cpu")
    gpu = CohFDMT(cfg, backend=gpu_backend)

    rng = np.random.default_rng(505)
    c64 = rng.standard_normal((4, cpu.block_nsamps, 2)).astype(
        np.float32
    ) + 1j * rng.standard_normal((4, cpu.block_nsamps, 2)).astype(np.float32)
    c64[1, 10, 0] = np.complex64(complex(float("nan"), 1.0))
    c64[2, 20, 1] = np.complex64(complex(float("inf"), float("-inf")))

    oc = cpu.execute(c64)
    og = gpu.execute(c64)
    assert np.all(np.isfinite(oc))
    assert np.all(np.isfinite(og))
    np.testing.assert_allclose(og, oc, rtol=1e-4, atol=1e-4)
    sc = cpu.block_stats()
    sg = gpu.block_stats()
    np.testing.assert_array_equal(sg["clip_count"], sc["clip_count"])
    assert int(sc["clip_count"][1, 0]) == 1
    assert int(sc["clip_count"][2, 1]) == 2


def test_non_default_stream_and_cai_lifetime(gpu_backend: str) -> None:
    """Non-default CUDA stream ordering and __cuda_array_interface__ owner lifetime."""
    cfg = CohFDMTConfig(400.0, 1.0, 8, 4.0e-6, 5.0, 5.5)
    gpu = CohFDMT(cfg, backend=gpu_backend)
    rng = np.random.default_rng(606)
    raw_h = rng.integers(0, 256, size=gpu.input_size(), dtype=np.uint8)
    want = gpu.execute(raw_h)

    class CAIWrapper:
        """Pure __cuda_array_interface__ view (no __dlpack__) owning a device buffer."""

        def __init__(self, arr: object) -> None:
            self._arr = arr
            self.__cuda_array_interface__ = arr.__cuda_array_interface__

    try:
        import cupy as cp  # type: ignore[import-not-found]
    except ImportError:
        cp = None
    if cp is not None:
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            d_raw = cp.asarray(raw_h)
            d_out = cp.empty(want.shape, dtype=cp.float32)
            gpu.execute(CAIWrapper(d_raw), out=d_out, stream=stream)
        stream.synchronize()
        np.testing.assert_allclose(cp.asnumpy(d_out), want, rtol=1e-6, atol=1e-6)
        return

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            d_raw = torch.as_tensor(raw_h, device="cuda")
            d_out = torch.empty(want.shape, dtype=torch.float32, device="cuda")
            gpu.execute(CAIWrapper(d_raw), out=d_out, stream=stream)
        stream.synchronize()
        np.testing.assert_allclose(d_out.cpu().numpy(), want, rtol=1e-6, atol=1e-6)
        return

    pytest.skip("neither cupy nor torch+cuda installed in this env")
