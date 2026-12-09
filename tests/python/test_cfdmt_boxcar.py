import dmtlib
import numpy as np
import pytest
from dmtlib import (
    BasebandFormat,
    BoxcarConfig,
    CohFDMTBoxcar,
    CohFDMTBoxcarConfig,
    CohFDMTConfig,
    CohFDMTPlan,
)

K_DISP = 1.0 / 2.41e-4  # dmt's dispersion constant (kDispConst)
KEY = ["dm_idx", "peak_sample", "filter_idx"]


def search_config(**kw: object) -> CohFDMTBoxcarConfig:
    """16 x 1 MHz at 392-408 MHz, DM 10-11, 2^17-sample blocks, widths to 64."""
    cfdmt = CohFDMTConfig(
        400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 17, **kw
    )
    return CohFDMTBoxcarConfig(cfdmt, BoxcarConfig(64, detect_thresh=7.0))


def stream(plan: CohFDMTPlan, total: int, js: list[int], ks: list[int]) -> np.ndarray:
    """Raw voltages with impulses at stream output samples js of coarse trials ks."""
    pulses = []
    for j, k in zip(js, ks, strict=True):
        dm = float(plan.dm_grid_coh[k])
        t_ref = plan.output_time_offset + j * plan.tsamp
        pulses.append((dm, t_ref - K_DISP * dm / plan.f_ref**2, 1.0e4, 0.0))
    return dmtlib.simulate_baseband(
        plan.f_center, plan.bw_sub, plan.nsub, total, pulses, 16.0, 21, 1
    )


def block(search: CohFDMTBoxcar, v: np.ndarray, b: int) -> np.ndarray:
    return dmtlib.pack_baseband(
        v, search.plan.format, 1.0, 0, 0, b * search.stride_nsamps, search.block_nsamps
    )


def three_blocks(search: CohFDMTBoxcar) -> tuple[np.ndarray, list[int], list[int]]:
    """A stream of three blocks, one pulse in each block's core."""
    plan = search.plan
    lead = search.lead_in_nsamps
    core = plan.output_nsamps - lead
    js = [lead + core // 2, core + lead + 100, 2 * core + lead]
    ks = [1, 2, 3]
    total = search.block_nsamps + 2 * search.stride_nsamps
    return stream(plan, total, js, ks), js, ks


def sorted_cands(c: np.ndarray) -> np.ndarray:
    return np.sort(c, order=KEY)


def brightest_near(c: np.ndarray, j: int) -> np.ndarray:
    near = c[np.abs(c["peak_sample"].astype(np.int64) - j) < 64]
    assert near.size > 0
    return near[np.argmax(near["snr"])]


def _stream(backend: str) -> None:
    search = CohFDMTBoxcar(search_config(), backend=backend)
    plan = search.plan
    lead = search.lead_in_nsamps
    assert lead == 63
    assert plan.lead_in_nsamps == lead
    assert plan.channel_frequencies.shape == (plan.nchans,)
    core = plan.output_nsamps - lead
    assert core == search.stride_nsamps // plan.n_p
    v, js, ks = three_blocks(search)
    results = []
    nxt = 0
    for b in range(3):
        res = search.execute(block(search, v, b))
        assert not res.overflowed
        assert res.input_sample_begin == nxt
        nxt = res.input_sample_begin + res.input_nsamps
        assert search.searched_nsamps == nxt
        c = res.candidates
        assert np.all(c["peak_sample"] >= res.input_sample_begin)
        assert np.all(c["peak_sample"] < nxt)
        np.testing.assert_array_equal(c["dm"], plan.dm_grid_final[c["dm_idx"]])
        results.append(res)
    assert nxt == 3 * core + lead
    # The results own their candidates: block 0's are unchanged by later calls.
    first = results[0].candidates.copy()
    search.execute(block(search, v, 0))
    np.testing.assert_array_equal(results[0].candidates, first)
    # Each pulse: the brightest candidate near it is at its time and DM, and
    # only one block holds that (row, time, width).
    every = np.concatenate([r.candidates for r in results])
    fine = 4 * abs(plan.get_dm(0, 1) - plan.get_dm(0, 0))
    for j, k in zip(js, ks, strict=True):
        best = brightest_near(every, j)
        assert best["snr"] > 20
        assert abs(float(best["dm"]) - float(plan.dm_grid_coh[k])) <= fine
        assert abs(int(best["peak_sample"]) - j) <= 4
        same = np.ones(every.size, dtype=bool)
        for f in KEY:
            same &= every[f] == best[f]
        assert same.sum() == 1
    search.reset_history()
    assert search.searched_nsamps == 0
    again = search.execute(block(search, v, 0))
    np.testing.assert_array_equal(
        sorted_cands(again.candidates), sorted_cands(results[0].candidates)
    )


def test_stream_cpu() -> None:
    _stream("cpu")


def test_stream_gpu(gpu_backend: str) -> None:
    _stream(gpu_backend)


def test_gpu_finds_what_the_cpu_finds(gpu_backend: str) -> None:
    cpu = CohFDMTBoxcar(search_config())
    gpu = CohFDMTBoxcar(search_config(), backend=gpu_backend)
    v, js, _ = three_blocks(cpu)
    for b in range(3):
        raw = block(cpu, v, b)
        a = cpu.execute(raw)
        g = gpu.execute(raw)
        assert (a.input_sample_begin, a.input_nsamps) == (
            g.input_sample_begin,
            g.input_nsamps,
        )
        ca = brightest_near(a.candidates, js[b])
        cg = brightest_near(g.candidates, js[b])
        assert [ca[k] for k in KEY] == [cg[k] for k in KEY]
        assert cg["snr"] == pytest.approx(ca["snr"], rel=1e-3)


def _masks(backend: str) -> None:
    cfg = search_config()
    nchans = CohFDMTPlan(cfg.cfdmt).nchans
    kill = np.ones(nchans, dtype=np.uint8)
    kill[-nchans // 4 :] = 0
    plain = CohFDMTBoxcar(cfg, backend=backend)
    ctor = CohFDMTBoxcar(cfg, backend=backend, kill_mask=kill)
    v, _, _ = three_blocks(plain)
    raw = block(plain, v, 0)
    want = ctor.execute(raw)
    got = plain.execute(raw, mask=kill.astype(bool))
    assert want.candidates.size > 0
    np.testing.assert_array_equal(
        sorted_cands(got.candidates), sorted_cands(want.candidates)
    )
    st = plain.block_stats()
    np.testing.assert_array_equal(st["live"], kill)
    assert st["nlive"] == nchans - nchans // 4
    # A notch keeps the channel live.
    plain.reset_history()
    f0 = plain.plan.f_min + 0.3
    plain.execute(raw, notch=[(f0, f0 + 0.01)])
    assert plain.block_stats()["nlive"] == nchans
    plain.reset_history()
    with pytest.raises(ValueError, match="mask"):
        plain.execute(raw, mask=np.ones(nchans - 1, dtype=np.uint8))
    with pytest.raises(TypeError, match="CohFDMTBoxcar.execute: notch"):
        plain.execute(raw, notch=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="kill_mask"):
        CohFDMTBoxcar(cfg, backend=backend, kill_mask=kill[:-1])


def test_masks_cpu() -> None:
    _masks("cpu")


def test_masks_gpu(gpu_backend: str) -> None:
    _masks(gpu_backend)


def _tail(backend: str) -> None:
    search = CohFDMTBoxcar(search_config(), backend=backend)
    v, js, _ = three_blocks(search)
    raw = block(search, v, 0)
    # Block 0 keeps its lead-in; without skew each n_p missing raw samples
    # lose one output.
    n_valid = search.block_nsamps - 1000
    lost = -(-1000 // search.plan.n_p)
    res = search.execute_tail(raw, n_valid)
    assert res.input_sample_begin == 0
    assert res.input_nsamps == search.plan.output_nsamps - lost
    assert np.all(res.candidates["peak_sample"] < res.input_nsamps)
    brightest_near(res.candidates, js[0])
    # The stream has ended.
    with pytest.raises(RuntimeError, match="reset_history"):
        search.execute(raw)
    with pytest.raises(RuntimeError, match="reset_history"):
        search.execute_tail(raw, n_valid)
    search.reset_history()
    with pytest.raises(ValueError, match="n_valid"):
        search.execute_tail(raw, 0)
    assert search.execute(raw).input_sample_begin == 0


def test_tail_cpu() -> None:
    _tail("cpu")


def test_tail_gpu(gpu_backend: str) -> None:
    _tail(gpu_backend)


def test_complex64_equals_bytes() -> None:
    cfg8 = search_config()
    cfg32 = search_config(format=BasebandFormat(nbits=32))
    s8 = CohFDMTBoxcar(cfg8)
    s32 = CohFDMTBoxcar(cfg32)
    v, js, _ = three_blocks(s8)
    codes = block(s8, v, 0)
    samples = codes.view(np.int8).astype(np.float32).view(np.complex64)
    assert samples.size * 8 == s32.input_size()
    a = s8.execute(codes).candidates
    b = s32.execute(samples).candidates
    ca, cb = brightest_near(a, js[0]), brightest_near(b, js[0])
    assert [ca[k] for k in KEY] == [cb[k] for k in KEY]
    assert cb["snr"] == pytest.approx(ca["snr"], rel=1e-4)


def _memory(backend: str) -> None:
    cfg = search_config()
    planned = CohFDMTBoxcar.estimate_plan(cfg, backend=backend)
    est = CohFDMTBoxcar.estimate_memory(cfg, backend=backend)
    search = CohFDMTBoxcar(cfg, backend=backend)
    got = search.memory_usage
    assert planned.plan.block_nsamps == search.plan.block_nsamps
    assert planned.plan.stride_nsamps == search.plan.stride_nsamps
    assert planned.plan.lead_in_nsamps == search.plan.lead_in_nsamps
    assert planned.plan.useful_fraction == pytest.approx(search.plan.useful_fraction)
    assert planned.memory.budgeted == est.budgeted == got.budgeted
    assert "CohFDMTBoxcarPlan" in repr(planned)
    assert est.total == got.total > 0
    assert est.budgeted == got.budgeted == est.total - est.host
    assert est.transform == got.transform
    assert est.search.total == got.search.total
    assert (est.tables, est.candidates, est.host) == (
        got.tables,
        got.candidates,
        got.host,
    )
    assert est.total == (
        est.transform["total"] + est.search.total + est.tables + est.candidates
    )
    assert (est.host == 0) == (backend == "cpu")
    cfg.cfdmt.max_memory_bytes = est.budgeted
    CohFDMTBoxcar(cfg, backend=backend)
    cfg.cfdmt.max_memory_bytes = est.budgeted - 1
    with pytest.raises(dmtlib.MemoryBudgetError, match="max_memory_bytes") as exc_info:
        CohFDMTBoxcar(cfg, backend=backend)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.required_bytes == est.budgeted
    assert exc_info.value.budget_bytes == est.budgeted - 1
    with pytest.raises(dmtlib.MemoryBudgetError):
        CohFDMTBoxcar.estimate_memory(cfg, backend=backend)
    with pytest.raises(dmtlib.MemoryBudgetError):
        CohFDMTBoxcar.estimate_plan(cfg, backend=backend)

    # useful_fraction checks the block excluding lead-in FFT blocks.
    auto_cfg = search_config()
    auto_cfg.cfdmt.block_nsamps = 0
    auto_cfg.cfdmt.min_useful_fraction = 0.9
    auto_planned = CohFDMTBoxcar.estimate_plan(auto_cfg, backend=backend)
    assert auto_planned.plan.useful_fraction >= 0.9
    plain = CohFDMTPlan(auto_cfg.cfdmt)
    assert plain.useful_fraction == pytest.approx(
        plain.stride_nsamps / plain.block_nsamps
    )


def test_memory_cpu() -> None:
    _memory("cpu")


def test_memory_gpu(gpu_backend: str) -> None:
    _memory(gpu_backend)


def test_properties_and_refusals() -> None:
    cfg = search_config()
    search = CohFDMTBoxcar(cfg, 1)
    assert search.backend == "cpu"
    assert search.device == -1
    assert search.nthreads == 1
    assert search.candidate_frontier == 0
    assert search.config.boxcar.max_boxcar == 64
    assert search.block_nsamps == search.plan.block_nsamps
    assert len(search.search_plans) == 1
    assert repr(search) == search.summary()
    raw = np.zeros(search.input_size(), dtype=np.uint8)
    with pytest.raises(TypeError, match="stream"):
        search.execute(raw, stream=0)
    with pytest.raises(ValueError, match="normalize"):
        CohFDMTBoxcar(search_config(normalize=False))


def test_row_owned_follows_the_ownership_rule() -> None:
    plan = CohFDMTPlan(search_config().cfdmt)
    owned = plan.row_owned
    assert owned.dtype == np.uint8
    assert owned.shape == (plan.ndm,)
    grid = plan.dm_grid_final.reshape(plan.ndm_coh, plan.ndm_fine)
    fine = float(np.abs(np.diff(grid, axis=1)).max())
    half = plan.dm_step_coh / 2
    for k in range(plan.ndm_coh):
        d = grid[k] - plan.dm_grid_coh[k]
        own = owned[k * plan.ndm_fine : (k + 1) * plan.ndm_fine].astype(bool)
        # Owned rows are within the trial's cell (up to a fine step at the
        # seams); rows well inside it are owned, rows well outside are not.
        assert np.all(np.abs(d[own]) <= half + fine)
        inside = (np.abs(d) < half - fine) & (grid[k] >= plan.config.dm_min)
        assert np.all(own[inside & (grid[k] <= plan.config.dm_max)])
        assert not np.any(own[np.abs(d) > half + fine])
    # Each DM in [dm_min, dm_max] has one owner: the owned DMs, sorted, are
    # distinct and cover the range (neighbouring trials' fine grids are not
    # aligned, so the step at a seam is under two fine steps).
    dms = np.sort(plan.dm_grid_final[owned.astype(bool)].astype(np.float64))
    assert np.all(np.diff(dms) > 0)
    assert np.diff(dms).max() < 2 * fine
    assert dms[0] == pytest.approx(plan.config.dm_min, abs=fine)
    assert dms[-1] == pytest.approx(plan.config.dm_max, abs=fine)


def _max_candidates_per_plane(backend: str) -> None:
    base = search_config()
    base.boxcar.detect_thresh = 5.0
    base.boxcar.peak_mode = dmtlib.PeakFindingMode.ALL_ABOVE_THRESHOLD
    base.boxcar.max_cands_per_dm = 1024
    ref = CohFDMTBoxcar(base, backend=backend)
    v, _, _ = three_blocks(ref)
    raw = block(ref, v, 0)
    full = ref.execute(raw)
    assert not full.overflowed
    assert full.candidates.size > 40
    cap = 10
    for policy in (
        dmtlib.OverflowPolicy.DROP_NEW,
        dmtlib.OverflowPolicy.KEEP_BRIGHTEST,
    ):
        cfg = search_config()
        cfg.boxcar.detect_thresh = 5.0
        cfg.boxcar.peak_mode = dmtlib.PeakFindingMode.ALL_ABOVE_THRESHOLD
        cfg.boxcar.max_cands_per_dm = 1024
        cfg.boxcar.max_candidates = full.candidates.size * 2
        cfg.boxcar.max_candidates_per_plane = cap
        cfg.boxcar.overflow_policy = policy
        s = CohFDMTBoxcar(cfg, backend=backend)
        res = s.execute(raw)
        assert res.overflowed
        assert res.candidates.size == cap
        assert res.emitted_count == cap
        assert len(res.plane_counts) == 1
        assert int(res.plane_counts[0]["emitted_count"]) == cap
        assert res.total_detected == full.total_detected
        if policy == dmtlib.OverflowPolicy.KEEP_BRIGHTEST:
            order = np.argsort(-full.candidates["snr"], kind="mergesort")[:cap]
            np.testing.assert_array_equal(
                sorted_cands(res.candidates),
                sorted_cands(full.candidates[order]),
            )


def test_max_candidates_per_plane_cpu() -> None:
    _max_candidates_per_plane("cpu")


def test_max_candidates_per_plane_gpu(gpu_backend: str) -> None:
    _max_candidates_per_plane(gpu_backend)


def _auto_block_budget(backend: str) -> None:
    cfdmt = CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
    cfg = CohFDMTBoxcarConfig(cfdmt, BoxcarConfig(64, detect_thresh=7.0))
    full_est = CohFDMTBoxcar.estimate_memory(cfg, backend=backend)
    full = CohFDMTBoxcar(cfg, backend=backend)
    # Budget tighter than the default auto block shrinks the block to fit.
    tight_cfdmt = CohFDMTConfig(
        400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, max_memory_bytes=full_est.budgeted - 1
    )
    tight = CohFDMTBoxcarConfig(tight_cfdmt, BoxcarConfig(64, detect_thresh=7.0))
    est = CohFDMTBoxcar.estimate_memory(tight, backend=backend)
    shrunk = CohFDMTBoxcar(tight, backend=backend)
    assert shrunk.memory_usage.budgeted == est.budgeted <= tight_cfdmt.max_memory_bytes
    assert shrunk.block_nsamps < full.block_nsamps
    # A floor whose shortest block needs more than the budget raises ValueError.
    floor_cfdmt = CohFDMTConfig(
        400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, min_useful_fraction=0.9
    )
    floor_cfg = CohFDMTBoxcarConfig(floor_cfdmt, BoxcarConfig(64, detect_thresh=7.0))
    floor_est = CohFDMTBoxcar.estimate_memory(floor_cfg, backend=backend)
    floor_cfg.cfdmt.max_memory_bytes = floor_est.budgeted - 1
    with pytest.raises(ValueError, match="min_useful_fraction"):
        CohFDMTBoxcar(floor_cfg, backend=backend)
    with pytest.raises(ValueError, match="min_useful_fraction"):
        CohFDMTBoxcar.estimate_memory(floor_cfg, backend=backend)


def test_auto_block_budget_cpu() -> None:
    _auto_block_budget("cpu")


def test_auto_block_budget_gpu(gpu_backend: str) -> None:
    _auto_block_budget(gpu_backend)


def test_gpu_host_staging_lazy_allocation(gpu_backend: str) -> None:
    cfg = search_config()
    est = CohFDMTBoxcar.estimate_memory(cfg, backend=gpu_backend)
    assert est.transform["host_staging"] > 0
    search = CohFDMTBoxcar(cfg, backend=gpu_backend)
    before = search.memory_usage
    assert before.transform["host_staging"] == est.transform["host_staging"]
    raw = np.zeros(search.input_size(), dtype=np.uint8)
    search.execute(raw)
    after = search.memory_usage
    assert after.transform["host_staging"] == 0
    assert after.budgeted == before.budgeted + est.transform["host_staging"]


def test_keep_brightest_by_width_step2_cpu() -> None:
    cfdmt = CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 17)
    cfg = CohFDMTBoxcarConfig(
        cfdmt,
        BoxcarConfig(
            max_boxcar=64,
            wtsp=2.0,
            detect_thresh=2.5,
            overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST_BY_WIDTH,
            max_cands_per_dm=8,
            max_candidates=16,
        ),
    )
    search = CohFDMTBoxcar(cfg, backend="cpu")
    v, _, _ = three_blocks(search)
    res = search.execute(block(search, v, 0))
    assert res.overflowed
    assert res.emitted_count == 16
    w = res.candidates["width"].astype(np.uint64)
    assert np.sum(w * w <= 64) == 8
    assert np.sum(w * w > 64) == 8
    assert np.all(res.candidates["flags"] == 0)
