"""FDMTBoxcar ownership, streaming, metadata and binding contracts."""

import numpy as np
import pytest

import dmtlib
from dmtlib import (
    BoxcarConfig,
    BoxcarScreenMode,
    FDMTBoxcar,
    FDMTPlan,
    OverflowPolicy,
    PeakFindingMode,
)

from ._helpers import assert_candidates_match, pack_lsb_first, sorted_candidates


def config(
    mode: PeakFindingMode = PeakFindingMode.CONTIGUOUS_PEAK_PER_WIDTH,
) -> BoxcarConfig:
    return BoxcarConfig(
        max_boxcar=17,
        wtsp=1.5,
        detect_thresh=2,
        max_cands_per_dm=0,
        peak_mode=mode,
    )


@pytest.mark.parametrize("mode", list(PeakFindingMode.__members__.values()))
def test_streamed_matches_monolithic(mode: PeakFindingMode) -> None:
    rng = np.random.default_rng(42)
    samples = 733
    blocks = 3
    data = rng.standard_normal((2, 7, samples * blocks), dtype=np.float32)
    data[:, :3, samples - 5 : samples + 9] += 5
    grid = [-73, -12, 0, 4, 97]
    small = FDMTPlan(700, 1200, 7, samples, 0.001, dt_grid=grid, subband_depth=2)
    large = FDMTPlan(
        700, 1200, 7, samples * blocks, 0.001, dt_grid=grid, subband_depth=2
    )
    streamed = FDMTBoxcar(small, config(mode), nthreads=1, nbeams=2, chunk_nsamps=64)
    whole = FDMTBoxcar(large, config(mode), nbeams=2)
    parts = []
    for k in range(blocks):
        result = streamed.execute(data[:, :, k * samples : (k + 1) * samples].copy())
        assert result.input_sample_begin == k * samples
        assert result.input_nsamps == samples
        assert not result.overflowed
        assert result.emitted_count == len(result.candidates)
        parts.append(result.candidates)
    parts.append(streamed.flush().candidates)
    actual = sorted_candidates(parts)
    expected = sorted_candidates(
        [whole.execute(data).candidates, whole.flush().candidates]
    )
    assert len(actual) > 0
    assert_candidates_match(actual, expected, 2e-5)
    saved = actual.copy()
    streamed.reset_history()
    streamed.execute(data[:, :, :samples].copy())
    np.testing.assert_array_equal(actual, saved)
    assert streamed.flush().input_nsamps == 0
    assert streamed.flush().emitted_count == 0
    assert streamed.backend == "cpu"
    assert streamed.nbeams == 2
    assert streamed.chunk_nsamps == 64
    assert streamed.memory_usage.total > 0
    assert "no root" in streamed.summary()
    # Depth 2 over 7 channels: 4 quarters + 3 staggered, 2 halves + 1, root.
    plans = streamed.search_plans
    assert len(plans) == 11
    assert [p.staggered for p in plans].count(True) == 4
    assert np.any((actual["flags"] & dmtlib.CANDIDATE_FLAG_STAGGERED) != 0)


def test_validation_and_owned_results() -> None:
    plan = FDMTPlan(700, 1200, 4, 32, 0.001, 10, subband_depth=1)
    cfg = config(PeakFindingMode.ALL_ABOVE_THRESHOLD)
    cfg.max_candidates = 2
    cfg.max_cands_per_dm = 3
    search = FDMTBoxcar(plan, cfg)
    data = np.full((4, 32), 10, dtype=np.float32)
    result = search.execute(data)
    saved = result.candidates.copy()
    assert result.overflowed
    assert result.emitted_count == 2
    assert (
        result.total_detected
        == result.emitted_count + result.dropped_global + result.dropped_per_dm
    )
    assert result.candidates.dtype["peak_sample"] == np.dtype("uint64")
    search.reset_history()
    search.execute(np.zeros_like(data))
    np.testing.assert_array_equal(result.candidates, saved)
    with pytest.raises(TypeError, match="float32"):
        search.execute(data.astype(np.float64))
    for invalid in [
        data[:, ::-1],
        data.reshape(128),
        data[:, :-1],
    ]:
        with pytest.raises(ValueError):
            search.execute(invalid)
    with pytest.raises(ValueError):
        FDMTBoxcar(plan, cfg, nbeams=0)
    cfg.noise_sigma = np.nan
    with pytest.raises(ValueError):
        FDMTBoxcar(plan, cfg)


@pytest.mark.parametrize("mode", list(PeakFindingMode.__members__.values()))
def test_gpu_matches_cpu(gpu_backend: str, mode: PeakFindingMode) -> None:
    rng = np.random.default_rng(81)
    plan = FDMTPlan(
        700, 1200, 7, 733, 0.001, dt_grid=[-73, -12, 0, 4, 97], subband_depth=2
    )
    cpu = FDMTBoxcar(plan, config(mode), chunk_nsamps=64)
    gpu = FDMTBoxcar(plan, config(mode), chunk_nsamps=64, backend=gpu_backend)
    wanted = []
    actual = []
    for _ in range(3):
        data = np.round(rng.standard_normal((7, 733), dtype=np.float32) * 16) / 16
        data[:3, 320:340] += 4
        wanted.append(cpu.execute(data).candidates)
        actual.append(gpu.execute(data).candidates)
    wanted.append(cpu.flush().candidates)
    actual.append(gpu.flush().candidates)
    expected = sorted_candidates(wanted)
    result = sorted_candidates(actual)
    assert_candidates_match(result, expected, 2e-5)


def test_packed_streaming_and_centered_reference() -> None:
    # 4 bits and an odd length: a row has ceil(nsamps * nbits / 8) bytes.
    rng = np.random.default_rng(13)
    bits = 4
    samples = 139
    blocks = 4
    maximum = (1 << bits) - 1
    codes = rng.integers(0, maximum + 1, (2, 7, blocks * samples), dtype=np.uint32)
    mean = maximum / 2
    cfg = config()
    cfg.input_nbits = bits
    cfg.input_mean = mean
    cfg.noise_sigma = np.sqrt(maximum * (maximum + 2) / 12)
    cfg.detect_thresh = 2.713
    grid = [-73, -12, 0, 4, 97]
    plan = FDMTPlan(700, 1200, 7, samples, 0.001, dt_grid=grid, subband_depth=2)
    packed = FDMTBoxcar(plan, cfg, nbeams=2, nthreads=1, chunk_nsamps=64)
    cfg.input_nbits = 32
    cfg.input_mean = 0
    floating = FDMTBoxcar(plan, cfg, nbeams=2)
    actual, expected = [], []
    for k in range(blocks):
        block = codes[:, :, k * samples : (k + 1) * samples]
        actual.append(packed.execute(pack_lsb_first(block, bits)).candidates)
        expected.append(
            floating.execute((block.astype(np.float32) - mean).copy()).candidates
        )
    actual.append(packed.flush().candidates)
    expected.append(floating.flush().candidates)
    a, b = sorted_candidates(actual), sorted_candidates(expected)
    assert len(a) > 0
    assert_candidates_match(a, b, 2e-5)
    with pytest.raises(TypeError):
        packed.execute(np.zeros((2, 7, samples), np.float32))
    with pytest.raises(ValueError):
        packed.execute(pack_lsb_first(codes[:, :, :samples], bits)[:, :, :-1].copy())
    assert len(packed.search_plans[-1].integer_thresh_lut) > 0


def test_constructor_calibrates_unsigned_codes() -> None:
    plan = FDMTPlan(700, 1200, 4, 64, 0.001, dt_grid=[0, 1])
    cfg = BoxcarConfig(
        8,
        detect_thresh=2,
        noise_sigma=2,
        input_nbits=8,
        input_mean=127,
        peak_mode=PeakFindingMode.ALL_ABOVE_THRESHOLD,
        max_cands_per_dm=0,
    )
    search = FDMTBoxcar(plan, cfg)
    result = search.execute(np.full((4, 64), 129, dtype=np.uint8))
    candidates = result.candidates
    width4 = candidates[(candidates["dm_idx"] == 0) & (candidates["width"] == 4)]
    assert len(width4) == 61
    np.testing.assert_allclose(width4["snr"], 4, rtol=1e-6)


def run(search: FDMTBoxcar, blocks: list[np.ndarray]) -> np.ndarray:
    parts = [search.execute(block).candidates for block in blocks]
    parts.append(search.flush().candidates)
    return sorted_candidates(parts)


def test_kill_mask_zeroes_channels_and_masks_the_noise() -> None:
    rng = np.random.default_rng(5)
    samples = 256
    plan = FDMTPlan(700, 1200, 8, samples, 0.001, dt_grid=[0, 5, 17], subband_depth=1)
    kill = [1, 0, 1, 1, 0, 0, 0, 0]
    keep = np.array(kill, dtype=bool)
    clean = [
        np.round(rng.standard_normal((8, samples), dtype=np.float32) * 16) / 16
        for _ in range(3)
    ]
    for block in clean:
        block[~keep] = 0
    dirty = [block.copy() for block in clean]
    for block in dirty:
        block[~keep] = 30
    masked = FDMTBoxcar(plan, config(), kill_mask=kill)
    as_array = FDMTBoxcar(plan, config(), kill_mask=keep)
    got = run(masked, dirty)
    assert len(got) > 0
    # Killed channels are never seen: zeroing them gives the same search.
    assert_candidates_match(got, run(as_array, clean))
    # Rows of the killed upper half have no noise and never detect.
    assert np.all(got["chan_begin"] < 4)
    # The full band's noise model is the plan's, with the same mask.
    p = masked.search_plans[-1]
    var = plan.get_subband_variance_grid(
        p.level, p.subband_idx, p.widths[0], kill_mask=kill
    )
    inv = np.asarray(p.inv_sigma_lut).reshape(-1, len(p.widths))[:, 0]
    np.testing.assert_allclose(1 / inv**2, var, rtol=1e-5)
    assert masked.memory_usage.staging == 8
    with pytest.raises(ValueError, match="kill mask"):
        FDMTBoxcar(plan, config(), kill_mask=[1] * 7)
    with pytest.raises(TypeError, match="bool or integer"):
        FDMTBoxcar(plan, config(), kill_mask=np.ones(8, dtype=np.float32))


@pytest.mark.parametrize("bits", [8, 32])
def test_kill_mask_gpu_matches_cpu(gpu_backend: str, bits: int) -> None:
    rng = np.random.default_rng(9)
    samples = 733
    plan = FDMTPlan(
        700, 1200, 7, samples, 0.001, dt_grid=[-73, -12, 0, 4, 97], subband_depth=2
    )
    kill = np.array([0, 1, 1, 0, 1, 1, 1], dtype=np.uint8)
    cfg = config()
    blocks = []
    if bits == 8:
        cfg.input_nbits = 8
        cfg.input_mean = 127.5
        cfg.noise_sigma = np.sqrt(255 * 257 / 12)
        for _ in range(3):
            codes = rng.integers(0, 256, (7, samples), dtype=np.uint8)
            codes[kill == 0] = 255
            blocks.append(codes)
    else:
        for _ in range(3):
            data = np.round(rng.standard_normal((7, samples), dtype=np.float32) * 16)
            data /= 16
            data[kill == 0] = 30
            data[1:3, 320:340] += 4
            blocks.append(data)
    cpu = run(FDMTBoxcar(plan, cfg, chunk_nsamps=64, kill_mask=kill), blocks)
    gpu = run(
        FDMTBoxcar(plan, cfg, chunk_nsamps=64, kill_mask=kill, backend=gpu_backend),
        blocks,
    )
    assert len(cpu) > 0
    if bits == 8:
        assert_candidates_match(gpu, cpu)
        return
    assert_candidates_match(gpu, cpu, 2e-5)


def test_drain_contract_on_the_gpu(gpu_backend: str) -> None:
    # The GPU searches this plan on its direct path (search_latency 0; its
    # windowed top, which lags, is covered by the C++ [skew] tests): drain()
    # ends the stream with the CPU tree path's candidates, bit for bit on
    # packed input, and the stream then refuses blocks.
    rng = np.random.default_rng(6)
    nchans, nsamps = 1152, 4096
    plan = FDMTPlan(1100.0, 1714.0, nchans, nsamps, 455.6e-6, 2700, subband_depth=1)
    codes = rng.integers(0, 216, (nchans, 2 * nsamps), dtype=np.uint8)
    codes[600:1100, -12:-6] += 40
    blocks = [
        np.ascontiguousarray(codes[:, k * nsamps : (k + 1) * nsamps]) for k in range(2)
    ]
    cfg = BoxcarConfig(
        17,
        wtsp=1.5,
        detect_thresh=5.5,
        noise_sigma=float(np.sqrt((216**2 - 1) / 12)),
        input_nbits=8,
        input_mean=107.5,
    )
    gpu = FDMTBoxcar(plan, cfg, backend=gpu_backend)
    parts = [gpu.execute(block).candidates for block in blocks]
    parts.append(gpu.drain().candidates)
    assert gpu.searched_nsamps == 2 * nsamps
    with pytest.raises(RuntimeError, match="drained"):
        gpu.execute(blocks[0])
    gpu.reset_history()
    assert gpu.searched_nsamps == 0
    tree = FDMTBoxcar(plan, cfg, nthreads=1, chunk_nsamps=nsamps)
    assert tree.search_latency == 0
    expected = run(tree, blocks)
    assert len(expected) > 0
    assert_candidates_match(sorted_candidates(parts), expected)


def masked_stream(search: FDMTBoxcar, blocks: list, masks: list) -> np.ndarray:
    parts = [
        search.execute(block, kill_mask=mask).candidates
        for block, mask in zip(blocks, masks, strict=True)
    ]
    parts.append(search.flush().candidates)
    return sorted_candidates(parts)


def mask_blocks(seed: int = 5) -> tuple[FDMTPlan, list, list]:
    # 16 channels, 300 samples per block: room for the largest support plus
    # max_boxcar - 1 (a per-call mask requires it).
    rng = np.random.default_rng(seed)
    plan = FDMTPlan(700, 1200, 16, 300, 0.001, dt_grid=[0, 4, 20, 60], subband_depth=1)
    blocks = []
    for _ in range(4):
        data = np.round(rng.standard_normal((16, 300), dtype=np.float32) * 16) / 16
        data[:, 290:] += 2
        blocks.append(data)
    masks = [
        (rng.random(16) > 0.3).astype(np.uint8),
        (rng.random(16) > 0.5).astype(bool),
        None,
        np.ones(16, dtype=np.uint8),
    ]
    return plan, blocks, masks


def packed_codes(blocks: list) -> list:
    """8-bit codes round(128 + 10 x) of float blocks."""
    return [np.clip(np.round(128 + 10 * b), 0, 255).astype(np.uint8) for b in blocks]


def packed_config(screen: BoxcarScreenMode = BoxcarScreenMode.PREFIX) -> BoxcarConfig:
    # 2.75 is exact in binary: float and integer cutoffs agree at the edge.
    cfg = config()
    cfg.detect_thresh = 2.75
    cfg.noise_sigma = 10.0
    cfg.input_nbits = 8
    cfg.input_mean = 128.0
    cfg.screen_mode = screen
    return cfg


def test_per_call_kill_mask() -> None:
    plan, blocks, masks = mask_blocks()
    cfg = config()
    cfg.skip_cold_prefix = False
    # uint8 and bool masks; an all-ones or omitted mask is the old call.
    plain = masked_stream(FDMTBoxcar(plan, cfg), blocks, [None] * 4)
    ones = masked_stream(FDMTBoxcar(plan, cfg), blocks, [np.ones(16, dtype=bool)] * 4)
    np.testing.assert_array_equal(ones, plain)
    # A constant per-call mask is the constructor mask, bit for bit.
    fixed = masks[0]
    by_call = masked_stream(FDMTBoxcar(plan, cfg), blocks, [fixed] * 4)
    by_ctor = masked_stream(FDMTBoxcar(plan, cfg, kill_mask=fixed), blocks, [None] * 4)
    np.testing.assert_array_equal(by_call, by_ctor)
    # Changing masks: the constructor mask ANDs in; nonzero means active.
    changing = masked_stream(FDMTBoxcar(plan, cfg), blocks, masks)
    assert not np.array_equal(changing, plain)
    scaled = [None if m is None else m.astype(np.uint8) * 7 for m in masks]
    np.testing.assert_array_equal(
        masked_stream(FDMTBoxcar(plan, cfg), blocks, scaled), changing
    )
    ones16 = np.ones(16, dtype=np.uint8)
    np.testing.assert_array_equal(
        masked_stream(FDMTBoxcar(plan, cfg, kill_mask=ones16), blocks, masks),
        changing,
    )


def test_per_call_kill_mask_validation() -> None:
    plan, blocks, _ = mask_blocks()
    search = FDMTBoxcar(plan, config())
    reference = FDMTBoxcar(plan, config())
    with pytest.raises(ValueError, match="kill_mask"):
        search.execute(blocks[0], kill_mask=np.ones(15, dtype=np.uint8))
    with pytest.raises(TypeError):
        search.execute(blocks[0], kill_mask=np.ones(16, dtype=np.float32))
    # The rejected calls left the stream untouched.
    for block in blocks:
        np.testing.assert_array_equal(
            search.execute(block).candidates, reference.execute(block).candidates
        )
    # Blocks shorter than the largest support plus max_boxcar - 1 work
    # (windows reaching over several blocks use the history mask).
    short = FDMTPlan(700, 1200, 16, 60, 0.001, dt_grid=[0, 4, 20, 60])
    FDMTBoxcar(short, config()).execute(
        np.zeros((16, 60), dtype=np.float32), kill_mask=np.ones(16, np.uint8)
    )
    # Packed input: killed channels read the code input_mean, which must be
    # a whole number; the rejected call leaves the stream as it was.
    cfg = config()
    cfg.input_nbits = 8
    cfg.input_mean = 127.5
    codes = packed_codes(blocks)
    packed = FDMTBoxcar(plan, cfg)
    packed_ref = FDMTBoxcar(plan, cfg)
    with pytest.raises(ValueError, match="input_mean"):
        packed.execute(codes[0], kill_mask=np.ones(16, np.uint8))
    for block in codes:
        np.testing.assert_array_equal(
            packed.execute(block).candidates, packed_ref.execute(block).candidates
        )


def test_per_call_kill_mask_packed() -> None:
    # Killed channels read the mean code: on codes minus the mean as float32
    # they read zero, so without box smearing the packed search equals the
    # float32 one bit for bit.
    plan, blocks, masks = mask_blocks(7)
    codes = packed_codes(blocks)
    centred = [c.astype(np.float32) - 128 for c in codes]
    cfg = packed_config(BoxcarScreenMode.NONE)
    fl = config()
    fl.detect_thresh = cfg.detect_thresh
    fl.noise_sigma = cfg.noise_sigma
    fl.screen_mode = cfg.screen_mode
    got = masked_stream(FDMTBoxcar(plan, cfg, use_box_smearing=False), codes, masks)
    want = masked_stream(FDMTBoxcar(plan, fl, use_box_smearing=False), centred, masks)
    assert len(want) > 0
    assert_candidates_match(got, want)


def test_per_call_kill_mask_packed_gpu_matches_cpu(gpu_backend: str) -> None:
    plan, blocks, masks = mask_blocks(9)
    codes = packed_codes(blocks)
    for screen in (
        BoxcarScreenMode.PREFIX,
        BoxcarScreenMode.KADANE,
        BoxcarScreenMode.NONE,
    ):
        cfg = packed_config(screen)
        cpu = masked_stream(FDMTBoxcar(plan, cfg), codes, masks)
        gpu = masked_stream(FDMTBoxcar(plan, cfg, backend=gpu_backend), codes, masks)
        assert len(cpu) > 0
        assert_candidates_match(gpu, cpu)


def test_per_call_kill_mask_gpu_matches_cpu(gpu_backend: str) -> None:
    plan, blocks, masks = mask_blocks(9)
    cpu = masked_stream(FDMTBoxcar(plan, config()), blocks, masks)
    gpu = masked_stream(FDMTBoxcar(plan, config(), backend=gpu_backend), blocks, masks)
    assert_candidates_match(gpu, cpu, 2e-5)


def test_boxcar_screen_mode_binding_defaults_and_roundtrip() -> None:
    assert BoxcarConfig().screen_mode == dmtlib.BoxcarScreenMode.AUTO
    assert set(BoxcarScreenMode.__members__) == {
        "PREFIX",
        "KADANE",
        "NONE",
        "AUTO",
    }
    for screen in BoxcarScreenMode.__members__.values():
        cfg = BoxcarConfig(
            32,
            wtsp=1.5,
            use_trapezoid=True,
            overflow_policy=OverflowPolicy.KEEP_BRIGHTEST,
            max_cands_per_dm=16,
            screen_mode=screen,
        )
        assert cfg.screen_mode == screen
        assert cfg.overflow_policy == OverflowPolicy.KEEP_BRIGHTEST
    cfg = BoxcarConfig()
    cfg.screen_mode = BoxcarScreenMode.KADANE
    assert cfg.screen_mode == BoxcarScreenMode.KADANE
    plan = FDMTPlan(700, 1200, 4, 64, 0.001, dt_grid=[0, 2])
    search = FDMTBoxcar(plan, cfg)
    assert search.config.screen_mode == BoxcarScreenMode.KADANE
    assert search.memory_usage.budgeted == search.memory_usage.total
    assert search.memory_usage.host == 0
    assert "screen_mode" in BoxcarConfig.__doc__
    assert "BoxcarScreenMode" in FDMTBoxcar.__doc__


@pytest.mark.parametrize("screen", list(BoxcarScreenMode.__members__.values()))
def test_screen_modes_gpu_matches_cpu(
    gpu_backend: str, screen: BoxcarScreenMode
) -> None:
    rng = np.random.default_rng(88)
    plan = FDMTPlan(
        700, 1200, 7, 733, 0.001, dt_grid=[-73, -12, 0, 4, 97], subband_depth=1
    )
    cfg = config()
    cfg.screen_mode = screen
    cpu = FDMTBoxcar(plan, cfg, chunk_nsamps=64)
    gpu = FDMTBoxcar(plan, cfg, chunk_nsamps=64, backend=gpu_backend)
    wanted, actual = [], []
    for _ in range(2):
        data = np.round(rng.standard_normal((7, 733), dtype=np.float32) * 16) / 16
        data[:4, 320:336] += 4
        wanted.append(cpu.execute(data).candidates)
        actual.append(gpu.execute(data).candidates)
    wanted.append(cpu.drain().candidates)
    actual.append(gpu.drain().candidates)
    expected = sorted_candidates(wanted)
    result = sorted_candidates(actual)
    assert_candidates_match(result, expected, 2e-5)


def test_estimate_memory_matches_instance(backend: str) -> None:
    """FDMTBoxcar.estimate_memory equals the built instance."""
    plan = FDMTPlan(1000.0, 1500.0, 128, 2048, 0.001, 200)
    kill = np.ones(plan.nchans, dtype=bool)
    kill[10:20] = False
    for kwargs in (
        {},
        {"nbeams": 2, "kill_mask": kill},
        {"chunk_nsamps": 256},
    ):
        est = FDMTBoxcar.estimate_memory(plan, config(), backend=backend, **kwargs)
        search = FDMTBoxcar(plan, config(), backend=backend, **kwargs)
        assert est.usage == search.memory_usage
        assert est.chunk_nsamps == search.chunk_nsamps
        assert "FDMTBoxcarMemoryEstimate(" in repr(est)
        u = est.usage
        parts = (u.plan, u.state, u.history, u.peaks, u.workspace, u.candidates)
        assert u.total == sum(parts) + u.staging == u.budgeted + u.host
        assert (u.host == 0) == (backend == "cpu")

    for depth in (0, 1):
        big = FDMTPlan(
            1100.0, 1714.0, 1152, 4096, 455.6e-6, 2700, subband_depth=depth
        )
        least = FDMTBoxcar.estimate_minimum_memory(big, config(), backend=backend)
        budget = least.max_memory_bytes
        assert "max_memory_bytes=" in repr(least)
        est = FDMTBoxcar.estimate_memory(
            big, config(), backend=backend, max_memory_bytes=budget
        )
        search = FDMTBoxcar(big, config(), backend=backend, max_memory_bytes=budget)
        assert least.usage == est.usage == search.memory_usage
        assert est.max_memory_bytes == budget
        assert est.chunk_nsamps == search.chunk_nsamps < big.nsamps
        # Only subband rows lag the input at the smallest budget.
        assert est.search_latency == search.search_latency
        assert (search.search_latency > 0) == (depth == 1)
        assert est.usage.budgeted <= budget
        with pytest.raises(ValueError, match="FDMTBoxcar: this configuration needs"):
            FDMTBoxcar.estimate_memory(
                big, config(), backend=backend, max_memory_bytes=budget - 1
            )

    with pytest.raises(ValueError, match="max_memory_bytes"):
        FDMTBoxcar.estimate_memory(
            plan, config(), backend=backend, max_memory_bytes=1024
        )


def test_declared_per_call_masks(backend: str) -> None:
    """per_call_masks=True: checked and reserved at construction."""
    plan, blocks, masks = mask_blocks()
    lazy_cfg = config()
    cfg = config()
    cfg.per_call_masks = True
    assert BoxcarConfig(17, per_call_masks=True).per_call_masks
    est = FDMTBoxcar.estimate_memory(plan, cfg, backend=backend)
    lazy_est = FDMTBoxcar.estimate_memory(plan, lazy_cfg, backend=backend)
    assert est.usage.total > lazy_est.usage.total
    search = FDMTBoxcar(plan, cfg, backend=backend)
    assert est.usage == search.memory_usage
    assert est.search_latency == search.search_latency
    assert est.selected_path == search.selected_path
    lazy = FDMTBoxcar(plan, lazy_cfg, backend=backend)
    assert_candidates_match(
        masked_stream(search, blocks, masks), masked_stream(lazy, blocks, masks)
    )
    # Masks and host (NumPy) input add nothing.
    after = search.memory_usage
    assert after.total == est.usage.total
    assert after.staging == est.usage.staging
    # Packed input: an integer input_mean (killed channels read that code).
    packed = BoxcarConfig(17, input_nbits=8, input_mean=127.5, per_call_masks=True)
    with pytest.raises(ValueError, match="input_mean"):
        FDMTBoxcar(plan, packed, backend=backend)
    lazy_pk = packed_config()
    lazy_pk.screen_mode = BoxcarScreenMode.AUTO
    decl_pk = packed_config()
    decl_pk.screen_mode = BoxcarScreenMode.AUTO
    decl_pk.per_call_masks = True
    est = FDMTBoxcar.estimate_memory(plan, decl_pk, backend=backend)
    search = FDMTBoxcar(plan, decl_pk, backend=backend)
    assert est.usage == search.memory_usage
    codes = packed_codes(blocks)
    assert_candidates_match(
        masked_stream(search, codes, masks),
        masked_stream(FDMTBoxcar(plan, lazy_pk, backend=backend), codes, masks),
    )
    after = search.memory_usage
    assert after.total == est.usage.total


def test_plane_counts(backend: str) -> None:
    """plane_counts add up; a per-plane share keeps each plane's brightest."""
    rng = np.random.default_rng(3)
    plan = FDMTPlan(
        700, 1200, 16, 512, 0.001, dt_grid=[0, 3, 9, 20, 41], subband_depth=1
    )
    blocks = [rng.standard_normal((16, 512), dtype=np.float32) for _ in range(2)]
    cfg = config()
    nplanes = len(FDMTBoxcar(plan, cfg, backend=backend).search_plans)
    full = FDMTBoxcar(plan, cfg, backend=backend).execute(blocks[0])
    planes = full.plane_counts
    assert planes.shape == (nplanes,)
    for name in ("emitted_count", "total_detected", "dropped_global", "dropped_per_dm"):
        assert int(planes[name].sum()) == getattr(full, name)
    shared = BoxcarConfig(
        17,
        wtsp=1.5,
        detect_thresh=2,
        max_cands_per_dm=1024,
        overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST,
        max_candidates=4 * nplanes,
        max_candidates_per_plane=4,
    )
    assert shared.max_candidates_per_plane == 4
    res = FDMTBoxcar(plan, shared, backend=backend).execute(blocks[0])
    assert np.all(
        res.plane_counts["emitted_count"] == np.minimum(4, planes["total_detected"])
    )
    shared.max_candidates = 4 * nplanes - 1
    with pytest.raises(ValueError, match="max_candidates_per_plane"):
        FDMTBoxcar(plan, shared, backend=backend)


def _check_time_reference(backend: str) -> None:
    # A dispersed pulse: every plane's brightest candidate has peak_sample at
    # the pulse's arrival at that plane's own lower edge f_low_mhz (channel
    # edges, f_min = lower edge of channel 0). With chan_dm (channels
    # coherently dedispersed, each referenced to its centre) the plan's
    # level-0 causal delay (here 23 samples) is already removed on every
    # plane.
    f_min, f_max, nchans, tsamp, nsamps, nblocks = 1200.0, 1600.0, 64, 1e-3, 4096, 4
    dm, t_inf = 1510.0, 2.5 * nsamps * tsamp
    df = (f_max - f_min) / nchans
    grid = np.linspace(1460.0, 1560.0, 201).astype(np.float32)
    for chan_dm in (0.0, 1500.0):
        plan = FDMTPlan(
            f_min,
            f_max,
            nchans,
            nsamps,
            tsamp,
            dm_grid=grid,
            subband_depth=1,
            chan_dm=chan_dm,
        )
        assert (plan.level0_causal_delay > 20) == (chan_dm > 0)
        flat = np.zeros((nchans, nblocks * nsamps), np.float32)
        for c in range(nchans):
            lo, hi = f_min + c * df, f_min + (c + 1) * df
            if chan_dm == 0:
                a = dmtlib.dispersion_delay(dm, hi, np.inf) + t_inf
                b = dmtlib.dispersion_delay(dm, lo, np.inf) + t_inf
            else:
                mid = dmtlib.dispersion_delay(dm, 0.5 * (lo + hi), np.inf) + t_inf
                half = 0.5 * dmtlib.dispersion_delay(dm - chan_dm, lo, hi)
                a, b = mid - half, mid + half
            i, j = int(a / tsamp), int(b / tsamp)
            flat[c, i : j + 1] += 20.0 / (j - i + 1)
        cfg = BoxcarConfig(16, detect_thresh=8.0, max_cands_per_dm=0)
        search = FDMTBoxcar(plan, cfg, backend=backend)
        blocks = [
            np.ascontiguousarray(flat[:, k * nsamps : (k + 1) * nsamps])
            for k in range(nblocks)
        ]
        parts = [search.execute(b).candidates for b in blocks]
        parts.append(search.drain().candidates)
        cands = np.concatenate(parts)
        planes = {(int(c["subband_level"]), int(c["subband_idx"])) for c in cands}
        assert len(planes) == 4  # full band, two halves, the staggered one
        for level, idx in planes:
            sel = cands[
                (cands["subband_level"] == level) & (cands["subband_idx"] == idx)
            ]
            best = sel[np.argmax(sel["snr"])]
            want = (
                dmtlib.dispersion_delay(dm, float(best["f_low_mhz"]), np.inf) + t_inf
            ) / tsamp
            assert abs(int(best["peak_sample"]) - want) <= 2, (chan_dm, level, idx)


def test_time_reference() -> None:
    _check_time_reference("cpu")


def test_time_reference_gpu(gpu_backend: str) -> None:
    _check_time_reference(gpu_backend)


def test_drain_with_short_tail_matches_one_pass() -> None:
    """Whole blocks then drain(tail, n_tail=...) find the single pass's
    candidates, none from the tail's padding."""
    nchans, nsamps, tail, nblocks = 16, 128, 45, 3
    total = nblocks * nsamps + tail
    rng = np.random.default_rng(6)
    values = rng.integers(76, 180, (nchans, total)).astype(np.uint8)
    cfg = BoxcarConfig(
        16,
        wtsp=1.5,
        detect_thresh=2.5,
        max_candidates=1 << 20,
        max_cands_per_dm=0,
        input_nbits=8,
        input_mean=128.0,
        noise_sigma=30.0,
    )

    def plan(n: int) -> FDMTPlan:
        return FDMTPlan(1200.0, 1600.0, nchans, n, 0.001, 40)

    whole = FDMTBoxcar(plan(total), cfg)
    want = np.concatenate([whole.execute(values).candidates, whole.drain().candidates])
    stream = FDMTBoxcar(plan(nsamps), cfg)
    parts = []
    for k in range(nblocks):
        blk = np.ascontiguousarray(values[:, k * nsamps : (k + 1) * nsamps])
        parts.append(stream.execute(blk).candidates)
        if k == 0:
            # Rejected drain(tail, ...) calls leave the open stream usable.
            pos = stream.searched_nsamps
            with pytest.raises(ValueError, match="shape"):
                stream.drain(np.ascontiguousarray(blk[:, :-1]), n_tail=tail)
            with pytest.raises(ValueError, match="n_tail"):
                stream.drain(blk, n_tail=0)
            with pytest.raises(ValueError, match="kill_mask"):
                stream.drain(blk, n_tail=tail, kill_mask=np.ones(nchans - 1, np.uint8))
            assert stream.searched_nsamps == pos
    block = np.full((nchans, nsamps), 255, dtype=np.uint8)
    block[:, :tail] = values[:, nblocks * nsamps :]
    parts.append(stream.drain(block, n_tail=tail).candidates)
    got = np.concatenate(parts)
    assert stream.searched_nsamps == total
    assert len(want) > 20
    assert np.all(got["end_sample"] < total)
    order = ("peak_sample", "dm_idx", "width", "begin_sample")
    np.testing.assert_array_equal(np.sort(got, order=order), np.sort(want, order=order))


def test_candidate_flags_and_constants() -> None:
    """RawCandidate structured dtype exposes flags and CANDIDATE_FLAG_* bits."""
    assert dmtlib.CANDIDATE_FLAG_STAGGERED == 1
    assert dmtlib.CANDIDATE_FLAG_MASK_TRANSITION == 2
    assert dmtlib.CANDIDATE_FLAG_TRAPEZOID == 4
    plan = FDMTPlan(700.0, 1200.0, 8, 256, 0.001, dt_grid=[0, 2, 5])
    cfg = BoxcarConfig(8, detect_thresh=1.5, use_trapezoid=True, max_cands_per_dm=0)
    data = np.random.default_rng(31).standard_normal((8, 256), dtype=np.float32)
    cands = FDMTBoxcar(plan, cfg).execute(data).candidates
    assert "flags" in cands.dtype.names
    assert "staggered" not in cands.dtype.names
    # Widths 1 and 2 have no trapezoid edge.
    wide = cands["width"] >= 3
    assert np.any(wide)
    assert np.any(~wide)
    trapezoid = (cands["flags"] & dmtlib.CANDIDATE_FLAG_TRAPEZOID) != 0
    np.testing.assert_array_equal(trapezoid, wide)


def test_chan_dm_drain_and_flush_after_drain() -> None:
    """chan_dm drain() recovers a pulse inside the final causal lag and guards flush()."""
    nchans, nsamps, nblocks = 32, 512, 8
    total = nblocks * nsamps
    plan = FDMTPlan(
        1000.0,
        1400.0,
        nchans,
        nsamps,
        0.001,
        dm_grid=np.array([1480.0, 1490.0, 1500.0, 1510.0, 1520.0], dtype=np.float32),
        chan_dm=1500.0,
    )
    lag = plan.level0_causal_delay
    assert lag >= 8
    t_pulse = total - lag // 2
    full = np.zeros((nchans, total), dtype=np.float32)
    f_centres = plan.f_min + (np.arange(nchans, dtype=np.float64) + 0.5) * plan.df
    dts = np.rint(
        (1.0 / 2.41e-4)
        * 1500.0
        * (1.0 / plan.f_min**2 - 1.0 / f_centres**2)
        / plan.tsamp
    ).astype(np.int64)
    for c in range(nchans):
        t = int(t_pulse - dts[c])
        if 0 <= t < total - 1:
            full[c, t : t + 2] = 20.0
    blocks = [
        np.ascontiguousarray(full[:, b * nsamps : (b + 1) * nsamps])
        for b in range(nblocks)
    ]
    cfg = BoxcarConfig(max_boxcar=16, wtsp=2.0, detect_thresh=8.0, max_cands_per_dm=0)
    for cls in (FDMTBoxcar, dmtlib.FDMTFFTBoxcar):
        search = cls(plan, cfg)
        parts = [search.execute(blk).candidates for blk in blocks]
        dr = search.drain()
        parts.append(dr.candidates)
        all_cands = np.concatenate(parts)
        assert search.searched_nsamps == total + lag
        assert search.candidate_frontier == total
        best = all_cands[np.argmax(all_cands["snr"])]
        assert best["snr"] > 80.0
        assert t_pulse - 2 <= int(best["peak_sample"]) <= t_pulse + 3
        with pytest.raises(RuntimeError, match="drained"):
            search.flush()
        with pytest.raises(RuntimeError, match="drained"):
            search.execute(blocks[0])
        search.reset_history()
        assert search.searched_nsamps == 0
