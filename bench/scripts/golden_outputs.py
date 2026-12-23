"""Capture and compare dmtlib outputs bit for bit (A/B checks of refactors).

    python bench/scripts/golden_outputs.py capture out.npz [--backend cpu]
    python bench/scripts/golden_outputs.py compare base.npz new.npz [--tol 0]
        [--only PATTERN] [--exclude PATTERN ...]

`capture` runs a fixed set of FDMT, DDMT, SDMT, DDMTFFT, FDMTFFT, CohFDMT,
FDMTBoxcar, FDMTFFTBoxcar and BeamState configurations on one backend (including
the FDMTBoxcar screen modes, keep-brightest, boxes wider than 4096, `chan_dm`
and subband DM grids) and stores every output (FDMTBoxcar candidate streams
field by field, sorted; the CPU skewed-window path through a memory budget).
Two data sets are used: integer-valued inputs, whose sums are exact on every
backend (so a GPU capture must equal the CPU one bit for bit), and
normal-distributed float inputs (bitwise only between builds of the same
backend). `compare` reports each differing key and exits non-zero on any
mismatch beyond `--tol` (absolute), on NaN/dtype/shape mismatches, when key
sets differ, or when zero keys match. Across backends, exclude the keys that
differ by design: `skew/`, `fdmt/float/`, `ddmt/float/`, `sdmt/float/`,
`ddmt_fft/`, `fdmt_fft`, `cfdmt/`, `baseband/`, float-input FDMTBoxcar `snr`
fields, and `boxcar_x/fft_boxcar/`.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import dmtlib

F_MIN, F_MAX, TSAMP = 1100.0, 1500.0, 0.001


def _pack(values: np.ndarray, nbits: int) -> np.ndarray:
    """Packs (rows, nsamps) unsigned samples LSB-first, as the engines read them."""
    rows, nsamps = values.shape
    if nbits >= 8:
        dtype = np.uint8 if nbits == 8 else "<u2"
        return values.astype(dtype).view(np.uint8).reshape(rows, -1)
    per_byte = 8 // nbits
    row_bytes = (nsamps * nbits + 7) // 8
    padded = np.zeros((rows, row_bytes * per_byte), dtype=np.uint32)
    padded[:, :nsamps] = values
    shifts = (np.arange(per_byte, dtype=np.uint32) * nbits)[None, None, :]
    return ((padded.reshape(rows, row_bytes, per_byte) << shifts).sum(axis=2)).astype(
        np.uint8
    )


def _fdmt(out: dict, backend: str, kind: str, data: np.ndarray) -> None:
    nchans, nsamps = data.shape[-2:]
    for mode in ("full", "roll", "valid"):
        for nbeams in (1, 3):
            wf = np.ascontiguousarray(np.broadcast_to(data, (nbeams, nchans, nsamps)))
            for fuse in (0, None):
                key = f"fdmt/{kind}/{mode}/b{nbeams}/f{fuse}"
                f = dmtlib.FDMT(
                    F_MIN,
                    F_MAX,
                    nchans,
                    nsamps,
                    TSAMP,
                    128,
                    mode=mode,
                    nbeams=nbeams,
                    fuse_levels=fuse,
                    backend=backend,
                )
                out[key] = f.execute(wf)
                if mode == "valid":
                    out[key + "/block2"] = f.execute(wf[..., ::-1].copy())
                    out[key + "/history"] = f.save_history()


def _fdmt_packed(out: dict, backend: str, rng: np.random.Generator) -> None:
    nchans, nsamps = 128, 1000
    for nbits in (1, 2, 4, 8, 16):
        values = rng.integers(0, 2**nbits, size=(nchans, nsamps), dtype=np.uint32)
        packed = _pack(values, nbits)
        for int_tree in (False, True):
            f = dmtlib.FDMT(
                F_MIN,
                F_MAX,
                nchans,
                nsamps,
                TSAMP,
                128,
                int_tree=int_tree,
                backend=backend,
            )
            out[f"fdmt/packed{nbits}/i{int(int_tree)}"] = f.execute(packed, nbits=nbits)


def _fdmt_stepper(out: dict, backend: str, data: np.ndarray) -> None:
    nchans, nsamps = data.shape
    f = dmtlib.FDMT(
        F_MIN, F_MAX, nchans, nsamps, TSAMP, 128, int_tree=False, backend=backend
    )
    f.reset(data)
    f.advance(2)
    out["fdmt/stepper/sub0"] = np.array(f.view_subband_data(0))
    out["fdmt/stepper/final"] = f.finalize()


def _ddmt(out: dict, backend: str, kind: str, data: np.ndarray) -> None:
    nchans = data.shape[0]
    for name, cls in (("ddmt", dmtlib.DDMT), ("sdmt", dmtlib.SDMT)):
        d = cls(F_MIN, F_MAX, nchans, TSAMP, 100.0, 1.0, backend=backend)
        out[f"{name}/{kind}/f32"] = d.execute(data)
        out[f"{name}/{kind}/f32/block2"] = d.execute(data[:, ::-1].copy())
        out[f"{name}/{kind}/f32/history"] = d.save_history()


def _ddmt_packed(out: dict, backend: str, rng: np.random.Generator) -> None:
    nchans, nsamps = 128, 3000
    for nbits in (1, 2, 4, 8, 16):
        values = rng.integers(0, 2**nbits, size=(nchans, nsamps), dtype=np.uint32)
        packed = _pack(values, nbits)
        for name, cls in (("ddmt", dmtlib.DDMT), ("sdmt", dmtlib.SDMT)):
            d = cls(
                F_MIN, F_MAX, nchans, TSAMP, 100.0, 1.0, nbits=nbits, backend=backend
            )
            out[f"{name}/packed{nbits}"] = d.execute(packed, nsamps=nsamps)


def _ddmt_fft(
    out: dict, backend: str, data: np.ndarray, rng: np.random.Generator
) -> None:
    nchans, nsamps = data.shape
    # Uniform grid (single NUFFT run) and piecewise grid.
    grid_pw = dmtlib.generate_dm_grid(
        F_MIN,
        F_MAX,
        nchans,
        TSAMP,
        0.0,
        80.0,
        max_snr_loss=0.05,
        pulse_width=TSAMP,
        piecewise=True,
        box_smearing=True,
    )
    for gtag, plan in (
        ("unif", dmtlib.DDMTPlan(F_MIN, F_MAX, nchans, TSAMP, 80.0, 2.0)),
        ("pw", dmtlib.DDMTPlan(F_MIN, F_MAX, nchans, TSAMP, grid_pw)),
    ):
        for method in ("brute", "nufft"):
            eng = dmtlib.DDMTFFT(plan, backend=backend, method=method)
            out[f"ddmt_fft/{gtag}/{method}/b1"] = eng.execute(data)
            out[f"ddmt_fft/{gtag}/{method}/b2"] = eng.execute(data[:, ::-1].copy())
            out[f"ddmt_fft/{gtag}/{method}/history"] = eng.save_history()
    # Packed 8-bit streaming.
    p8 = dmtlib.DDMTPlan(F_MIN, F_MAX, nchans, TSAMP, 80.0, 2.0, nbits=8)
    e8 = dmtlib.DDMTFFT(p8, backend=backend, method="auto")
    vals = rng.integers(0, 256, size=(nchans, nsamps), dtype=np.uint32)
    packed = _pack(vals, 8)
    out["ddmt_fft/packed8/b1"] = e8.execute(packed, nsamps=nsamps)
    out["ddmt_fft/packed8/b2"] = e8.execute(packed[:, ::-1].copy(), nsamps=nsamps)


def _beam_state(out: dict, backend: str, rng: np.random.Generator) -> None:
    nchans, nsamps = 64, 512
    stor = dmtlib.BeamStorage.DEVICE if backend != "cpu" else dmtlib.BeamStorage.HOST
    # DDMT float and 4-bit interleaved BeamStates.
    for tag, nbits in (("f32", 32), ("u4", 4)):
        plan = dmtlib.DDMTPlan(F_MIN, F_MAX, nchans, TSAMP, 40.0, 2.0, nbits=nbits)
        eng = dmtlib.DDMT(plan, backend=backend)
        states = eng.create_beam_states(2, storage=stor)
        for blk in range(2):
            if nbits == 32:
                wf = rng.integers(0, 8, size=(2, nchans, nsamps)).astype(np.float32)
                out[f"beam_state/ddmt/{tag}/b{blk}"] = eng.execute_batch(
                    wf, states=states
                )
            else:
                vals = rng.integers(0, 16, size=(2 * nchans, nsamps), dtype=np.uint32)
                wf = _pack(vals, 4).reshape(2, nchans, -1)
                out[f"beam_state/ddmt/{tag}/b{blk}"] = eng.execute_batch(
                    wf, states=states, nsamps=nsamps
                )
    # FDMTBoxcar float and 4-bit interleaved BeamStates + drain.
    fplan = dmtlib.FDMTPlan(F_MIN, F_MAX, nchans, nsamps, TSAMP, 64, mode="valid")
    for tag, nbits, mean, sigma in (("f32", 32, 0.0, 1.0), ("u4", 4, 7.0, 2.0)):
        cfg = dmtlib.BoxcarConfig(
            max_boxcar=16,
            wtsp=1.5,
            detect_thresh=5.0,
            input_nbits=nbits,
            input_mean=mean,
            noise_sigma=sigma,
        )
        eng = dmtlib.FDMTBoxcar(fplan, cfg, backend=backend)
        states = eng.create_beam_states(2, storage=stor)
        parts, counts = [], []
        for blk in range(2):
            raw = rng.standard_normal((2, nchans, nsamps)).astype(np.float32) * sigma
            raw[:, :, 200:204] += 2.5 * sigma
            if nbits == 32:
                res = eng.execute_batch(raw, states=states)
            else:
                codes = np.clip(np.rint(mean + raw), 0, 15).astype(np.uint32)
                wf = _pack(codes.reshape(2 * nchans, nsamps), 4).reshape(2, nchans, -1)
                res = eng.execute_batch(wf, states=states)
            for r in res:
                parts.append(r.candidates)
                counts.append(
                    (
                        r.emitted_count,
                        r.total_detected,
                        r.dropped_global,
                        r.dropped_per_dm,
                    )
                )
        for st in states:
            r = eng.drain(st)
            parts.append(r.candidates)
            counts.append(
                (
                    r.emitted_count,
                    r.total_detected,
                    r.dropped_global,
                    r.dropped_per_dm,
                )
            )
        _store_candidates(out, f"beam_state/fdmt_boxcar/{tag}", parts, counts)


def _fft(out: dict, backend: str, data: np.ndarray) -> None:
    nchans, nsamps = data.shape
    for mode in ("full", "roll", "valid"):
        for frac, tag in ((True, ""), (False, "_int")):
            f = dmtlib.FDMTFFT(
                F_MIN,
                F_MAX,
                nchans,
                nsamps,
                TSAMP,
                128,
                mode=mode,
                backend=backend,
                fractional_delays=frac,
            )
            out[f"fdmt_fft{tag}/{mode}"] = f.execute(data)
    coh = dmtlib.CohFDMT(
        dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0), backend=backend
    )
    rng = np.random.default_rng(3)
    raw = rng.integers(0, 256, size=coh.input_size(), dtype=np.uint8)
    out["cfdmt/u8"] = coh.execute(raw)
    out["cfdmt/u8/block2"] = coh.execute(raw[::-1].copy())


_CAND_ORDER = (
    "beam_idx",
    "subband_level",
    "subband_idx",
    "dm_idx",
    "filter_idx",
    "begin_sample",
    "end_sample",
    "peak_sample",
)


def _store_candidates(out: dict, key: str, parts: list, counts: list) -> None:
    """Store a candidate stream field by field, in a fixed order.

    The engines' storage order is unspecified (parallel), so the candidates
    are sorted first. Counts are (emitted, detected, dropped global, dropped
    per DM) per call.
    """
    cands = np.sort(np.concatenate(parts), order=list(_CAND_ORDER))
    for name in cands.dtype.names:
        out[f"{key}/{name}"] = np.ascontiguousarray(cands[name])
    out[f"{key}/counts"] = np.asarray(counts, dtype=np.uint64)


def _run_search(search: dmtlib.FDMTBoxcar, blocks: list[np.ndarray], end: str) -> tuple:
    parts, counts = [], []
    for block in [*blocks, None]:
        if block is None:
            result = search.drain() if end == "drain" else search.flush()
        else:
            result = search.execute(block)
        parts.append(result.candidates)
        counts.append(
            (
                result.emitted_count,
                result.total_detected,
                result.dropped_global,
                result.dropped_per_dm,
            )
        )
    return parts, counts


def _fdmt_boxcar(out: dict, backend: str) -> None:
    """FDMTBoxcar candidate streams on integer input (exact sums).

    Several width banks, including two whose geometric widths stop below
    `max_boxcar` (9 at wtsp 2, 17 at wtsp 1.5) and one that ends on it (32),
    subband depths 0 and 2, every peak mode, trapezoids, two beams, float
    input holding integers and packed 8-bit codes, streamed over three
    blocks and ended by flush() or drain().
    """
    rng = np.random.default_rng(2026)
    nchans, nsamps, nblocks = 64, 512, 3
    # Centred integers: mean 0, variance 2 (uniform on -2..2).
    codes = rng.integers(0, 5, size=(2, nchans, nsamps * nblocks)).astype(np.int32)
    codes[:, 10:40, 700:712] += 2  # a broad, undispersed burst
    codes[1, :, 1100:1103] += 1
    ints = (codes - 2).astype(np.float32)
    sigma = float(np.sqrt(2.0))
    modes = {
        "pw": dmtlib.PeakFindingMode.CONTIGUOUS_PEAK_PER_WIDTH,
        "aw": dmtlib.PeakFindingMode.CONTIGUOUS_PEAK_ACROSS_WIDTHS,
        "all": dmtlib.PeakFindingMode.ALL_ABOVE_THRESHOLD,
    }
    cases = [
        # Fields: max_boxcar, wtsp, depth, peak mode, trapezoid, beams, end.
        (9, 2.0, 0, "pw", False, 1, "flush"),
        (17, 1.5, 2, "pw", False, 2, "drain"),
        (17, 1.5, 2, "aw", False, 1, "flush"),
        (32, 2.0, 1, "all", False, 1, "drain"),
        (17, 1.5, 1, "pw", True, 1, "drain"),
    ]
    for max_boxcar, wtsp, depth, mode, trap, nbeams, end in cases:
        plan = dmtlib.FDMTPlan(
            F_MIN, F_MAX, nchans, nsamps, TSAMP, 96, subband_depth=depth
        )
        tag = f"w{max_boxcar}_s{wtsp}/d{depth}/{mode}/t{int(trap)}/b{nbeams}/{end}"
        for kind in ("float", "u8"):
            cfg = dmtlib.BoxcarConfig(
                max_boxcar,
                wtsp=wtsp,
                detect_thresh=4.0,
                noise_sigma=sigma,
                peak_mode=modes[mode],
                max_cands_per_dm=0,
                use_trapezoid=trap,
            )
            if kind == "u8":
                cfg.input_nbits = 8
                cfg.input_mean = 2.0
            search = dmtlib.FDMTBoxcar(
                plan, cfg, nbeams=nbeams, chunk_nsamps=128, backend=backend
            )
            blocks = []
            for k in range(nblocks):
                sl = slice(k * nsamps, (k + 1) * nsamps)
                if kind == "u8":
                    block = codes[:nbeams, :, sl].astype(np.uint8)
                else:
                    block = ints[:nbeams, :, sl]
                blocks.append(np.ascontiguousarray(block))
            parts, counts = _run_search(search, blocks, end)
            _store_candidates(out, f"fdmt_boxcar/{kind}/{tag}", parts, counts)
            out[f"fdmt_boxcar/{kind}/{tag}/widths"] = np.asarray(
                search.search_plans[0].widths, dtype=np.int64
            )
    # Overflow counters: small buffers, first-come order.
    plan = dmtlib.FDMTPlan(F_MIN, F_MAX, nchans, nsamps, TSAMP, 96, subband_depth=1)
    cfg = dmtlib.BoxcarConfig(
        17,
        wtsp=1.5,
        detect_thresh=3.0,
        noise_sigma=sigma,
        peak_mode=modes["all"],
        max_candidates=4096,
        max_cands_per_dm=16,
    )
    search = dmtlib.FDMTBoxcar(plan, cfg, chunk_nsamps=128, backend=backend)
    blocks = [
        np.ascontiguousarray(ints[0, :, k * nsamps : (k + 1) * nsamps])
        for k in range(nblocks)
    ]
    _, counts = _run_search(search, blocks, "flush")
    out["fdmt_boxcar/overflow/counts"] = np.asarray(counts, dtype=np.uint64)


def _boxcar_features(out: dict, backend: str) -> None:  # noqa: PLR0915
    """FDMTBoxcar options added after 0.8.0, on integer input (exact sums).

    Every screen mode on a screened configuration (wtsp 1, blocks of several
    scoring tiles), `kKeepBrightest` under a candidate storm, a box wider than
    4096 samples (the GPU's device-memory ring), `chan_dm` level-0 boxes
    (FDMT output and candidates), subband DM grids, and FDMTFFTBoxcar.
    """
    rng = np.random.default_rng(4242)
    nchans, nsamps, nblocks = 64, 512, 3
    codes = rng.integers(0, 5, size=(nchans, nsamps * nblocks)).astype(np.int32)
    codes[10:40, 700:712] += 2
    codes[:, 1100:1103] += 1
    ints = (codes - 2).astype(np.float32)
    sigma = float(np.sqrt(2.0))
    blocks = [
        np.ascontiguousarray(ints[:, k * nsamps : (k + 1) * nsamps])
        for k in range(nblocks)
    ]
    u8_blocks = [
        np.ascontiguousarray(codes[:, k * nsamps : (k + 1) * nsamps].astype(np.uint8))
        for k in range(nblocks)
    ]
    pw = dmtlib.PeakFindingMode.CONTIGUOUS_PEAK_PER_WIDTH
    every = dmtlib.PeakFindingMode.ALL_ABOVE_THRESHOLD
    screens = {
        "auto": dmtlib.BoxcarScreenMode.AUTO,
        "prefix": dmtlib.BoxcarScreenMode.PREFIX,
        "kadane": dmtlib.BoxcarScreenMode.KADANE,
        "none": dmtlib.BoxcarScreenMode.NONE,
    }
    plan = dmtlib.FDMTPlan(F_MIN, F_MAX, nchans, nsamps, TSAMP, 96, subband_depth=1)
    for name, screen in screens.items():
        for kind in ("float", "u8"):
            cfg = dmtlib.BoxcarConfig(
                32,
                wtsp=1.0,
                detect_thresh=4.0,
                noise_sigma=sigma,
                peak_mode=pw,
                max_cands_per_dm=0,
                screen_mode=screen,
            )
            if kind == "u8":
                cfg.input_nbits = 8
                cfg.input_mean = 2.0
            search = dmtlib.FDMTBoxcar(plan, cfg, chunk_nsamps=128, backend=backend)
            parts, counts = _run_search(
                search, u8_blocks if kind == "u8" else blocks, "drain"
            )
            _store_candidates(out, f"boxcar_x/screen/{name}/{kind}", parts, counts)

    # kKeepBrightest: a storm far above both quotas.
    for depth in (0, 2):
        plan = dmtlib.FDMTPlan(
            F_MIN, F_MAX, nchans, nsamps, TSAMP, 96, subband_depth=depth
        )
        cfg = dmtlib.BoxcarConfig(
            17,
            wtsp=1.5,
            detect_thresh=2.0,
            noise_sigma=sigma,
            peak_mode=every,
            max_candidates=300,
            max_cands_per_dm=3,
            overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST,
        )
        search = dmtlib.FDMTBoxcar(plan, cfg, chunk_nsamps=128, backend=backend)
        parts, counts = _run_search(search, blocks, "flush")
        _store_candidates(out, f"boxcar_x/keep/d{depth}", parts, counts)

    # A box wider than 4096 samples (few widths): long blocks, a wide burst.
    # On the L40 (~100 KB of shared memory per block) the GPU runs it on the
    # device-memory ring.
    for width, long_n in ((5000, 6144),):
        wide = rng.integers(0, 5, size=(nchans, 2 * long_n)).astype(np.int32)
        wide[:, long_n // 2 : long_n // 2 + width] += 1
        wide_f = (wide - 2).astype(np.float32)
        plan = dmtlib.FDMTPlan(F_MIN, F_MAX, nchans, long_n, TSAMP, 96)
        cfg = dmtlib.BoxcarConfig(
            width, wtsp=4.0, detect_thresh=5.0, noise_sigma=sigma, peak_mode=pw
        )
        search = dmtlib.FDMTBoxcar(plan, cfg, backend=backend)
        wide_blocks = [
            np.ascontiguousarray(wide_f[:, k * long_n : (k + 1) * long_n])
            for k in range(2)
        ]
        parts, counts = _run_search(search, wide_blocks, "drain")
        _store_candidates(out, f"boxcar_x/wide{width}", parts, counts)
        out[f"boxcar_x/wide{width}/widths"] = np.asarray(
            search.search_plans[0].widths, dtype=np.int64
        )

    # chan_dm: level-0 boxes for coherently dedispersed channels.
    plan = dmtlib.FDMTPlan(
        F_MIN, F_MAX, nchans, nsamps, TSAMP, 96, subband_depth=1, chan_dm=30.0
    )
    f = dmtlib.FDMT(plan, backend=backend)
    out["boxcar_x/chan_dm/fdmt/block0"] = f.execute(blocks[0])
    out["boxcar_x/chan_dm/fdmt/block1"] = f.execute(blocks[1])
    for kind in ("float", "u8"):
        cfg = dmtlib.BoxcarConfig(
            17, wtsp=1.5, detect_thresh=4.0, noise_sigma=sigma, peak_mode=pw
        )
        if kind == "u8":
            cfg.input_nbits = 8
            cfg.input_mean = 2.0
        search = dmtlib.FDMTBoxcar(plan, cfg, chunk_nsamps=128, backend=backend)
        parts, counts = _run_search(
            search, u8_blocks if kind == "u8" else blocks, "drain"
        )
        _store_candidates(out, f"boxcar_x/chan_dm/{kind}", parts, counts)

    # Subband DM grids: only the rows nearest each subband's own grid.
    plan = dmtlib.FDMTPlan(
        F_MIN,
        F_MAX,
        nchans,
        nsamps,
        TSAMP,
        96,
        subband_depth=2,
        subband_max_snr_loss=0.1,
    )
    cfg = dmtlib.BoxcarConfig(
        17, wtsp=1.5, detect_thresh=4.0, noise_sigma=sigma, peak_mode=pw
    )
    search = dmtlib.FDMTBoxcar(plan, cfg, chunk_nsamps=128, backend=backend)
    parts, counts = _run_search(search, blocks, "drain")
    _store_candidates(out, "boxcar_x/subgrid", parts, counts)

    # FDMTFFTBoxcar, integer delays (bitwise within one backend).
    plan = dmtlib.FDMTPlan(F_MIN, F_MAX, nchans, nsamps, TSAMP, 96)
    cfg = dmtlib.BoxcarConfig(
        17, wtsp=1.5, detect_thresh=4.0, noise_sigma=sigma, peak_mode=pw
    )
    search = dmtlib.FDMTFFTBoxcar(plan, cfg, fractional_delays=False, backend=backend)
    parts, counts = _run_search(search, blocks, "drain")
    _store_candidates(out, "boxcar_x/fft_boxcar", parts, counts)


def _skewed(out: dict, backend: str) -> None:
    """Capture the CPU skewed-window path, forced by a memory budget.

    A 1152-channel plan to 2700 samples of delay on 4096-sample blocks, with
    a budget below the tree path's. The GPU takes its direct path at this
    size (its skewed levels are covered by the C++ [skew] tests); the same
    configuration is captured there too.
    """
    rng = np.random.default_rng(77)
    nchans, nsamps, nblocks = 1152, 4096, 3
    # Codes 0..215 plus a burst of 40: every value fits in 8 bits.
    codes = rng.integers(0, 216, size=(nchans, nsamps * nblocks), dtype=np.int32)
    codes[200:900, 5000:5006] += 40
    plan = dmtlib.FDMTPlan(1100.0, 1714.0, nchans, nsamps, 455.6e-6, 2700)
    # CPU needs <30 MiB on the skewed path; CUDA's direct path holds 38.4 MiB
    # with its full tree history allocated upfront (chunk=256).
    budget = (30 if backend == "cpu" else 40) << 20
    f = dmtlib.FDMT(plan, max_memory_bytes=budget, backend=backend)
    for k in range(2):
        block = codes[:, k * nsamps : (k + 1) * nsamps].astype(np.float32)
        out[f"skew/fdmt/f32/block{k}"] = f.execute(block)
    out["skew/fdmt/f32/history"] = f.save_history()
    f = dmtlib.FDMT(plan, max_memory_bytes=budget, backend=backend)
    for k in range(2):
        block = codes[:, k * nsamps : (k + 1) * nsamps].astype(np.uint8)
        out[f"skew/fdmt/u8/block{k}"] = f.execute(block, nbits=8)
    out["skew/fdmt/u8/history"] = f.save_history()

    sub = dmtlib.FDMTPlan(
        1100.0, 1714.0, nchans, nsamps, 455.6e-6, 2700, subband_depth=2
    )
    # Uniform codes on 0..215: mean 107.5, variance (216**2 - 1) / 12. Float
    # input is the centred codes times 2 (integers, exact in float32).
    sigma = float(np.sqrt((216**2 - 1) / 12))
    for kind in ("float", "u8"):
        if kind == "u8":
            cfg = dmtlib.BoxcarConfig(
                17,
                wtsp=1.5,
                detect_thresh=5.5,
                noise_sigma=sigma,
                input_nbits=8,
                input_mean=107.5,
            )
        else:
            cfg = dmtlib.BoxcarConfig(
                17, wtsp=1.5, detect_thresh=5.5, noise_sigma=2 * sigma
            )
        search = dmtlib.FDMTBoxcar(sub, cfg, max_memory_bytes=75 << 20, backend=backend)
        if backend == "cpu" and search.search_latency == 0:
            msg = "the skewed golden did not take the skewed path"
            raise RuntimeError(msg)
        blocks = []
        for k in range(nblocks):
            block = codes[:, k * nsamps : (k + 1) * nsamps]
            if kind == "u8":
                blocks.append(np.ascontiguousarray(block.astype(np.uint8)))
            else:
                blocks.append((2 * block - 215).astype(np.float32))
        parts, counts = _run_search(search, blocks, "drain")
        _store_candidates(out, f"skew/fdmt_boxcar/{kind}", parts, counts)


def _baseband(out: dict, backend: str) -> None:
    """Baseband-input engines: CohFDMT, CohFDMTBoxcar, BasebandDechirp, BasebandFilterbank."""
    # Shared simulated baseband with one injected pulse + noise.
    f_c, bw_sub, nsub = 400.0, 1.0, 16
    base_cfg = dmtlib.CohFDMTConfig(f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0)
    plan0 = dmtlib.CohFDMT(base_cfg, backend=backend).plan
    ns = plan0.block_nsamps
    v = dmtlib.simulate_baseband(
        f_c,
        bw_sub,
        nsub,
        ns,
        pulses=[(10.5, 0.002, 25.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=2026,
    )

    # CohFDMT: nbits=2, 4, 32, mirrored (descending + lower_sideband), subband_groups,
    # skewed_input, execute_tail, mask + notch + remove_dc.
    for nbits in (2, 4):
        fmt = dmtlib.BasebandFormat("FTPRI", nbits=nbits)
        cfg = dmtlib.CohFDMTConfig(f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0, format=fmt)
        coh = dmtlib.CohFDMT(cfg, backend=backend)
        raw = dmtlib.pack_baseband(v, fmt, scale=2.0)
        out[f"baseband/cfdmt/b{nbits}"] = coh.execute(raw)

    fmt32 = dmtlib.BasebandFormat("FTPRI", nbits=32)
    cfg32 = dmtlib.CohFDMTConfig(f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0, format=fmt32)
    coh32 = dmtlib.CohFDMT(cfg32, backend=backend)
    c64 = np.ascontiguousarray(np.transpose(v, (1, 2, 0)))  # (nsub, ns, 2) complex64
    out["baseband/cfdmt/f32"] = coh32.execute(c64)

    fmt_mir = dmtlib.BasebandFormat(
        "FTPRI", nbits=8, descending=True, lower_sideband=True
    )
    cfg_mir = dmtlib.CohFDMTConfig(
        f_c,
        bw_sub,
        nsub,
        4.0e-6,
        10.0,
        11.0,
        format=fmt_mir,
        subband_groups=[8, 8],
        remove_dc=True,
    )
    coh_mir = dmtlib.CohFDMT(cfg_mir, backend=backend)
    g0 = dmtlib.pack_baseband(v, fmt_mir, scale=8.0, sub_begin=0, sub_count=8)
    g1 = dmtlib.pack_baseband(v, fmt_mir, scale=8.0, sub_begin=8, sub_count=8)
    mask = np.ones(coh_mir.plan.nchans, dtype=np.uint8)
    mask[3:6] = 0
    notch = [(coh_mir.plan.f_min + 1.1, coh_mir.plan.f_min + 1.3)]
    out["baseband/cfdmt/mirrored_groups_mask"] = coh_mir.execute(
        [g0, g1], mask=mask, notch=notch
    )
    tail_arr, tail_n = coh_mir.execute_tail([g0, g1], ns - 256, mask=mask, notch=notch)
    out["baseband/cfdmt/mirrored_tail"] = tail_arr
    out["baseband/cfdmt/mirrored_tail_n"] = np.asarray([tail_n], dtype=np.int64)

    cfg_skew = dmtlib.CohFDMTConfig(
        f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0, skewed_input=True
    )
    coh_skew = dmtlib.CohFDMT(cfg_skew, backend=backend)
    offs = coh_skew.plan.subband_read_offsets
    skew_ns = coh_skew.block_nsamps
    v_skew = dmtlib.simulate_baseband(
        f_c,
        bw_sub,
        nsub,
        skew_ns + int(np.max(offs)),
        pulses=[(10.5, 0.002, 25.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=2027,
    )
    v_shifted = np.empty((2, nsub, skew_ns), dtype=np.complex64)
    for s in range(nsub):
        o = int(offs[s])
        v_shifted[:, s, :] = v_skew[:, s, o : o + skew_ns]
    raw_skew = dmtlib.pack_baseband(
        v_shifted, dmtlib.BasebandFormat("FTPRI"), scale=8.0
    )
    out["baseband/cfdmt/skewed"] = coh_skew.execute(raw_skew)

    # CohFDMTBoxcar: execute + execute_tail + mask/notch + KEEP_BRIGHTEST_BY_WIDTH.
    bcfg = dmtlib.CohFDMTBoxcarConfig(
        dmtlib.CohFDMTConfig(f_c, bw_sub, nsub, 4.0e-6, 10.0, 11.0, remove_dc=True),
        dmtlib.BoxcarConfig(
            16,
            wtsp=1.5,
            detect_thresh=4.5,
            max_candidates=256,
            overflow_policy=dmtlib.OverflowPolicy.KEEP_BRIGHTEST_BY_WIDTH,
        ),
    )
    search = dmtlib.CohFDMTBoxcar(bcfg, backend=backend)
    sb_ns = search.block_nsamps
    sb_st = search.stride_nsamps
    v_box = dmtlib.simulate_baseband(
        f_c,
        bw_sub,
        nsub,
        sb_ns + sb_st,
        pulses=[(10.5, 0.002, 40.0, 1.0e-5)],
        noise_sigma=1.0,
        seed=2028,
    )
    b0 = dmtlib.pack_baseband(
        v_box, dmtlib.BasebandFormat("FTPRI"), scale=8.0, t_begin=0, t_count=sb_ns
    )
    b1 = dmtlib.pack_baseband(
        v_box, dmtlib.BasebandFormat("FTPRI"), scale=8.0, t_begin=sb_st, t_count=sb_ns
    )
    r0 = search.execute(b0, mask=mask, notch=notch)
    r1 = search.execute_tail(b1, sb_ns - 512, mask=mask, notch=notch)
    _store_candidates(
        out,
        "baseband/cfdmt_boxcar/masked_tail",
        [r0.candidates, r1.candidates],
        [
            (r0.emitted_count, r0.total_detected, r0.dropped_global, r0.dropped_per_dm),
            (r1.emitted_count, r1.total_detected, r1.dropped_global, r1.dropped_per_dm),
        ],
    )

    # BasebandDechirp: standard and mirrored multi-group.
    dc_cfg = dmtlib.BasebandDechirpConfig(f_c, bw_sub, nsub, 10.0, block_nsamps=4096)
    dc = dmtlib.BasebandDechirp(dc_cfg, backend=backend)
    raw_dc = dmtlib.pack_baseband(
        v, dmtlib.BasebandFormat("FTPRI"), scale=8.0, t_begin=0, t_count=dc.block_nsamps
    )
    out["baseband/dechirp/std"] = dc.execute(raw_dc)

    dc_mir_cfg = dmtlib.BasebandDechirpConfig(
        f_c,
        bw_sub,
        nsub,
        10.0,
        block_nsamps=4096,
        format=fmt_mir,
        subband_groups=[8, 8],
    )
    dc_mir = dmtlib.BasebandDechirp(dc_mir_cfg, backend=backend)
    dg0 = dmtlib.pack_baseband(
        v, fmt_mir, scale=8.0, sub_begin=0, sub_count=8, t_begin=0, t_count=4096
    )
    dg1 = dmtlib.pack_baseband(
        v, fmt_mir, scale=8.0, sub_begin=8, sub_count=8, t_begin=0, t_count=4096
    )
    out["baseband/dechirp/mirrored_groups"] = dc_mir.execute([dg0, dg1])

    # BasebandFilterbank: n_v=1, 8, 15 (odd), 32 (per_pol), 64 (tscrunch=0).
    fb_ns = 4096
    raw_fb = dmtlib.pack_baseband(
        v, dmtlib.BasebandFormat("FTPRI"), scale=8.0, t_begin=0, t_count=fb_ns
    )
    for tag, n_v, tscrunch, per_pol in (
        ("nv1", 1, 16, False),
        ("nv8", 8, 16, False),
        ("nv15_odd", 15, 8, False),
        ("nv32_pol", 32, 8, True),
        ("nv64_all", 64, 0, False),
    ):
        fb_cfg = dmtlib.BasebandFilterbankConfig(
            f_c, bw_sub, nsub, fb_ns, n_v=n_v, tscrunch=tscrunch, per_pol=per_pol
        )
        fb = dmtlib.BasebandFilterbank(fb_cfg, backend=backend)
        out[f"baseband/filterbank/{tag}"] = fb.execute(raw_fb)


def capture(path: str, backend: str) -> None:
    out: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(12345)
    ints = rng.integers(0, 8, size=(256, 1024)).astype(np.float32)
    floats = rng.standard_normal((256, 1024), dtype=np.float32)
    for kind, data in (("int", ints), ("float", floats)):
        _fdmt(out, backend, kind, data)
        _ddmt(out, backend, kind, data)
    _fdmt_packed(out, backend, rng)
    _fdmt_stepper(out, backend, ints)
    _ddmt_packed(out, backend, rng)
    _ddmt_fft(out, backend, floats, rng)
    _fft(out, backend, floats)
    _fdmt_boxcar(out, backend)
    _boxcar_features(out, backend)
    _skewed(out, backend)
    _baseband(out, backend)
    _beam_state(out, backend, rng)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in out.items()})
    print(f"captured {len(out)} arrays on {backend} -> {path}")


def compare(
    base: str, new: str, tol: float, only: str | None, exclude: list[str]
) -> int:
    a, b = np.load(base), np.load(new)

    def wanted(k: str) -> bool:
        if only is not None and not k.startswith(only):
            return False
        return not any(e in k for e in exclude)

    keys_a = {k for k in a.files if wanted(k)}
    keys_b = {k for k in b.files if wanted(k)}
    status = 0
    for k in sorted(keys_a ^ keys_b):
        print(f"only in {'base' if k in keys_a else 'new'}: {k}")
        status = 1
    common = sorted(keys_a & keys_b)
    if not common:
        print("DIFF: no matching keys compared")
        return 1
    same = 0
    for k in common:
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            print(f"DIFF {k}: shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}")
            status = 1
            continue
        if np.array_equal(x, y):
            same += 1
            continue
        t = np.complex128 if np.iscomplexobj(x) or np.iscomplexobj(y) else np.float64
        diff = float(np.max(np.abs(x.astype(t) - y.astype(t))))
        ndiff = int(np.count_nonzero(x != y))
        verdict = "ok " if diff <= tol else "DIFF"
        print(f"{verdict} {k}: {ndiff}/{x.size} differ, max |diff| {diff:.3g}")
        if not diff <= tol:
            status = 1
    print(f"{same}/{len(common)} arrays bitwise identical")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("out")
    cap.add_argument("--backend", default="cpu")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("base")
    cmp_.add_argument("new")
    cmp_.add_argument("--tol", type=float, default=0.0)
    cmp_.add_argument("--only", help="compare keys with this prefix only")
    cmp_.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="skip keys containing this text (repeatable)",
    )
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.out, args.backend)
        return 0
    return compare(args.base, args.new, args.tol, args.only, args.exclude)


if __name__ == "__main__":
    sys.exit(main())
