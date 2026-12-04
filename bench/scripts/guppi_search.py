"""Reference baseband dedispersion search driver for GUPPI RAW files.

Not part of the installed ``dmtlib`` package: an executable reference script
under ``bench/scripts/`` demonstrating the full raw-time baseband search pipeline:

    GUPPI RAW blocks (bench/scripts/guppi_raw.py)
      -> BasebandFilterbank time view (n_v=32) + line view (n_v=4096)
      -> TEST STAND-IN RFI flagger (whole-band time noise replacement,
         per-channel outlier flags, narrowband line notches)
      -> host circular ring buffer (holding at least sweep + search block)
      -> skewed per-subband extraction + frequency-overlap mask/notch mapping
      -> CohFDMTBoxcar (execute + execute_tail)
      -> DM-seam ownership filtering (plan.row_owned) and double-precision DMs

NOTE: ``standin_flag_time_view``, ``standin_find_notches``, and
``standin_replace_time_flags`` are **test stand-ins only** for development and
validation, not a production RFI mitigation pipeline.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import dmtlib

try:
    from . import guppi_raw
except ImportError:
    import guppi_raw  # type: ignore[no-redef]

if TYPE_CHECKING:
    from collections.abc import Sequence

# Maximum notch intervals accepted by CohFDMTMask (kCohFDMTMaxNotchIntervals).
MAX_NOTCH_INTERVALS = 4096


@dataclass(frozen=True)
class RawBlockFlags:
    """RFI flags derived from one raw-time GUPPI block (ascending freq)."""

    start: int
    stop: int
    view_bad: np.ndarray  # bool, shape (nsub * n_v_time,)
    notches: list[tuple[float, float]]  # sorted (f_lo, f_hi) MHz


@dataclass(frozen=True)
class SearchOptions:
    """Configuration for one streaming GUPPI baseband search pass."""

    dm_min: float
    dm_max: float
    t_p: float
    max_boxcar: int = 128
    detect_thresh: float = 8.0
    backend: str = "cuda"
    nthreads: int = 1
    device: int = 0
    lower_sideband: bool = True
    skewed_input: bool = True
    max_memory_bytes: int = 8 * 1024**3
    rfi_enabled: bool = True
    start_block: int = 0
    nblocks: int | None = None
    view_n_v: int = 32
    view_tscrunch: int = 128
    line_n_v: int = 4096
    chans: Sequence[int] | None = None


class HostRingBuffer:
    """Circular host int8 buffer holding raw dual-pol baseband voltages.

    Stores shape ``(nsub, capacity, 2, 2)`` in ``FTPRI`` order (input subband
    order) along with the per-raw-block RFI flags covering the resident span.
    """

    def __init__(self, nsub: int, capacity: int) -> None:
        if nsub <= 0 or capacity <= 0:
            msg = f"invalid ring shape: nsub={nsub}, capacity={capacity}"
            raise ValueError(msg)
        self.nsub = nsub
        self.capacity = capacity
        self.buf = np.zeros((nsub, capacity, 2, 2), dtype=np.int8)
        self.head = 0
        self.tail = 0
        self._initialized = False
        self._flags: deque[RawBlockFlags] = deque()

    @property
    def nbytes(self) -> int:
        return int(self.buf.nbytes)

    def append(
        self,
        raw: np.ndarray,
        start_sample: int,
        flags: RawBlockFlags | None = None,
    ) -> None:
        """Append ``raw`` of shape ``(nsub, n, 2, 2)`` starting at ``start_sample``."""
        if raw.ndim != 4 or raw.shape[0] != self.nsub or raw.shape[2:] != (2, 2):
            msg = f"expected ({self.nsub}, n, 2, 2), got {raw.shape}"
            raise ValueError(msg)
        n = int(raw.shape[1])
        if n > self.capacity:
            msg = f"raw block length {n} exceeds ring capacity {self.capacity}"
            raise ValueError(msg)
        if not self._initialized:
            self.head = start_sample
            self.tail = start_sample
            self._initialized = True
        elif start_sample != self.tail:
            msg = f"non-contiguous append: expected {self.tail}, got {start_sample}"
            raise ValueError(msg)

        pos = start_sample % self.capacity
        first = min(n, self.capacity - pos)
        self.buf[:, pos : pos + first] = raw[:, :first]
        if first < n:
            self.buf[:, : n - first] = raw[:, first:]

        self.tail = start_sample + n
        self.head = max(self.head, self.tail - self.capacity)

        if flags is not None:
            self._flags.append(flags)
            while self._flags and self._flags[0].stop <= self.head:
                self._flags.popleft()

    def extract(
        self,
        s0: int,
        offsets: Sequence[int] | np.ndarray,
        n: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract ``n`` samples per subband at ``s0 + offsets[m]``.

        Samples past ``self.tail`` (for ``execute_tail`` at EOF) are zero-filled.
        """
        if len(offsets) != self.nsub:
            msg = f"expected {self.nsub} offsets, got {len(offsets)}"
            raise ValueError(msg)
        dst = np.empty((self.nsub, n, 2, 2), dtype=np.int8) if out is None else out
        cap = self.capacity
        for m in range(self.nsub):
            a = int(s0) + int(offsets[m])
            if a < self.head:
                msg = f"subband {m} start {a} predates ring head {self.head}"
                raise ValueError(msg)
            avail = max(0, min(n, self.tail - a))
            if avail > 0:
                pos = a % cap
                first = min(avail, cap - pos)
                dst[m, :first] = self.buf[m, pos : pos + first]
                if first < avail:
                    dst[m, first:avail] = self.buf[m, : avail - first]
            if avail < n:
                dst[m, avail:] = 0
        return dst

    def overlapping_flags(
        self, s0: int, offsets: Sequence[int] | np.ndarray, n: int
    ) -> list[list[RawBlockFlags]]:
        """Return raw-block flags overlapping each input subband's span."""
        per_input_sub: list[list[RawBlockFlags]] = [[] for _ in range(self.nsub)]
        for m in range(self.nsub):
            lo = int(s0) + int(offsets[m])
            hi = lo + n
            for fl in self._flags:
                if fl.stop > lo and fl.start < hi:
                    per_input_sub[m].append(fl)
        return per_input_sub


# ---------------------------------------------------------------------------
# TEST STAND-IN RFI FLAGGER ONLY (not for production RFI excision)
# ---------------------------------------------------------------------------


def _robust_z_axis(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Vectorised median / MAD robust z-score (test stand-in helper)."""
    med = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - med), axis=axis, keepdims=True)
    scale = 1.4826 * mad
    return np.divide(
        x - med,
        scale,
        out=np.zeros_like(x, dtype=np.float64),
        where=scale > 0.0,
    )


def standin_flag_time_view(
    spec: np.ndarray,
    nsub: int,
    *,
    chan_z: float = 6.0,
    time_z: float = 6.0,
    edge_z: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """TEST STAND-IN ONLY: flag outlier channels and broadband time spikes."""
    ntime, nchans = spec.shape
    n_v = nchans // nsub

    ch_med = np.median(spec, axis=0).astype(np.float64).reshape(nsub, n_v)
    ch_std = np.std(spec, axis=0, dtype=np.float64).reshape(nsub, n_v)
    dead = ch_med <= 0.0
    rel = ch_std / np.maximum(ch_med, 1e-12)

    z_m = np.abs(_robust_z_axis(ch_med, axis=1))
    z_s = np.abs(_robust_z_axis(ch_std, axis=1))
    z_r = np.abs(_robust_z_axis(rel, axis=1))
    bad_2d = dead | (z_m > chan_z) | (z_s > chan_z) | (z_r > chan_z)

    sub_rel = np.median(ch_std, axis=1) / np.maximum(np.median(ch_med, axis=1), 1e-12)
    z_sub = _robust_z_axis(sub_rel, axis=0)
    bad_2d[z_sub > edge_z, :] = True
    chan_bad = bad_2d.ravel()

    good = ~chan_bad
    if np.any(good) and ntime >= 8:
        med_flat = ch_med.ravel()
        norm = spec[:, good] / np.maximum(med_flat[good], 1e-12)
        ts = np.mean(norm, axis=1, dtype=np.float64)
        time_bad = np.abs(_robust_z_axis(ts, axis=0)) > time_z
    else:
        time_bad = np.zeros(ntime, dtype=bool)
    return chan_bad, time_bad


def standin_replace_time_flags(
    raw: np.ndarray,
    time_bad: np.ndarray,
    tscrunch: int,
    hop: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """TEST STAND-IN ONLY: replace whole-band flagged raw intervals with noise."""
    if not np.any(time_bad):
        return raw
    out = raw.copy()
    nsub, nsamps = out.shape[0], out.shape[1]
    row_step = tscrunch * hop
    flagged = np.flatnonzero(time_bad)
    sub_std = np.std(out[:, ::64, :, :].astype(np.float32), axis=(1, 3))
    for r in flagged:
        lo = int(r) * row_step
        hi = min(nsamps, lo + row_step + hop)
        if lo >= hi:
            continue
        noise = rng.standard_normal((nsub, hi - lo, 2, 2), dtype=np.float32)
        noise *= sub_std[:, None, :, None]
        out[:, lo:hi, :, :] = np.clip(np.rint(noise), -128, 127).astype(np.int8)
    return out


def merge_notches(
    intervals: Sequence[tuple[float, float]],
    *,
    tol_mhz: float = 1e-9,
    max_intervals: int = MAX_NOTCH_INTERVALS,
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent ``(f_lo, f_hi)`` MHz notch intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[float, float]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + tol_mhz:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    if len(merged) > max_intervals:
        merged.sort(key=lambda iv: iv[1] - iv[0], reverse=True)
        merged = sorted(merged[:max_intervals])
    return merged


def standin_find_notches(
    line_spec: np.ndarray,
    freqs_mhz: np.ndarray,
    df_mhz: float,
    nsub: int,
    *,
    line_z: float = 8.0,
    notch_dc: bool = True,
    max_frac_per_sub: float = 0.15,
    max_intervals: int = 2048,
) -> list[tuple[float, float]]:
    """TEST STAND-IN ONLY: find narrowband lines from a high-n_v spectrum."""
    spec = np.asarray(line_spec, dtype=np.float64).ravel()
    n_v = spec.size // nsub
    half_df = 0.5 * df_mhz
    chunk = 64 if n_v % 64 == 0 else n_v
    reshaped = spec.reshape(nsub, n_v // chunk, chunk)
    flagged_2d = (_robust_z_axis(reshaped, axis=2) > line_z).reshape(nsub, n_v)

    if notch_dc:
        dc = n_v // 2
        flagged_2d[:, max(0, dc - 1) : min(n_v, dc + 2)] = True

    broad = np.mean(flagged_2d, axis=1) > max_frac_per_sub
    if np.any(broad):
        flagged_2d[broad, :] = False
        if notch_dc:
            dc = n_v // 2
            flagged_2d[broad, max(0, dc - 1) : min(n_v, dc + 2)] = True

    flat = flagged_2d.ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    starts = np.concatenate([[idx[0]], idx[splits]])
    ends = np.concatenate([idx[splits - 1], [idx[-1]]])
    intervals = [
        (float(freqs_mhz[a]) - half_df, float(freqs_mhz[b]) + half_df)
        for a, b in zip(starts, ends, strict=True)
    ]
    return merge_notches(intervals, max_intervals=max_intervals)


# ---------------------------------------------------------------------------
# Frequency-overlap mapping from BasebandFilterbank view to CohFDMTPlan
# ---------------------------------------------------------------------------


def map_view_mask_to_plan(
    per_input_sub_flags: Sequence[Sequence[RawBlockFlags]],
    view_freqs_mhz: np.ndarray,
    view_df_mhz: float,
    plan: dmtlib.CohFDMTPlan,
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw-block RFI flags onto a search block's fine channels and notches."""
    nsub = plan.nsub
    n_p = plan.n_p
    n_v = view_freqs_mhz.size // nsub
    desc = plan.format.descending
    plan_freqs = plan.channel_frequencies
    half_c = 0.5 * float(plan.bw_chan)
    half_v = 0.5 * float(view_df_mhz)

    channel_keep = np.ones(plan.nchans, dtype=np.uint8)
    notch_list: list[tuple[float, float]] = []

    for s in range(nsub):
        m = (nsub - 1 - s) if desc else s
        flags_m = per_input_sub_flags[m]
        if not flags_m:
            continue
        v_lo = s * n_v
        v_hi = v_lo + n_v
        sub_bad = np.zeros(n_v, dtype=bool)
        f_sub_lo = float(plan.f_min) + s * float(plan.bw_sub)
        f_sub_hi = f_sub_lo + float(plan.bw_sub)
        for fl in flags_m:
            sub_bad |= fl.view_bad[v_lo:v_hi]
            for nlo, nhi in fl.notches:
                if nhi > f_sub_lo and nlo < f_sub_hi:
                    notch_list.append((max(nlo, f_sub_lo), min(nhi, f_sub_hi)))

        if np.any(sub_bad):
            bad_v_idx = np.flatnonzero(sub_bad)
            bad_lo = view_freqs_mhz[v_lo + bad_v_idx] - half_v
            bad_hi = view_freqs_mhz[v_lo + bad_v_idx] + half_v
            c_lo = s * n_p
            c_freqs = plan_freqs[c_lo : c_lo + n_p]
            c_edge_lo = c_freqs - half_c
            c_edge_hi = c_freqs + half_c
            overlaps = (c_edge_lo[:, None] < bad_hi[None, :]) & (
                c_edge_hi[:, None] > bad_lo[None, :]
            )
            channel_keep[c_lo : c_lo + n_p] = (~np.any(overlaps, axis=1)).astype(
                np.uint8
            )

    merged = merge_notches(notch_list, max_intervals=MAX_NOTCH_INTERVALS)
    notch_arr = (
        np.array(merged, dtype=np.float64).reshape(-1, 2)
        if merged
        else np.empty((0, 2), dtype=np.float64)
    )
    return channel_keep, notch_arr


# ---------------------------------------------------------------------------
# End-to-end streaming search loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BankMeta:
    f_center: float
    bw_sub: float
    nsub: int
    tbin: float
    raw_ntime: int
    descending: bool
    base_sample: int
    total_raw_blocks: int
    sel_chans: list[int] | None


def _bank_meta(
    bank: guppi_raw.BankPair | guppi_raw.Scan, chans: Sequence[int] | None
) -> _BankMeta:
    if isinstance(bank, guppi_raw.BankPair):
        freqs = bank.freqs()
        hdr = bank.banks[0].blocks[0].header
        chan_bw = float(hdr["CHAN_BW"])
        return _BankMeta(
            f_center=float(0.5 * (freqs[0] + freqs[-1])),
            bw_sub=abs(chan_bw),
            nsub=bank.nchan,
            tbin=bank.banks[0].tbin,
            raw_ntime=bank.banks[0].ntime,
            descending=chan_bw < 0.0,
            base_sample=bank.start,
            total_raw_blocks=(bank.stop - bank.start) // bank.banks[0].ntime,
            sel_chans=None,
        )
    sel = list(range(bank.nchan)) if chans is None else list(chans)
    freqs = bank.freqs()[sel]
    chan_bw = float(bank.blocks[0].header["CHAN_BW"])
    return _BankMeta(
        f_center=float(0.5 * (freqs[0] + freqs[-1])),
        bw_sub=abs(chan_bw),
        nsub=len(sel),
        tbin=bank.tbin,
        raw_ntime=bank.ntime,
        descending=chan_bw < 0.0,
        base_sample=bank.start,
        total_raw_blocks=(bank.stop - bank.start) // bank.ntime,
        sel_chans=sel,
    )


def _read_scan_block(
    scan: guppi_raw.Scan, chans: Sequence[int], b_start: int
) -> np.ndarray:
    """Fast whole-block read (one mmap per bank instead of per channel)."""
    starts = [b.first_sample for b in scan.blocks]
    idx = bisect.bisect_left(starts, b_start)
    if idx < len(starts) and starts[idx] == b_start:
        arr = scan.blocks[idx].data()
        return np.ascontiguousarray(arr[list(chans)])
    return scan.read(chans, b_start, scan.ntime)


def _read_raw_block(
    bank: guppi_raw.BankPair | guppi_raw.Scan, meta: _BankMeta, b_start: int
) -> np.ndarray:
    if isinstance(bank, guppi_raw.BankPair):
        a = _read_scan_block(bank.banks[0], bank.chans[0], b_start)
        b = _read_scan_block(bank.banks[1], bank.chans[1], b_start)
        return np.concatenate([a, b], axis=0)
    return _read_scan_block(bank, meta.sel_chans or [], b_start)


def _build_engines(
    meta: _BankMeta, opts: SearchOptions
) -> tuple[
    dmtlib.CohFDMTBoxcar,
    dmtlib.BasebandFilterbank | None,
    dmtlib.BasebandFilterbank | None,
]:
    fmt = dmtlib.BasebandFormat(
        order="FTPRI",
        nbits=8,
        is_signed=True,
        descending=meta.descending,
        lower_sideband=opts.lower_sideband,
    )
    cfdmt_cfg = dmtlib.CohFDMTConfig(
        meta.f_center,
        meta.bw_sub,
        meta.nsub,
        opts.t_p,
        opts.dm_min,
        opts.dm_max,
        format=fmt,
        skewed_input=opts.skewed_input,
        max_memory_bytes=opts.max_memory_bytes,
    )
    box_cfg = dmtlib.BoxcarConfig(opts.max_boxcar, detect_thresh=opts.detect_thresh)
    search = dmtlib.CohFDMTBoxcar(
        dmtlib.CohFDMTBoxcarConfig(cfdmt_cfg, box_cfg),
        nthreads=opts.nthreads,
        backend=opts.backend,
        device=opts.device,
    )
    if not opts.rfi_enabled:
        return search, None, None
    fb_time = dmtlib.BasebandFilterbank(
        dmtlib.BasebandFilterbankConfig(
            meta.f_center,
            meta.bw_sub,
            meta.nsub,
            meta.raw_ntime,
            n_v=opts.view_n_v,
            tscrunch=opts.view_tscrunch,
            format=fmt,
        ),
        nthreads=opts.nthreads,
        backend=opts.backend,
        device=opts.device,
    )
    fb_line = dmtlib.BasebandFilterbank(
        dmtlib.BasebandFilterbankConfig(
            meta.f_center,
            meta.bw_sub,
            meta.nsub,
            meta.raw_ntime,
            n_v=opts.line_n_v,
            tscrunch=0,
            format=fmt,
        ),
        nthreads=opts.nthreads,
        backend=opts.backend,
        device=opts.device,
    )
    return search, fb_time, fb_line


def _process_raw_block(
    bank: guppi_raw.BankPair | guppi_raw.Scan,
    meta: _BankMeta,
    b_start: int,
    fb_time: dmtlib.BasebandFilterbank | None,
    fb_line: dmtlib.BasebandFilterbank | None,
    rng: np.random.Generator,
    timings: dict[str, float],
) -> tuple[np.ndarray, RawBlockFlags | None]:
    t_io = time.perf_counter()
    raw = _read_raw_block(bank, meta, b_start)
    timings["io"] += time.perf_counter() - t_io
    if fb_time is None or fb_line is None:
        return raw, None
    t0 = time.perf_counter()
    time_spec = fb_time.execute(raw)
    line_spec = fb_line.execute(raw)
    timings["fb"] += time.perf_counter() - t0
    t1 = time.perf_counter()
    chan_bad, time_bad = standin_flag_time_view(time_spec, meta.nsub)
    raw = standin_replace_time_flags(
        raw, time_bad, fb_time.tscrunch, fb_time.hop_nsamps, rng
    )
    notches = standin_find_notches(
        line_spec[0], fb_line.channel_frequencies, fb_line.df, meta.nsub
    )
    timings["rfi"] += time.perf_counter() - t1
    return raw, RawBlockFlags(b_start, b_start + meta.raw_ntime, chan_bad, notches)


def _format_candidates(
    chunks: list[np.ndarray],
    plan: dmtlib.CohFDMTPlan,
    stream_start: int,
) -> list[dict[str, Any]]:
    if not chunks:
        return []
    all_c = np.concatenate(chunks)
    if all_c.size == 0:
        return []
    order = np.argsort(all_c["snr"])[::-1]
    all_c = all_c[order]
    ndm_fine = plan.ndm_fine
    t0_s = stream_start * plan.tbin + plan.output_time_offset
    tsamp = float(plan.tsamp)
    return [
        {
            "dm_idx": int(row["dm_idx"]),
            "dm": float(
                plan.get_dm(
                    int(row["dm_idx"]) // ndm_fine, int(row["dm_idx"]) % ndm_fine
                )
            ),
            "peak_sample": int(row["peak_sample"]),
            "t_ref_s": float(t0_s + int(row["peak_sample"]) * tsamp),
            "width_samples": int(row["width"]),
            "width_ms": float(int(row["width"]) * tsamp * 1e3),
            "snr": float(row["snr"]),
        }
        for row in all_c
    ]


def run_search(
    bank: guppi_raw.BankPair | guppi_raw.Scan, opts: SearchOptions
) -> dict[str, Any]:
    """Run the streaming baseband search on a GUPPI scan or bank pair."""
    meta = _bank_meta(bank, opts.chans)
    search, fb_time, fb_line = _build_engines(meta, opts)
    plan = search.plan
    offsets = np.asarray(plan.subband_read_offsets, dtype=np.int64)
    max_offset = int(offsets.max()) if offsets.size else 0
    row_owned = np.asarray(plan.row_owned, dtype=np.uint8)

    ring = HostRingBuffer(
        meta.nsub, max_offset + plan.block_nsamps + 2 * meta.raw_ntime
    )
    work_block = np.empty((meta.nsub, plan.block_nsamps, 2, 2), dtype=np.int8)
    end_block = (
        meta.total_raw_blocks
        if opts.nblocks is None
        else min(meta.total_raw_blocks, opts.start_block + opts.nblocks)
    )
    stream_start = meta.base_sample + opts.start_block * meta.raw_ntime
    stream_stop = meta.base_sample + end_block * meta.raw_ntime
    s0 = stream_start

    rng = np.random.default_rng(12345)
    cand_chunks: list[np.ndarray] = []
    live_fracs: list[float] = []
    notch_counts: list[int] = []
    timings = {"io": 0.0, "fb": 0.0, "rfi": 0.0, "search": 0.0}
    search_blocks = 0

    def _run_block(s_cur: int, tail_valid: int | None) -> None:
        nonlocal search_blocks
        ring.extract(s_cur, offsets, plan.block_nsamps, out=work_block)
        mask_arr, notch_arr = None, None
        if fb_time is not None:
            per_sub = ring.overlapping_flags(s_cur, offsets, plan.block_nsamps)
            mask_arr, notch_arr = map_view_mask_to_plan(
                per_sub, fb_time.channel_frequencies, fb_time.df, plan
            )
            notch_counts.append(int(notch_arr.shape[0]))
        t0 = time.perf_counter()
        res = (
            search.execute(work_block, mask=mask_arr, notch=notch_arr)
            if tail_valid is None
            else search.execute_tail(
                work_block, tail_valid, mask=mask_arr, notch=notch_arr
            )
        )
        timings["search"] += time.perf_counter() - t0
        live_fracs.append(float(search.block_stats()["nlive"]) / float(plan.nchans))
        c = res.candidates
        if c.size > 0:
            owned = c[row_owned[c["dm_idx"]] != 0]
            if owned.size > 0:
                cand_chunks.append(owned.copy())
        search_blocks += 1

    wall_start = time.perf_counter()
    for ib in range(opts.start_block, end_block):
        b_start = meta.base_sample + ib * meta.raw_ntime
        raw, flags = _process_raw_block(
            bank, meta, b_start, fb_time, fb_line, rng, timings
        )
        ring.append(raw, b_start, flags)
        while s0 + max_offset + plan.block_nsamps <= ring.tail:
            _run_block(s0, None)
            s0 += plan.stride_nsamps

    n_valid_tail = stream_stop - s0
    if 0 < n_valid_tail < max_offset + plan.block_nsamps:
        _run_block(s0, int(n_valid_tail))

    wall_s = time.perf_counter() - wall_start
    exposure_s = float(search.searched_nsamps * plan.tsamp)
    compute_s = timings["fb"] + timings["search"]
    return {
        "backend": opts.backend,
        "nthreads": opts.nthreads,
        "dm_min": opts.dm_min,
        "dm_max": opts.dm_max,
        "n_p": plan.n_p,
        "nchans": plan.nchans,
        "tsamp_us": float(plan.tsamp * 1e6),
        "ndm_coh": plan.ndm_coh,
        "ndm_fine": plan.ndm_fine,
        "ndm": plan.ndm,
        "block_nsamps": plan.block_nsamps,
        "stride_nsamps": plan.stride_nsamps,
        "lead_in_nsamps": plan.lead_in_nsamps,
        "max_read_offset": max_offset,
        "ring_mib": ring.nbytes / (1024.0 * 1024.0),
        "raw_blocks": end_block - opts.start_block,
        "search_blocks": search_blocks,
        "raw_duration_s": float((stream_stop - stream_start) * meta.tbin),
        "exposure_s": exposure_s,
        "searched_nsamps": int(search.searched_nsamps),
        "mean_live_frac": float(np.mean(live_fracs)) if live_fracs else 0.0,
        "mean_notches": float(np.mean(notch_counts)) if notch_counts else 0.0,
        "wall_s": wall_s,
        "io_s": timings["io"],
        "filterbank_s": timings["fb"],
        "standin_rfi_s": timings["rfi"],
        "search_s": timings["search"],
        "rtf_wall": exposure_s / wall_s if wall_s > 0 else 0.0,
        "rtf_compute": exposure_s / compute_s if compute_s > 0 else 0.0,
        "ncandidates": sum(int(c.size) for c in cand_chunks),
        "candidates": _format_candidates(cand_chunks, plan, stream_start),
    }


def parse_slice(spec: str, nmax: int) -> list[int]:
    """Parse ``start:stop`` or comma-separated indices into a list of ints."""
    if ":" in spec:
        parts = spec.split(":")
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1]) if len(parts) > 1 and parts[1] else nmax
        return list(range(start, stop))
    return [int(x) for x in spec.split(",") if x.strip()]


def _expand_paths(specs: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for spec in specs:
        p = Path(spec)
        if any(ch in spec for ch in "*?["):
            matched = sorted(p.parent.glob(p.name))
            paths.extend(matched or [p])
        else:
            paths.append(p)
    return paths


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upper", nargs="+", required=True, help="Upper-bank .raw files")
    ap.add_argument("--lower", nargs="+", default=None, help="Lower-bank .raw files")
    ap.add_argument("--upper-chans", default="16:64", help="Upper-bank channel slice")
    ap.add_argument("--lower-chans", default="0:48", help="Lower-bank channel slice")
    ap.add_argument("--dm-min", type=float, required=True)
    ap.add_argument("--dm-max", type=float, required=True)
    ap.add_argument("--dm-segments", type=int, default=1)
    ap.add_argument("--n-p", type=int, default=64, help="Fine channels per subband")
    ap.add_argument("--t-p", type=float, default=None, help="Target tsamp (s)")
    ap.add_argument("--max-boxcar", type=int, default=128)
    ap.add_argument("--thresh", type=float, default=8.0)
    ap.add_argument("--backend", default="cuda", choices=["cpu", "cuda", "hip"])
    ap.add_argument("--nthreads", type=int, default=1)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument(
        "--upper-sideband",
        action="store_true",
        help="Upper sideband input (default: lower_sideband=True for GBT BL)",
    )
    ap.add_argument("--no-skew", action="store_true")
    ap.add_argument("--no-rfi", action="store_true")
    ap.add_argument("--max-memory-gib", type=float, default=8.0)
    ap.add_argument("--start-block", type=int, default=0)
    ap.add_argument("--nblocks", type=int, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    return ap


def _write_outputs(
    out_csv: Path | None,
    out_json: Path | None,
    seg_results: list[dict[str, Any]],
    all_cands: list[dict[str, Any]],
) -> None:
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "dm_idx",
            "dm",
            "peak_sample",
            "t_ref_s",
            "width_samples",
            "width_ms",
            "snr",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_cands)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "segments": [
                {k: v for k, v in r.items() if k != "candidates"} for r in seg_results
            ],
            "top_candidates": all_cands[:50],
            "total_candidates": len(all_cands),
        }
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    upper = guppi_raw.Scan(_expand_paths(args.upper))
    u_chans = parse_slice(args.upper_chans, upper.nchan)
    if args.lower:
        lower = guppi_raw.Scan(_expand_paths(args.lower))
        l_chans = parse_slice(args.lower_chans, lower.nchan)
        bank: guppi_raw.BankPair | guppi_raw.Scan = guppi_raw.BankPair(
            upper, lower, u_chans, l_chans
        )
        chans_arg = None
    else:
        bank = upper
        chans_arg = u_chans

    bw_sub = abs(float(upper.blocks[0].header["CHAN_BW"]))
    t_p = args.t_p if args.t_p is not None else float(args.n_p) / (bw_sub * 1e6)
    edges = np.linspace(args.dm_min, args.dm_max, args.dm_segments + 1)
    seg_results: list[dict[str, Any]] = []
    all_cands: list[dict[str, Any]] = []

    for iseg in range(args.dm_segments):
        d0, d1 = float(edges[iseg]), float(edges[iseg + 1])
        opts = SearchOptions(
            dm_min=d0,
            dm_max=d1,
            t_p=t_p,
            max_boxcar=args.max_boxcar,
            detect_thresh=args.thresh,
            backend=args.backend,
            nthreads=args.nthreads,
            device=args.device,
            lower_sideband=not args.upper_sideband,
            skewed_input=not args.no_skew,
            max_memory_bytes=int(args.max_memory_gib * 1024**3),
            rfi_enabled=not args.no_rfi,
            start_block=args.start_block,
            nblocks=args.nblocks,
            chans=chans_arg,
        )
        res = run_search(bank, opts)
        seg_results.append(res)
        all_cands.extend(res["candidates"])
        live_pct = 100.0 * res["mean_live_frac"]
        sys.stdout.write(
            f"[seg {iseg + 1}/{args.dm_segments} DM {d0:.2f}-{d1:.2f}] "
            f"n_p={res['n_p']} tsamp={res['tsamp_us']:.2f}us "
            f"blocks={res['search_blocks']} exposure={res['exposure_s']:.2f}s "
            f"live={live_pct:.1f}% notches={res['mean_notches']:.0f} "
            f"wall={res['wall_s']:.2f}s "
            f"(io={res['io_s']:.2f}s fb={res['filterbank_s']:.2f}s "
            f"rfi={res['standin_rfi_s']:.2f}s search={res['search_s']:.2f}s) "
            f"RTF={res['rtf_wall']:.2f}x (compute={res['rtf_compute']:.2f}x) "
            f"cands={res['ncandidates']}\n"
        )
        sys.stdout.flush()

    all_cands.sort(key=lambda c: c["snr"], reverse=True)
    if all_cands:
        sys.stdout.write("Top candidates (owned rows):\n")
        for c in all_cands[:15]:
            sys.stdout.write(
                f"  SNR={c['snr']:7.2f}  DM={c['dm']:8.3f}  "
                f"t_ref={c['t_ref_s']:9.4f}s  w={c['width_samples']:4d} "
                f"({c['width_ms']:.3f} ms)\n"
            )
        sys.stdout.flush()

    _write_outputs(args.out_csv, args.out_json, seg_results, all_cands)


if __name__ == "__main__":
    main()
