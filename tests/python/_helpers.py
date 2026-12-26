"""Shared test helpers for the Python test suite."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import dmtlib

if TYPE_CHECKING:
    from collections.abc import Callable

_CANDIDATE_SORT_FIELDS = [
    "beam_idx",
    "subband_level",
    "subband_idx",
    "dm_idx",
    "filter_idx",
    "begin_sample",
    "end_sample",
    "peak_sample",
]


def pack_lsb_first(values: np.ndarray, nbits: int) -> np.ndarray:
    """Pack unsigned ``nbits``-wide samples along the last axis, LSB-first."""
    if nbits == 8:
        return np.ascontiguousarray(values, dtype=np.uint8)
    if nbits == 16:
        return (
            np.ascontiguousarray(values, dtype="<u2")
            .view(np.uint8)
            .reshape(*values.shape[:-1], 2 * values.shape[-1])
        )
    per_byte = 8 // nbits
    nsamps = values.shape[-1]
    row_bytes = (nsamps * nbits + 7) // 8
    lead = values.shape[:-1]
    padded = np.zeros((*lead, row_bytes * per_byte), dtype=np.uint32)
    padded[..., :nsamps] = values
    shifts = np.arange(per_byte, dtype=np.uint32) * nbits
    lanes = padded.reshape(*lead, row_bytes, per_byte) << shifts
    return lanes.sum(axis=-1).astype(np.uint8)


def sorted_candidates(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate and canonically sort structured candidate arrays."""
    return np.sort(np.concatenate(parts), order=_CANDIDATE_SORT_FIELDS)


def assert_candidates_match(
    got: np.ndarray, want: np.ndarray, snr_rtol: float = 0.0
) -> None:
    """Every field equal, ``snr`` to ``snr_rtol``; both arrays in the same order."""
    assert len(got) == len(want)
    for name in want.dtype.names:
        if name == "snr" and snr_rtol > 0:
            np.testing.assert_allclose(got[name], want[name], rtol=snr_rtol)
        else:
            np.testing.assert_array_equal(got[name], want[name])


def assert_same_candidates(got: np.ndarray, want: np.ndarray) -> None:
    """The same candidates, in any order."""
    assert_candidates_match(sorted_candidates([got]), sorted_candidates([want]))


def two_stage_block(
    plan: dmtlib.CohFDMTPlan,
    block_nsamps: int,
    dm_ref: float,
    dm_true: float,
    backend: str,
    seed: int,
) -> tuple[dmtlib.BasebandDechirp, np.ndarray]:
    """A pre-dechirp engine for a second stage with ``plan``, and one raw block
    for it: noise and a pulse in the middle of the second stage's output."""
    band = (plan.f_center, plan.bw_sub, plan.nsub, dm_ref)
    req_in = dmtlib.BasebandDechirp.required_block_nsamps(*band, block_nsamps)
    cfg = dmtlib.BasebandDechirpConfig(*band, block_nsamps=req_in)
    dc = dmtlib.BasebandDechirp(cfg, nthreads=1, backend=backend)
    offsets = dc.subband_read_offsets
    t_fmin = (
        dc.output_time_offset
        + plan.output_time_offset
        + 0.5 * plan.output_nsamps * plan.tsamp
    )
    t_inf = t_fmin - dm_true / 2.41e-4 / (plan.f_min**2)
    v = dmtlib.simulate_baseband(
        plan.f_center,
        plan.bw_sub,
        plan.nsub,
        req_in + int(offsets.max()),
        [(dm_true, t_inf, 1.5e4, 0.0)],
        noise_sigma=16.0,
        seed=seed,
        nthreads=1,
    )
    skewed = np.empty((2, plan.nsub, req_in), dtype=np.complex64)
    for s, off in enumerate(offsets.astype(int)):
        skewed[:, s, :] = v[:, s, off : off + req_in]
    return dc, dmtlib.pack_baseband(skewed, cfg.format, 1.0)


def check_overlap_rejected(
    backend: str,
    asarray: Callable = np.asarray,
    synchronize: Callable = lambda: None,
) -> None:
    """FDMT and DDMT engines: overlapping input and out= views raise ValueError;
    adjacent views work."""
    nchans, nsamps = 16, 64
    plan = dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, 8)
    in_n, out_n = nchans * nsamps, plan.dmt_size
    buf = asarray(np.zeros(in_n + out_n, dtype=np.float32))
    wf = buf[:in_n].reshape(nchans, nsamps)
    overlap = buf[in_n - 4 : in_n - 4 + out_n]
    for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
        eng = cls(plan, nthreads=1, backend=backend)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute(wf, out=overlap)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute_tail(wf, nsamps // 2, out=overlap)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.reset(wf, dmt=overlap)
        got = eng.execute(wf, out=buf[in_n : in_n + out_n])
        synchronize()
        assert got.shape == (plan.dmt_ndms, plan.dmt_nsamps)

    dms = np.array([0.0, 1.0], dtype=np.float32)
    nsamps = 256
    in_n = nchans * nsamps
    for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
        eng = cls(1000.0, 1500.0, nchans, 0.001, dms, nthreads=1, backend=backend)
        nout = eng.get_output_nsamps(nsamps)
        assert nout > 0
        out_n = len(dms) * nout
        buf = asarray(np.zeros(in_n + out_n, dtype=np.float32))
        wf = buf[:in_n].reshape(nchans, nsamps)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute(wf, out=buf[in_n - 2 : in_n - 2 + out_n])
        got = eng.execute(wf, out=buf[in_n : in_n + out_n])
        synchronize()
        assert got.shape == (len(dms), nout)


def check_tail_matches_one_pass(
    make: Callable,
    nsamps: int,
    nbits: int,
    rtol: float,
    atol: float,
    *,
    tail_ends_history: bool = False,
) -> None:
    """Whole blocks then a short tail give the single pass's samples, and the
    tail ends the stream. ``make(nsamps)`` builds a 16-channel engine."""
    nchans, tail, nblocks = 16, 23, 3
    total = nblocks * nsamps + tail
    values = np.random.default_rng(5).integers(0, 256, (nchans, total))
    data = values.astype(np.uint8 if nbits else np.float32)
    kw = {"nbits": nbits} if nbits else {}
    want = make(total).execute(data, **kw)
    stream = make(nsamps)
    parts = [
        stream.execute(np.ascontiguousarray(data[:, k : k + nsamps]), **kw)
        for k in range(0, nblocks * nsamps, nsamps)
    ]
    block = np.full((nchans, nsamps), 255, dtype=data.dtype)  # padding
    block[:, :tail] = data[:, nblocks * nsamps :]
    last = stream.execute_tail(block, tail, **kw)
    got = np.concatenate([*parts, last[:, :tail]], axis=1)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)
    with pytest.raises(RuntimeError, match="execute_tail"):
        stream.execute(block, **kw)
    if tail_ends_history:
        with pytest.raises(RuntimeError, match="execute_tail"):
            stream.save_history()
    stream.reset_history()
    with pytest.raises(ValueError, match="n_tail"):
        stream.execute_tail(block, 0, **kw)
