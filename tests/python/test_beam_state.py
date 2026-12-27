"""Swappable BeamState and multibeam regression tests across all 7 intensity engines."""

from __future__ import annotations

import copy
import ctypes
import pickle

import numpy as np
import pytest

from dmtlib import (
    DDMT,
    DDMTFFT,
    FDMT,
    FDMTFFT,
    SDMT,
    BeamState,
    BeamStorage,
    BoxcarConfig,
    DDMTPlan,
    FDMTBoxcar,
    FDMTFFTBoxcar,
    FDMTPlan,
    add_frb_track,
)

from ._helpers import assert_same_candidates


class _CudaArray:
    """Minimal ``__cuda_array_interface__`` array for GPU tests.

    It uses the driver, in the context of an engine made before it: loading a
    CUDA runtime here can keep PyTorch from finding its own later.
    """

    _drv = None

    @classmethod
    def drv(cls) -> ctypes.CDLL:
        if cls._drv is None:
            lib = ctypes.CDLL("libcuda.so.1")
            ptr, size = ctypes.c_void_p, ctypes.c_size_t
            lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ptr), size]
            lib.cuMemFree_v2.argtypes = [ptr]
            lib.cuMemcpyHtoD_v2.argtypes = [ptr, ptr, size]
            lib.cuMemcpyDtoH_v2.argtypes = [ptr, ptr, size]
            cls._drv = lib
        return cls._drv

    def __init__(
        self, shape: tuple[int, ...], dtype: np.dtype, host: np.ndarray | None = None
    ):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        ptr = ctypes.c_void_p()
        if self.nbytes > 0:
            err = self.drv().cuMemAlloc_v2(ctypes.byref(ptr), self.nbytes)
            assert err == 0, f"cuMemAlloc failed: {err}"
        self._ptr = ptr.value or 0
        if host is not None and self.nbytes > 0:
            arr = np.ascontiguousarray(host, dtype=self.dtype)
            err = self.drv().cuMemcpyHtoD_v2(self._ptr, arr.ctypes.data, self.nbytes)
            assert err == 0, f"cuMemcpyHtoD failed: {err}"

    @property
    def __cuda_array_interface__(self) -> dict:
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self._ptr, False),
            "version": 3,
        }

    def to_host(self) -> np.ndarray:
        self.drv().cuCtxSynchronize()
        out = np.empty(self.shape, dtype=self.dtype)
        if self.nbytes > 0:
            err = self.drv().cuMemcpyDtoH_v2(out.ctypes.data, self._ptr, self.nbytes)
            assert err == 0, f"cuMemcpyDtoH failed: {err}"
        return out

    def __del__(self):
        if getattr(self, "_ptr", 0):
            self.drv().cuMemFree_v2(self._ptr)
            self._ptr = 0


@pytest.mark.parametrize("cls", [DDMT, SDMT, DDMTFFT])
def test_beam_state_ddmt_family_cpu(cls) -> None:
    rng = np.random.default_rng(42)
    nchans, nsamps, nbeams = 16, 128, 4
    plan = DDMTPlan(1200.0, 1500.0, nchans, 1e-3, 20.0, 2.0)

    shared = cls(plan, nthreads=1, nbeams=1, backend="cpu")
    est = cls.estimate_memory(plan, nsamps, nthreads=1, nbeams=1, backend="cpu")
    assert est.beam_state_bytes == shared.beam_state_bytes
    assert est.beam_swap_slots_bytes == 0

    states = shared.create_beam_states(nbeams)
    assert len(states) == nbeams
    assert all(isinstance(s, BeamState) and bool(s) for s in states)
    solos = [cls(plan, nthreads=1, nbeams=1, backend="cpu") for _ in range(nbeams)]

    for blk in range(2):
        wf = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
        got = shared.execute_batch(wf, states)
        for b in range(nbeams):
            ref = solos[b].execute(wf[b])
            np.testing.assert_array_equal(got[b], ref)
            assert states[b].stream_position == (blk + 1) * nsamps

    # Save / reload checkpoint mid-stream
    blob = states[2].save()
    assert isinstance(blob, bytes)
    assert len(blob) == states[2].serialized_bytes
    reloaded = shared.load_beam_state(blob)
    wf_next = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    np.testing.assert_array_equal(
        shared.execute(wf_next, state=reloaded),
        solos[2].execute(wf_next),
    )

    # Copy / pickle must be forbidden
    with pytest.raises(TypeError):
        copy.copy(states[0])
    with pytest.raises(TypeError):
        copy.deepcopy(states[0])
    with pytest.raises(TypeError):
        pickle.dumps(states[0])


@pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
def test_beam_state_fdmt_family_cpu(cls) -> None:
    rng = np.random.default_rng(7)
    nchans, nsamps, nbeams = 32, 256, 3
    plan = FDMTPlan(1200.0, 1500.0, nchans, nsamps, 1e-3, 64, 0, 1, "valid")

    shared = cls(plan, use_box_smearing=True, nthreads=1, nbeams=1, backend="cpu")
    est = cls.estimate_memory(
        plan, use_box_smearing=True, nthreads=1, nbeams=1, backend="cpu"
    )
    assert est.beam_state_bytes == shared.beam_state_bytes

    states = shared.create_beam_states(nbeams)
    solos = [
        cls(plan, use_box_smearing=True, nthreads=1, nbeams=1, backend="cpu")
        for _ in range(nbeams)
    ]

    for _ in range(2):
        wf = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
        got = shared.execute_batch(wf, states)
        for b in range(nbeams):
            np.testing.assert_array_equal(got[b], solos[b].execute(wf[b]))

    # execute_tail on beam 0 ends only beam 0
    tail = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    np.testing.assert_array_equal(
        shared.execute_tail(tail, 80, state=states[0]),
        solos[0].execute_tail(tail, 80),
    )
    assert states[0].ended
    assert not states[1].ended
    with pytest.raises(RuntimeError):
        shared.execute(tail, state=states[0])

    # Beam 1 continues normally
    np.testing.assert_array_equal(
        shared.execute(tail, state=states[1]),
        solos[1].execute(tail),
    )
    shared.reset_history(states[0])
    assert not states[0].ended


def test_beam_state_fdmt_boxcar_cpu_masks_and_owned_result() -> None:
    rng = np.random.default_rng(99)
    nchans, nsamps, nbeams = 32, 512, 3
    plan = FDMTPlan(1200.0, 1500.0, nchans, nsamps, 1e-3, 64, 0, 1, "valid")
    cfg = BoxcarConfig(max_boxcar=16, wtsp=1.5, detect_thresh=5.5, per_call_masks=True)

    shared = FDMTBoxcar(plan, cfg, backend="cpu")
    est = FDMTBoxcar.estimate_memory(plan, cfg, backend="cpu")
    assert est.beam_state_bytes == shared.beam_state_bytes

    states = shared.create_beam_states(nbeams)
    solos = [FDMTBoxcar(plan, cfg, backend="cpu") for _ in range(nbeams)]

    wf = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
    masks = np.ones((nbeams, nchans), dtype=np.uint8)
    for b in range(nbeams):
        add_frb_track(wf[b], plan, 6 + b * 5, 3.0, 150 + b * 20, 4)
        masks[b, b * 3] = 0

    assert states[0].payload_bytes == shared.beam_state_bytes
    assert states[0].candidate_frontier == 0

    results = shared.execute_batch(wf, states, masks)
    assert len(results) == nbeams
    # Verify state.result returns an owned copy that survives subsequent calls.
    snap0 = states[0].result
    assert snap0 is not None
    snap0_copy = snap0.candidates.copy()
    for b in range(nbeams):
        ref = solos[b].execute(wf[b], masks[b])
        assert_same_candidates(results[b].candidates, ref.candidates)
        assert_same_candidates(states[b].result.candidates, ref.candidates)
        assert states[b].candidate_frontier == solos[b].candidate_frontier

    # Non-contiguous / negative-stride checkpoint buffer rejected cleanly.
    blob0 = np.frombuffer(states[0].save(), dtype=np.uint8)
    with pytest.raises(ValueError, match="C-contiguous"):
        shared.load_beam_state(blob0[::-1])

    # Mutate states[0] via drain and verify prior snap0 is unchanged!
    d0 = shared.drain(wf[0], n_tail=200, kill_mask=masks[0], state=states[0])
    ref_d0 = solos[0].drain(wf[0], n_tail=200, kill_mask=masks[0])
    assert_same_candidates(d0.candidates, ref_d0.candidates)
    assert states[0].ended
    np.testing.assert_array_equal(snap0.candidates, snap0_copy)

    # Resetting restores candidate_frontier == 0.
    shared.reset_history(states[0])
    assert states[0].candidate_frontier == 0


def test_beam_state_fdmt_fft_boxcar_cpu() -> None:
    rng = np.random.default_rng(123)
    nchans, nsamps, nbeams = 16, 512, 3
    plan = FDMTPlan(1200.0, 1500.0, nchans, nsamps, 1e-3, 32, 0, 1, "valid")
    cfg = BoxcarConfig(max_boxcar=16, detect_thresh=5.5)

    shared = FDMTFFTBoxcar(plan, cfg, backend="cpu")
    states = shared.create_beam_states(nbeams)
    solos = [
        FDMTFFTBoxcar(plan, cfg, backend="cpu") for _ in range(nbeams)
    ]

    wf = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
    for b in range(nbeams):
        add_frb_track(wf[b], plan, 4 + b * 4, 3.0, 180, 4)

    results = shared.execute_batch(wf, states)
    for b in range(nbeams):
        ref = solos[b].execute(wf[b])
        assert_same_candidates(results[b].candidates, ref.candidates)
        assert_same_candidates(
            shared.drain(state=states[b]).candidates, solos[b].drain().candidates
        )


def _check_batch_time_major(cls, backend: str, *, device: bool) -> None:
    rng = np.random.default_rng(31)
    nchans, nsamps, nbeams = 16, 128, 3
    if cls is FDMTFFT:
        plan = FDMTPlan(1200.0, 1500.0, nchans, nsamps, 1e-3, 32, 0, 1, "valid")
        kw = {"nbits": 8}
    else:
        plan = DDMTPlan(1200.0, 1500.0, nchans, 1e-3, 20.0, 2.0, nbits=8)
        kw = {"nsamps": nsamps}
    tm = rng.integers(0, 256, size=(2, nbeams, nsamps, nchans), dtype=np.uint8)

    shared = cls(plan, nbeams=1, backend=backend)
    states = shared.create_beam_states(nbeams)
    solos = [cls(plan, nbeams=1, backend=backend) for _ in range(nbeams)]
    for block in tm:
        want = np.stack(
            [
                eng.execute_time_major(beam, **kw)
                for eng, beam in zip(solos, block, strict=True)
            ]
        )
        if device:
            out = _CudaArray(want.shape, want.dtype)
            shared.execute_batch_time_major(
                _CudaArray(block.shape, block.dtype, block), states, out=out, **kw
            )
            got = out.to_host()
        else:
            got = shared.execute_batch_time_major(block, states, **kw)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("cls", [DDMT, SDMT, DDMTFFT, FDMTFFT])
def test_execute_batch_time_major_cpu(cls) -> None:
    _check_batch_time_major(cls, "cpu", device=False)


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("cls", [DDMT, SDMT, DDMTFFT, FDMTFFT])
def test_execute_batch_time_major_gpu(cls, device: bool, gpu_backend: str) -> None:
    if gpu_backend != "cuda":
        pytest.skip("CUDA array interface helper requires cuda backend")
    _check_batch_time_major(cls, gpu_backend, device=device)


def test_execute_batch_without_beams_checks_the_shape() -> None:
    nchans = 32
    fdmt = FDMT(1000.0, 1500.0, nchans, 128, 1e-3, 16)
    wf = np.empty((0, nchans, 999), dtype=np.uint8)
    with pytest.raises(ValueError, match="must have shape"):
        fdmt.execute_batch(wf, [], nbits=3)
    for nbits, nsamps in ((8, 0), (32, 5)):
        ddmt = DDMT(1000.0, 1500.0, nchans, 1e-3, 20.0, 1.0, nbits=nbits)
        with pytest.raises(ValueError, match="must have shape"):
            ddmt.execute_batch(wf, [], nsamps=nsamps)
    # A float batch may have any length.
    assert ddmt.execute_batch(wf.astype(np.float32), []).shape[0] == 0


def test_beam_state_gpu_mixed_storage_and_device_arrays(gpu_backend: str) -> None:
    if gpu_backend != "cuda":
        pytest.skip("CUDA array interface helper requires cuda backend")
    rng = np.random.default_rng(2026)
    nchans, nsamps = 32, 256
    storages = [
        BeamStorage.DEVICE,
        BeamStorage.PINNED_HOST,
        BeamStorage.HOST,
        BeamStorage.PINNED_HOST,
    ]
    nbeams = len(storages)

    # 1. FDMTBoxcar GPU mixed storage + device array execute_batch
    plan = FDMTPlan(1200.0, 1500.0, nchans, 512, 1e-3, 64, 0, 1, "valid")
    cfg = BoxcarConfig(max_boxcar=16, wtsp=1.5, detect_thresh=5.5, per_call_masks=True)
    shared_box = FDMTBoxcar(plan, cfg, backend=gpu_backend)
    est_box = FDMTBoxcar.estimate_memory(plan, cfg, backend=gpu_backend)
    assert est_box.beam_state_bytes == shared_box.beam_state_bytes
    assert est_box.beam_swap_slots_bytes == 2 * shared_box.beam_state_bytes

    states = [shared_box.create_beam_state(s) for s in storages]
    solos = [
        FDMTBoxcar(plan, cfg, backend=gpu_backend) for _ in range(nbeams)
    ]
    wf = rng.standard_normal((nbeams, nchans, 512), dtype=np.float32)
    for b in range(nbeams):
        add_frb_track(wf[b], plan, 6 + b * 4, 3.0, 150, 4)
    d_wf = _CudaArray(wf.shape, wf.dtype, wf)
    res_batch = shared_box.execute_batch(d_wf, states)
    for b in range(nbeams):
        ref = solos[b].execute(wf[b])
        assert_same_candidates(res_batch[b].candidates, ref.candidates)

    # 2. Legacy multibeam device-array parity for FDMTBoxcar & SDMT (nbeams=4)
    multi_box = FDMTBoxcar(plan, cfg, nbeams=nbeams, backend=gpu_backend)
    r_dev = multi_box.execute(d_wf)
    multi_box_h = FDMTBoxcar(plan, cfg, nbeams=nbeams, backend=gpu_backend)
    r_host = multi_box_h.execute(wf)
    assert_same_candidates(r_dev.candidates, r_host.candidates)

    dd_plan = DDMTPlan(1200.0, 1500.0, nchans, 1e-3, 40.0, 4.0)
    sdmt_multi = SDMT(dd_plan, nthreads=1, nbeams=nbeams, backend=gpu_backend)
    wf_dd = rng.standard_normal((nbeams, nchans, nsamps), dtype=np.float32)
    d_dd_in = _CudaArray(wf_dd.shape, wf_dd.dtype, wf_dd)
    ndm = len(dd_plan.dm_grid)
    nout = sdmt_multi.get_output_nsamps(nsamps)
    d_dd_out = _CudaArray((nbeams, ndm, nout), np.float32)
    sdmt_multi.execute(d_dd_in, out=d_dd_out)
    sdmt_ref = SDMT(dd_plan, nthreads=1, nbeams=nbeams, backend=gpu_backend)
    np.testing.assert_array_equal(d_dd_out.to_host(), sdmt_ref.execute(wf_dd))

    # 3. DDMT + FDMT + FDMTFFT + DDMTFFT + FDMTFFTBoxcar GPU mixed-storage quick check
    for cls in (DDMT, SDMT, DDMTFFT):
        eng = cls(dd_plan, nthreads=1, nbeams=1, backend=gpu_backend)
        sts = [eng.create_beam_state(s) for s in storages]
        sl = [
            cls(dd_plan, nthreads=1, nbeams=1, backend=gpu_backend)
            for _ in range(nbeams)
        ]
        got = eng.execute_batch(wf_dd, sts)
        for b in range(nbeams):
            np.testing.assert_array_equal(got[b], sl[b].execute(wf_dd[b]))

    for cls in (FDMT, FDMTFFT):
        eng = cls(
            plan, use_box_smearing=True, nthreads=1, nbeams=1, backend=gpu_backend
        )
        sts = [eng.create_beam_state(s) for s in storages]
        sl = [
            cls(plan, use_box_smearing=True, nthreads=1, nbeams=1, backend=gpu_backend)
            for _ in range(nbeams)
        ]
        got = eng.execute_batch(wf, sts)
        for b in range(nbeams):
            np.testing.assert_array_equal(got[b], sl[b].execute(wf[b]))

    fft_box = FDMTFFTBoxcar(
        FDMTPlan(1200.0, 1500.0, 16, 512, 1e-3, 32, 0, 1, "valid"),
        BoxcarConfig(max_boxcar=16, detect_thresh=5.5),
        backend=gpu_backend,
    )
    sts = [fft_box.create_beam_state(s) for s in storages]
    wf16 = rng.standard_normal((nbeams, 16, 512), dtype=np.float32)
    r_fb = fft_box.execute_batch(wf16, sts)
    assert len(r_fb) == nbeams
    for b in range(nbeams):
        solo = FDMTFFTBoxcar(
            FDMTPlan(1200.0, 1500.0, 16, 512, 1e-3, 32, 0, 1, "valid"),
            BoxcarConfig(max_boxcar=16, detect_thresh=5.5),
            backend=gpu_backend,
        )
        r_solo = solo.execute(wf16[b])
        assert len(r_fb[b].candidates) == len(r_solo.candidates)
        if len(r_solo.candidates) > 0:
            np.testing.assert_array_equal(r_fb[b].candidates, r_solo.candidates)
