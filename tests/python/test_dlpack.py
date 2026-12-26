"""Device-memory inputs and outputs of the engines.

Each test runs one engine on device arrays and compares with the same engine
type fed NumPy arrays on the same backend. The device arrays come from every
installed array library: CuPy and PyTorch (DLPack) and Numba (CUDA array
interface only); each test runs once per library through the small `Lib`
adapters below.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
from typing import TYPE_CHECKING, Any

import dmtlib
import numpy as np
import pytest

from dmtlib import DDMT, DDMTFFT, FDMT, FDMTFFT, SDMT, CohFDMT

try:
    from ._helpers import pack_lsb_first
except ImportError:
    from _helpers import pack_lsb_first

if TYPE_CHECKING:
    from collections.abc import Iterator


class Lib:
    """The parts of a device-array library the tests use (CUDA device 0)."""

    name = ""

    def asarray(self, a: np.ndarray) -> Any:  # noqa: ANN401
        raise NotImplementedError

    def get(self, a: Any) -> np.ndarray:  # noqa: ANN401
        raise NotImplementedError

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:  # noqa: ANN401
        raise NotImplementedError

    def astype(self, a: Any, dtype: Any) -> Any:  # noqa: ANN401
        raise NotImplementedError

    def ptr(self, a: Any) -> int:  # noqa: ANN401
        raise NotImplementedError

    def is_array(self, a: Any) -> bool:  # noqa: ANN401
        raise NotImplementedError

    def stream(self) -> Any:  # noqa: ANN401
        """A new non-blocking stream."""
        raise NotImplementedError

    def use(self, stream: Any) -> contextlib.AbstractContextManager[Any]:  # noqa: ANN401
        """Make ``stream`` the library's current stream."""
        raise NotImplementedError

    def handle(self, stream: Any) -> int:  # noqa: ANN401
        raise NotImplementedError

    def default_stream(self) -> Any:  # noqa: ANN401
        raise NotImplementedError

    def synchronize(self) -> None:
        raise NotImplementedError

    def used_bytes(self) -> int | None:
        """Bytes this library has allocated, or None when it cannot tell."""
        raise NotImplementedError

    def full(self, shape: int | tuple[int, ...], value: float, dtype: Any) -> Any:  # noqa: ANN401
        return self.asarray(np.full(shape, value, dtype=dtype))


class CuPy(Lib):
    name = "cupy"

    def __init__(self) -> None:
        import cupy  # noqa: PLC0415

        self.cp = cupy

    def asarray(self, a: np.ndarray) -> Any:  # noqa: ANN401
        return self.cp.asarray(a)

    def get(self, a: Any) -> np.ndarray:  # noqa: ANN401
        return a.get()

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:  # noqa: ANN401
        return self.cp.empty(shape, dtype=dtype)

    def astype(self, a: Any, dtype: Any) -> Any:  # noqa: ANN401
        return a.astype(dtype)

    def ptr(self, a: Any) -> int:  # noqa: ANN401
        return a.data.ptr

    def is_array(self, a: Any) -> bool:  # noqa: ANN401
        return isinstance(a, self.cp.ndarray)

    def stream(self) -> Any:  # noqa: ANN401
        return self.cp.cuda.Stream(non_blocking=True)

    def use(self, stream: Any) -> contextlib.AbstractContextManager[Any]:  # noqa: ANN401
        return stream

    def handle(self, stream: Any) -> int:  # noqa: ANN401
        return stream.ptr

    def default_stream(self) -> Any:  # noqa: ANN401
        return self.cp.cuda.Stream.null

    def synchronize(self) -> None:
        self.cp.cuda.Device().synchronize()

    def used_bytes(self) -> int:
        return self.cp.get_default_memory_pool().used_bytes()


class Torch(Lib):
    name = "torch"

    def __init__(self) -> None:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            pytest.skip("torch has no CUDA device")
        self.torch = torch

    def dtype(self, dtype: Any) -> Any:  # noqa: ANN401
        return getattr(self.torch, np.dtype(dtype).name)

    def asarray(self, a: np.ndarray) -> Any:  # noqa: ANN401
        return self.torch.as_tensor(np.ascontiguousarray(a), device="cuda")

    def get(self, a: Any) -> np.ndarray:  # noqa: ANN401
        return a.cpu().numpy()

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:  # noqa: ANN401
        return self.torch.empty(shape, dtype=self.dtype(dtype), device="cuda")

    def astype(self, a: Any, dtype: Any) -> Any:  # noqa: ANN401
        return a.to(self.dtype(dtype))

    def ptr(self, a: Any) -> int:  # noqa: ANN401
        return a.data_ptr()

    def is_array(self, a: Any) -> bool:  # noqa: ANN401
        return isinstance(a, self.torch.Tensor)

    def stream(self) -> Any:  # noqa: ANN401
        return self.torch.cuda.Stream()

    def use(self, stream: Any) -> contextlib.AbstractContextManager[Any]:  # noqa: ANN401
        return self.torch.cuda.stream(stream)

    def handle(self, stream: Any) -> int:  # noqa: ANN401
        return stream.cuda_stream

    def default_stream(self) -> Any:  # noqa: ANN401
        return self.torch.cuda.default_stream()

    def synchronize(self) -> None:
        self.torch.cuda.synchronize()

    def used_bytes(self) -> int:
        return self.torch.cuda.memory_allocated()


class Numba(Lib):
    """Numba device arrays: ``__cuda_array_interface__`` only, no DLPack."""

    name = "numba"

    def __init__(self) -> None:
        with warnings.catch_warnings():
            # numba-cuda 0.30 trips a NumPy 2.5 deprecation on import.
            warnings.simplefilter("ignore", DeprecationWarning)
            from numba import cuda  # noqa: PLC0415

        if not cuda.is_available():
            pytest.skip("numba has no CUDA device")
        self.cuda = cuda

    def asarray(self, a: np.ndarray) -> Any:  # noqa: ANN401
        return self.cuda.to_device(np.ascontiguousarray(a))

    def get(self, a: Any) -> np.ndarray:  # noqa: ANN401
        return a.copy_to_host()

    def empty(self, shape: int | tuple[int, ...], dtype: Any) -> Any:  # noqa: ANN401
        return self.cuda.device_array(shape, dtype=dtype)

    def astype(self, a: Any, dtype: Any) -> Any:  # noqa: ANN401
        return self.asarray(self.get(a).astype(dtype))

    def ptr(self, a: Any) -> int:  # noqa: ANN401
        return a.__cuda_array_interface__["data"][0]

    def is_array(self, a: Any) -> bool:  # noqa: ANN401
        return self.cuda.is_cuda_array(a) and not hasattr(a, "__dlpack__")

    def stream(self) -> Any:  # noqa: ANN401
        return self.cuda.stream()

    def use(self, stream: Any) -> contextlib.AbstractContextManager[Any]:  # noqa: ANN401, ARG002
        return contextlib.nullcontext()  # Numba has no current stream

    def handle(self, stream: Any) -> int:  # noqa: ANN401
        handle = stream.handle
        return int(getattr(handle, "value", handle) or 0)

    def default_stream(self) -> Any:  # noqa: ANN401
        return self.cuda.default_stream()

    def synchronize(self) -> None:
        self.cuda.synchronize()

    def used_bytes(self) -> int | None:
        # Numba has no allocator count of its own; the device-wide free
        # memory races with other processes (parallel pytest workers).
        return None


LIBS = {"cupy": CuPy, "torch": Torch, "numba": Numba}


@pytest.fixture
def cuda(gpu_backend: str) -> str:
    if gpu_backend != "cuda":
        pytest.skip("the device arrays here are CUDA arrays")
    return gpu_backend


@pytest.fixture(params=list(LIBS))
def xp(request: pytest.FixtureRequest, cuda: str) -> Lib:  # noqa: ARG001
    """Each installed device-array library in turn."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pytest.importorskip(request.param)
    return LIBS[request.param]()


class StreamProtocol:
    """A bare CUDA stream protocol (``__cuda_stream__``) object."""

    def __init__(self, handle: int) -> None:
        self.handle = handle

    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, self.handle)


FDMT_ARGS = (1000.0, 1500.0, 64, 256, 0.001, 40)


class TestFDMT:
    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_execute_matches_host(self, cls: type, cuda: str, xp: Lib) -> None:
        wf = np.random.default_rng(0).standard_normal((64, 256), dtype=np.float32)
        want = cls(*FDMT_ARGS, backend=cuda).execute(wf)
        got = cls(*FDMT_ARGS, backend=cuda).execute(xp.asarray(wf))
        assert xp.is_array(got)
        assert tuple(got.shape) == want.shape
        np.testing.assert_array_equal(xp.get(got), want)

    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_transposed_input_is_rejected(self, cls: type, cuda: str, xp: Lib) -> None:
        engine = cls(*FDMT_ARGS, backend=cuda)
        wf_t = xp.asarray(np.zeros((256, 64), dtype=np.float32))
        packed_t = xp.asarray(np.zeros((256, 64), dtype=np.uint8))
        with pytest.raises(ValueError, match="shape"):
            engine.execute(wf_t)
        with pytest.raises(ValueError, match="shape"):
            engine.execute(packed_t, nbits=8)
        with pytest.raises(ValueError, match="shape"):
            engine.reset(wf_t)
        with pytest.raises(ValueError, match="shape"):
            engine.reset(packed_t, nbits=8)
        for ddmt_cls in (DDMT, DDMTFFT):
            dms = np.array([0.0, 10.0], dtype=np.float32)
            dd = ddmt_cls(1000.0, 1500.0, 64, 0.001, dms, nbits=8, backend=cuda)
            with pytest.raises(ValueError, match="shape"):
                dd.execute(packed_t, nsamps=256)

    def test_out_is_written_in_place(self, cuda: str, xp: Lib) -> None:
        fdmt = FDMT(*FDMT_ARGS, backend=cuda)
        wf = xp.asarray(np.random.default_rng(1).standard_normal((64, 256), np.float32))
        out = xp.full(fdmt.plan.dmt_size + 7, -1.0, dtype=np.float32)
        used = xp.used_bytes()
        got = fdmt.execute(wf, out=out)
        if used is not None:
            assert xp.used_bytes() == used  # no copy of the input or output
        assert xp.ptr(got) == xp.ptr(out)
        assert tuple(got.shape) == (fdmt.plan.dmt_ndms, fdmt.plan.dmt_nsamps)
        assert float(out[-1]) == -1.0
        np.testing.assert_array_equal(xp.get(got), FDMT(*FDMT_ARGS).execute(xp.get(wf)))

    def test_input_is_not_copied(self, cuda: str, xp: Lib) -> None:
        # A view at an offset into a larger allocation is read in place.
        fdmt = FDMT(*FDMT_ARGS, backend=cuda)
        big = np.random.default_rng(2).standard_normal((65, 256), dtype=np.float32)
        view = xp.asarray(big)[1:]
        np.testing.assert_array_equal(
            xp.get(fdmt.execute(view)),
            FDMT(*FDMT_ARGS, backend=cuda).execute(big[1:]),
        )

    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_beams_and_packed(self, cls: type, cuda: str, xp: Lib) -> None:
        values = np.random.default_rng(3).integers(0, 4, (2, 64, 256))
        packed = pack_lsb_first(values, 2)
        host = cls(*FDMT_ARGS, nbeams=2, backend=cuda)
        dev = cls(*FDMT_ARGS, nbeams=2, backend=cuda)
        got = dev.execute(xp.asarray(packed), nbits=2)
        assert tuple(got.shape) == (2, dev.plan.dmt_ndms, dev.plan.dmt_nsamps)
        np.testing.assert_array_equal(xp.get(got), host.execute(packed, nbits=2))
        with pytest.raises(TypeError):
            dev.execute(xp.asarray(packed), 2)

    def test_streams(self, cuda: str, xp: Lib) -> None:
        # "roll" mode keeps no history, so every call gives the same result.
        fdmt = FDMT(*FDMT_ARGS, mode="roll", backend=cuda)
        wf = np.random.default_rng(4).standard_normal((64, 256), dtype=np.float32)
        want = FDMT(*FDMT_ARGS, mode="roll", backend=cuda).execute(wf)
        stream = xp.stream()
        with xp.use(stream):  # default: the library's current stream
            d_wf = xp.asarray(wf)
            got = fdmt.execute(d_wf)
        xp.synchronize()
        np.testing.assert_array_equal(xp.get(got), want)
        handle = xp.handle(stream)
        for s in (
            stream,
            handle,
            StreamProtocol(handle),
            xp.default_stream(),
            0,
        ):
            got = fdmt.execute(d_wf, stream=s)
            xp.synchronize()
            np.testing.assert_array_equal(xp.get(got), want)

    def test_errors(self, cuda: str, xp: Lib) -> None:
        fdmt = FDMT(*FDMT_ARGS, backend=cuda)
        wf = xp.asarray(np.zeros((64, 256), dtype=np.float32))
        with pytest.raises(TypeError, match="float32"):
            fdmt.execute(xp.astype(wf, np.float64))
        with pytest.raises(ValueError, match="C-contiguous"):
            fdmt.execute(xp.empty((64, 512), np.float32)[:, ::2])
        with pytest.raises(TypeError, match="nbits"):
            fdmt.execute(xp.astype(wf, np.uint8))
        with pytest.raises(ValueError, match="cpu backend"):
            FDMT(*FDMT_ARGS).execute(wf)
        with pytest.raises(ValueError, match="needs at least"):
            fdmt.execute(wf, out=xp.empty(10, np.float32))
        with pytest.raises(TypeError, match="out must be a float32"):
            fdmt.execute(wf, out=xp.empty(fdmt.plan.dmt_size, np.int32))
        with pytest.raises(TypeError, match="out must be a device array"):
            fdmt.execute(wf, out=np.empty(fdmt.plan.dmt_size, dtype=np.float32))
        with pytest.raises(TypeError):
            fdmt.execute(wf, stream="not a stream")

    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_stepper(self, cls: type, cuda: str, xp: Lib) -> None:
        wf = np.random.default_rng(5).integers(0, 4, (64, 256)).astype(np.float32)
        want = cls(*FDMT_ARGS, backend=cuda).execute(wf)
        eng = cls(*FDMT_ARGS, backend=cuda)
        stream = xp.stream()
        eng.reset(xp.asarray(wf), stream=stream)
        eng.advance(stream=stream)
        eng.advance_until_remaining(0)  # stays on the reset's stream
        got = eng.finalize()
        xp.synchronize()
        assert xp.is_array(got)
        np.testing.assert_allclose(xp.get(got), want, rtol=1e-5, atol=1e-4)
        # A host reset() afterwards goes back to NumPy results.
        eng.reset(wf)
        eng.advance_until_remaining(0)
        assert isinstance(eng.finalize(), np.ndarray)

    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_stepper_packed(self, cls: type, cuda: str, xp: Lib) -> None:
        packed = pack_lsb_first(np.random.default_rng(18).integers(0, 4, (64, 256)), 2)
        want = cls(*FDMT_ARGS, backend=cuda).execute(packed, nbits=2)
        eng = cls(*FDMT_ARGS, backend=cuda)
        with pytest.raises(TypeError):
            eng.reset(xp.asarray(packed), 2)
        eng.reset(xp.asarray(packed), nbits=2)
        eng.advance_until_remaining(0)
        got = eng.finalize()
        xp.synchronize()
        assert xp.is_array(got)
        np.testing.assert_allclose(xp.get(got), want, rtol=1e-5, atol=1e-4)

    def test_stepper_dmt_buffer(self, cuda: str, xp: Lib) -> None:
        fdmt = FDMT(*FDMT_ARGS, int_tree=False, backend=cuda)
        dmt = xp.empty(fdmt.plan.dmt_size, np.float32)
        fdmt.reset(xp.asarray(np.zeros((64, 256), dtype=np.float32)), dmt=dmt)
        fdmt.advance_until_remaining(0)
        assert xp.ptr(fdmt.finalize()) == xp.ptr(dmt)

    @pytest.mark.parametrize("cls", [FDMT, FDMTFFT])
    def test_history_round_trip(self, cls: type, cuda: str, xp: Lib) -> None:
        rng = np.random.default_rng(6)
        blocks = rng.standard_normal((2, 64, 256), dtype=np.float32)
        host = cls(*FDMT_ARGS, mode="valid", backend=cuda)
        host.execute(blocks[0])
        want = host.execute(blocks[1])

        first = cls(*FDMT_ARGS, mode="valid", backend=cuda)
        first.execute(xp.asarray(blocks[0]))
        hist = xp.empty(first.history_state_size(), np.float32)
        assert first.save_history(hist) is hist
        np.testing.assert_array_equal(xp.get(hist), host_history(cls, blocks[0], cuda))

        second = cls(*FDMT_ARGS, mode="valid", backend=cuda)
        second.load_history(hist)
        np.testing.assert_array_equal(
            xp.get(second.execute(xp.asarray(blocks[1]))), want
        )


def host_history(cls: type, block: np.ndarray, backend: str) -> np.ndarray:
    eng = cls(*FDMT_ARGS, mode="valid", backend=backend)
    eng.execute(block)
    return eng.save_history()


def _boxcar_plan() -> dmtlib.FDMTPlan:
    return dmtlib.FDMTPlan(1000.0, 1500.0, 64, 256, 0.001, 40)


def _same_candidates(got: np.ndarray, want: np.ndarray) -> None:
    order = ("peak_sample", "dm_idx", "width", "beam_idx")
    np.testing.assert_array_equal(np.sort(got, order=order), np.sort(want, order=order))


class TestBoxcar:
    """FDMTBoxcar / FDMTFFTBoxcar on device blocks: the same candidates as
    host blocks of the same stream, returned as host results."""

    @pytest.mark.parametrize("packed", [False, True])
    def test_fdmt_boxcar_stream_matches_host(
        self, packed: bool, cuda: str, xp: Lib
    ) -> None:
        rng = np.random.default_rng(31)
        if packed:
            cfg = dmtlib.BoxcarConfig(
                16,
                detect_thresh=4.0,
                input_nbits=8,
                input_mean=128.0,
                noise_sigma=20.0,
            )
            blocks = [
                rng.integers(80, 176, (64, 256)).astype(np.uint8) for _ in range(3)
            ]
        else:
            cfg = dmtlib.BoxcarConfig(16, detect_thresh=4.0)
            blocks = [rng.standard_normal((64, 256), np.float32) for _ in range(3)]
        mask = np.ones(64, dtype=np.uint8)
        mask[5] = 0
        host = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        dev = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        for k, block in enumerate(blocks):
            kill = mask if k == 1 else None
            want = host.execute(block, kill_mask=kill)
            got = dev.execute(xp.asarray(block), kill_mask=kill)
            assert isinstance(got, dmtlib.BoxcarResult)
            assert got.emitted_count == want.emitted_count
            assert got.input_sample_begin == want.input_sample_begin
            _same_candidates(got.candidates, want.candidates)
        _same_candidates(dev.flush().candidates, host.flush().candidates)

    def test_fdmt_boxcar_on_a_stream(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BoxcarConfig(16, detect_thresh=4.0)
        block = np.random.default_rng(32).standard_normal((64, 256), np.float32)
        want = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda).execute(block)
        dev = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        stream = xp.stream()
        with xp.use(stream):
            data = xp.asarray(block)
        got = dev.execute(data, stream=stream)
        _same_candidates(got.candidates, want.candidates)

    @pytest.mark.parametrize("packed", [False, True])
    def test_fdmt_fft_boxcar_matches_host(
        self, packed: bool, cuda: str, xp: Lib
    ) -> None:
        """Device blocks and a device tail (garbage padding) as host ones."""
        rng = np.random.default_rng(33)
        if packed:
            cfg = dmtlib.BoxcarConfig(
                16,
                detect_thresh=4.0,
                input_nbits=8,
                input_mean=128.0,
                noise_sigma=20.0,
            )
            blocks = [
                rng.integers(80, 176, (64, 256)).astype(np.uint8) for _ in range(3)
            ]
            blocks[2][:, 100:] = 255
        else:
            cfg = dmtlib.BoxcarConfig(16, detect_thresh=4.0)
            blocks = [rng.standard_normal((64, 256), np.float32) for _ in range(3)]
            blocks[2][:, 100:] = 1.0e3
        host = dmtlib.FDMTFFTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        dev = dmtlib.FDMTFFTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        for block in blocks[:2]:
            want = host.execute(block)
            got = dev.execute(xp.asarray(block))
            assert got.emitted_count == want.emitted_count
            _same_candidates(got.candidates, want.candidates)
        want = host.drain(blocks[2], n_tail=100)
        got = dev.drain(xp.asarray(blocks[2]), n_tail=100)
        assert dev.searched_nsamps == host.searched_nsamps == 612
        _same_candidates(got.candidates, want.candidates)

    def test_fdmt_fft_short_tail(self, cuda: str, xp: Lib) -> None:
        """FDMTFFT.execute_tail on a device block: the padding reads zero."""
        rng = np.random.default_rng(35)
        block = rng.standard_normal((64, 256), np.float32)
        padded = block.copy()
        padded[:, 100:] = 0.0
        block[:, 100:] = 1.0e4
        want = FDMTFFT(*FDMT_ARGS, backend=cuda).execute(padded)
        dev = FDMTFFT(*FDMT_ARGS, backend=cuda)
        got = dev.execute_tail(xp.asarray(block), 100)
        np.testing.assert_array_equal(xp.get(got), want)
        with pytest.raises(RuntimeError, match="execute_tail"):
            dev.execute(xp.asarray(block))

    def test_short_tail(self, cuda: str, xp: Lib) -> None:
        """FDMT.execute_tail and FDMTBoxcar.drain(tail) on device blocks."""
        rng = np.random.default_rng(34)
        block = rng.standard_normal((64, 256), np.float32)
        host = FDMT(*FDMT_ARGS, backend=cuda)
        dev = FDMT(*FDMT_ARGS, backend=cuda)
        want = host.execute_tail(block, 100)
        got = dev.execute_tail(xp.asarray(block), 100)
        np.testing.assert_array_equal(xp.get(got)[:, :100], want[:, :100])
        with pytest.raises(RuntimeError, match="execute_tail"):
            host.save_history()
        with pytest.raises(RuntimeError, match="execute_tail"):
            dev.save_history(xp.empty(dev.history_state_size(), np.float32))
        mask = np.ones(64, dtype=np.uint8)
        mask[[3, 19]] = 0
        masked_block = block.copy()
        masked_block[mask == 0, :100] = 50.0
        cfg = dmtlib.BoxcarConfig(16, detect_thresh=3.0, per_call_masks=True)
        host_s = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        dev_s = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        with pytest.raises(TypeError, match="host array"):
            dev_s.drain(
                xp.asarray(masked_block), n_tail=100, kill_mask=xp.asarray(mask)
            )
        want_c = host_s.drain(masked_block, n_tail=100, kill_mask=mask)
        got_c = dev_s.drain(xp.asarray(masked_block), n_tail=100, kill_mask=mask)
        _same_candidates(got_c.candidates, want_c.candidates)
        assert dev_s.searched_nsamps == 100

    def test_errors(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BoxcarConfig(16)
        dev = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg, backend=cuda)
        with pytest.raises(ValueError, match="shape"):
            dev.execute(xp.asarray(np.zeros((256, 64), np.float32)))
        with pytest.raises(TypeError):
            dev.execute(xp.asarray(np.zeros((64, 256), np.float64)))
        cpu = dmtlib.FDMTBoxcar(_boxcar_plan(), cfg)
        with pytest.raises(ValueError, match="cpu backend"):
            cpu.execute(xp.asarray(np.zeros((64, 256), np.float32)))


DDMT_ARGS = (1000.0, 1500.0, 64, 0.001, 50.0, 1.0)


class TestDDMT:
    @pytest.mark.parametrize("cls", [DDMT, SDMT])
    def test_execute_matches_host(self, cls: type, cuda: str, xp: Lib) -> None:
        rng = np.random.default_rng(7)
        host = cls(*DDMT_ARGS, backend=cuda)
        dev = cls(*DDMT_ARGS, backend=cuda)
        for _ in range(2):  # the second block uses the carried history
            wf = rng.standard_normal((64, 1024), dtype=np.float32)
            want = host.execute(wf)
            got = dev.execute(xp.asarray(wf))
            assert xp.is_array(got)
            assert tuple(got.shape) == want.shape
            np.testing.assert_allclose(xp.get(got), want, rtol=1e-5, atol=1e-4)

    @pytest.mark.parametrize("cls", [DDMT, SDMT])
    def test_packed_and_time_major(self, cls: type, cuda: str, xp: Lib) -> None:
        rng = np.random.default_rng(8)
        packed = rng.integers(0, 256, (64, 1024), dtype=np.uint8)
        host = cls(*DDMT_ARGS, nbits=8, backend=cuda)
        dev = cls(*DDMT_ARGS, nbits=8, backend=cuda)
        got = dev.execute(xp.asarray(packed), nsamps=1024)
        assert xp.get(got).dtype == np.int32
        np.testing.assert_array_equal(xp.get(got), host.execute(packed, nsamps=1024))
        with pytest.raises(TypeError):
            dev.execute(xp.asarray(packed), 1024)
        tm = np.ascontiguousarray(packed.T)
        out = xp.empty(got.shape[0] * dev.get_output_nsamps(1024), np.int32)
        got = dev.execute_time_major(xp.asarray(tm), nsamps=1024, out=out)
        assert xp.ptr(got) == xp.ptr(out)
        np.testing.assert_array_equal(
            xp.get(got), host.execute_time_major(tm, nsamps=1024)
        )
        with pytest.raises(TypeError):
            dev.execute_time_major(xp.asarray(tm), 1024)

    @pytest.mark.parametrize("cls", [DDMT, SDMT])
    @pytest.mark.parametrize(("nbits", "dtype"), [(32, np.float32), (8, np.uint8)])
    def test_history_round_trip(
        self, cls: type, nbits: int, dtype: type, cuda: str, xp: Lib
    ) -> None:
        rng = np.random.default_rng(9)
        if nbits == 32:
            blocks = [rng.standard_normal((64, 512), dtype=np.float32) for _ in "ab"]
            run = lambda e, b: e.execute(b)  # noqa: E731
        else:
            blocks = [rng.integers(0, 256, (64, 512), dtype=np.uint8) for _ in "ab"]
            run = lambda e, b: e.execute(b, nsamps=512)  # noqa: E731
        host = cls(*DDMT_ARGS, nbits=nbits, backend=cuda)
        run(host, blocks[0])
        want = run(host, blocks[1])

        first = cls(*DDMT_ARGS, nbits=nbits, backend=cuda)
        run(first, xp.asarray(blocks[0]))
        hist = xp.empty(first.history_state_size(), dtype)
        first.save_history(hist)
        second = cls(*DDMT_ARGS, nbits=nbits, backend=cuda)
        second.load_history(hist)
        np.testing.assert_allclose(
            xp.get(run(second, xp.asarray(blocks[1]))), want, rtol=1e-5, atol=1e-4
        )
        with pytest.raises(TypeError, match=np.dtype(dtype).name):
            first.save_history(xp.empty(first.history_state_size(), np.int16))

    @pytest.mark.parametrize("cls", [DDMT, SDMT])
    def test_errors(self, cls: type, cuda: str, xp: Lib) -> None:
        dev = cls(*DDMT_ARGS, backend=cuda)
        with pytest.raises(ValueError, match="shape"):
            dev.execute(xp.asarray(np.zeros((32, 128), dtype=np.float32)))
        with pytest.raises(ValueError, match="shape"):
            dev.execute(xp.asarray(np.zeros((2, 64, 128), dtype=np.float32)))

    @pytest.mark.parametrize("cls", [DDMT, SDMT, DDMTFFT])
    def test_cold_start_empty_output(self, cls: type, cuda: str, xp: Lib) -> None:
        dev = cls(*DDMT_ARGS, backend=cuda)
        assert dev.get_output_nsamps(16) == 0
        wf = xp.asarray(np.zeros((64, 16), dtype=np.float32))
        got = dev.execute(wf)
        assert tuple(got.shape) == (51, 0)
        out = xp.empty((51, 0), np.float32)
        got_out = dev.execute(wf, out=out)
        assert tuple(got_out.shape) == (51, 0)

    @pytest.mark.parametrize("method", ["brute", "nufft"])
    def test_ddmt_fft(self, method: str, cuda: str, xp: Lib) -> None:
        rng = np.random.default_rng(10)
        args = (1100.0, 1500.0, 64, 0.001, 30.0, 0.25)
        host = DDMTFFT(*args, nbeams=2, method=method, backend=cuda)
        dev = DDMTFFT(*args, nbeams=2, method=method, backend=cuda)
        for _ in range(2):
            wf = rng.standard_normal((2, 64, 2000), dtype=np.float32)
            want = host.execute(wf)
            got = dev.execute(xp.asarray(wf))
            assert xp.is_array(got)
            np.testing.assert_allclose(
                xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
            )
        hist = xp.empty(dev.history_state_size(), np.float32)
        dev.save_history(hist)
        np.testing.assert_allclose(
            xp.get(hist), host.save_history(), rtol=0, atol=1e-5 * np.abs(want).max()
        )
        fresh = DDMTFFT(*args, nbeams=2, method=method, backend=cuda)
        fresh.load_history(hist)
        wf = rng.standard_normal((2, 64, 2000), dtype=np.float32)
        want = host.execute(wf)
        np.testing.assert_allclose(
            xp.get(fresh.execute(xp.asarray(wf))),
            want,
            rtol=0,
            atol=1e-5 * np.abs(want).max(),
        )

    def test_ddmt_fft_packed(self, cuda: str, xp: Lib) -> None:
        rng = np.random.default_rng(11)
        args = (1100.0, 1500.0, 64, 0.001, 30.0, 0.25)
        packed = rng.integers(0, 256, (64, 2000), dtype=np.uint8)
        want = DDMTFFT(*args, nbits=8, backend=cuda).execute(packed, nsamps=2000)
        ddmt_fft = DDMTFFT(*args, nbits=8, backend=cuda)
        with pytest.raises(TypeError):
            ddmt_fft.execute(xp.asarray(packed), 2000)
        got = ddmt_fft.execute(xp.asarray(packed), nsamps=2000)
        assert xp.get(got).dtype == np.float32
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )


class TestCohFDMT:
    def test_execute_matches_host(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
        coh = CohFDMT(cfg, backend=cuda)
        rng = np.random.default_rng(12)
        data = rng.normal(0.0, 8.0, size=coh.input_size()).astype(np.int8)
        want = coh.execute(data)
        got = coh.execute(xp.asarray(data))
        assert xp.is_array(got)
        assert tuple(got.shape) == want.shape
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )
        out = xp.empty(coh.dmt_size, np.float32)
        again = coh.execute(xp.asarray(data.view(np.uint8)), out=out, stream=0)
        assert xp.ptr(again) == xp.ptr(out)
        xp.synchronize()
        np.testing.assert_array_equal(xp.get(again), xp.get(got))

    def test_subband_groups(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 13.0, subband_groups=[6, 10]
        )
        coh = CohFDMT(cfg, backend=cuda)
        rng = np.random.default_rng(13)
        groups = [
            rng.integers(0, 256, coh.input_size(g), dtype=np.uint8) for g in (0, 1)
        ]
        want = coh.execute(groups)
        got = coh.execute([xp.asarray(g) for g in groups])
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

    def test_complex64_and_tail(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, format=dmtlib.BasebandFormat(nbits=32)
        )
        coh = CohFDMT(cfg, backend=cuda)
        rng = np.random.default_rng(14)
        n = coh.input_size() // 4
        data = rng.normal(0.0, 8.0, size=n).astype(np.float32).view(np.complex64)
        want = coh.execute(data)
        got = coh.execute(xp.asarray(data))
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )
        n_valid = coh.block_nsamps // 2
        want_t, n_host = coh.execute_tail(data, n_valid)
        got_t, n_dev = coh.execute_tail(xp.asarray(data), n_valid)
        assert xp.is_array(got_t)
        assert n_dev == n_host
        np.testing.assert_allclose(
            xp.get(got_t), want_t, rtol=0, atol=1e-5 * np.abs(want_t).max()
        )
        with pytest.raises(TypeError, match="all groups alike"):
            coh.execute([xp.asarray(data), xp.asarray(data.view(np.uint8))])

    def test_errors(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
        coh = CohFDMT(cfg, backend=cuda)
        data = np.zeros(coh.input_size(), dtype=np.uint8)
        with pytest.raises(TypeError, match="stream"):
            coh.execute(data, stream=0)
        with pytest.raises(TypeError, match="uint8 or int8"):
            coh.execute(xp.empty(coh.input_size() // 2, np.int16))
        with pytest.raises(TypeError, match="device array"):
            coh.execute([xp.asarray(data), data])
        with pytest.raises(TypeError, match="not mixed"):
            coh.execute([data, xp.asarray(data)])
        notch = xp.asarray(np.array([[395.0, 396.0]], dtype=np.float64))
        with pytest.raises(TypeError, match="device array"):
            coh.execute(xp.asarray(data), notch=notch)
        with pytest.raises(ValueError, match="cpu backend"):
            CohFDMT(cfg).execute(xp.asarray(data))


class TestBasebandFilterbank:
    def test_execute_matches_host(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BasebandFilterbankConfig(
            1400.0,
            4.0,
            4,
            512,
            n_v=32,
            tscrunch=4,
            per_pol=False,
            format=dmtlib.BasebandFormat(descending=True),
        )
        fb = dmtlib.BasebandFilterbank(cfg, backend=cuda)
        rng = np.random.default_rng(21)
        data = rng.integers(0, 256, fb.input_size(), dtype=np.uint8)
        want = fb.execute(data)
        got = fb.execute(xp.asarray(data))
        assert xp.is_array(got)
        assert tuple(got.shape) == want.shape
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

        # out= reuse and per_pol=True with groups + complex64.
        out = xp.empty(fb.output_size, np.float32)
        got2 = fb.execute(xp.asarray(data), out=out, stream=xp.stream())
        xp.synchronize()
        np.testing.assert_allclose(
            xp.get(got2), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

    def test_groups_per_pol_and_complex64(self, cuda: str, xp: Lib) -> None:
        cfg_grp = dmtlib.BasebandFilterbankConfig(
            1400.0,
            4.0,
            6,
            256,
            n_v=16,
            tscrunch=3,
            per_pol=True,
            subband_groups=[2, 4],
        )
        fb_grp = dmtlib.BasebandFilterbank(cfg_grp, backend=cuda)
        rng = np.random.default_rng(22)
        groups = [
            rng.integers(0, 256, fb_grp.input_size(g), dtype=np.uint8) for g in (0, 1)
        ]
        want = fb_grp.execute(groups)
        got = fb_grp.execute([xp.asarray(g) for g in groups])
        assert tuple(got.shape) == (2, fb_grp.output_nsamps, fb_grp.nchans)
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

        cfg_c = dmtlib.BasebandFilterbankConfig(
            1400.0,
            4.0,
            4,
            256,
            n_v=16,
            tscrunch=2,
            format=dmtlib.BasebandFormat(nbits=32),
        )
        fb_c = dmtlib.BasebandFilterbank(cfg_c, backend=cuda)
        data = (
            rng.normal(0.0, 5.0, size=fb_c.input_size() // 4)
            .astype(np.float32)
            .view(np.complex64)
        )
        want_c = fb_c.execute(data)
        got_c = fb_c.execute(xp.asarray(data))
        np.testing.assert_allclose(
            xp.get(got_c), want_c, rtol=0, atol=1e-5 * np.abs(want_c).max()
        )

    def test_errors(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BasebandFilterbankConfig(1400.0, 4.0, 4, 256, n_v=16, tscrunch=2)
        fb = dmtlib.BasebandFilterbank(cfg, backend=cuda)
        data = np.zeros(fb.input_size(), dtype=np.uint8)
        with pytest.raises(TypeError, match="stream"):
            fb.execute(data, stream=0)
        with pytest.raises(TypeError, match="uint8 or int8"):
            fb.execute(xp.empty(fb.input_size() // 2, np.int16))
        with pytest.raises(TypeError, match="device array"):
            fb.execute([xp.asarray(data), data])
        with pytest.raises(TypeError, match="not mixed"):
            fb.execute([data, xp.asarray(data)])
        with pytest.raises(ValueError, match="cpu backend"):
            dmtlib.BasebandFilterbank(cfg).execute(xp.asarray(data))


class TestBasebandDechirp:
    def test_execute_matches_host(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 5.0)
        dc = dmtlib.BasebandDechirp(cfg, backend=cuda)
        rng = np.random.default_rng(14)
        data = rng.integers(0, 256, dc.input_size(), dtype=np.uint8)

        want = dc.execute(data)
        got = dc.execute(xp.asarray(data))
        assert xp.is_array(got)
        assert tuple(got.shape) == (4, dc.output_nsamps, 2)
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

        # out= reuse and caller stream.
        out = xp.empty(dc.output_size, np.complex64)
        got2 = dc.execute(xp.asarray(data), out=out, stream=xp.stream())
        xp.synchronize()
        np.testing.assert_allclose(
            xp.get(got2), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

    def test_device_chain_into_cohfdmt_and_boxcar(self, cuda: str, xp: Lib) -> None:
        f_center, bw_sub, nsub, t_p = 400.0, 1.0, 8, 4.0e-6
        dm_ref, delta_dm = 20.0, 1.0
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
        box = dmtlib.CohFDMTBoxcar(box_cfg, backend=cuda)
        coh_cfg = dmtlib.CohFDMTConfig(
            f_center,
            bw_sub,
            nsub,
            t_p,
            0.0,
            delta_dm,
            block_nsamps=box.block_nsamps,
            format=dmtlib.BasebandDechirp.output_format(),
        )
        coh = dmtlib.CohFDMT(coh_cfg, backend=cuda)
        req_in = dmtlib.BasebandDechirp.required_block_nsamps(
            f_center, bw_sub, nsub, dm_ref, box.block_nsamps
        )
        dc_cfg = dmtlib.BasebandDechirpConfig(
            f_center, bw_sub, nsub, dm_ref, block_nsamps=req_in
        )
        dc = dmtlib.BasebandDechirp(dc_cfg, backend=cuda)
        offsets = dc.subband_read_offsets
        total_nsamps = req_in + int(offsets.max())

        plan = coh.plan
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
            seed=41,
            nthreads=1,
        )
        v_skew = np.empty((2, nsub, req_in), dtype=np.complex64)
        for s in range(nsub):
            off = int(offsets[s])
            v_skew[:, s, :] = v[:, s, off : off + req_in]
        raw = dmtlib.pack_baseband(v_skew, dc_cfg.format, 1.0)

        # Host reference two-stage.
        h_dechirped = dc.execute(raw)
        h_dmt = coh.execute(h_dechirped)
        h_res = box.execute(h_dechirped)

        # Pure device-to-device chain on a caller stream:
        # raw -> BasebandDechirp -> CohFDMT & CohFDMTBoxcar.
        stream = xp.stream()
        with xp.use(stream):
            d_raw = xp.asarray(raw)
        d_dechirped = dc.execute(d_raw, stream=stream)
        assert xp.is_array(d_dechirped)
        d_dmt = coh.execute(d_dechirped, stream=stream)
        box.reset_history()
        d_res = box.execute(d_dechirped, stream=stream)
        xp.synchronize()

        np.testing.assert_allclose(
            xp.get(d_dmt), h_dmt, rtol=0, atol=1e-5 * np.abs(h_dmt).max()
        )
        assert h_res.candidates.size > 0
        order = ["dm_idx", "peak_sample", "filter_idx"]
        np.testing.assert_array_equal(
            np.sort(d_res.candidates, order=order),
            np.sort(h_res.candidates, order=order),
        )

    def test_groups_and_complex64(self, cuda: str, xp: Lib) -> None:
        cfg_grp = dmtlib.BasebandDechirpConfig(
            400.0,
            1.0,
            6,
            5.0,
            format=dmtlib.BasebandFormat(descending=True, lower_sideband=True),
            subband_groups=[2, 4],
        )
        dc_grp = dmtlib.BasebandDechirp(cfg_grp, backend=cuda)
        rng = np.random.default_rng(29)
        groups = [
            rng.integers(0, 256, dc_grp.input_size(g), dtype=np.uint8) for g in (0, 1)
        ]
        want = dc_grp.execute(groups)
        got = dc_grp.execute([xp.asarray(g) for g in groups])
        assert tuple(got.shape) == (6, dc_grp.output_nsamps, 2)
        np.testing.assert_allclose(
            xp.get(got), want, rtol=0, atol=1e-5 * np.abs(want).max()
        )

        cfg_c = dmtlib.BasebandDechirpConfig(
            400.0, 1.0, 4, 5.0, format=dmtlib.BasebandFormat(nbits=32)
        )
        dc_c = dmtlib.BasebandDechirp(cfg_c, backend=cuda)
        data = (
            rng.normal(0.0, 5.0, size=dc_c.input_size() // 4)
            .astype(np.float32)
            .view(np.complex64)
        )
        want_c = dc_c.execute(data)
        got_c = dc_c.execute(xp.asarray(data))
        np.testing.assert_allclose(
            xp.get(got_c), want_c, rtol=0, atol=1e-5 * np.abs(want_c).max()
        )

    def test_errors(self, cuda: str, xp: Lib) -> None:
        cfg = dmtlib.BasebandDechirpConfig(400.0, 1.0, 4, 5.0)
        dc = dmtlib.BasebandDechirp(cfg, backend=cuda)
        data = np.zeros(dc.input_size(), dtype=np.uint8)
        with pytest.raises(TypeError, match="stream"):
            dc.execute(data, stream=0)
        with pytest.raises(TypeError, match="uint8 or int8"):
            dc.execute(xp.empty(dc.input_size() // 2, np.int16))
        with pytest.raises(TypeError, match="complex64"):
            dc.execute(xp.asarray(data), out=xp.empty(dc.output_size, np.float32))
        with pytest.raises(TypeError, match="device array"):
            dc.execute([xp.asarray(data), data])
        with pytest.raises(TypeError, match="not mixed"):
            dc.execute([data, xp.asarray(data)])
        with pytest.raises(ValueError, match="cpu backend"):
            dmtlib.BasebandDechirp(cfg).execute(xp.asarray(data))


class TestCohFDMTBoxcar:
    @staticmethod
    def _config(**kw: object) -> dmtlib.CohFDMTBoxcarConfig:
        cfdmt = dmtlib.CohFDMTConfig(
            400.0, 1.0, 16, 4.0e-6, 10.0, 11.0, block_nsamps=1 << 17, **kw
        )
        return dmtlib.CohFDMTBoxcarConfig(
            cfdmt, dmtlib.BoxcarConfig(64, detect_thresh=7.0)
        )

    @staticmethod
    def _block(search: dmtlib.CohFDMTBoxcar) -> np.ndarray:
        """One block of noise with a pulse in its core."""
        plan = search.plan
        k = plan.ndm_coh // 2
        dm = float(plan.dm_grid_coh[k])
        t_ref = plan.output_time_offset + (plan.output_nsamps // 2) * plan.tsamp
        t_inf = t_ref - dm / 2.41e-4 / plan.f_ref**2
        v = dmtlib.simulate_baseband(
            plan.f_center,
            plan.bw_sub,
            plan.nsub,
            search.block_nsamps,
            [(dm, t_inf, 1.0e4, 0.0)],
            16.0,
            31,
            1,
        )
        return dmtlib.pack_baseband(v, plan.format, 1.0)

    @staticmethod
    def _same(a: dmtlib.BoxcarResult, b: dmtlib.BoxcarResult) -> None:
        order = ["dm_idx", "peak_sample", "filter_idx"]
        assert a.candidates.size > 0
        assert (a.input_sample_begin, a.input_nsamps) == (
            b.input_sample_begin,
            b.input_nsamps,
        )
        np.testing.assert_array_equal(
            np.sort(a.candidates, order=order), np.sort(b.candidates, order=order)
        )

    def test_execute_matches_host(self, cuda: str, xp: Lib) -> None:
        # Host and device input on one GPU instance give the same candidates,
        # with a per-call mask and on a caller's stream too.
        search = dmtlib.CohFDMTBoxcar(self._config(), backend=cuda)
        raw = self._block(search)
        want = search.execute(raw)
        search.reset_history()
        got = search.execute(xp.asarray(raw))
        assert isinstance(got.candidates, np.ndarray)
        self._same(want, got)
        nchans = search.plan.nchans
        kill = np.ones(nchans, dtype=np.uint8)
        kill[-nchans // 4 :] = 0
        search.reset_history()
        want = search.execute(raw, mask=kill)
        stream = xp.stream()
        with xp.use(stream):
            d_raw = xp.asarray(raw)
        search.reset_history()
        got = search.execute(d_raw, mask=kill, stream=stream)
        self._same(want, got)
        np.testing.assert_array_equal(search.block_stats()["live"], kill)

    def test_groups_complex64_and_tail(self, cuda: str, xp: Lib) -> None:
        cfg = self._config(subband_groups=[6, 10])
        search = dmtlib.CohFDMTBoxcar(cfg, backend=cuda)
        raw = self._block(search)
        cut = search.input_size(0)
        groups = [raw[:cut], raw[cut:]]
        want = search.execute(groups)
        search.reset_history()
        self._same(want, search.execute([xp.asarray(g) for g in groups]))
        search32 = dmtlib.CohFDMTBoxcar(
            self._config(format=dmtlib.BasebandFormat(nbits=32)), backend=cuda
        )
        # The same voltages as complex64 (one sample per (re, im) pair).
        samples = raw.view(np.int8).astype(np.float32).view(np.complex64)
        n_valid = search32.block_nsamps - 1000
        want = search32.execute_tail(samples, n_valid)
        search32.reset_history()
        got = search32.execute_tail(xp.asarray(samples), n_valid)
        self._same(want, got)
        with pytest.raises(RuntimeError, match="reset_history"):
            search32.execute(xp.asarray(samples))

    def test_errors(self, cuda: str, xp: Lib) -> None:
        cfg = self._config()
        search = dmtlib.CohFDMTBoxcar(cfg, backend=cuda)
        data = np.zeros(search.input_size(), dtype=np.uint8)
        with pytest.raises(TypeError, match="stream"):
            search.execute(data, stream=0)
        with pytest.raises(TypeError, match="uint8 or int8"):
            search.execute(xp.empty(search.input_size() // 2, np.int16))
        with pytest.raises(TypeError, match="device array"):
            search.execute([xp.asarray(data), data])
        with pytest.raises(TypeError, match="not mixed"):
            search.execute([data, xp.asarray(data)])
        mask = xp.asarray(np.ones(search.plan.nchans, dtype=np.uint8))
        with pytest.raises(TypeError, match="host array"):
            search.execute(xp.asarray(data), mask=mask)
        notch = xp.asarray(np.array([[395.0, 396.0]], dtype=np.float64))
        with pytest.raises(TypeError, match="device array"):
            search.execute(xp.asarray(data), notch=notch)
        with pytest.raises(ValueError, match="cpu backend"):
            dmtlib.CohFDMTBoxcar(cfg).execute(xp.asarray(data))

    def test_device_call_does_not_allocate_host_staging(
        self, cuda: str, xp: Lib
    ) -> None:
        search = dmtlib.CohFDMTBoxcar(self._config(), backend=cuda)
        before = search.memory_usage
        assert before.transform.host_staging > 0
        raw = self._block(search)
        search.execute(xp.asarray(raw))
        after = search.memory_usage
        assert after.transform.host_staging == before.transform.host_staging
        assert after.budgeted == before.budgeted


# Stream semantics checked against PyTorch and CuPy. Each producer holds its
# stream on a host-mapped flag via cuStreamWaitValue32 until the host opens the
# gate after queuing the consumer, so stream ordering is tested deterministically
# with no cycle-count sleeps.


def _load_library(names: tuple[str, ...]) -> Any:  # noqa: ANN401
    """The first of `names` that loads, or skip the test."""
    import ctypes  # noqa: PLC0415

    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    pytest.skip(f"none of {', '.join(names)} could be loaded")
    return None


class _StreamGate:
    """Host-controlled GPU stream barrier backed by mapped pinned memory."""

    def __init__(self) -> None:
        import ctypes

        self._ctypes = ctypes
        self._cuda = _load_library(("libcuda.so.1", "libcuda.so"))
        # Runtime installs often ship only the versioned library.
        self._cudart = _load_library(
            ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0")
        )
        self._wait_fn = getattr(
            self._cuda, "cuStreamWaitValue32_v2", self._cuda.cuStreamWaitValue32
        )
        host_ptr = ctypes.c_void_p()
        dev_ptr = ctypes.c_void_p()
        # cudaHostAllocMapped = 2
        if (
            self._cudart.cudaHostAlloc(ctypes.byref(host_ptr), ctypes.c_size_t(4), 2)
            != 0
        ):
            pytest.skip("cudaHostAllocMapped unavailable")
        if (
            self._cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, 0)
            != 0
        ):
            self._cudart.cudaFreeHost(host_ptr)
            pytest.skip("cudaHostGetDevicePointer unavailable")
        self._host_ptr = host_ptr
        self._dev_ptr = dev_ptr
        self._flag = ctypes.c_uint32.from_address(host_ptr.value)
        self._flag.value = 0
        self._released = False

    def wait(self, stream_ptr: int) -> None:
        rc = self._wait_fn(
            self._ctypes.c_void_p(stream_ptr),
            self._ctypes.c_uint64(self._dev_ptr.value),
            self._ctypes.c_uint32(1),
            self._ctypes.c_uint(0),
        )
        if rc != 0:
            self.release()
            pytest.skip(f"cuStreamWaitValue32 unavailable (rc={rc})")

    def release(self) -> None:
        if not self._released:
            self._flag.value = 1
            self._released = True

    def __enter__(self) -> "_StreamGate":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
        self._cudart.cudaDeviceSynchronize()
        self._cudart.cudaFreeHost(self._host_ptr)


@pytest.fixture
def torch(cuda: str) -> Any:  # noqa: ANN401, ARG001
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device")
    return torch


@contextlib.contextmanager
def slow_producer(
    torch: Any, stream: Any, src: Any
) -> Iterator[tuple[Any, _StreamGate]]:  # noqa: ANN401
    """On ``stream``: wait on a host gate, then copy ``src`` into a new tensor."""
    with _StreamGate() as gate, torch.cuda.stream(stream):
        x = torch.zeros_like(src)
        gate.wait(stream.cuda_stream)
        x.copy_(src)
        yield x, gate


def roll_fdmt(torch: Any) -> tuple[FDMT, np.ndarray, np.ndarray]:  # noqa: ANN401
    """A warmed-up FDMT, a waterfall and its transform.

    With CUDA's lazy module loading (the default), the first launch of a
    kernel in the process loads its module and synchronizes the device,
    which would hide a missing stream dependency; the warm-up call does it.
    """
    fdmt = FDMT(*FDMT_ARGS, mode="roll", backend="cuda")
    wf = np.random.default_rng(15).standard_normal((64, 256), dtype=np.float32)
    fdmt.execute(torch.zeros((64, 256), device="cuda"))
    torch.cuda.synchronize()
    return fdmt, wf, FDMT(*FDMT_ARGS, mode="roll").execute(wf)


def stream_of_block(torch: Any, ptr: int) -> int | None:  # noqa: ANN401
    """The stream PyTorch's caching allocator assigned to the block at ``ptr``."""
    for seg in torch.cuda.memory_snapshot():
        if seg["address"] <= ptr < seg["address"] + seg["total_size"]:
            return seg["stream"]
    return None


class TestTorchStreams:
    def test_current_stream_is_used(self, torch: Any) -> None:  # noqa: ANN401
        # stream=None inside `with torch.cuda.stream(s)`: the output is
        # allocated on s and the transform queued on s after the producer's
        # work there; synchronizing s alone is enough.
        fdmt, wf, want = roll_fdmt(torch)
        src = torch.from_numpy(wf).cuda()
        s = torch.cuda.Stream()
        torch.cuda.synchronize()
        with slow_producer(torch, s, src) as (x, gate):
            got = fdmt.execute(x)
            assert not s.query()
            gate.release()
            s.synchronize()
        assert stream_of_block(torch, got.data_ptr()) == s.cuda_stream
        np.testing.assert_array_equal(got.cpu().numpy(), want)

    def test_producer_ordering(self, torch: Any) -> None:  # noqa: ANN401
        # The input is written on stream A, still busy, and the call runs on
        # B while A is current: __dlpack__(stream=B) makes B wait for A.
        fdmt, wf, want = roll_fdmt(torch)
        src = torch.from_numpy(wf).cuda()
        a, b = torch.cuda.Stream(), torch.cuda.Stream()
        torch.cuda.synchronize()
        with slow_producer(torch, a, src) as (x, gate):
            got = fdmt.execute(x, stream=b)
            assert not a.query()
            assert not b.query()
            gate.release()
            b.synchronize()
        assert stream_of_block(torch, got.data_ptr()) == b.cuda_stream
        np.testing.assert_array_equal(got.cpu().numpy(), want)

    @pytest.mark.parametrize("default", ["zero", "object"])
    def test_default_stream(self, torch: Any, default: str) -> None:  # noqa: ANN401
        # The legacy default stream (handle 0) is passed to __dlpack__ as 1;
        # PyTorch rejects 0 there. A side stream does not synchronize with it
        # implicitly (PyTorch streams are non-blocking).
        fdmt, wf, want = roll_fdmt(torch)
        src = torch.from_numpy(wf).cuda()
        stream = 0 if default == "zero" else torch.cuda.default_stream()
        side = torch.cuda.Stream()
        torch.cuda.synchronize()
        with slow_producer(torch, side, src) as (x, gate):
            got = fdmt.execute(x, stream=stream)
            assert not side.query()
            gate.release()
            torch.cuda.default_stream().synchronize()
        np.testing.assert_array_equal(got.cpu().numpy(), want)

    def test_per_thread_default_stream(self, torch: Any) -> None:  # noqa: ANN401
        # Handle 2 is cudaStreamPerThread (DLPack's 2 as well); PyTorch does
        # not export to it and says so.
        fdmt, wf, _ = roll_fdmt(torch)
        with pytest.raises(BufferError, match="per-thread"):
            fdmt.execute(torch.from_numpy(wf).cuda(), stream=2)

    def test_input_dropped_after_call(self, torch: Any) -> None:  # noqa: ANN401
        # The input is allocated on A, the call runs on a busy stream B, and
        # the caller drops the input at once. record_stream(B) keeps the
        # caching allocator from reusing the block on A while B still has to
        # read it.
        fdmt, wf, want = roll_fdmt(torch)
        a, b = torch.cuda.Stream(), torch.cuda.Stream()
        with _StreamGate() as gate:
            gate.wait(b.cuda_stream)
            with torch.cuda.stream(a):
                x = torch.from_numpy(wf).cuda()
                got = fdmt.execute(x, stream=b)
                del x
                junk = torch.full((64, 256), np.nan, device="cuda")
            assert not b.query()
            gate.release()
            b.synchronize()
        assert junk.isnan().all()
        np.testing.assert_array_equal(got.cpu().numpy(), want)

    def test_output_type(self, torch: Any) -> None:  # noqa: ANN401
        ddmt = DDMT(*DDMT_ARGS, nbits=8, backend="cuda")
        packed = torch.randint(0, 256, (64, 512), dtype=torch.uint8, device="cuda")
        shape = (len(ddmt.plan.dm_grid), ddmt.get_output_nsamps(512))
        got = ddmt.execute(packed, nsamps=512)
        assert type(got) is torch.Tensor
        assert got.dtype == torch.int32
        assert got.device == packed.device
        assert tuple(got.shape) == shape
        assert got.is_contiguous()

    def test_multi_gpu(self, torch: Any) -> None:  # noqa: ANN401
        if torch.cuda.device_count() < 2:
            pytest.skip("needs two visible CUDA devices")
        wf = np.random.default_rng(16).standard_normal((64, 256), dtype=np.float32)
        x1 = torch.from_numpy(wf).to("cuda:1")
        with pytest.raises(ValueError, match="cuda:1 but this instance runs on cuda:0"):
            FDMT(*FDMT_ARGS, backend="cuda", device=0).execute(x1)
        got = FDMT(*FDMT_ARGS, backend="cuda", device=1).execute(x1)
        assert got.device == x1.device
        torch.cuda.synchronize(1)
        np.testing.assert_array_equal(got.cpu().numpy(), FDMT(*FDMT_ARGS).execute(wf))


# The CUDA array interface (CAI) path, through objects that only define
# __cuda_array_interface__ over CuPy memory (the generic case) and Numba.


class CAIOnly:
    """A CAI-only view of a CuPy array, with overridable interface fields."""

    def __init__(self, base: Any, **fields: Any) -> None:  # noqa: ANN401
        self.base = base
        self.shape = base.shape
        self.fields = fields

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        desc = dict(self.base.__cuda_array_interface__)
        desc.pop("stream", None)
        desc.update(self.fields)
        return desc


@pytest.fixture
def cp(cuda: str) -> Any:  # noqa: ANN401, ARG001
    return pytest.importorskip("cupy")


@contextlib.contextmanager
def busy_producer(
    cp: Any,
    wf: np.ndarray,  # noqa: ANN401
) -> Iterator[tuple[Any, Any, _StreamGate]]:
    """A waterfall written on a new stream after the host opens the gate."""
    src = cp.asarray(wf)
    cp.cuda.Device().synchronize()
    stream = cp.cuda.Stream(non_blocking=True)
    with _StreamGate() as gate:
        with stream:
            x = cp.zeros_like(src)
            gate.wait(stream.ptr)
            x[...] = src
        yield x, stream, gate


def warm_fdmt(cp: Any) -> tuple[FDMT, np.ndarray, np.ndarray]:  # noqa: ANN401
    """A warmed-up "roll" FDMT (see roll_fdmt), a waterfall and its transform."""
    fdmt = FDMT(*FDMT_ARGS, mode="roll", backend="cuda")
    fdmt.execute(cp.zeros((64, 256), dtype=cp.float32))
    cp.cuda.Device().synchronize()
    wf = np.random.default_rng(17).standard_normal((64, 256), dtype=np.float32)
    return fdmt, wf, FDMT(*FDMT_ARGS, mode="roll").execute(wf)


class TestCudaArrayInterface:
    def test_generic_object(self, cp: Any) -> None:  # noqa: ANN401
        fdmt, wf, want = warm_fdmt(cp)
        x = CAIOnly(cp.asarray(wf))
        out = cp.empty(fdmt.plan.dmt_size, dtype=cp.float32)
        got = fdmt.execute(x, out=CAIOnly(out))
        cp.cuda.Device().synchronize()
        assert isinstance(got, CAIOnly)  # `out` itself: it has no reshape()
        np.testing.assert_array_equal(out.get().reshape(want.shape), want)
        shaped = CAIOnly(cp.empty(want.shape, dtype=cp.float32))
        assert fdmt.execute(x, out=shaped) is shaped
        cp.cuda.Device().synchronize()
        np.testing.assert_array_equal(shaped.base.get(), want)
        # Without out=, there is no library to allocate the result with.
        with pytest.raises(TypeError, match="pass out="):
            fdmt.execute(x)

    @pytest.mark.parametrize("sync", ["default", "0"])
    def test_producer_stream(
        self,
        cp: Any,  # noqa: ANN401
        sync: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The producer's stream is still busy writing the input; the call runs
        # on another stream and must wait for it (an event, not a host sync)
        # unless NUMBA_CUDA_ARRAY_INTERFACE_SYNC=0 turns that off.
        if sync == "0":
            monkeypatch.setenv("NUMBA_CUDA_ARRAY_INTERFACE_SYNC", "0")
        else:
            monkeypatch.delenv("NUMBA_CUDA_ARRAY_INTERFACE_SYNC", raising=False)
        fdmt, wf, want = warm_fdmt(cp)
        with busy_producer(cp, wf) as (x, producer, gate):
            call = cp.cuda.Stream(non_blocking=True)
            out = cp.empty(fdmt.plan.dmt_size, dtype=cp.float32)
            fdmt.execute(CAIOnly(x, stream=producer.ptr), out=out, stream=call)
            assert not producer.done  # the host did not wait
            if sync == "0":
                call.synchronize()  # finishes while producer is still gated
                gate.release()
                producer.synchronize()
                got = out.get().reshape(want.shape)
                assert not np.array_equal(got, want)  # read before it was written
            else:
                assert not call.done  # consumer is waiting on producer
                gate.release()
                call.synchronize()
                got = out.get().reshape(want.shape)
                np.testing.assert_array_equal(got, want)

    def test_numba_producer_stream(self, cp: Any) -> None:  # noqa: ANN401
        numba = Numba()
        fdmt, wf, want = warm_fdmt(cp)
        with busy_producer(cp, wf) as (x, producer, gate):
            # A Numba array bound to the busy stream reports it in its CAI.
            nb = numba.cuda.as_cuda_array(x, sync=False).bind(
                numba.cuda.external_stream(producer.ptr)
            )
            assert nb.__cuda_array_interface__["stream"] == producer.ptr
            got = fdmt.execute(nb, stream=0)
            assert not producer.done
            gate.release()
            numba.cuda.default_stream().synchronize()
            np.testing.assert_array_equal(got.copy_to_host(), want)

    def test_errors(self, cp: Any) -> None:  # noqa: ANN401
        fdmt = FDMT(*FDMT_ARGS, backend="cuda")
        wf = cp.zeros((64, 256), dtype=cp.float32)
        out = cp.empty(fdmt.plan.dmt_size, dtype=cp.float32)
        with pytest.raises(ValueError, match="C-contiguous"):
            fdmt.execute(CAIOnly(cp.zeros((64, 512), cp.float32)[:, ::2]), out=out)
        with pytest.raises(ValueError, match="writeable"):
            ptr = out.data.ptr
            fdmt.execute(wf, out=CAIOnly(out, data=(ptr, True)))
        with pytest.raises(TypeError, match="masked"):
            fdmt.execute(CAIOnly(wf, mask=CAIOnly(wf)), out=out)
        with pytest.raises(ValueError, match="stream 0"):
            fdmt.execute(CAIOnly(wf, stream=0), out=out)
        with pytest.raises(TypeError, match="typestr"):
            fdmt.execute(CAIOnly(wf, typestr=">f4"), out=out)
        for bad_ts in ("<f32", "<f4x", "!f4", "<f+4", "<f0"):
            with pytest.raises(TypeError, match="typestr"):
                fdmt.execute(CAIOnly(wf, typestr=bad_ts), out=out)
        with pytest.raises(TypeError, match="bool"):
            fdmt.execute(wf, stream=True)
        with pytest.raises(TypeError, match="bool"):
            fdmt.execute(wf, stream=False)
        with pytest.raises(TypeError, match="float32"):
            fdmt.execute(CAIOnly(wf, typestr="<i4"), out=out)
        host = np.zeros((64, 256), dtype=np.float32)
        with pytest.raises(ValueError, match="not cuda device memory"):
            fdmt.execute(CAIOnly(wf, data=(host.ctypes.data, False)), out=out)
        with pytest.raises(ValueError, match="cpu backend"):
            FDMT(*FDMT_ARGS).execute(CAIOnly(wf))

    def test_dlpack_preferred(self, cp: Any) -> None:  # noqa: ANN401
        # CuPy arrays have both protocols; DLPack is used, so the result is a
        # CuPy array allocated by CuPy (the CAI path could not allocate).
        fdmt, wf, want = warm_fdmt(cp)
        x = cp.asarray(wf)
        assert hasattr(x, "__cuda_array_interface__")
        got = fdmt.execute(x)
        assert isinstance(got, cp.ndarray)
        np.testing.assert_array_equal(got.get(), want)


class TestCohFDMTBoxcarStreams:
    """Stream isolation and producer ordering for CohFDMTBoxcar device calls."""

    def test_non_blocking_stream_isolation(self, cp: Any) -> None:  # noqa: ANN401
        cfg = TestCohFDMTBoxcar._config()
        search = dmtlib.CohFDMTBoxcar(cfg, backend="cuda")
        raw = TestCohFDMTBoxcar._block(search)
        want = search.execute(raw)
        # Warm up kernels/cuFFT before gating an unrelated blocking stream.
        nb = cp.cuda.Stream(non_blocking=True)
        with nb:
            d_raw = cp.asarray(raw)
            search.reset_history()
            search.execute(d_raw, stream=nb)
        blocking = cp.cuda.Stream(non_blocking=False)
        cp.cuda.Device().synchronize()

        with _StreamGate() as gate:
            gate.wait(blocking.ptr)
            got: list[dmtlib.BoxcarResult] = []
            err: list[BaseException] = []

            def run() -> None:
                try:
                    with nb:
                        search.reset_history()
                        got.append(search.execute(d_raw, stream=nb))
                except BaseException as exc:  # noqa: BLE001
                    err.append(exc)

            worker = threading.Thread(target=run)
            worker.start()
            worker.join(timeout=5.0)
            finished_while_gated = not worker.is_alive()
            gate.release()
            worker.join(timeout=10.0)

        assert not err, f"worker failed: {err[0]!r}"
        assert finished_while_gated
        TestCohFDMTBoxcar._same(got[0], want)

    @pytest.mark.parametrize("same_stream", [True, False])
    def test_producer_ordering(
        self,
        cp: Any,  # noqa: ANN401
        same_stream: bool,
    ) -> None:
        cfg = TestCohFDMTBoxcar._config()
        search = dmtlib.CohFDMTBoxcar(cfg, backend="cuda")
        raw = TestCohFDMTBoxcar._block(search)
        want = search.execute(raw)
        src = cp.asarray(raw)
        # Warm up on a non-blocking stream.
        prod = cp.cuda.Stream(non_blocking=True)
        cons = prod if same_stream else cp.cuda.Stream(non_blocking=True)
        with cons:
            search.reset_history()
            search.execute(src, stream=cons)
        cp.cuda.Device().synchronize()

        with _StreamGate() as gate:
            with prod:
                d_buf = cp.zeros_like(src)
                gate.wait(prod.ptr)
                d_buf[...] = src
            got: list[dmtlib.BoxcarResult] = []
            err: list[BaseException] = []

            def run() -> None:
                try:
                    # Keep `prod` current so CuPy's __dlpack__(stream=cons)
                    # emits the cross-stream dependency when cons != prod.
                    with prod:
                        search.reset_history()
                        got.append(search.execute(d_buf, stream=cons))
                except BaseException as exc:  # noqa: BLE001
                    err.append(exc)

            worker = threading.Thread(target=run)
            worker.start()
            worker.join(timeout=0.2)
            assert worker.is_alive()  # must wait for producer gate
            gate.release()
            worker.join(timeout=10.0)
            assert not worker.is_alive()

        assert not err, f"worker failed: {err[0]!r}"
        TestCohFDMTBoxcar._same(got[0], want)


class _DLPackMask:
    """Host array wrapper with a configurable ``__dlpack_device__``."""

    def __init__(self, arr: np.ndarray, device: object) -> None:
        self._arr = arr
        self._device = device

    def __array__(
        self,
        dtype: Any = None,
        copy: bool | None = None,  # noqa: ANN401
    ) -> np.ndarray:
        return np.array(self._arr, dtype=dtype, copy=copy)

    def __dlpack_device__(self) -> object:
        if isinstance(self._device, BaseException):
            raise self._device
        return self._device


class _BadDLPackOnly:
    """Non-array object whose ``__dlpack_device__`` raises or returns junk."""

    def __init__(self, device: object) -> None:
        self._device = device

    def __dlpack_device__(self) -> object:
        if isinstance(self._device, BaseException):
            raise self._device
        return self._device


def test_kill_mask_dlpack_host_and_error_guards() -> None:
    """CPU/pinned-host DLPack masks work; device and bad descriptors raise TypeError."""
    mask = np.ones(16, dtype=np.uint8)
    mask[[2, 9]] = 0
    wf = np.ones((16, 64), dtype=np.float32)
    dms = np.array([0.0, 5.0], dtype=np.float32)
    want_ddmt = DDMT(
        dmtlib.DDMTPlan(1000.0, 1500.0, 16, 0.001, dms, kill_mask=mask)
    ).execute(wf)
    plan = dmtlib.FDMTPlan(1000.0, 1500.0, 16, 64, 0.001, 8)
    cfg = dmtlib.BoxcarConfig(8, detect_thresh=2.0, per_call_masks=True)
    want_box = dmtlib.FDMTBoxcar(plan, cfg, nthreads=1).execute(wf, kill_mask=mask)

    for dev in ((1, 0), (3, 0), (11, 0), (), BufferError("not exportable")):
        wrapped = _DLPackMask(mask, dev)
        got_ddmt = DDMT(
            dmtlib.DDMTPlan(1000.0, 1500.0, 16, 0.001, dms, kill_mask=wrapped)
        ).execute(wf)
        np.testing.assert_array_equal(got_ddmt, want_ddmt)
        got_box = dmtlib.FDMTBoxcar(plan, cfg, nthreads=1).execute(
            wf, kill_mask=wrapped
        )
        np.testing.assert_array_equal(got_box.candidates, want_box.candidates)

    for dev in ((2, 0), (10, 0)):
        with pytest.raises(TypeError, match="host array"):
            dmtlib.DDMTPlan(
                1000.0, 1500.0, 16, 0.001, dms, kill_mask=_DLPackMask(mask, dev)
            )
        with pytest.raises(TypeError, match="host array"):
            dmtlib.FDMTBoxcar(plan, cfg, nthreads=1).execute(
                wf, kill_mask=_DLPackMask(mask, dev)
            )

    for bad in (
        np.ndarray,
        _BadDLPackOnly(BufferError("no dlpack")),
        _BadDLPackOnly("not-a-tuple"),
        _BadDLPackOnly(("bad-type", 0)),
    ):
        with pytest.raises(TypeError, match="1-D bool or integer array"):
            dmtlib.DDMTPlan(1000.0, 1500.0, 16, 0.001, dms, kill_mask=bad)


def test_gpu_phase_e_packed_3d_time_major_and_boxcar_reset_stream(
    cuda: str, xp: Lib
) -> None:
    """GPU 3D (1,...) packed shape, FDMTFFT/DDMTFFT device execute_time_major, boxcar reset_history(stream=)."""
    rng = np.random.default_rng(19)
    nchans, nsamps = 32, 256
    dms = np.array([0.0, 5.0, 12.0], dtype=np.float32)
    packed_cm = rng.integers(0, 256, (1, nchans, nsamps), dtype=np.uint8)
    packed_tm = np.ascontiguousarray(packed_cm.transpose(0, 2, 1))

    for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
        eng = cls(1000.0, 1500.0, nchans, 0.001, dms, nbits=8, backend=cuda)
        got = eng.execute(xp.asarray(packed_cm), nsamps=nsamps)
        xp.synchronize()
        assert got.ndim == 3
        assert got.shape[0] == 1
        assert got.shape[1] == len(dms)
        eng_tm_host = cls(1000.0, 1500.0, nchans, 0.001, dms, nbits=8, backend=cuda)
        want_tm = eng_tm_host.execute_time_major(packed_tm, nsamps=nsamps)
        eng.reset_history()
        got_tm = eng.execute_time_major(xp.asarray(packed_tm), nsamps=nsamps)
        xp.synchronize()
        assert got_tm.ndim == 3
        np.testing.assert_array_equal(xp.get(got_tm), want_tm)

    plan = dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, 16)
    f_host = dmtlib.FDMTFFT(plan, backend=cuda)
    f_dev = dmtlib.FDMTFFT(plan, backend=cuda)
    want_f = f_host.execute_time_major(packed_tm, nbits=8)
    got_f = f_dev.execute_time_major(xp.asarray(packed_tm), nbits=8)
    xp.synchronize()
    assert got_f.ndim == 3
    np.testing.assert_array_equal(xp.get(got_f), want_f)

    # Boxcar reset_history(stream=...) on GPU.
    s = xp.stream()
    for bcls in (dmtlib.FDMTBoxcar, dmtlib.FDMTFFTBoxcar):
        search = bcls(plan, dmtlib.BoxcarConfig(8), backend=cuda)
        search.reset_history(stream=s)
        xp.synchronize()
        with pytest.raises(TypeError, match="bool"):
            search.reset_history(stream=True)


def test_overlapping_out_buffers_rejected_device(cuda: str, xp: Lib) -> None:
    """Overlapping device input and out= views raise ValueError; adjacent views work."""
    nchans, nsamps, dt_max = 16, 64, 8
    plan = dmtlib.FDMTPlan(1000.0, 1500.0, nchans, nsamps, 0.001, dt_max)
    in_n = nchans * nsamps
    out_n = plan.dmt_size
    buf = xp.asarray(np.zeros(in_n + out_n, dtype=np.float32))
    wf = buf[:in_n].reshape(nchans, nsamps)
    out_overlap = buf[in_n - 4 : in_n - 4 + out_n]
    out_disjoint = buf[in_n : in_n + out_n]

    for cls in (dmtlib.FDMT, dmtlib.FDMTFFT):
        eng = cls(plan, backend=cuda)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute(wf, out=out_overlap)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute_tail(wf, nsamps // 2, out=out_overlap)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.reset(wf, dmt=out_overlap)
        got = eng.execute(wf, out=out_disjoint)
        xp.synchronize()
        assert got.shape == (plan.dmt_ndms, plan.dmt_nsamps)

    dms = np.array([0.0, 1.0], dtype=np.float32)
    ddmt_nsamps = 256
    ddmt_in = nchans * ddmt_nsamps
    for cls in (dmtlib.DDMT, dmtlib.SDMT, dmtlib.DDMTFFT):
        eng = cls(1000.0, 1500.0, nchans, 0.001, dms, backend=cuda)
        nout = eng.get_output_nsamps(ddmt_nsamps)
        assert nout > 0
        need = len(dms) * nout
        dbuf = xp.asarray(np.zeros(ddmt_in + need, dtype=np.float32))
        x = dbuf[:ddmt_in].reshape(nchans, ddmt_nsamps)
        with pytest.raises(ValueError, match="out must not overlap input"):
            eng.execute(x, out=dbuf[ddmt_in - 2 : ddmt_in - 2 + need])
        got = eng.execute(x, out=dbuf[ddmt_in : ddmt_in + need])
        xp.synchronize()
        assert got.shape == (len(dms), nout)


def test_generic_and_copied_dlpack_deferred_release_async(cp: Any) -> None:  # noqa: ANN401
    """Generic and IS_COPIED DLPack capsules defer deleter until stream completion."""
    import ctypes  # noqa: PLC0415

    class _DLPackVersion(ctypes.Structure):
        _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]

    class _DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class _DLDataType(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_uint8),
            ("bits", ctypes.c_uint8),
            ("lanes", ctypes.c_uint16),
        ]

    class _DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", _DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", _DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    deleter_t = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    class _DLManagedTensorVersioned(ctypes.Structure):
        _fields_ = [
            ("version", _DLPackVersion),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", deleter_t),
            ("flags", ctypes.c_uint64),
            ("dl_tensor", _DLTensor),
        ]

    pyapi = ctypes.pythonapi
    pyapi.PyCapsule_New.restype = ctypes.py_object
    pyapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

    # Keep live state per exported capsule until its deleter runs.
    live_handles: list[object] = []

    class _GenericDLPackArray:
        """Minimal generic DLPack producer (module != torch/cupy) with tracked deleter."""

        def __init__(self, arr: Any, *, flags: int = 0) -> None:  # noqa: ANN401
            self._arr = arr
            self._flags = flags
            self.deleter_calls = 0

        def __dlpack_device__(self) -> tuple[int, int]:
            return (2, int(self._arr.device.id))

        def __dlpack__(
            self,
            *,
            stream: int | None = None,
            max_version: tuple[int, int] | None = None,
        ) -> object:
            del stream, max_version
            shape_arr = (ctypes.c_int64 * self._arr.ndim)(*self._arr.shape)
            itemsize = self._arr.dtype.itemsize
            strides_arr = (ctypes.c_int64 * self._arr.ndim)(
                *(s // itemsize for s in self._arr.strides)
            )
            managed = _DLManagedTensorVersioned()

            def _on_delete(_ptr: int) -> None:
                self.deleter_calls += 1
                live_handles.remove(keep)

            cb = deleter_t(_on_delete)
            managed.version = _DLPackVersion(1, 0)
            managed.manager_ctx = None
            managed.deleter = cb
            managed.flags = self._flags
            managed.dl_tensor = _DLTensor(
                data=ctypes.c_void_p(self._arr.data.ptr),
                device=_DLDevice(2, int(self._arr.device.id)),
                ndim=self._arr.ndim,
                dtype=_DLDataType(2, 32, 1),  # float32
                shape=shape_arr,
                strides=strides_arr,
                byte_offset=0,
            )
            keep = (managed, shape_arr, strides_arr, cb, self._arr)
            live_handles.append(keep)
            return pyapi.PyCapsule_New(
                ctypes.addressof(managed), b"dltensor_versioned", None
            )

    fdmt, wf, want = warm_fdmt(cp)
    nb = cp.cuda.Stream(non_blocking=True)
    with nb:
        d_wf = cp.asarray(wf)
        d_out = cp.empty((fdmt.plan.dmt_ndms, fdmt.plan.dmt_nsamps), dtype=cp.float32)
    cp.cuda.Device().synchronize()

    # 1. Generic producer (flags=0) and copied export (flags=IS_COPIED=2) on input:
    #    both must stay async, defer deleter while stream is gated, produce exact
    #    output, and reap cleanly once the stream finishes.
    for flags in (0, 2):
        gen = _GenericDLPackArray(d_wf, flags=flags)
        with _StreamGate() as gate:
            gate.wait(nb.ptr)
            fdmt.execute(gen, out=d_out, stream=nb)
            # Call returned asynchronously; kernels are still behind gate, so
            # the producer's deleter must NOT have run yet.
            assert gen.deleter_calls == 0
            gate.release()
        nb.synchronize()
        np.testing.assert_array_equal(d_out.get(), want)
        # Next device call reaps the completed deferred capsule.
        fdmt.execute(d_wf, out=d_out, stream=nb)
        nb.synchronize()
        assert gen.deleter_calls == 1

    # 2. IS_COPIED on out= must still be rejected.
    copied_out = _GenericDLPackArray(d_out, flags=2)
    with pytest.raises(ValueError, match="writeable in place"):
        fdmt.execute(d_wf, out=copied_out, stream=nb)
    # Trigger reap for the rejected out capsule (its stream event is already done).
    fdmt.execute(d_wf, out=d_out, stream=nb)
    nb.synchronize()
    assert copied_out.deleter_calls == 1
    assert not live_handles


@pytest.mark.parametrize("nbits", [1, 4])
def test_fdmt_boxcar_subbyte_dlpack_parity(nbits: int, cuda: str, xp: Lib) -> None:
    """1-bit and 4-bit GPU DLPack FDMTBoxcar with kill mask matches CPU."""
    plan = dmtlib.FDMTPlan(
        1100.0, 1500.0, 32, 256, 0.001, 64, mode="valid", subband_depth=1
    )
    rng = np.random.default_rng(17 + nbits)
    maxv = (1 << nbits) - 1
    codes = rng.integers(0, maxv + 1, size=(32, 256), dtype=np.uint8)
    packed = pack_lsb_first(codes, nbits)
    kill = np.ones(32, dtype=np.uint8)
    kill[4:8] = 0
    cfg = dmtlib.BoxcarConfig(
        max_boxcar=16,
        detect_thresh=3.5,
        noise_sigma=0.5 if nbits == 1 else 2.0,
        input_nbits=nbits,
        input_mean=0.5 * maxv,
    )
    cpu = dmtlib.FDMTBoxcar(plan, cfg, backend="cpu", kill_mask=kill)
    gpu = dmtlib.FDMTBoxcar(plan, cfg, backend=cuda, kill_mask=kill)
    want = cpu.execute(packed)
    d_packed = xp.asarray(packed)
    got = gpu.execute(d_packed)
    assert isinstance(got, dmtlib.BoxcarResult)
    assert got.emitted_count == want.emitted_count
    _same_candidates(got.candidates, want.candidates)
    _same_candidates(gpu.flush().candidates, cpu.flush().candidates)
