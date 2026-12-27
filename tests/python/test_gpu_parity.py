import dmtlib
import numpy as np
import pytest

from dmtlib import DDMT, DDMTFFT, FDMT, FDMTFFT, SDMT, CohFDMT

from ._helpers import pack_lsb_first

# Every test runs on the GPU backend of this build (the `gpu_backend`
# parameter of conftest.py: "cuda" or "hip") and compares with the CPU.


def on(backend: str, cls: type, *args: object, **kwargs: object) -> object:
    return cls(*args, backend=backend, **kwargs)


def test_fdmt_gpu_matches_cpu(gpu_backend: str) -> None:
    rng = np.random.default_rng(0)
    waterfall = rng.standard_normal((16, 64), dtype=np.float32)
    cpu = FDMT(1000.0, 1500.0, 16, 64, 0.001, 8, mode="roll")
    gpu = on(gpu_backend, FDMT, 1000.0, 1500.0, 16, 64, 0.001, 8, mode="roll")
    np.testing.assert_allclose(
        gpu.execute(waterfall), cpu.execute(waterfall), rtol=1e-4, atol=1e-4
    )


def test_fdmt_fft_gpu_matches_cpu(gpu_backend: str) -> None:
    rng = np.random.default_rng(1)
    waterfall = rng.standard_normal((16, 64), dtype=np.float32)
    cpu = FDMTFFT(1000.0, 1500.0, 16, 64, 0.001, 8, mode="roll")
    gpu = on(gpu_backend, FDMTFFT, 1000.0, 1500.0, 16, 64, 0.001, 8, mode="roll")
    np.testing.assert_allclose(
        gpu.execute(waterfall), cpu.execute(waterfall), rtol=1e-4, atol=1e-4
    )


def _assert_coh_close(got: np.ndarray, want: np.ndarray) -> None:
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-4 * np.abs(want).max())


def test_coh_fdmt_gpu_matches_cpu(gpu_backend: str) -> None:
    cfg = dmtlib.CohFDMTConfig(400.0, 1.0, 16, 4.0e-6, 10.0, 11.0)
    cpu = CohFDMT(cfg, 1)
    gpu = on(gpu_backend, CohFDMT, cfg)
    assert gpu.backend == gpu_backend
    rng = np.random.default_rng(2)
    data = rng.normal(0.0, 8.0, size=cpu.input_size()).astype(np.int8)
    want = cpu.execute(data)
    got = gpu.execute(data)
    _assert_coh_close(got, want)
    # out= reuse and a repeated (stateless) call.
    buf = np.empty(gpu.dmt_size, dtype=np.float32)
    again = gpu.execute(data, out=buf)
    assert np.shares_memory(again, buf)
    np.testing.assert_array_equal(again, got)


def test_fdmt_gpu_packed_matches_cpu(gpu_backend: str) -> None:
    # Integer-valued input: every partial sum is exact, so GPU and CPU agree
    # bit-for-bit (fast-math reassociation cannot change exact sums).
    nchans, nsamps, nbits = 64, 203, 4
    rng = np.random.default_rng(nbits)
    values = rng.integers(0, 2**nbits, size=(nchans, nsamps), dtype=np.uint32)
    packed = pack_lsb_first(values, nbits)
    cpu = FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 40)
    gpu = on(gpu_backend, FDMT, 1000.0, 1500.0, nchans, nsamps, 0.001, 40)
    ref = cpu.execute(values.astype(np.float32))
    np.testing.assert_array_equal(gpu.execute(packed, nbits=nbits), ref)


def test_fdmt_gpu_stepper_matches_cpu(gpu_backend: str) -> None:
    nchans, nsamps = 32, 128
    rng = np.random.default_rng(5)
    values = rng.integers(0, 4, size=(nchans, nsamps), dtype=np.uint8)
    packed = pack_lsb_first(values, 2)
    waterfall = values.astype(np.float32)

    cpu = FDMT(1000.0, 1500.0, nchans, nsamps, 0.001, 32, int_tree=False)
    gpu = on(
        gpu_backend, FDMT, 1000.0, 1500.0, nchans, nsamps, 0.001, 32, int_tree=False
    )
    cpu.reset(packed, nbits=2)
    gpu.reset(packed, nbits=2)
    while not cpu.is_finished:
        assert gpu.current_level == cpu.current_level
        assert gpu.num_subbands == cpu.num_subbands
        for s in range(cpu.num_subbands):
            np.testing.assert_allclose(
                gpu.view_subband_data(s),
                cpu.view_subband_data(s),
                rtol=1e-5,
                atol=1e-4,
            )
        cpu.advance()
        gpu.advance()
    np.testing.assert_allclose(gpu.finalize(), cpu.finalize(), rtol=1e-5, atol=1e-4)

    # Same streaming hard fail as the CPU.
    gpu.reset(waterfall)
    gpu.advance_until_remaining(2)
    with pytest.raises(RuntimeError):
        gpu.reset(waterfall)
    gpu.reset_history()
    np.testing.assert_allclose(
        gpu.get_effective_sigma_grid(), cpu.get_effective_sigma_grid()
    )


def test_fdmt_gpu_execute_out_buffer(gpu_backend: str) -> None:
    rng = np.random.default_rng(6)
    waterfall = rng.standard_normal((2, 16, 64), dtype=np.float32)
    gpu = on(gpu_backend, FDMT, 1000.0, 1500.0, 16, 64, 0.001, 8, nbeams=2)
    cpu = FDMT(1000.0, 1500.0, 16, 64, 0.001, 8, nbeams=2)
    out = np.empty(2 * gpu.plan.dmt_size, dtype=np.float32)
    got = gpu.execute(waterfall, out=out)
    assert np.shares_memory(got, out)
    np.testing.assert_allclose(got, cpu.execute(waterfall), rtol=1e-4, atol=1e-4)


def test_fdmt_history_moves_between_cpu_and_gpu(gpu_backend: str) -> None:
    # One plain-tree layout on every backend: a stream saved on the CPU
    # continues on the GPU and back, bit for bit on integer input, and the
    # header refuses a buffer from another configuration.
    rng = np.random.default_rng(12)
    blocks = [rng.integers(0, 8, size=(32, 128)).astype(np.float32) for _ in "abc"]
    ref = FDMT(1000.0, 1500.0, 32, 128, 0.001, 40)
    want = [ref.execute(b) for b in blocks]
    cpu = FDMT(1000.0, 1500.0, 32, 128, 0.001, 40)
    gpu = on(gpu_backend, FDMT, 1000.0, 1500.0, 32, 128, 0.001, 40)
    cpu.execute(blocks[0])
    gpu.load_history(cpu.save_history())
    np.testing.assert_array_equal(gpu.execute(blocks[1]), want[1])
    back = FDMT(1000.0, 1500.0, 32, 128, 0.001, 40)
    back.load_history(gpu.save_history())
    np.testing.assert_array_equal(back.execute(blocks[2]), want[2])
    np.testing.assert_array_equal(back.save_history(), ref.save_history())
    other = on(
        gpu_backend, FDMT, 1000.0, 1500.0, 32, 128, 0.001, 40, use_box_smearing=False
    )
    with pytest.raises(ValueError, match="different configuration"):
        other.load_history(ref.save_history())
    with pytest.raises(ValueError, match="reset_history"):
        gpu.load_history(np.zeros(gpu.history_state_size(), dtype=np.float32))


def test_ddmt_gpu_matches_cpu(gpu_backend: str) -> None:
    nchans, nsamps = 64, 1024
    rng = np.random.default_rng(7)
    waterfall = rng.standard_normal((nchans, nsamps), dtype=np.float32)
    cpu = DDMT(1000.0, 1500.0, nchans, 0.001, 50.0, 1.0)
    gpu = on(gpu_backend, DDMT, 1000.0, 1500.0, nchans, 0.001, 50.0, 1.0)
    np.testing.assert_allclose(
        gpu.execute(waterfall), cpu.execute(waterfall), rtol=1e-5, atol=1e-4
    )
    # Second block exercises the carried history on both backends.
    np.testing.assert_allclose(
        gpu.execute(waterfall[:, ::-1].copy()),
        cpu.execute(waterfall[:, ::-1].copy()),
        rtol=1e-5,
        atol=1e-4,
    )


# SDMT: a dense grid over many channels, so the GPU runs its shared-sum
# kernel (the DDMT kernel otherwise; the results are the same either way).
SDMT_ARGS = (1000.0, 1500.0, 256, 0.001, (0.4 * np.arange(400)).astype(np.float32))


def test_sdmt_gpu_matches_cpu(gpu_backend: str) -> None:
    nsamps = 1500
    rng = np.random.default_rng(9)
    waterfall = rng.standard_normal((256, nsamps), dtype=np.float32)
    cpu = DDMT(*SDMT_ARGS)
    gpu = on(gpu_backend, SDMT, *SDMT_ARGS)
    assert gpu.backend == gpu_backend
    for block in (waterfall, waterfall[:, ::-1].copy()):
        np.testing.assert_allclose(
            gpu.execute(block), cpu.execute(block), rtol=1e-5, atol=1e-3
        )


def test_ddmt_fft_gpu_matches_cpu(gpu_backend: str) -> None:
    rng = np.random.default_rng(13)
    args = (1100.0, 1500.0, 64, 0.001, 30.0, 0.25)
    cpu = DDMTFFT(*args, nbeams=2, method="nufft")
    gpu = on(gpu_backend, DDMTFFT, *args, nbeams=2, method="nufft")
    assert gpu.method_used == cpu.method_used
    for _ in range(3):
        waterfall = rng.standard_normal((2, 64, 2000), dtype=np.float32)
        a = cpu.execute(waterfall)
        b = gpu.execute(waterfall)
        np.testing.assert_allclose(b, a, rtol=0, atol=2e-5 * np.abs(a).max())
