# Python API reference

The `dmtlib` package, by topic:

- [Engines](python_engines.md): `FDMT`, `FDMTFFT`, `DDMT`, `SDMT`, `DDMTFFT`,
  one-call dedispersion, and `BeamState` for many beams.
- [Candidate search](python_search.md): `FDMTBoxcar`, `FDMTFFTBoxcar`,
  `CohFDMTBoxcar` and the candidates they return.
- [Baseband](python_baseband.md): `CohFDMT`, `BasebandDechirp` and
  `BasebandFilterbank`.
- [Plans, grids and utilities](python_plans.md): plans, DM grids, channel
  order, simulation, sensitivity, FFT planner and logging.
- [Memory usage](python_memory.md): what each engine holds or would hold.

```{toctree}
:hidden:

python_engines
python_search
python_baseband
python_plans
python_memory
```

## Backends

`backend=` selects `"cpu"` (default), `"cuda"` or `"hip"`, `device=` the GPU,
and `nthreads=` the OpenMP threads on the CPU (GPU backends ignore it). A
backend that is not in the build raises `ValueError`. NumPy arrays work on every
backend; a GPU backend copies them to the device and back and returns when the
result is on the host.

On the FDMT and DDMT engines, every option after the grid, plan or config is
keyword-only. Packed `DDMT` / `SDMT` output is `int32` (`float32` on every
other engine); see
[quirks and gotchas](../pipeline_guide/quirks_and_gotchas.md).

```{eval-rst}
.. autofunction:: dmtlib.available_backends

.. autofunction:: dmtlib.build_info
```

(device-arrays)=
## Device arrays

On a GPU backend, engines read and write PyTorch, CuPy and Numba arrays in
place, and any other array with `__dlpack__` or `__cuda_array_interface__` on
the engine's device. This covers the `execute` methods (also
`execute_time_major()`, `execute_tail()` and `execute_batch()`), `drain(tail)`,
the stepper's `reset()`, and `save_history()` / `load_history()`. The boxcar
engines return host candidates. See
[tutorial 8](../tutorials/08_gpu_zero_copy_arrays.ipynb).

```python
import cupy as cp

fdmt = dmtlib.FDMT(f_min, f_max, nchans, nsamps, tsamp, dt_max, backend="cuda")
waterfall = cp.asarray(block)                  # or a torch.cuda tensor
dmt = fdmt.execute(waterfall)                  # a cupy.ndarray on the GPU
out = cp.empty(fdmt.plan.dmt_size, cp.float32)
dmt = fdmt.execute(waterfall, out=out, stream=cp.cuda.Stream())
```

- **Dtype and layout.** Arrays must be C-contiguous with the exact dtype:
  float32, uint8 for packed input, and uint8, int8 or complex64 for baseband.
  A wrong dtype raises `TypeError`, a wrong layout `ValueError`.
- **Output.** Without `out=` the result is a new array of the input's library.
  With `out=`, which must be writeable, it is a view of `out`. JAX and bare
  `__cuda_array_interface__` objects need `out=`.
- **Streams.** The call queues its work and returns. `stream=` takes a handle,
  or a PyTorch, CuPy or Numba stream; the default is the input library's
  current stream. Synchronise that stream before reading the result.
- **Input written on another stream.** PyTorch orders only the work on its
  current stream. If another stream wrote the input, call inside
  `with torch.cuda.stream(...)` or synchronise first.
- **Lifetime.** Keep inputs alive until the stream has read them. Only PyTorch
  inputs can be dropped at once.
- **Stepper.** `advance()` and `finalize()` stay on the stream of `reset()`
  unless given another. `view_*` returns host copies.
