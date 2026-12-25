# Quirks and gotchas

Small things that are easy to trip over.

## Output length depends on the mode

The time axis has `plan.dmt_nsamps` samples (C++ `get_dmt_nsamps()`):

| mode | samples per block | history | first `startup_samples` outputs |
| :--- | :--- | :--- | :--- |
| `"valid"` | `nsamps` | yes | partial sums on the first block after a cold start |
| `"full"` | `nsamps` + largest delay magnitude | no | partial sums on every block |
| `"roll"` | `nsamps`, late samples wrapped to the start | no | wrapped; avoid for single-pulse searches |

Partial sums are written, not withheld (DDMT withholds them). See
[streaming](streaming_and_history.md).

## Custom grids are keyword-only in Python

So a float DM array can't land in the integer `dt_max`:

```python
FDMT(1200.0, 1600.0, 256, 1024, 1e-3, my_dm_array)           # TypeError
FDMT(1200.0, 1600.0, 256, 1024, 1e-3, dm_grid=my_dm_array)   # or dt_grid=
```

The planner sorts custom grids and drops duplicates.

## Pass contiguous arrays with exact dtype

The Python bindings require C-contiguous memory and exact dtype (`float32`,
`uint8` for packed input, `complex64` for `pack_baseband`), raising `TypeError`
for a wrong dtype and `ValueError` for a non-contiguous layout rather than
silently copying or casting (including `load_history()` and
in-place `dmt=` / `out=` buffers). Wrap strided slices such as
`waterfall[:, :nsamps]` or `waterfall[::2, :]` in `.copy()` or
`np.ascontiguousarray(...)` before `execute()`.

(output-buffers)=
## Output buffers

The output buffer holds only the transform; the engine owns its working
state, so your buffer is written, never used as scratch.

- **Size.** `nbeams * plan.get_dmt_size()` floats (Python `plan.dmt_size`),
  where `dmt_size` is $N_{\text{DM}} \times N_{\text{times}}$. Larger buffers
  are accepted; only the leading part is written.
- **Layout.** $(N_{\text{beams}}, N_{\text{DM}}, N_{\text{times}})$ row-major;
  beam $b$ starts at $b \cdot$ `dmt_size`.
- **Reuse.** Allocate once and pass it to every `execute()`. On the CPU the
  engine allocates nothing per call; on a GPU the first call with host
  memory allocates device copies of the input and output, kept for later
  calls.

```cpp
std::vector<float> buf(fdmt.get_nbeams() * fdmt.get_plan().get_dmt_size());
fdmt.execute(waterfall, buf);   // every block
```

In Python, `execute()` (including `FDMTFFT.execute()` and
`execute_time_major()`) returns a view of the output buffer. Pass `out=` to
reuse one buffer; without it every call allocates a new array.

```python
out = np.empty(fdmt.nbeams * fdmt.plan.dmt_size, dtype=np.float32)
for block in stream:
    dmt = fdmt.execute(block, out=out)
```

```{warning}
With `out=`, the returned view is **overwritten by the next call**. `.copy()`
what you keep.
```

(memory-budget)=
## Memory budget

The engines take `max_memory_bytes` (default 10 GiB, `0` for no limit). It
bounds the memory the engine owns: all of it on the CPU, device memory on a
GPU. Your input and output arrays are not counted.

- **Fitting.** An engine that would exceed the budget uses shorter chunks,
  segments or blocks where it can. When nothing fits, construction raises
  `MemoryBudgetError` (a `ValueError`; C++ `std::invalid_argument`) with
  `required_bytes` and `budget_bytes`.
- **Planning.** `estimate_memory(...)` gives what an engine would hold,
  without allocating it. `estimate_minimum_memory(...)` gives the smallest
  budget that builds.
- **Repeatable.** Paths and sizes follow the arguments, never the free memory
  of the card. If the card is too full, the call raises `MemoryError`.

Not counted, because only some calls need it:

- **Host arrays on a GPU.** The device buffers for host (NumPy) input and
  output, allocated by the first host call and reported as `host_staging`.
  `FDMTBoxcar` and `FDMTFFTBoxcar` do count theirs.
- **Time-major input.** The buffer in which `execute_time_major()` reorders
  packed input.
- **`BeamState`.** The states themselves, and on a GPU the two slots through
  which states in host memory are swapped (twice `beam_state_bytes`). See
  [multi-beam searches](multibeam.md).
- **`FDMTFFT` stepper.** Its level-by-level state, allocated on first use.

## Two signatures differ between engine families

- **Packed DDMT output is `int32`.** `DDMT` and `SDMT` sum packed input in
  32-bit integers, so their packed `execute()` (and `execute_time_major()`)
  writes an `int32` DM-time array; every other engine (`FDMT`, `FDMTFFT`,
  `DDMTFFT`, `CohFDMT`) writes `float32` for packed input too. Scale or cast
  before mixing the two.
- **`kill_mask` sits in different places.** In the DDMT family (`DDMT`,
  `SDMT`, `DDMTFFT`) it comes before `nbeams` in C++ and is positional in
  Python; in the FDMT family (`FDMTFFT`, `FDMTBoxcar`, `FDMTFFTBoxcar`) it
  follows `nbeams` (last in C++) and is keyword-only in Python. Pass it by
  name in Python to stay clear of the difference.

(stepper-rules)=
## Stepper rules

The stepper exposes the intermediate subband levels, for example to stop
before the root for a subband search:

```python
plan = FDMTPlan(f_min, f_max, nchans, nsamps, tsamp, dt_max, subband_depth=2)
fdmt = FDMT(plan, chunk_nsamps=nsamps)
fdmt.reset(block)                  # consume one block (level 0)
fdmt.advance_until_remaining(2)    # 4 subbands + 3 staggered
for s in range(fdmt.num_subbands):
    sub = fdmt.view_subband(s)     # data, ndt, nsamps, f_start, f_end, dt_grid,
                                   # chan_begin, chan_end, staggered
dmt = fdmt.finalize()              # finish to the root
```

With `k` levels remaining there are `2**k` equal subbands in ascending
frequency, then, if `subband_depth >= k`, `2**k - 1` *staggered* ones: extra
subbands of the same width that straddle the boundaries.

- **Finish each block.** In `mode="valid"`, `finalize()` before the next
  `reset()`/`execute()`, or it raises `RuntimeError` (C++
  `std::logic_error`). `reset_history()` abandons the block. `full`/`roll`
  allow restarting.
- **Whole blocks only.** The stepper needs `chunk_nsamps == nsamps` and raises
  otherwise. It is also not available on the *skewed-window path*, a
  low-memory path the engine picks for very large plans: use `execute()`, or
  a larger `max_memory_bytes`.
- **Keyword-only arguments in Python.** Pass `dmt=` (and `nbits=` for packed
  input) to `reset()` by keyword only; positional calls raise `TypeError`.
- **Slower than `execute()`.** The stepper computes one level at a time and
  ignores `fuse_levels`.
- **Views are overwritten.** On the CPU they share memory with the engine;
  copy what you keep. On CUDA from Python they are host copies.
- **Packed input.** With `int_tree=True` (the default), integer levels can't
  be viewed; construct with `int_tree=False`.
- **Multi-beam.** Views show beam 0 only; every beam is still processed.

## Search results and known limits

- **Times of subband candidates.** `peak_sample`, `begin_sample` and
  `end_sample` are arrival times at `f_low_mhz`, the lower edge of the
  candidate's own subband. To compare subbands, shift each by
  `dispersion_delay(dm, f_min, f_low_mhz)`.
- **Times at negative DM.** Rows with `dt < 0` refer to the upper edge of
  their own subband (`f_max` for the full band) instead of the lower one;
  `Dedispersed.arrival_times()` handles both signs.
- **Dispersion constant.** `dmt` uses $1 / 2.41 \times 10^{-4} = 4149.378$
  s MHz² pc⁻¹ cm³, the same value as TEMPO2, PRESTO and DSPSR, so DMs from
  those packages need no conversion. The physical value, 4148.806, is 0.014%
  smaller. A DM quoted with it converts as
  `dm = dm_si * kDispConstSI / kDispConstMT`.
- **Packed cold start with `skip_cold_prefix=False`.** In `FDMTBoxcar`,
  before the first sample of a stream, packed input is padded with code 0
  while float input is padded with 0.0, so on packed input the cold windows
  (those reaching before the stream's start) carry a bias of `-input_mean`
  per missing sample. `FDMTFFTBoxcar` pads with 0.0 for packed input too.
  The default `skip_cold_prefix=True` never searches those windows.
- **32-bit indices on GPUs.** The GPU engines index a beam's waterfall,
  the search's tree history and a standalone FDMT's output with 32-bit
  offsets: blocks of more than about 2^31 / nchans samples per beam (about
  322,000 samples at 6656 channels), tree histories above 2^32 elements
  (very wide DM ranges at fine resolution) and FDMT outputs above
  `INT32_MAX` elements raise instead of running. Use shorter blocks, a
  smaller `max_memory_bytes` (the skewed-window path keeps no tree history)
  or the CPU backend there.

## Logging and summaries

dmt is silent by default.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import dmtlib
dmtlib.set_log_level("debug")   # "off" (default) or "debug"
print(fdmt.summary())           # plan + engine: mode, threads, fusion, memory
print(fdmt.plan.summary())      # plan only
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
dmt::set_log_level(dmt::LogLevel::kDebug);   // kOff (default) or kDebug
```
:::
::::
