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

`FDMTPlan` sorts custom grids and drops duplicates. `DDMT` and `SDMT` keep the order you
give ([direct dedispersion](direct_dedispersion.md)).

## Pass contiguous arrays with exact dtype

The Python bindings never copy or cast silently:

- **Wrong dtype** raises `TypeError`. Use `float32`, `uint8` for packed input, and
  `complex64` for `pack_baseband`.
- **A non-contiguous array** raises `ValueError`. Wrap strided slices such as
  `waterfall[:, :nsamps]` or `waterfall[::2, :]` in `.copy()` or
  `np.ascontiguousarray(...)` before `execute()`.

This includes `load_history()` and in-place `dmt=` / `out=` buffers.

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

:::{dropdown} Code written for the old `buffer_size` layout
:icon: info

Code that allocates `plan.buffer_size` per beam still runs (a larger buffer
is accepted), but beams are now `dmt_size` apart. `buffer_size` is only the
largest tree level of one block; real allocations are in `memory_usage` (C++
`get_memory_usage()`).
:::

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

| Allocation | Engines | Allocated by |
| :--- | :--- | :--- |
| device buffers for host (NumPy) input and output (`host_staging`) | GPU engines, except `FDMTBoxcar` and `FDMTFFTBoxcar`, which count theirs | the first host call |
| the buffer that reorders packed time-major input | those with `execute_time_major()` | that call |
| `BeamState` states, and on a GPU two swap slots for states in host memory (twice `beam_state_bytes`) | [multi-beam](multibeam.md) engines | creating and first swapping them |
| the stepper's level-by-level state | `FDMTFFT` | first use |

## Packed DDMT output is `int32`

`DDMT` and `SDMT` sum packed input in 32-bit integers, so their packed
`execute()` (and `execute_time_major()`) writes an `int32` DM-time array; every
other engine (`FDMT`, `FDMTFFT`, `DDMTFFT`, `CohFDMT`) writes `float32` for
packed input too. Scale or cast before mixing the two.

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
frequency, then `2**k - 1` staggered ones if `subband_depth >= k`.

- **Finish each block.** In `mode="valid"`, `finalize()` before the next
  `reset()`/`execute()`, or it raises `RuntimeError` (C++
  `std::logic_error`). `reset_history()` abandons the block. `full`/`roll`
  allow restarting.
- **Whole blocks, tree path only.** The stepper needs `chunk_nsamps == nsamps`
  on the tree path and raises otherwise. The skewed-window path (chosen when
  `max_memory_bytes` is below the tree path's) has no stepper on any backend;
  use `execute()`, or a budget that fits the tree path.
- **Keyword-only arguments in Python.** Pass `dmt=` (and `nbits=` for packed
  input) to `reset()` by keyword only; positional calls raise `TypeError`.
- **No fusion.** It runs level by level; only `execute()` uses `fuse_levels`.
- **Views are overwritten.** On the CPU they share memory with the engine;
  copy what you keep. On CUDA from Python they are host copies.
- **Packed input.** With `int_tree=True` (the default), integer levels can't
  be viewed; construct with `int_tree=False`.
- **Multi-beam.** Views show beam 0 only; every beam is still processed.

## Search results and known limits

### Subband candidate times

An `FDMTBoxcar` candidate's `peak_sample`, `begin_sample` and `end_sample`, and an
`FDMT` / `FDMTFFT` row, are arrival times at the lower edge `f_low_mhz` of their own
subband (`f_min` for the full band). To line up candidates of different subbands, shift
each by `dispersion_delay(dm, f_min, f_low_mhz)` (`dmtlib.dispersion_delay`,
`dmt::dispersion_delay`).

For negative DMs, `FDMT` and `FDMTFFT` refer to the upper edge instead (`f_max`, or the
subband's `f_high_mhz`), so causality holds; `Dedispersed.arrival_times()` handles both
signs.

### Dispersion constant

`dmt` uses $1 / 2.41 \times 10^{-4} = 4149.378$ s MHz² pc⁻¹ cm³, the same value as
TEMPO2, PRESTO and DSPSR, so DMs from those packages need no conversion. The physical
value, 4148.806, is 0.014% smaller. A DM quoted with it converts as
`dm = dm_si * kDispConstSI / kDispConstMT`.

### 32-bit indices on GPUs

The GPU engines raise, instead of running, above these sizes:

| Limit | Reached by |
| :--- | :--- |
| about 2^31 / nchans samples per beam and block | about 322,000 samples at 6656 channels |
| 2^32 elements of tree history in a search | very wide DM ranges at fine resolution |
| `INT32_MAX` elements of a standalone FDMT's output | many DM trials × long blocks |

Use shorter blocks, a smaller `max_memory_bytes` (the skewed path has no tree history)
or the CPU backend there.

### Packed cold start with `skip_cold_prefix=False`

The default `skip_cold_prefix=True` never searches the windows that reach before the
stream's start. With `False`, `FDMTBoxcar` pads packed input with code 0 there (float input
with 0.0), so those windows carry a bias of `-input_mean` per missing sample.
`FDMTFFTBoxcar` pads with 0.0 for packed input too.

### The CohFDMT DM axis is not increasing

`CohFDMTPlan.dm_grid_final` holds `ndm_coh` blocks of `ndm_fine` rows, coarse-major. Each block covers its coarse
trial's fine window and neighbouring windows overlap, so the DMs increase within a block
and step back at the next one. Sort the rows, or search each block, where you need a
single increasing axis.

### `BasebandFilterbank` rows are correlated at `tscrunch=1`

Its frames are 50%-overlapping midpoint-Hann (`hop = n_v / 2` for `n_v >= 2`), so adjacent
output rows share half their raw voltage samples and their noise has a positive lag-1
correlation. Increase `tscrunch` when you need uncorrelated time samples, or account for
it downstream.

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
