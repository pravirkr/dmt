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
`uint8` for packed input, `complex64` for `pack_baseband`), raising `ValueError`
rather than silently copying or casting (including `load_history()` and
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

:::{dropdown} Code written for the old `buffer_size` layout
:icon: info

Code that allocates `plan.buffer_size` per beam still runs (a larger buffer
is accepted), but beams are now `dmt_size` apart. `buffer_size` is only the
largest tree level of one block; real allocations are in `memory_usage` (C++
`get_memory_usage()`).
:::

## Two signatures differ between engine families

They stay as they are, since changing them would break existing code:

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

- **Subband candidate times & negative-DM reference.** For `dt >= 0` (`DM >= 0`),
  an `FDMT` / `FDMTFFT` row and an `FDMTBoxcar` candidate's `peak_sample`,
  `begin_sample` and `end_sample` are arrival times at the lower edge
  `f_low_mhz` of the candidate's own subband (`f_min` for full-band). For
  `dt < 0` (`DM < 0`), `FDMT` and `FDMTFFT` reference output sample times to
  the upper edge (`f_max` / subband `f_high_mhz`) instead, so causality holds in
  reverse-dispersed sweeps; `Dedispersed.arrival_times()` handles both signs
  automatically. To line up positive-DM candidates of different subbands, shift
  each by `dispersion_delay(dm, f_min, f_low_mhz)` (`dmtlib.dispersion_delay`,
  `dmt::dispersion_delay`).
- **Dispersion constant (`kDispConstMT`) vs PRESTO/DSPSR.** All `dmt` engines
  use the TEMPO2 constant `kDispConstMT = 1 / 2.41e-4 = 4149.3776`
  s MHz² cm³ pc⁻¹ (`+0.0138%` above `kDispConstSI = 4148.8064` used by
  PRESTO/DSPSR/PSRCHIVE). When ingesting DSPSR coherently pre-dedispersed data
  via `chan_dm` or matching an ephemeris DM in `CohFDMT` / `BasebandDechirp`,
  convert with `DM_dmt = DM_SI * (kDispConstSI / kDispConstMT)`.
- **`BasebandFilterbank` lag-1 correlation at `tscrunch=1`.** Because
  `BasebandFilterbank` uses 50%-overlapping midpoint-Hann frames (`hop = n_v / 2`
  for `n_v >= 2`), adjacent output rows share half their raw voltage samples
  when `tscrunch == 1`, introducing a positive lag-1 temporal correlation in
  noise. Increase `tscrunch` (or account for lag-1 correlation downstream) when
  uncorrelated time samples are required.
- **`CohFDMTPlan.dm_grid_final` is piecewise monotonic.** The output is
  `ndm_coh` blocks of `ndm_fine` rows, coarse-major. Each block covers its
  coarse trial's fine window and neighbouring windows overlap, so the DMs
  increase within a block and step back at the next one. This rectangular
  layout is deliberate; sort the rows, or search each block, where a single
  increasing DM axis is needed.
- **Packed cold start with `skip_cold_prefix=False`.** In both `FDMTBoxcar`
  and `FDMTFFTBoxcar`, before the first sample of a stream, packed input is
  padded with code 0 while float input is padded with 0.0, so on packed input
  the cold windows (those reaching before the stream's start) carry a bias of
  `-input_mean` per missing sample. The default `skip_cold_prefix=True` never
  searches those windows.
- **`DDMTPlan` delays are lazy.** `DDMTPlan` evaluates delays on the fly
  (`delay()`, `max_delay`) and only materializes `delay_table` on demand; both
  `DDMT` and `SDMT` accept unsorted custom DM grids on CPU and GPU. See
  [direct dedispersion](direct_dedispersion.md).
- **GPU direct/skewed float32 running sums.** On GPUs, direct and skewed
  float32 paths accumulate channel running sums in compensated double-float
  (`DirectFloat2`, guarded Knuth `TwoSum` using round-to-nearest intrinsics
  safe under `-use_fast_math`) with Sterbenz-exact 3-op box differences,
  preserving 48-bit mantissa accuracy at FP32 throughput without FP64
  pipeline bottlenecks.
- **32-bit indices on GPUs.** The GPU engines index a beam's waterfall,
  the search's tree history and a standalone FDMT's output with 32-bit
  offsets: blocks of more than about 2^31 / nchans samples per beam (about
  322,000 samples at 6656 channels), tree histories above 2^32 elements
  (very wide DM ranges at fine resolution) and FDMT outputs above
  `INT32_MAX` elements raise instead of running. Use shorter blocks, a
  smaller `max_memory_bytes` (the skewed path has no tree history) or the
  CPU backend there.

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
