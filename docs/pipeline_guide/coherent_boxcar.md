# Coherent search with candidates (CohFDMTBoxcar)

`CohFDMTBoxcar` runs the [coherent hybrid transform](coherent_hybrid.md) and
the [boxcar search](fdmt_boxcar.md) together. It returns candidates instead of
the DM-time plane. Each coarse trial's fine rows are searched as they are
made, so the whole plane is never stored.

## Configuration

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import dmtlib

coh = dmtlib.CohFDMTConfig(
    f_center=1406.25, bw_sub=1500 / 512, nsub=64, t_p=10e-6,
    dm_min=50.0, dm_max=60.0,
    format=dmtlib.BasebandFormat("FTPRI", nbits=8),
)
cfg = dmtlib.CohFDMTBoxcarConfig(
    coh, dmtlib.BoxcarConfig(max_boxcar=256, detect_thresh=7.0)
)
search = dmtlib.CohFDMTBoxcar(cfg, nthreads=8)       # or backend="cuda"
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
dmt::CohFDMTBoxcarConfig cfg{
    .cfdmt  = {.f_center = 1406.25F, .bw_sub = 1500.0F / 512.0F, .nsub = 64,
               .t_p = 10.0E-6F, .dm_min = 50.0F, .dm_max = 60.0F,
               .format = {.order = "FTPRI", .nbits = 8}},
    .boxcar = {.max_boxcar = 256, .detect_thresh = 7.0F}};
dmt::algorithms::CohFDMTBoxcar search(cfg, dmt::Exec::cpu(8));
```
:::
::::

The transform settings are those of `CohFDMT`, with `normalize` on: the
thresholds use the noise of the normalised output. The search settings are
those of `FDMTBoxcar`, for boxcar widths only.

## Processing a file

Read blocks as for `CohFDMT`: `search.block_nsamps` raw samples per subband,
advancing by `search.stride_nsamps`. The search keeps no state between
blocks. Instead, every block also searches the last
`search.lead_in_nsamps` (`max_boxcar - 1`) output samples of the block
before it, so every width is searched at every sample. Candidates whose
window ends in that lead-in belong to the previous block and are left out.

```python
plan = search.plan
for s0 in range(0, nsamps_file - plan.block_nsamps + 1, plan.stride_nsamps):
    res = search.execute(read_block(s0, plan.block_nsamps))
    for c in res.candidates:                      # NumPy structured array
        t = plan.output_time_offset + c["peak_sample"] * plan.tsamp
        report(t, c["dm"], c["snr"], c["width"])
```

- **Time.** `peak_sample` (the window's trailing end) counts output samples
  from the start of the stream. Its time is `plan.output_time_offset +
  peak_sample · plan.tsamp` after the stream's first raw sample, at frequency
  `plan.f_ref`. `res.input_sample_begin` and `res.input_nsamps` give the
  samples the block searched for, and consecutive blocks tile the stream.
- **DM.** `dm_idx` is `k · plan.ndm_fine + r` for coarse trial `k` and fine
  row `r`, and `dm` is `plan.dm_grid_final[dm_idx]`. Neighbouring coarse
  windows overlap, so a pulse near a window edge can be found by two trials.
  `plan.row_owned` flags the one row that owns each DM. Use it to sift.
- **Results.** Each result owns its candidates, so it stays valid after the
  next call. At most `max_candidates` (capped by `max_candidates_per_plane`
  when nonzero) are kept per block. With `OverflowPolicy.KEEP_BRIGHTEST`,
  they are the brightest; with `OverflowPolicy.KEEP_BRIGHTEST_BY_WIDTH`,
  narrow (`width^2 <= max_boxcar`) and wide (`width^2 > max_boxcar`) detections
  share both the per-DM and per-block quotas with a soft-floor split so wide
  red noise cannot crowd out narrow bursts.
- **Frontier & new stream.** `search.candidate_frontier` (and
  `search.get_candidate_frontier()`) reports the stream samples whose
  candidates are complete (equal to `search.searched_nsamps`).
  `search.reset_history()` makes the next block block 0.
- **Finite-block normalisation (`w / N`).** Because `CohFDMT` with
  `normalize=True` subtracts each channel's block mean over the `N` output
  samples of a block, a boxcar sum of width `w` on white noise has variance
  reduced by the exact factor `(1 - w / N)`. `CohFDMTBoxcar` applies this
  factor to its noise tables so white-noise S/N stays unit-calibrated, and
  rejects `max_boxcar >= N`. Note that a real pulse of width `w` still loses a
  fraction `w / N` of its amplitude to the block-mean subtraction; keep
  `max_boxcar / N <= 0.1` (use a longer block when searching very wide
  boxcars).

### The last block

The last block of a file is usually short. Pad it with zeros to a whole block
and pass the number of raw samples per subband that are data:

```python
res = search.execute_tail(padded_block, n_valid)
```

Only the outputs those samples make are searched, and the stream ends. The
next `execute()` raises until `reset_history()`.

## Masks

`execute(..., mask=..., notch=...)` takes a channel mask and notch ranges for
one block, as `CohFDMT.execute` does. Set `CohFDMTConfig.remove_dc=True` to
zero baseband DC bin 0 before power measurement, and
`CohFDMTConfig.min_notch_bw_frac` (default `0.5`) to auto-kill fine channels
whose surviving unnotched power fraction drops below the threshold so notch
slivers cannot skew S/N. Thresholds and S/N use the noise of the block's live
channels: kept by the constructor's `kill_mask` and the block's `mask`, not
auto-killed by a notch, and not dead in the data
(`search.block_stats()["live"]`).

A block whose live channels differ from the constructor's gets its own noise
tables. They are computed the first time that set of channels is seen, and
the last three sets are kept. A new set refills the fine FDMT tree once across
all widths (typically under a millisecond on large plans). Set
`BoxcarConfig.per_call_masks` to reserve the memory for per-block tables at
construction.

## Memory

`CohFDMTBoxcar.estimate_plan(cfg, backend=...)` resolves the budget-fitted
plan and memory estimate (`CohFDMTBoxcarPlan`, with `.plan` and `.memory`)
without allocating device buffers; `CohFDMTBoxcar.estimate_memory(cfg, ...)`
returns the memory breakdown alone, and `search.memory_usage` reports the same
right after construction. `CohFDMTBoxcar.estimate_minimum_memory(cfg, ...)`
gives the exact minimum budget that builds (`any max_memory_bytes >= budgeted`
succeeds monotonically with no gaps). Both give a
`CohFDMTBoxcarMemoryUsage`: the transform (`transform`, a
`CohFDMTMemoryUsage`), the search (`search`), the per-block noise tables
(`tables`) and the candidate store (`candidates`). On a GPU, `host` is the part
in host memory, and a first host-memory (NumPy) call lazily allocates a device
copy of the input block (`transform.host_staging`, outside `max_memory_bytes`);
device-array callers never allocate it. A nonzero `cfg.cfdmt.max_memory_bytes`
bounds `budgeted` (`0` means unlimited), which is all of it on the CPU and the
device part on a GPU: an automatic block (`block_nsamps = 0`) is shortened to
fit (subject to `min_useful_fraction`), and construction raises
`MemoryBudgetError` (a `ValueError` subclass with `.required_bytes` and
`.budget_bytes`) when no valid block fits or an explicit `block_nsamps` needs
more.

## GPU and device input

With `backend="cuda"`, `execute` and `execute_tail` also take device arrays
(PyTorch, CuPy, Numba, ...) on the instance's device. Pass `stream=` to read
and search them on your stream. The call returns when the block is searched,
and the candidates are in host memory.

## Two-stage pre-dechirp (`BasebandDechirp`)

At high DM and very fine time resolution (`n_p <= 4`, sub-2 µs on GBT 820 MHz),
each subband's intra-channel dispersion at `dm_min` makes `CohFDMT`'s channel
FFT length `mbin` exceed the 4096-bin fused GPU kernel limit, falling back to
cuFFT with multi-GiB spectrum buffers.

`BasebandDechirp` splits the work into two stages:

1. **Stage 1 (`BasebandDechirp`)** coherently removes a fixed reference DM
   (`dm_ref = dm_min`) per subband via all-pass phase-only overlap-save
   convolution (folding each subband's fractional-sample read remainder into the
   phase ramp), and writes ascending-frequency upper-sideband `complex64`
   voltages in `FTPRI` order (`BasebandDechirp.output_format()`).
2. **Stage 2 (`CohFDMTBoxcar` or `CohFDMT`)** searches `dm_min = 0` to
   `dm_max = delta_dm` on the dechirped stream (`skewed_input=False`,
   `format=BasebandDechirp.output_format()`). Because Stage 2 only sees the
   residual sweep `delta_dm`, `mbin` stays `<= 4096` (fused GPU kernel) down to
   `n_p = 2` (0.68 µs on GBT 820 MHz).

On a GPU backend, `BasebandDechirp.execute` returns a device `complex64` array
that passes directly into `CohFDMTBoxcar.execute` with no host round-trip. When
sizing VRAM for two-stage runs, budget for `BasebandDechirp.memory_usage.total`
(bounded scratch + chirp cache) plus the intermediate `complex64` buffer
(`output_size * 8` bytes) plus Stage 2's `CohFDMTBoxcar.memory_usage.budgeted`.
For coarse/moderate resolutions (`n_p >= 16`, or `n_p = 8` with narrow `delta_dm`),
single-stage skewed `CohFDMTBoxcar` is faster. Two-stage is 1.4× faster at
`n_p = 8` with `delta_dm = 20`, and at `n_p = 4` it is 4.0–4.6× faster and
uses 3.5–10× less engine memory.

## Pre-search RFI inspection (`BasebandFilterbank`)

`BasebandFilterbank` channelises raw baseband blocks directly into detected
float32 dynamic spectra (`(output_nsamps, nchans)` Stokes I, or `(2, output_nsamps,
nchans)` with `per_pol=True`) on the exact same ascending channel frequency grid
as `CohFDMTPlan.channel_frequencies`. Use it ahead of `CohFDMTBoxcar` to build
per-block `mask=` / `notch=` RFI masks on host or device arrays without leaving
the GPU; power-of-two `n_v` up to 4096 and `n_v == 1` run in zero-scratch fused
kernels on the GPU.

## Measured GUPPI 820 MHz runtime matrix

Measured via `bench/scripts/run_suite.py --suite cfdmt_boxcar` on synthetic
noise in the stitched GBT 820 MHz GUPPI configuration (96 × 2.93 MHz,
660.84–942.09 MHz, DM 500 + ΔDM, `dt_step = 1`, `max_boxcar = 128`, 10 GiB
budget):

:::{dropdown} Full runtime and memory tables
:icon: table

```{include} ../../bench/results/cfdmt_boxcar/plots/cfdmt_boxcar_summary.md
```
:::

```{seealso}
- [Coherent hybrid search](coherent_hybrid.md) for the transform, the DM grid
  and the input formats.
- [Boxcar search](fdmt_boxcar.md) for the scorer and its settings.
- [Benchmarks](../benchmarks.md#coherent-hybrid-search-cohfdmt) for
  benchmark reproduction and machine details.
```
