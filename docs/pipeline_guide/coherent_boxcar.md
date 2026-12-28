# Coherent search with candidates (CohFDMTBoxcar)

`CohFDMTBoxcar` runs the [coherent hybrid transform](coherent_hybrid.md) and the
[boxcar search](fdmt_boxcar.md) together and returns candidates. Each coarse trial's fine rows
are searched as they are made, so the whole DM–time plane is never stored.

:::{admonition} In short
:class: dmt-summary

- **Read blocks as for `CohFDMT`**, and end the file with `execute_tail()`.
- **Every width at every sample:** each block also searches the last
  `max_boxcar - 1` output samples of the block before it.
- **Keep `max_boxcar` under a tenth of a block's output samples**, or wide
  pulses lose S/N to the block normalisation.
- **High DM at very fine resolution** (`n_p <= 4`): run `BasebandDechirp` first.
:::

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

The transform settings are those of `CohFDMT`, with `normalize` on: the thresholds use the noise
of the normalised output. The search settings are those of `FDMTBoxcar`, for boxcar widths only
(no trapezoids).

## Processing a file

```python
plan = search.plan
for s0 in range(0, nsamps_file - plan.block_nsamps + 1, plan.stride_nsamps):
    res = search.execute(read_block(s0, plan.block_nsamps))
    for c in res.candidates:                      # NumPy structured array
        t = plan.output_time_offset + c["peak_sample"] * plan.tsamp
        report(t, c["dm"], c["snr"], c["width"])
```

- **Blocks.** Read them as for `CohFDMT`: `search.block_nsamps` raw samples per subband, advancing by
  `search.stride_nsamps`. The search keeps no state between blocks.
- **Lead-in.** Every block also searches the last `search.lead_in_nsamps` (`max_boxcar - 1`) output
  samples of the block before it. Candidates whose window ends there belong to the previous block
  and are left out.
- **Time.** `peak_sample` (the window's trailing end) counts output samples from the start of the
  stream. Its time is `plan.output_time_offset + peak_sample · plan.tsamp` after the stream's first
  raw sample, at frequency `plan.f_ref`. `res.input_sample_begin` and `res.input_nsamps` give the
  samples the block searched for, and consecutive blocks tile the stream.
- **DM.** `dm_idx` is `k · plan.ndm_fine + r` for coarse trial `k` and fine row `r`, and `dm` is
  `plan.dm_grid_final[dm_idx]`. Neighbouring coarse windows overlap, so a pulse near a window edge
  can be found by two trials. `plan.row_owned` flags the one row that owns each DM. Use it to sift.
- **Results.** Each result owns its candidates, so it stays valid after the next call. The caps and
  the `overflow_policy` work as on [`FDMTBoxcar`](fdmt_boxcar.md#candidate-limits), per block.
- **Frontier and new stream.** `search.candidate_frontier` reports the stream samples whose candidates
  are complete (equal to `search.searched_nsamps`). `search.reset_history()` makes the next block
  block 0.

### Wide boxes against the block length

`normalize=True` subtracts each channel's mean over the `N` output samples of a block, so a real pulse
of width `w` loses a fraction `w / N` of its amplitude. **Keep `max_boxcar / N <= 0.1`,** with a longer
block for very wide boxcars.

White-noise S/N stays calibrated: the subtraction reduces the variance of a width-`w` sum by exactly
`(1 - w / N)`, and the noise tables include that factor. `max_boxcar >= N` is rejected.

### The last block

Pad a short last block with zeros to a whole block, and pass the number of raw samples per subband that
are data:

```python
res = search.execute_tail(padded_block, n_valid)
```

Only the outputs those samples make are searched, and the stream ends. The next `execute()` raises until
`reset_history()`.

## Masks

`execute(..., mask=..., notch=...)` takes a channel mask and notch ranges for one block, as
`CohFDMT.execute` does; `remove_dc` and `min_notch_bw_frac` work
[as they do there](coherent_hybrid.md#noise-statistics-and-sn).

- **S/N uses the block's live channels:** kept by the constructor's `kill_mask` and the block's `mask`, not
  auto-killed by a notch, and not dead in the data (`search.block_stats()["live"]`). Pass that mask to
  `plan.get_effective_variance_grid(w, mask)` to get the same noise.
- **Reserve the memory** for per-block tables at construction with `BoxcarConfig.per_call_masks`.

:::{dropdown} What a new mask costs
:icon: info

A block whose live channels differ from the constructor's gets its own noise tables. They are computed the
first time that set of channels is seen, and the last three sets are kept. A new set refills the fine FDMT
tree once across all widths (a few milliseconds on large plans).
:::

## Memory

`estimate_plan`, `estimate_memory` and `estimate_minimum_memory` work
[as on `CohFDMT`](coherent_hybrid.md#choosing-the-block-length), here from a `CohFDMTBoxcarConfig`. The first
returns a `CohFDMTBoxcarPlanEstimate` (`.plan` and `.memory`), and the minimum budget is the last one's
`budgeted`.

| `CohFDMTBoxcarMemoryUsage` | Holds |
| :--- | :--- |
| `transform` | the transform (a `CohFDMTMemoryUsage`) |
| `search` | the search |
| `tables` | the per-block noise tables |
| `candidates` | the candidate store |
| `host` | on a GPU, the part in host memory |
| `budgeted` | what the budget bounds: everything on the CPU, the device part on a GPU |

- **Budget.** `cfg.cfdmt.max_memory_bytes` bounds `budgeted` (`0` means unlimited). An automatic block
  (`block_nsamps = 0`) is shortened to fit, down to `min_useful_fraction`. Construction raises
  `MemoryBudgetError` (a `ValueError` subclass with `.required_bytes` and `.budget_bytes`) when no valid block
  fits or an explicit `block_nsamps` needs more.
- **NumPy input on a GPU** lazily allocates a device copy of the input block on the first call
  (`transform.host_staging`, outside the budget). Device-array callers never allocate it.

## GPU and device input

With `backend="cuda"`, `execute` and `execute_tail` also take device arrays (PyTorch, CuPy, Numba, ...) on the
instance's device. Pass `stream=` to read and search them on your stream. The call returns when the block is
searched, and the candidates are in host memory.

## Two-stage pre-dechirp (`BasebandDechirp`)

At high DM and very fine time resolution, first remove `dm_min` from each subband with `BasebandDechirp`, then
search the rest:

```{image} ../diagrams/light/predechirp.svg
:class: only-light dmt-diagram
:alt: One stage: baseband into CohFDMTBoxcar from dm_min to dm_max. Two stages: BasebandDechirp removes dm_min from each subband, then CohFDMTBoxcar searches 0 to delta_dm on complex64 voltages
```
```{image} ../diagrams/dark/predechirp.svg
:class: only-dark dmt-diagram
:alt: One stage: baseband into CohFDMTBoxcar from dm_min to dm_max. Two stages: BasebandDechirp removes dm_min from each subband, then CohFDMTBoxcar searches 0 to delta_dm on complex64 voltages
```

| Resolution | Use |
| :--- | :--- |
| `n_p <= 4` (sub-2 µs on GBT 820 MHz) | two stages: 4.1–4.6× faster on the GPU at `n_p = 4`, with 3.5–10× less engine memory |
| `n_p = 8` | two stages for a wide `delta_dm` (1.4× faster at 20), one stage for a narrow one |
| `n_p >= 16` | one stage, with `skewed_input` |

- **Stage 2** searches `dm_min = 0` to `dm_max = delta_dm` with `skewed_input=False` and
  `format=BasebandDechirp.output_format()`, through `CohFDMTBoxcar` or `CohFDMT`.
- **On a GPU,** `BasebandDechirp.execute` returns a device `complex64` array that passes directly into
  `CohFDMTBoxcar.execute`, with no host round-trip.
- **GPU memory for both stages:** `BasebandDechirp.memory_usage.total` (bounded scratch + chirp cache), plus the
  intermediate `complex64` buffer (`output_size * 8` bytes), plus Stage 2's
  `CohFDMTBoxcar.memory_usage.budgeted`.

Measured runtimes are on the [Benchmarks](../benchmarks.md#coherent-hybrid-search-cohfdmt) page.

:::{dropdown} Why two stages are faster, and how stage 1 works
:icon: info

In one stage, each subband's intra-channel dispersion at `dm_min` makes `CohFDMT`'s channel FFT length `mbin`
exceed the 8192-bin fused GPU kernel limit, falling back to cuFFT with multi-GiB spectrum buffers. Stage 2 only
sees the residual sweep `delta_dm`, so `mbin` stays `<= 4096` (fused GPU kernel) down to `n_p = 2` (0.68 µs on
GBT 820 MHz).

`BasebandDechirp` coherently removes a fixed reference DM (`dm_ref = dm_min`) per subband via all-pass phase-only
overlap-save convolution, folding each subband's fractional-sample read remainder into the phase ramp. It writes
ascending-frequency upper-sideband `complex64` voltages in `FTPRI` order.
:::

## Pre-search RFI inspection (`BasebandFilterbank`)

`BasebandFilterbank` channelises raw baseband blocks into detected float32 dynamic spectra. Use it ahead of
`CohFDMTBoxcar` to build per-block `mask=` / `notch=` RFI masks on host or device arrays without leaving the GPU.

- **Output:** `(output_nsamps, nchans)` Stokes I, or `(2, output_nsamps, nchans)` with `per_pol=True`.
- **Channels:** exactly the ascending frequency grid of `CohFDMTPlan.channel_frequencies`.
- **GPU:** power-of-two `n_v` up to 4096 and `n_v == 1` run in zero-scratch fused kernels.

```{seealso}
- [Coherent hybrid search](coherent_hybrid.md) for the transform, the DM grid
  and the input formats.
- [Boxcar search](fdmt_boxcar.md) for the scorer and its settings.
- [Benchmarks](../benchmarks.md#coherent-hybrid-search-cohfdmt) for
  the measured GUPPI 820 MHz runtime matrix, reproduction commands, and machine
  details.
```
