# Coherent hybrid search (CohFDMT)

`CohFDMT` searches baseband voltages for short dispersed pulses with the hybrid algorithm
of Zackay & Ofek (2017): coherent dedispersion at a few *coarse* DM trials, and a fine FDMT
around each. This gives nearly the sensitivity of full coherent dedispersion at every DM, at
FDMT cost. It is meant for offline processing of recorded baseband (GUPPI raw, LOFAR, PSRDADA
files), read block by block.

:::{admonition} In short
:class: dmt-summary

- **Resolution:** `t_p` sets the output sampling and, with the DM range, the
  number of DM rows.
- **No state between calls:** read `plan.block_nsamps` samples, then advance by
  `plan.stride_nsamps`.
- **S/N needs no calibration run:** divide a boxcar sum by the square root of
  the plan's variance grid.
- **For candidates** instead of the DM–time plane, use
  [`CohFDMTBoxcar`](coherent_boxcar.md).
:::

```{image} ../diagrams/light/coherent_stages.svg
:class: only-light dmt-diagram
:alt: One block through CohFDMT: a forward FFT once, then for each coarse DM coherent dedispersion, inverse FFT and detection, channel alignment and a fine FDMT, whose rows CohFDMTBoxcar can search as they are made
```
```{image} ../diagrams/dark/coherent_stages.svg
:class: only-dark dmt-diagram
:alt: One block through CohFDMT: a forward FFT once, then for each coarse DM coherent dedispersion, inverse FFT and detection, channel alignment and a fine FDMT, whose rows CohFDMTBoxcar can search as they are made
```

Each subband is split into `n_p` fine channels, so the output sampling is
`tsamp = n_p / bw_sub ≈ t_p`. Channels are detected to Stokes I (`|X|² + |Y|²`), and the fine
FDMT covers the residual DM in `[-Δ, +Δ]`.

## Configuration

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import dmtlib

cfg = dmtlib.CohFDMTConfig(
    f_center=1406.25,        # MHz, centre of the whole band
    bw_sub=1500 / 512,       # MHz per subband (GUPPI: 2.9296875)
    nsub=64,
    t_p=10e-6,               # target resolution, s
    dm_min=50.0, dm_max=60.0,
    dt_step=16,              # optional: coarser DM rows for wider pulses
    format=dmtlib.BasebandFormat("FTPRI", nbits=8),
)
search = dmtlib.CohFDMT(cfg, nthreads=8)          # or backend="cuda"
print(search.plan.summary())
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
dmt::CohFDMTConfig cfg{.f_center = 1406.25F, .bw_sub = 1500.0F / 512.0F,
                       .nsub = 64, .t_p = 10.0E-6F,
                       .dm_min = 50.0F, .dm_max = 60.0F, .dt_step = 16,
                       .format = {.order = "FTPRI", .nbits = 8}};
dmt::algorithms::CohFDMT search(cfg, dmt::Exec::cpu(8));
```
:::
::::

| Field | Meaning |
| :--- | :--- |
| `f_center`, `bw_sub`, `nsub` | Band layout. Each subband is complex baseband, critically sampled (interval `1 / bw_sub`), upper sideband, DC at its centre. |
| `t_p` | Target output resolution. `n_p = t_p · bw_sub` is rounded to the nearest 2,3,5,7-smooth integer (`plan.n_p`, `plan.tsamp`). A power of two is fastest. |
| `dm_min`, `dm_max` | DM range. |
| `block_nsamps` | Raw samples per subband you read per block (0 = automatic, see below). |
| `nbin` | Forward FFT length (0 = automatic). |
| `smear_tol` | Largest residual intra-channel smearing, in output samples (default 1). |
| `filter_leakage` | Share of the channel filter's impulse-response energy allowed past each FFT block's overlap (default `1e-4`). It sets the filter's part of `plan.noverlap`. |
| `dt_step` | Stride between fine delay trials (default 1). |
| `normalize` | Normalise every channel to zero mean and unit variance (default on). |
| `remove_dc` | Zero baseband DC bin 0 of each subband before power stats and dedispersion (default off). |
| `min_notch_bw_frac` | Minimum surviving unnotched power fraction in `[0, 1]` to keep a partially notched channel live (default `0.5`; `0` disables auto-kill). |
| `skewed_input` | Read each subband from `plan.subband_read_offsets` so the block only needs the sweep of `dm_max - dm_min` (default off). |
| `format` | Input layout and encoding (below; supports `nbits` 2, 4, 8, 32 and mirrored `descending`/`lower_sideband` flags). |
| `subband_groups` | Subbands per input array, e.g. `[64] * 8` for eight GUPPI node files. |
| `min_useful_fraction` | Smallest share of valid output samples the automatic block may be shortened to when fitting the budget (default 0.25; `0` disables the limit). |
| `max_memory_bytes` | Engine {ref}`memory budget <memory-budget>` in bytes (default 10 GiB; `0` = unlimited). |

## Input formats

`BasebandFormat.order` names the four axes outermost first; any permutation of `P`
(polarisation), `RI` (real/imaginary), `T` (time) and `F` (subband) is accepted.

| Data | `order` | `nbits` | Notes |
| :--- | :--- | :--- | :--- |
| GUPPI raw (GBT, Parkes, BL) | `FTPRI` | 8, 4, or 2 | signed; 4-bit has real in the high nibble (`msb_first=True`); set `descending=True, lower_sideband=True` when `CHAN_BW < 0` |
| LOFAR (separate Xr, Xi, Yr, Yi) | `PRITF` | 8 | concatenate the four streams |
| PSRDADA time-major | `TFPRI` | 8 | |
| Pre-dechirped / float32 voltages | `FTPRI` | 32 | `complex64` (`RI` innermost), e.g. `BasebandDechirp.output_format()` |

Interleaved T-inner layouts (such as GUPPI `FTPRI`) take a vectorised fast path. Other orders
are decoded with strided loads.

### Multiple files per block

A GUPPI band spread over several nodes (for example blc00–blc07) can be passed as one array per
node, in ascending frequency. Set `subband_groups=[64] * 8` and call
`search.execute([node0, node1, ...])`. All subbands then go through one full-band FDMT.

```{warning}
Splitting the FDMT per node would lose a factor `√8` in S/N, for emission across all eight
nodes. A burst confined to a fraction of the band gains S/N from a matching narrower window
instead, so a full-band search alone can miss spectrally narrow bursts.
```

## Processing a file: stateless blocks

Each `execute()` searches one self-contained block; the engine keeps no state between calls.
Advance the read position by `plan.stride_nsamps`, and the valid outputs tile the time axis
exactly.

```{image} ../diagrams/light/coherent_blocks.svg
:class: only-light dmt-diagram
:alt: Three consecutive blocks, each a sweep and margin, a valid output and a short margin. Blocks start stride_nsamps apart and overlap by overlap_nsamps, so their valid outputs tile the time axis
```
```{image} ../diagrams/dark/coherent_blocks.svg
:class: only-dark dmt-diagram
:alt: Three consecutive blocks, each a sweep and margin, a valid output and a short margin. Blocks start stride_nsamps apart and overlap by overlap_nsamps, so their valid outputs tile the time axis
```

```python
plan = search.plan
out = None
for s0 in range(0, nsamps_file - plan.block_nsamps + 1, plan.stride_nsamps):
    block = read_block(s0, plan.block_nsamps)       # your reader, uint8/int8
    out = search.execute(block, out=out)            # (plan.ndm, plan.output_nsamps)
    t0 = s0 * plan.tbin + plan.output_time_offset   # time of out[:, 0]
    find_candidates(out, t0, plan.tsamp, plan.dm_grid_final)
```

- **Overlap.** `plan.overlap_nsamps` is the dispersion sweep at `dm_max` (with `skewed_input`,
  the sweep of `dm_max - dm_min`) plus the coherent filter margins.
- **Output axes.** `out[i, j]` is DM `plan.dm_grid_final[i]` at arrival time
  `t0 + j · plan.tsamp` at frequency `plan.f_ref` (`f_min`, the bottom edge of the band, the
  default of every engine), for every row.
- **Input size.** The byte size of a block is `search.input_size()` (per group:
  `input_size(g)`). The array may have any shape, as long as it is C-contiguous and its bytes
  are in the configured `order`.
- **Last block (`execute_tail`).** Zero-pad a short final block to `block_nsamps` and call
  `arr, n_valid_out = search.execute_tail(block, n_valid)`. Only the `n_valid` raw samples are
  used for power stats and normalisation, and `n_valid_out` leading output samples depend solely
  on real data.
- **Output buffer.** `execute(out=...)` reuses a result buffer.
- **Concurrency.** Use one instance per thread or stream: calls on one instance take turns. On
  the GPU, device-memory calls on different streams are ordered, each after the previous call's
  device work.

### Choosing the block length

Leave it automatic: that aims for four times as many valid samples as the sweep costs, within
1 GiB of spectrum. A block pays once for the forward transform of all its samples, sweep
included; every coarse trial then transforms only the part of each channel that reaches the valid
output. The useful fraction is `stride / block` (`plan.summary()` prints it). Longer blocks help
most when there are few coarse trials, and memory grows with the block:

| Buffer | Size |
| :--- | :--- |
| spectrum | 16 bytes × `nsub` × `nfft` × `nbin` (≈ 16 bytes per dual-pol raw sample) |
| waterfall | `nchans` × `plan.fdmt_nsamps` floats (one coarse trial) |
| result | `plan.ndm` × `plan.output_nsamps` floats (your buffer) |

To size it without allocating:

| Call | Returns |
| :--- | :--- |
| `CohFDMT.estimate_plan(config, backend=...)` | the budget-fitted plan and its exact memory (`CohFDMTPlanEstimate`, with `.plan` and `.memory`) |
| `CohFDMT.estimate_memory(config, backend=...)` | the `CohFDMTMemoryUsage` alone, equal to `search.memory_usage` after construction |
| `CohFDMT.estimate_minimum_memory(config, backend=...)` | the smallest budget that builds |

Any `max_memory_bytes >= min_mem.total` succeeds, without gaps; a tighter one raises
`MemoryBudgetError`, and `max_memory_bytes=0` is unlimited. `plan.memory_estimate()` is only a
rough lower bound.

:::{dropdown} The filter margin (`plan.noverlap`)
:icon: info

Each FFT block keeps `plan.noverlap` raw samples per side for the coherent filter: the channel's
chirp response at `dm_max` plus the ringing of the channel filter. The ringing part is sized so
that at most `filter_leakage` of the filter's impulse-response energy falls outside it.

The default of `1e-4` leaves an amplitude tail of about 1%, below 8-bit quantisation noise.
Against `1e-6` it changes the output by about `2e-4` of the peak. In the GUPPI reference search it
cuts the margin from 1470 to 540 samples per side, and the automatic `nbin` then picks 256-bin
channel transforms instead of 1024-bin ones.
:::

## The DM grid

### Coarse trials

The coarse step is the largest that keeps the residual smearing inside the bottom channel, at the
edge of a coarse window, within `smear_tol · tsamp`. `plan.intra_channel_smear` reports the worst
case achieved.

- **Set by the bottom channel's width.** Channels are `bw_sub / n_p` wide, so there are
  `nsub · n_p` across the band. The step scales with that full-band count, not with `n_p` alone.
- **Safe on wide bands.** The smearing is evaluated at `f_min`, not at band centre, so it stays
  bounded at the bottom of wide fractional bands too.

### Fine rows

Rows are one output sample of full-band delay apart (`dt_step` samples with `dt_step > 1`), so
there are about `sweep / (tsamp · dt_step)` of them.

- **The time resolution sets that number,** not `dm_max`: coherent dedispersion keeps a pulse `t_p`
  wide at every DM, so the DM step has to stay at one sample of band delay.
- **For wider pulses only,** use `dt_step` or a narrow DM range.

DMs use the same dispersion constant as TEMPO2, PRESTO and DSPSR (see
[quirks and gotchas](quirks_and_gotchas.md#search-results-and-known-limits)).

## Noise statistics and S/N

With `normalize=True`, every channel is scaled by its own noise statistics, measured once per
block. Row `i` then has variance `plan.get_effective_variance_grid(w)[i]` after a boxcar of `w`
samples, so **`S/N = boxcar_sum / sqrt(variance_grid[i])`** needs no calibration run on noise or on
an array of ones.

- **It assumes** stationary, uncorrelated dual-polarisation Gaussian noise with every channel live.
  Dead or zero-filled channels, correlated polarisations, a bandpass slope within a channel, and
  non-stationary or impulsive noise make the true variance differ.
- **With masked or dead channels** use `CohFDMTPlan.get_effective_variance_grid(w, mask)`, which
  counts live channels only. `CohFDMTBoxcar` does so by itself.
- **DC offsets.** `remove_dc=True` zeroes baseband DC bin 0 of each subband before power measurement
  and dedispersion.
- **Notches.** With sky-frequency `notch=` ranges, any fine channel whose surviving power fraction
  drops below `min_notch_bw_frac` (default `0.5`) is killed, so thin slivers do not corrupt its
  variance.
- **Use blocks much longer than your pulses.** The statistics are per block, so a very bright pulse
  slightly raises its own block's mean power.
- **Tight false-alarm budgets.** The noise tail is heavier than a normal one when `nchans · w` is
  modest: see the dropdown.

:::{dropdown} What the variance includes
:icon: info

The statistics come from the forward spectrum (Parseval). The chirp only changes phase, so they are
the same for all coarse trials. Up to the finite-block estimation of each channel's mean and
variance, the output has zero mean, and the analytic baseline:

- includes the FDMT's box smearing, with the fine FDMT's box-mean weights (each channel contributes
  the weighted mean of its level-0 box; see {ref}`box means <box-mean>`);
- includes the small correlation between neighbouring samples of a channel that the channel filter
  introduces (`plan.get_lag_correlation`: about 0.4% per lag, which adds a few percent for long
  boxcars).

With `normalize=False` the output is raw detected power in box-mean units.
`plan.get_cumulative_count_grid()[i]` is row `i`'s DC gain, the output for a unit constant input:
$\sum_c w_c L_c$ over channels, box-mean weight times box length, about `nchans`.
:::

:::{dropdown} False-alarm probability at low S/N
:icon: info

Because detected dual-polarisation intensity in each channel follows a $\chi^2_4$ (Gamma)
distribution rather than a Gaussian, the sum over `nchans · w` channel-samples is Gamma-distributed
with roughly `2 · nchans · w` shape degrees of freedom (moment-matched to the variance grid).

When `nchans · w` is modest (narrow widths and few channels, or heavy masking), the upper tail at a
fixed S/N threshold is heavier than a standard normal tail. Convert quoted S/N to tail probability
using the Gamma survival function when setting tight false-alarm budgets.
:::

## Performance notes

- **FFTW planning** matters for the non-power-of-two forward transforms. Use
  `dmtlib.set_fft_planner(dmtlib.FFTPlanner.MEASURE)` together with a wisdom file (see
  [Fourier-domain variants](fourier_variants.md)).
- **Keep channel transforms at power-of-two lengths up to 8192 bins** (`plan.mbin`), which is what
  the automatic `nbin` gives. Other lengths fall back to a slower path on the GPU.
- **Pass device arrays** (`DeviceSpan`, C++) to keep the input on the GPU: the host-array
  `execute()` is bound by the host-to-device copy.

:::{dropdown} Where the time goes
:icon: info

- **CPU.** A single-coarse-trial search is bound by the forward FFT. With several coarse trials, the
  per-trial inverse FFTs and the fine FDMT dominate. Both run at the speed of FFTW and the FDMT; the
  chirp, detection and alignment are fused into the per-channel inverse-FFT pass.
- **GPU front end.** The block's front end (unpack, forward cuFFT, channel powers) runs in fixed
  24 MiB subband chunks, so each chunk's passes can stay on chip. The chunks also pace the
  host-array upload.
- **GPU coherent stage.** One fused kernel per coarse trial: gather times chirp, an in-shared-memory
  inverse FFT, detection, normalisation and the delay-aligned write. It reads the spectrum once and
  writes the waterfall once. This covers power-of-two channel transforms of 16–8192 bins (within
  64 KiB of shared memory). Other lengths fall back to batched cuFFT through a shared work buffer.
  The output matches the CPU engine to 1e-4 relative.
- **Fine FDMT.** With many coarse trials it becomes the largest GPU cost: 1.9 ms per trial for
  DM 50–250, against 1.0 ms for the coherent stage (study `gpu_cfdmt_stages`).
- **Host arrays.** The host-array `execute()` uploads the block chunk by chunk on a copy stream. The
  front end of each chunk starts as soon as its bytes have landed, and the result comes back through
  pinned staging. The copy is about 124 MiB per block in the GUPPI reference search.
:::

```{seealso}
- [Coherent search with candidates](coherent_boxcar.md) for `CohFDMTBoxcar`,
  which searches the output as it is made.
- [Benchmarks](../benchmarks.md#coherent-hybrid-search-cohfdmt) for
  measured throughput.
- [Fourier-domain variants](fourier_variants.md) for FFTW planning and wisdom.
- {ref}`Box means <box-mean>`.
```
