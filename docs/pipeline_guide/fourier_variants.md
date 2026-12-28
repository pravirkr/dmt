# Fourier-domain variants

Two engines apply delays as phase ramps,
$x(t-\tau) \leftrightarrow \tilde x[k]\,e^{-2\pi i k\tau/N}$, so a shift can be any real number.
Time-domain engines round delays to whole samples, which smears narrow pulses by up to half a sample per
channel.

| | `FDMTFFT` | `DDMTFFT` |
| :--- | :--- | :--- |
| Algorithm | FDMT tree, merges as phase ramps | direct channel sum per frequency bin |
| Delays | fractional per merge (least-squares fit of the head and tail subbands' mean timing); `fractional_delays=False` rounds like FDMT, for equivalence tests only | exact per channel, always |
| Grid | FDMT delay grids | any DDMT grid: linear, explicit, Levin, piecewise-uniform |
| Streaming | `"valid"` (overlap-save), `"full"`, `"roll"` | DDMT's history model |
| Stepper / level views | yes | no |

- **When to use them:** float waterfalls, and searches where fractional delays matter (narrow pulses, high
  Fourier frequencies). Packed input only saves reading bytes; the transforms run on complex floats either
  way.
- **Input:** float32 and packed 1–16-bit (channel- or time-major), a kill mask, and `save_history` /
  `load_history`, on the CPU and GPU (CUDA/HIP; CPU and CUDA agree to float rounding).
- **Conventions:** each follows its time-domain counterpart's DM constant, native time resolution and
  `plan.f_ref` (`f_min` by default; `DDMTFFT` also takes `f_max`). `DDMTFFT` uses channel-centre delays and
  `plan.time_offset` (see [periodicity](periodicity.md)).

```python
fdmt = dmtlib.FDMTFFT(1200.0, 1600.0, 1024, 16384, 6.4e-5, 1024,
                      kill_mask=mask, backend="cuda")
dmt = fdmt.execute(packed_rows, nbits=2)              # (nchans, row_bytes) uint8
dmt = fdmt.execute_time_major(filterbank, nbits=2)    # (nsamps, sample_bytes) uint8
state = fdmt.save_history()                     # same layout on every backend
```

## Look-ahead, latency and startup

A fractional shift is band-limited interpolation, so each output needs `guard` = 64 samples of context on
both sides. Streams then match one long call to the sinc truncation, about $1/(\pi\sqrt{\text{guard}})$ of the
per-sample noise.

- **`FDMTFFT`, valid mode.** The output lags the input by `get_output_latency()` (Python `output_latency`) = 64:
  output `o` is stream time `block_start - 64 + o`. Full, roll and integer mode have no latency.
- **`DDMTFFT`.** The look-ahead is part of its streaming model (`get_output_nsamps()`): `get_max_delay()` is
  `plan.time_offset + ceil(largest positive delay) + guard`.

```{warning}
After a cold start, drop or mask the first `startup_samples` outputs of `FDMTFFT` in valid mode (support, guard
and latency together).
```

### End of stream

End an `FDMTFFT` stream with `execute_tail(block, n_tail)`: a whole block whose first `n_tail` samples are data.
The rest is read as zero (the look-ahead would otherwise read the padding), and outputs `o < n_tail + 64` are the
stream's.

A tail longer than `nsamps - 64` leaves its last samples past that block. Run it, zero padded, through `execute()`,
and end with `execute_tail()` of a zero block and `n_tail + 64 - nsamps`.

### Memory

`max_memory_bytes` bounds the working memory; see {ref}`memory budget <memory-budget>`. Over it, the engines cut
their work into smaller pieces. `estimate_memory()` shows the planned usage and `selected_path` before anything is
allocated.

:::{dropdown} What is cut first, and what is kept
:icon: info

- **CPU:** `FDMTFFT` and `FDMTFFTBoxcar` shorten the overlap-save segments first, and cap DM batches and tree
  threads only if that is not enough.
- **GPU:** they first cap DM batches, bin slabs and FFT strip width, then try shorter segments at full width, and
  combine both only as a last step.
- **`DDMTFFT`** slabs channels in the time domain and caps NUFFT sub-runs before shortening segments, keeping
  commercial 6–10 GiB GPUs and CPU hosts within budget.
- **History rings.** Packed `DDMTFFT` and `FDMTFFTBoxcar` keep compact 8/16-bit circular history rings (`uint8_t` for
  ≤ 8-bit, `uint16_t` for 16-bit).
- **Box smearing.** `FDMTFFT` uses the FDMT's dyadic box-mean weights ({ref}`box means <box-mean>`) but never rounds
  the means, for packed input too.
:::

## Block length

Every call transforms the block plus its context (the overlap history for
`FDMTFFT`, `get_max_delay() + guard` for `DDMTFFT`). Short blocks waste most
of each FFT on context:

| block / context | 0.5 | 1 | 4 | 8 |
| :--- | ---: | ---: | ---: | ---: |
| useful output | 33% | 50% | 80% | 89% |

`get_suggested_nsamps()` (Python `suggested_nsamps`) gives an FFT-friendly
block length that keeps at least 80%. Debug logging warns below 60%.

## `DDMTFFT` methods

Per frequency bin, a uniform run of DM trials is a type-1 non-uniform FFT over the DM axis.

| `method` | What it does | `method_used` |
| :--- | :--- | :--- |
| `"auto"` (default) | splits the grid into maximal uniform runs: NUFFT for runs of ≥ 32 trials (accurate to `tolerance`, default $10^{-6}$), brute force for the rest | `"nufft"`, `"piecewise_nufft"` or `"brute"` |
| `"brute"` | rotates every channel for every trial and bin; exact for any grid, and the reference the NUFFT is tested against | `"brute"` |

A NUFFT run has a fixed cost that only pays off over many trials, hence the 32-trial threshold.

### Piecewise-uniform grids

A plain S/N-loss or Levin grid has no uniform runs, so `DDMTFFT` would fall back to brute force. Pass
`piecewise=True` to the grid generator (`piecewise_uniform` in `LevinConfig`):

- **Segments** break where the step doubles or halves.
- **Spacing** in each is the smallest step inside it, so it is never coarser than the plain grid.
- **Length** is at least 32 trials, and each segment runs as one NUFFT, far cheaper than brute force. A Levin grid
  grows by 1.2–1.4×.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
cfg = dmtlib.LevinConfig(0.0, 2000.0, pulse_width=1e-4, tol=1.2,
                         piecewise_uniform=True)
eng = dmtlib.DDMTFFT(1200.0, 1600.0, 1024, 6.4e-5, cfg)
assert eng.method_used == "piecewise_nufft"

# Or from dmt's own grid rule (no box smearing in DDMTFFT):
dms = dmtlib.generate_dm_grid(
    1200.0, 1600.0, 1024, 6.4e-5, 0.0, 2000.0,
    pulse_width=1e-4, box_smearing=False, piecewise=True)
```
:::
:::{tab-item} C++
:sync: cpp

`plans::LevinConfig{..., .piecewise_uniform = true}` or
`plans::DDMTPlan::generate_levin_dm_grid_piecewise(...)`.
:::
::::

Any grid of uniform segments of ≥ 32 trials is detected the same way.

## FFT planning

CPU transforms use FFTW, and the engines are FFT-bound. `FFTW_ESTIMATE` (the
default) plans instantly; `FFTW_MEASURE` plans run faster for the
non-power-of-two lengths used, but take seconds per length. For long-running
pipelines, measure once per machine and keep the wisdom.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
dmtlib.set_fft_planner(dmtlib.FFTPlanner.MEASURE)   # plans created from now on
eng = dmtlib.DDMTFFT(...)
dmtlib.export_fft_wisdom("dmt.wisdom")              # later: import_fft_wisdom
```
:::
:::{tab-item} C++
:sync: cpp

`dmt::fft::set_planner`, `import_wisdom` and `export_wisdom`
(`dmt/common/fft_config.hpp`).
:::
:::{tab-item} Environment

```bash
export DMT_FFTW_PLANNER=measure          # estimate | measure | patient | exhaustive
export DMT_FFTW_WISDOM=$HOME/.dmt.wisdom # read before the first plan, updated after
```
:::
::::

```{note}
If NumPy is linked to MKL, importing it before `dmtlib` can make MKL's FFTW
wrappers stand in for FFTW: transforms work, but the wisdom functions return
`False`. Import `dmtlib` first.
```

:::{dropdown} Transform lengths
:icon: info

Lengths are even 7-smooth integers (prime factors 2, 3, 5, 7), promoted to
the smallest `8 * (5-smooth)` length whenever within 3% (avoiding slow
radix-7 stages on cuFFT, FFTW and rocFFT while staying monotone and
idempotent). `FDMTFFT` in valid and full mode transforms long blocks in
overlap-save segments sized by a portable radix-weighted cost model, so
memory stays bounded and the result is the same linear convolution.
:::

## Performance

At high DM with few channels, `DDMTFFT` with the NUFFT is the fastest engine for float32 input on the CPU. `FDMT`
leads with many channels, and `FDMTFFT` stays close to `FDMT` everywhere. See the [benchmarks](../benchmarks.md), and
{ref}`which engine <which-engine>` for a choice by science case.

:::{dropdown} In numbers
:icon: info

Float32 input at each preset's reference point:

- **512 channels, CPU:** `DDMTFFT` runs at 104× real time on `cryopaf_low`, against 54× for `FDMT`. With 1152 channels
  the two are level, and with 4096 channels and more `FDMT` leads.
- **`FDMTFFT`** takes 0.9–1.4× FDMT's time on the CPU and 0.8–1.1× on the GPU.
- **`DDMTFFT`** takes 0.7–1.4× FDMT's time on the GPU.
:::
