# Benchmarks

Every engine on one shared node: an AMD EPYC 9654 (8 threads) and an NVIDIA
RTX 6000 Ada. The rankings hold for this machine. FDMT speed follows memory bandwidth,
brute-force DDMT is compute-bound, so other hardware can order the engines
differently.

## Setup

| preset | band | channels | sampling | DM trials (0–3000) | 32K-sample block |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `meerkat_lband` | 856–1712 MHz | 4096 | 612.48 µs | 9158 | 20.1 s |
| `dsa_full` | 700–2000 MHz | 10 752 | 1000 µs | 11 852 | 32.8 s |
| `cryopaf_lband` | 1100–1714 MHz | 1152 | 455.6 µs | 4192 | 14.9 s |
| `cryopaf_low` | 704–1216 MHz | 512 | 512 µs | 2803 | 16.8 s |

- **Timing.** Steady-state streaming (valid mode, box smearing):
  `execute()` calls on a 32 768-sample block after the stream's history is
  filled. GPU: median of 3 after warm-up; CPU: one measurement.
- **GPU.** Device-resident input and output, timed with CUDA events. Copying
  data to and from the GPU is part of the caller's pipeline and is not
  benchmarked.
- **Grid.** Every engine gets the same piecewise all-channel S/N-loss grid
  (`generate_dm_grid`, `max_snr_loss = 0.05`, box smearing); the FDMT engines
  round it to integer delays and keep every trial.
- **Reading the figures.** Colour is the engine. The grey line is real time
  (the duration of one block); below it, or above 1×, keeps up.

:::{dropdown} Measurement details
:icon: info

- **CPU placement.** One thread per core complex (`OMP_PROC_BIND=true
  OMP_PLACES='{8}:8:8'`), so each thread has its own 32 MiB L3 slice. The node
  is shared; the runner checks that those core complexes (and the GPU) are
  idle before each run and records the check with the results.
- **FFTs.** CPU FFTs are planned with `FFTW_MEASURE` and saved wisdom, as a
  long-running pipeline would. `FDMT-FFT` and `DDMT-FFT` use fractional
  delays (`DDMT-FFT` with the NUFFT over the DM axis).
- **Memory.** Every point records its peak memory in the same run: peak RSS on
  the CPU, device memory in use on the GPU, from construction through the
  timed blocks.
- **Memory budget.** Every engine runs with a 10 GiB budget for the memory it
  owns (`max_memory_bytes`, the library default; the caller's input and
  output are not counted) and picks its path or chunk to fit it. A point
  whose engine would exceed it is skipped and listed under the tables, on
  the CPU and the GPU alike.
:::

## Key results

```{image} ../bench/results/plots/light/reference_rtf.png
:class: only-light
:alt: Real-time factor of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on three presets, on 8 CPU threads and on the GPU
```
```{image} ../bench/results/plots/dark/reference_rtf.png
:class: only-dark
:alt: Real-time factor of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on three presets, on 8 CPU threads and on the GPU
```

- **Every engine keeps up** on both backends at the reference point, and all
  points across the three presets (up to DM 5000 and 65 536 samples) fit
  within the 10 GiB memory budget.
- **FDMT leads on `meerkat_lband`** (4096 channels), where it is fastest on
  both backends (294 ms / 68× real time on CPU; 48.2 ms / 416× on GPU), ahead
  of FDMT-FFT (382 ms CPU, 52.2 ms GPU) and DDMT-FFT (408 ms CPU, 64.0 ms
  GPU). Brute-force DDMT takes 23× FDMT's time on the CPU with 4096 channels,
  6.5× with 1152 and 1.4× with 512. On `dsa_full` (10 752 channels), FDMT
  leads on the CPU (423 ms against 577 ms for FDMT-FFT) while FDMT-FFT leads
  on the GPU (69.3 ms against 78.6 ms for FDMT).
- **With fewer channels the engines converge and trade places.** On
  `cryopaf_lband` (1152 channels), FDMT (139 ms) and DDMT-FFT (142 ms) lead
  on the CPU, while FDMT-FFT (19.1 ms) and DDMT-FFT (20.0 ms) lead on the GPU
  ahead of SDMT (24.7 ms) and FDMT (24.9 ms). On `cryopaf_low` (512 channels),
  long dispersion sweeps make every tree level large and memory-bound while
  direct engines reuse each input window from cache: DDMT-FFT is fastest on
  the CPU (all five within 2.8×) and SDMT/DDMT are fastest on the GPU (all
  five within 2.6×).

:::::{dropdown} Exact numbers (time per block, memory, input widths)
:icon: table

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat

```{include} ../bench/results/meerkat_lband/plots/summary.md
:start-after: "<!-- results -->"
:end-before: "**FDMTBoxcar**"
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{include} ../bench/results/cryopaf_low/plots/summary.md
:start-after: "<!-- results -->"
:end-before: "**FDMTBoxcar**"
```
:::
:::{tab-item} cryopaf_lband
:sync: lband

```{include} ../bench/results/cryopaf_lband/plots/summary.md
:start-after: "<!-- results -->"
:end-before: "**FDMTBoxcar**"
```
:::
::::
:::::

## Time per block vs number of DM trials

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat

```{image} ../bench/results/meerkat_lband/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: lband

```{image} ../bench/results/cryopaf_lband/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the number of DM trials, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
::::

- **FDMT** follows the tree's row count, which grows with the maximum delay
  as well as the trial count.
- **DDMT** is linear in the trial count. **SDMT** shares partial sums within
  subbands: most on dense grids; on the GPU none where the grid gets sparse
  (`cryopaf_low` above DM 1000), where it runs the DDMT kernel.
- **The Fourier-domain engines** are dominated by their FFTs and grow slowly
  with the trial count. DDMT-FFT wins where there are many trials per channel.

## Time per block vs block length

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat

```{image} ../bench/results/meerkat_lband/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: lband

```{image} ../bench/results/cryopaf_lband/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
::::

- **FDMT** is linear in the block length (within 2%; 13% more per sample at
  8192 on `cryopaf_lband`, CPU), and **DDMT and SDMT** stay within 8% on the
  CPU and 20% on the GPU: their distance to real time stays nearly constant,
  so choose the block for latency.
- **The Fourier-domain engines** get cheaper per sample with longer blocks,
  which amortise the overlap (the dispersion sweep).

## Real-time throughput by input width

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat

```{image} ../bench/results/meerkat_lband/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: lband

```{image} ../bench/results/cryopaf_lband/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width for FDMT, DDMT, SDMT, FDMT-FFT and DDMT-FFT
```
:::
::::

- **FDMT on packed 1–4-bit input** runs its early tree levels in narrow
  integer lanes, 1.2–1.5× faster than float32 on 8 CPU threads (1.17–1.46×;
  1.00–1.12× on `dsa_full`) and 1.35–1.5× faster on the GPU (1.36–1.49×)
  across the L-band and low-band presets.
- **16-bit** input is within a few per cent of float32 for FDMT (0.98–1.02×
  across both backends) and 0.93–1.24× for DDMT and SDMT.
- **DDMT and SDMT on low-bit input** use bit-parallel and narrow integer
  kernels: 1–4-bit input accelerates DDMT by 2.6–9.5× on the CPU and 1.5–11×
  on the GPU (SDMT by 2.3–2.8× on the CPU and 1.5–5.8× on the GPU), making
  1-bit GPU DDMT and SDMT the fastest engines on all three presets. **The
  Fourier-domain engines** transform complex floats whatever the input, so
  their curves are flat.

## Operation count

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat

```{image} ../bench/results/meerkat_lband/plots/light/ops_theory.png
:class: only-light
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
```{image} ../bench/results/meerkat_lband/plots/dark/ops_theory.png
:class: only-dark
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/ops_theory.png
:class: only-light
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
```{image} ../bench/results/cryopaf_low/plots/dark/ops_theory.png
:class: only-dark
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
:::
:::{tab-item} cryopaf_lband
:sync: lband

```{image} ../bench/results/cryopaf_lband/plots/light/ops_theory.png
:class: only-light
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/ops_theory.png
:class: only-dark
:alt: Operations per output sample against DM trials and against channels, for FDMT, FDMT-FFT and DDMT
```
:::
::::

Additions per output sample, summed over all DM trials: `nchans × ndm` for
DDMT, the plan's exact count for FDMT (`FDMTPlan.total_operations`), and a
flop model for FDMT-FFT (channel and row FFTs plus one complex multiply-add
per tree node and bin). SDMT's count depends on the grid and is not drawn.

FDMT's advantage grows with both channels and trials. Less of it shows in
wall-clock time: each FDMT operation is a memory access, while brute force
is compute-bound and reuses its input from cache.

## Parkes UWL search

6656 channels over 704–4032 MHz at 64 µs, DM 0–2000 (`max_snr_loss = 0.10`,
12 002 trials), searched by `FDMTBoxcar` at subband depth 4 (about 385 000
searched rows) with boxcars to 100 ms, within the default 10 GiB memory
budget. The sweep repeats the search downsampled to 256, 512 and 1024 µs, on
2.1 s blocks. The other engines are not run here (plain float32 FDMT-FFT
exceeds the 10 GiB budget).

```{image} ../bench/results/parkes_uwl/plots/light/uwl_realtime.png
:class: only-light
:alt: Real-time factor of the Parkes UWL depth-4 search against time resolution, GPU and 8 CPU threads, uint8 and float32
```
```{image} ../bench/results/parkes_uwl/plots/dark/uwl_realtime.png
:class: only-dark
:alt: Real-time factor of the Parkes UWL depth-4 search against time resolution, GPU and 8 CPU threads, uint8 and float32
```

- **The GPU keeps up at the native 64 µs on 8-bit input** (1.72× real time,
  8.88 GiB peak device memory). Float32 fits the budget only at 512-sample
  chunks and runs at 0.55× real time.
- **From 256 µs on, each halving of the resolution is 3.0–4.1× cheaper on
  the GPU and 2.7–4.2× on the CPU.** From 256 µs, 8 CPU threads keep up
  (4.2–5.1×). At high DM the bottom channels are smeared far beyond 256 µs
  anyway, so a real-time system can search at 256–512 µs and keep the 64 µs
  data around triggers.
- **On the CPU, 64 µs** is for offline processing (0.45× uint8, 0.10×
  float32). From 512 µs on, 8-bit and float32 run at comparable speed on the
  CPU (0.92–0.96×).

:::{dropdown} Exact numbers
:icon: table

```{include} ../bench/results/parkes_uwl/plots/summary.md
```
:::

## Coherent hybrid search (CohFDMT)

CohFDMT searches baseband voltages, so it has its own configuration: one GUPPI
node (64 × 2.93 MHz at 1.31–1.50 GHz, int8), t_p = 10 µs, DM 50–60 pc cm⁻³.
Each sweep passes through that point and varies one of the target
resolution, input width, DM range or block length. The real-time factor
counts one stride per block (excluding the overlap).

```{image} ../bench/results/cfdmt/plots/light/cfdmt_rtf.png
:class: only-light
:alt: CohFDMT real-time factor against t_p, input bits, DM range width and block length
```
```{image} ../bench/results/cfdmt/plots/dark/cfdmt_rtf.png
:class: only-dark
:alt: CohFDMT real-time factor against t_p, input bits, DM range width and block length
```

At L-band a DM range of a few tens of pc cm⁻³ needs a single coherent trial,
and on the GPU the forward transform shared by all trials is the largest
stage. Each extra
coarse trial for a wider range adds its own inverse transforms and one fine
FDMT.

:::{dropdown} Exact numbers (CohFDMT reference point)
:icon: table

```{include} ../bench/results/cfdmt/plots/cfdmt_summary.md
```
:::

### GUPPI 820 MHz baseband search matrix

The `cfdmt_boxcar` suite (`run_suite.py --suite cfdmt_boxcar`) measures the
end-to-end baseband building blocks on synthetic noise in the layout of a
stitched GBT 820 MHz GUPPI band (96 × 2.93 MHz, 660.84–942.09 MHz, int8 FTPRI
descending + lower sideband, DM 500 + ΔDM, `dt_step = 1`, `max_boxcar = 128`,
10 GiB budget). The noise gives no candidates above the threshold:

- **Single-stage skewed `CohFDMTBoxcar`** runs at 9.8–24.8× real time on the
  GPU at 21.8 µs (`n_p = 64`), 5.1–20.8× at 10.9 µs (`n_p = 32`), 2.2–15.1× at
  5.5 µs (`n_p = 16`), and 2.2–4.8× at 2.7 µs (`n_p = 8`, ΔDM = 2–5), all in
  1.4–1.6 GiB of engine memory on the fused kernel. Eight CPU threads run above
  real time at 21.8 µs and 10.9 µs for ΔDM ≤ 5 (1.4–1.9× RT) and at 5.5 µs for
  ΔDM = 2 (1.27× RT).
- **Two-stage `BasebandDechirp(500)` + `CohFDMTBoxcar(0, ΔDM)`** avoids the
  long channel FFT at high DM for `n_p <= 4`: at 1.37 µs (`n_p = 4`), it is
  4.0–4.6× faster than single-stage (1.73× real time at ΔDM = 2) with 3.5–10×
  less engine memory (0.54–1.53 GiB vs 5.34–5.35 GiB; peak device memory
  1.8–4.4× lower), and stays on the fused GPU kernel down to 0.68 µs (`n_p = 2`).
- **`BasebandFilterbank`** produces diagnostic and RFI views of a 179 ms raw
  block in 1.4–3.9 ms on the GPU (46–128× real time, < 1 MiB fused workspace)
  and 29–43 ms on 8 CPU threads (4.2–6.2× real time).

:::{dropdown} Exact numbers (GUPPI 820 MHz matrix)
:icon: table

```{include} ../bench/results/cfdmt_boxcar/plots/cfdmt_boxcar_summary.md
```
:::

## Reproducing

The suite, runner and plot scripts are in `bench/`; `bench/README.md` gives
the steps. Raw results are the JSON files under
`bench/results/<config>/rtx6000ada-epyc9654/`, and the tuning studies the
guide quotes are under `bench/results/studies/rtx6000ada-epyc9654/`.
