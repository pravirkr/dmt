# Benchmarks

Every engine on one shared node: an AMD EPYC 9654 (8 threads) and an NVIDIA
RTX 6000 Ada. The rankings hold for this machine. FDMT speed follows memory bandwidth,
brute-force DDMT is compute-bound, so other hardware can order the engines
differently.

## Setup

| preset | band | channels | sampling | DM trials (0–2000) | 32K-sample block |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `meerkat_lband` | 856–1712 MHz | 4096 | 612.48 µs | 4057 | 20.1 s |
| `cryopaf_lband` | 1100–1714 MHz | 1152 | 455.6 µs | 1941 | 14.9 s |
| `cryopaf_low` | 704–1216 MHz | 512 | 512 µs | 1545 | 16.8 s |

- **Timing.** Steady-state streaming (valid mode, box smearing):
  `execute()` calls on a 32 768-sample block after the stream's history is
  filled. GPU: median of 3 after warm-up; CPU: one measurement.
- **GPU.** Device-resident input and output, timed with CUDA events. Copying
  data to and from the GPU is part of the caller's pipeline and is not
  benchmarked.
- **Grid.** Every engine gets the same piecewise-uniform Levin grid
  (tolerance 1.1); the FDMT engines round it to integer delays and keep every
  trial.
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

- **Every engine keeps up** on both backends at the reference point.
- **FDMT's lead grows with the channel count.** It is the fastest engine on
  `meerkat_lband` and `cryopaf_lband` on both backends; on the GPU SDMT comes
  close on `cryopaf_lband`. Brute-force DDMT takes 20× FDMT's time on the
  CPU with 4096 channels, 4× with 1152 and 1.2× with 512.
- **With few channels the engines converge.** On `cryopaf_low` long
  dispersion sweeps make every tree level large and memory-bound, while DDMT
  and SDMT reuse each input window from cache. All five are within 2× of
  each other on the CPU and 3.8× on the GPU, and DDMT-FFT is the fastest on
  both backends.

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
  subbands: most on dense grids, none where the Levin grid gets sparse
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

- **FDMT** is linear in the block length on both backends, and so are DDMT
  and SDMT on the CPU: their distance to real time stays constant, so choose
  the block for latency. On the GPU, DDMT and SDMT cost more per sample on
  long blocks with few channels (about 1.5× from 8192 to 65536 samples on
  `cryopaf_low`).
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

- **CPU.** Packed 1–4-bit input runs the FDMT tree in narrow integer lanes,
  1.1–1.4× faster than float32 (least on `meerkat_lband`).
- **GPU.** Packed 1–4-bit input is 1.1–1.2× faster than float32 across all
  three presets, using the same direct bottom and top kernels.
- **16-bit** input is no faster than float32 for FDMT (slower on the GPU);
  on the CPU DDMT and SDMT gain 3–17%.
- **DDMT** sums packed input two samples per instruction; **SDMT** shares sums
  only for float32 and 16-bit input on the GPU. **The Fourier-domain engines**
  transform complex floats whatever the input, so their curves are flat.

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

6656 channels over 704–4032 MHz at 64 µs, DM 0–2000 (4749 trials), searched
by `FDMTBoxcar` at subband depth 4 (about 218 000 searched rows) with
boxcars to 100 ms, within the default 10 GiB memory budget. The sweep repeats
the search downsampled to 256, 512 and 1024 µs, on 2.1 s blocks. The other
engines are not run here (FDMT-FFT does not fit the budget).

```{image} ../bench/results/parkes_uwl/plots/light/uwl_realtime.png
:class: only-light
:alt: Real-time factor of the Parkes UWL depth-4 search against time resolution, GPU and 8 CPU threads, uint8 and float32
```
```{image} ../bench/results/parkes_uwl/plots/dark/uwl_realtime.png
:class: only-dark
:alt: Real-time factor of the Parkes UWL depth-4 search against time resolution, GPU and 8 CPU threads, uint8 and float32
```

- **The GPU keeps up at the native 64 µs on 8-bit input** (2.1× real time).
  Float32 fits the budget only with short chunks and runs at about real
  time.
- **From 256 µs on, each halving of the resolution is 3.8–4.4× cheaper on
  the GPU and 3.3–5× on the CPU.** From 256 µs, 8 CPU threads keep up. At high DM the bottom
  channels are smeared far beyond 256 µs anyway, so a real-time system can
  search at 256–512 µs and keep the 64 µs data around triggers.
- **On the CPU, 64 µs** is for offline processing. From 512 µs on, 8-bit
  input is no faster than float32 on the CPU (1.1× at 512 µs, 1.0× at
  1024 µs).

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

### GUPPI 820 MHz baseband search matrix

The `cfdmt_boxcar` suite (`run_suite.py --suite cfdmt_boxcar`) measures the
end-to-end baseband building blocks on synthetic noise in the layout of a
stitched GBT 820 MHz GUPPI band (96 × 2.93 MHz, 660.84–942.09 MHz, int8 FTPRI
descending + lower sideband, DM 500 + ΔDM, `dt_step = 1`, `max_boxcar = 128`,
10 GiB budget). The noise gives no candidates above the threshold:

- **Single-stage skewed `CohFDMTBoxcar`** runs at 9.7–23.8× real time on the
  GPU at 21.8 µs (`n_p = 64`), 5.0–20.2× at 10.9 µs (`n_p = 32`), 2.2–14.8× at
  5.5 µs (`n_p = 16`), and 2.2–4.7× at 2.7 µs (`n_p = 8`, ΔDM = 2–5), all in
  1.4–1.6 GiB of engine memory on the fused kernel. Eight CPU threads run above
  real time at 21.8 µs and 10.9 µs for ΔDM ≤ 5 (1.4–1.9× RT) and at 5.5 µs for
  ΔDM = 2 (1.25× RT).
- **Two-stage `BasebandDechirp(500)` + `CohFDMTBoxcar(0, ΔDM)`** avoids the
  long channel FFT at high DM for `n_p <= 4`: at 1.37 µs (`n_p = 4`), it is
  4.7–5.4× faster than single-stage (1.70× real time at ΔDM = 2) with 3.7–10×
  less engine memory (0.6–1.6 GiB vs 5.9 GiB; peak device memory 1.9–4.5×
  lower), and stays on the fused GPU kernel down to 0.68 µs (`n_p = 2`).
- **`BasebandFilterbank`** produces diagnostic and RFI views of a 179 ms raw
  block in 3.8–4.2 ms on the GPU (42–47× real time, 64–72 MiB workspace) and
  38–88 ms on 8 CPU threads (2.0–4.8× real time).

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
