# Benchmarks

Every engine, measured on one shared node: an AMD EPYC 9654 (8 threads) and an NVIDIA
RTX 6000 Ada. The rankings hold for this machine. FDMT speed follows memory bandwidth,
brute-force DDMT is compute-bound, so other hardware can order the engines
differently.

## Key results

float32 input, 32 768-sample blocks, DM 0–3000. Above 1× an engine keeps up with
real time; the four presets are described under [Setup](#setup).

```{image} ../bench/results/plots/light/reference_rtf.png
:class: only-light
:alt: Real-time factor of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on four presets, on 8 CPU threads and on the GPU
```
```{image} ../bench/results/plots/dark/reference_rtf.png
:class: only-dark
:alt: Real-time factor of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on four presets, on 8 CPU threads and on the GPU
```

- **Every engine keeps up** on both backends.
- **With thousands of channels, use FDMT or FDMT-FFT.** FDMT is the fastest on
  the CPU on `meerkat_lband` and `dsa_full`. On the GPU the two are level on
  `meerkat_lband`, and FDMT-FFT leads `dsa_full`.
- **Brute force catches up as channels get fewer.** DDMT takes 16× FDMT's time on
  the CPU with 4096 channels, 6.5× with 1152 and 1.2× with 512.
- **With few channels and a long sweep, the direct engines win:** DDMT-FFT on the
  CPU with 512 and 1152 channels, SDMT and DDMT on the GPU with 512. Every tree
  level is then large and memory-bound, while the direct engines reuse each input
  window from cache.

:::{dropdown} Times per block
:icon: info

- **`meerkat_lband`:** FDMT 285 ms on the CPU and 45.8 ms on the GPU, FDMT-FFT
  342 and 44.9 ms, DDMT-FFT 326 and 49.7 ms.
- **`dsa_full`:** FDMT 421 ms on the CPU and 71.8 ms on the GPU, FDMT-FFT 523 and
  60.3 ms.
- **`cryopaf_lband`:** on the CPU, DDMT-FFT 115 ms and FDMT 136 ms; on the GPU,
  DDMT-FFT 16.1 ms, FDMT-FFT 16.6 ms, SDMT 20.4 ms and FDMT 23.0 ms.
- **`cryopaf_low`:** all five engines are within 2.9× of the fastest on both
  backends.
- **Memory:** all points of the four presets, up to DM 5000 and 65 536 samples,
  fit the 10 GiB budget.
:::

Peak memory at the same point, with the input and output blocks:

```{image} ../bench/results/plots/light/reference_memory.png
:class: only-light
:alt: Peak memory of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on four presets, on the CPU and on the GPU
```
```{image} ../bench/results/plots/dark/reference_memory.png
:class: only-dark
:alt: Peak memory of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on four presets, on the CPU and on the GPU
```

DDMT and SDMT need the least memory on every preset. FDMT-FFT needs the most
with many channels.

## Setup

| preset | band | channels | sampling | DM trials (0–3000) | 32K-sample block |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `meerkat_lband` | 856–1712 MHz | 4096 | 612.48 µs | 6278 | 20.1 s |
| `dsa_full` | 700–2000 MHz | 10 752 | 1000 µs | 8078 | 32.8 s |
| `cryopaf_lband` | 1100–1714 MHz | 1152 | 455.6 µs | 2873 | 14.9 s |
| `cryopaf_low` | 704–1216 MHz | 512 | 512 µs | 1930 | 16.8 s |

- **Timing.** Steady-state streaming (valid mode, box smearing):
  `execute()` calls on a 32 768-sample block after the stream's history is
  filled. GPU: median of 3 after warm-up; CPU: one measurement.
- **GPU.** Device-resident input and output, timed with CUDA events. Copying
  data to and from the GPU is part of the caller's pipeline and is not
  benchmarked.
- **Grid.** Every engine gets the same piecewise all-channel S/N-loss grid
  (`generate_dm_grid`, `max_snr_loss = 0.10`, box smearing); the FDMT engines
  round it to integer delays and keep every trial.
- **Reading the figures.** Colour is the engine. The grey line is real time
  (the duration of one block); below it, or above 1×, keeps up. Every measured
  point is in the JSON files ([Reproducing](#reproducing)).

:::{dropdown} Measurement details
:icon: info

- **CPU placement.** One thread on each of eight core complexes of one socket
  (`OMP_PROC_BIND=true` and, for example, `OMP_PLACES='{8}:8:8'`), so each
  thread has its own 32 MiB L3 slice. The node is shared; the runner checks
  that those core complexes (and the GPU) are idle before each run and records
  the check with the results.
- **FFTs.** CPU FFTs are planned with `FFTW_MEASURE` and saved wisdom, as a
  long-running pipeline would. `FDMT-FFT` and `DDMT-FFT` use fractional
  delays (`DDMT-FFT` with the NUFFT over the DM axis).
- **Memory.** Every point records its peak memory in the same run: peak RSS on
  the CPU, device memory in use on the GPU, from construction through the
  timed blocks.
- **Memory budget.** Every engine runs with a 10 GiB budget for the memory it
  owns (`max_memory_bytes`, the library default; the caller's input and
  output are not counted) and picks its path or chunk to fit it, on the CPU
  and the GPU alike. Every point of the four presets fits.
:::

## Time per block vs DM range

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat_lband

```{image} ../bench/results/meerkat_lband/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} dsa_full
:sync: dsa_full

```{image} ../bench/results/dsa_full/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/dsa_full/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: cryopaf_lband

```{image} ../bench/results/cryopaf_lband/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/runtime_vs_ndms.png
:class: only-light
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/runtime_vs_ndms.png
:class: only-dark
:alt: Time per 32K-sample block against the maximum DM, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
::::

- **FDMT and FDMT-FFT** follow the maximum delay as well as the trial count. Above
  DM 250 their time grows faster than the number of trials (except on `dsa_full`).
- **DDMT** is close to linear in the trial count on the GPU (except on
  `cryopaf_low`). On the CPU a trial costs more at high DM.
- **SDMT** shares partial sums within subbands, which helps most on dense grids.
- **DDMT-FFT** is the fastest CPU engine where few channels meet a long sweep.

:::{dropdown} Exact ranges
:icon: info

- **DDMT per trial, DM 5000 against DM 250:** on the GPU 2.0× more on `cryopaf_low`
  and up to 1.1× on the other presets; 1.2–2.0× more on the CPU.
- **SDMT on the GPU** runs the DDMT kernel where the grid gets sparse:
  `cryopaf_low` above DM 1000.
- **DDMT-FFT is the fastest on the CPU** on `cryopaf_low` from DM 500 (level with
  FDMT-FFT there), on `cryopaf_lband` from DM 2000 and on `meerkat_lband` at
  DM 5000.
:::

## Time per block vs block length

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat_lband

```{image} ../bench/results/meerkat_lband/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} dsa_full
:sync: dsa_full

```{image} ../bench/results/dsa_full/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/dsa_full/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: cryopaf_lband

```{image} ../bench/results/cryopaf_lband/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/runtime_vs_nsamps.png
:class: only-light
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/runtime_vs_nsamps.png
:class: only-dark
:alt: Time per block against block length, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
::::

- **FDMT, DDMT and SDMT** are close to linear in the block length: their distance
  to real time stays nearly constant, so choose the block for latency.
- **The Fourier-domain engines** get cheaper per sample with longer blocks,
  which amortise the overlap (the dispersion sweep).

:::{dropdown} How linear
:icon: info

Time per sample, against the 32 768-sample block:

- **FDMT:** within 2% on the GPU and 8% on the CPU.
- **DDMT and SDMT:** within 18% on both backends.
:::

## Real-time throughput by input width

::::{tab-set}
:::{tab-item} meerkat_lband
:sync: meerkat_lband

```{image} ../bench/results/meerkat_lband/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/meerkat_lband/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} dsa_full
:sync: dsa_full

```{image} ../bench/results/dsa_full/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/dsa_full/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_lband
:sync: cryopaf_lband

```{image} ../bench/results/cryopaf_lband/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_lband/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
:::{tab-item} cryopaf_low
:sync: cryopaf_low

```{image} ../bench/results/cryopaf_low/plots/light/throughput_nbits.png
:class: only-light
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
```{image} ../bench/results/cryopaf_low/plots/dark/throughput_nbits.png
:class: only-dark
:alt: Real-time factor against input sample width, for FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT
```
:::
::::

- **DDMT and SDMT gain the most from low-bit input:** they use bit-parallel and
  narrow integer kernels. On 1-bit input they are the fastest GPU engines on
  every preset except `dsa_full`.
- **FDMT gains less:** only its early tree levels run in narrow integer lanes.
- **16-bit input** runs at about the speed of float32.
- **The Fourier-domain engines** transform floats whatever the input, so their
  curves are flat.

:::{dropdown} Speedups over float32
:icon: info

- **FDMT, 1–4-bit:** 1.2–1.5× on 8 CPU threads (1.0–1.2× on `dsa_full`) and
  1.3–1.7× on the GPU.
- **DDMT, 1–4-bit:** 2.9–10× on the CPU and 1.4–12× on the GPU.
- **SDMT, 1–4-bit:** 2.3–3.0× on the CPU and 1.4–5.9× on the GPU.
- **16-bit:** FDMT is within about 6% of float32 on both backends; DDMT and SDMT
  run at 0.95–1.29× its speed.
:::

## Operation count

```{image} ../bench/results/meerkat_lband/plots/light/ops_theory.png
:class: only-light
:alt: Operations per output sample against the maximum DM and against channels, for FDMT, FDMT-FFT and DDMT on meerkat_lband
```
```{image} ../bench/results/meerkat_lband/plots/dark/ops_theory.png
:class: only-dark
:alt: Operations per output sample against the maximum DM and against channels, for FDMT, FDMT-FFT and DDMT on meerkat_lband
```

Additions per output sample, summed over all DM trials: `nchans × ndm` for
DDMT, the plan's exact count for FDMT (`FDMTPlan.total_operations`), and a
flop model for FDMT-FFT (channel and row FFTs plus one complex multiply-add
per tree node and bin). SDMT's count depends on the grid and is not drawn.

FDMT's advantage grows with the number of channels. At the reference point DDMT
needs 5.2× as many operations as FDMT with 512 channels (`cryopaf_low`), 27× with
1152 (`cryopaf_lband`), 106× with 4096 (`meerkat_lband`) and 289× with 10 752
(`dsa_full`). Less of it shows in wall-clock time: each FDMT operation is a memory
access, while brute force is compute-bound and reuses its input from cache.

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

- **The GPU keeps up at the native 64 µs on 8-bit input** (1.74× real time,
  8.88 GiB peak device memory). Float32 fits the budget only at 512-sample
  chunks and runs at 0.55× real time.
- **From 256 µs on, each halving of the resolution is 3.1–4.1× cheaper on
  the GPU and 2.6–4.5× on the CPU.** From 256 µs, 8 CPU threads keep up
  (4.2–5.1×). At high DM the bottom channels are smeared far beyond 256 µs
  anyway, so a real-time system can search at 256–512 µs and keep the 64 µs
  data around triggers.
- **On the CPU, 64 µs** is for offline processing (0.44× uint8, 0.10×
  float32). From 512 µs on, 8-bit runs at 0.87–0.95× the speed of float32 on
  the CPU.

## Coherent hybrid search (CohFDMT)

CohFDMT searches baseband voltages, so it has its own configuration: one GUPPI
node (64 × 2.93 MHz at 1.31–1.50 GHz, int8), t_p = 10 µs, DM 50–60 pc cm⁻³.
Each panel passes through that point and varies one parameter. The real-time
factor counts one stride per block (excluding the overlap).

```{image} ../bench/results/cfdmt/plots/light/cfdmt_rtf.png
:class: only-light
:alt: CohFDMT real-time factor against target resolution, DM range width and block length, on the GPU and on 8 CPU threads
```
```{image} ../bench/results/cfdmt/plots/dark/cfdmt_rtf.png
:class: only-dark
:alt: CohFDMT real-time factor against target resolution, DM range width and block length, on the GPU and on 8 CPU threads
```

At L-band a DM range of a few tens of pc cm⁻³ needs a single coherent trial,
and on the GPU the forward transform shared by all trials is the largest
stage. Each extra coarse trial for a wider range adds its own inverse
transforms and one fine FDMT. 2-bit and 4-bit input run at the speed of 8-bit
on the GPU and about 25% slower on the CPU.

### High-DM baseband search (GBT 820 MHz)

The `cfdmt_boxcar` suite (`run_suite.py --suite cfdmt_boxcar`) measures the
end-to-end baseband building blocks on synthetic noise in the layout of a
stitched GBT 820 MHz GUPPI band (96 × 2.93 MHz, 660.84–942.09 MHz, int8 FTPRI
descending + lower sideband, DM 500 + ΔDM, `dt_step = 1`, `max_boxcar = 128`,
10 GiB budget). The noise gives no candidates above the threshold. One stage is
`CohFDMTBoxcar` with a skewed input; two stages are `BasebandDechirp(500)`, then
`CohFDMTBoxcar(0, ΔDM)`:

```{image} ../bench/results/cfdmt_boxcar/plots/light/cfdmt_boxcar.png
:class: only-light
:alt: Real-time factor and engine memory of the baseband search against time resolution, for one and two stages and three DM ranges, on the GPU and on 8 CPU threads
```
```{image} ../bench/results/cfdmt_boxcar/plots/dark/cfdmt_boxcar.png
:class: only-dark
:alt: Real-time factor and engine memory of the baseband search against time resolution, for one and two stages and three DM ranges, on the GPU and on 8 CPU threads
```

| time resolution | `n_p` | faster on the GPU |
| :--- | ---: | :--- |
| 21.8 and 10.9 µs | 64, 32 | one stage (the only one run) |
| 5.5 µs | 16 | one stage; equal at ΔDM = 20 |
| 2.7 µs | 8 | one stage at ΔDM = 2, equal at 5, two stages at 20 |
| 1.37 µs | 4 | two stages, 4.1–4.6× |
| 0.68 µs | 2 | two stages (the only one run) |

- **Two stages** avoid the long channel FFT at high DM, and stay on the fused GPU
  kernel with less memory down to 0.68 µs.
- **Eight CPU threads** keep up at 10.9 µs and coarser for ΔDM ≤ 5, and at 5.5 µs
  for ΔDM = 2.

:::{dropdown} Real-time factors, memory and `BasebandFilterbank`
:icon: info

- **One stage, GPU:** 10–27× real time at 21.8 µs, 5.2–21× at 10.9 µs, 2.2–15.5×
  at 5.5 µs, and 2.2–4.8× at 2.7 µs for ΔDM = 2–5, all in 1.4–1.6 GiB of engine
  memory on the fused kernel.
- **One stage, 8 CPU threads:** 1.4–1.9× at 21.8 and 10.9 µs for ΔDM ≤ 5, and
  1.25× at 5.5 µs for ΔDM = 2.
- **Two stages, GPU, 1.37 µs:** 1.76× real time at ΔDM = 2, with 3.5–10× less
  engine memory than one stage (0.54–1.53 GiB against 5.34–5.35 GiB) and
  1.9–4.9× lower peak device memory.
- **`BasebandFilterbank`** makes diagnostic and RFI views of a 179 ms raw block in
  1.4–3.8 ms on the GPU (47–130× real time, < 1 MiB fused workspace) and 28–41 ms
  on 8 CPU threads (4.4–6.4× real time).
- **Not run:** one stage at 0.68 µs; on the CPU, one stage below 5.5 µs and two
  stages below 2.7 µs.
:::

## Reproducing

The suite, runner and plot scripts are in `bench/`; `bench/README.md` gives
the steps. Raw results are the JSON files under
`bench/results/<config>/rtx6000ada-epyc9654/`, and the tuning studies the
guide quotes are under `bench/results/studies/rtx6000ada-epyc9654/`.
