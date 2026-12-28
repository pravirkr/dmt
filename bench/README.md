# dmt benchmarks

Three benchmark executables are built with `-DDMT_BUILD_BENCHMARKS=ON`:

| binary | sources | description |
| :--- | :--- | :--- |
| `dmt_bench_suite` | `bench/suite/` | The published benchmarks (every preset, every engine, FDMTBoxcar, CohFDMT) |
| `dmt_bench` | `bench/*_b.cpp`, `bench/*_b.cu` | Developer microbenchmarks: FDMT fusion/packed calibration, the skewed-window stage breakdown, CohFDMT GPU stages |
| `dmt_bench_mem` | `bench/*_mem_b.cpp` | Peak memory of the tree and skewed-window FDMT engines on the presets |

`bench/scripts/` holds the Python drivers (see [Scripts](#scripts)).

## Presets

Five filterbank presets share dmt's piecewise all-channel S/N-loss DM grid
(`generate_dm_grid`, `piecewise=True`, `box_smearing=True`, `pulse_width=tsamp`),
valid mode (streaming), box smearing, and the default 10 GiB memory budget.
The four main presets share DM 0–3000 at the reference point (swept 250–5000)
and `max_snr_loss = 0.05`; `parkes_uwl` runs DM 0–2000 at `max_snr_loss = 0.10`:

| preset | band (MHz) | channels | sample interval | `max_snr_loss` | DM ref (sweep) | DM trials | max subband depth | reference block |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `meerkat_lband` (default) | 856–1712 | 4096 | 612.48 µs | 0.05 | 0–3000 (250–5000) | 9158 | 3 (107 MHz) | 32768 samples (20.07 s) |
| `cryopaf_lband` | 1100–1714 | 1152 | 455.6 µs | 0.05 | 0–3000 (250–5000) | 4192 | 3 (77 MHz) | 32768 samples (14.93 s) |
| `cryopaf_low` | 704–1216 | 512 | 512 µs | 0.05 | 0–3000 (250–5000) | 2803 | 3 (64 MHz) | 32768 samples (16.78 s) |
| `dsa_full` | 700–2000 | 10752 | 1000 µs | 0.05 | 0–3000 (250–5000) | 11852 | 4 (81 MHz) | 32768 samples (32.77 s) |
| `parkes_uwl` | 704–4032 | 6656 | 64 µs | 0.10 | 0–2000 | 12002 | 4 (208 MHz) | 32768 samples (2.097 s) |

- **`meerkat_lband`**: the headline preset, the 4096-channel MeerTRAP /
  TRAPUM filterbank mode downsampled by two in time.
- **`cryopaf_lband`**: the CryoPAF L-band configuration.
- **`cryopaf_low`**: few channels and a wide fractional band, where FDMT,
  DDMT, SDMT and DDMT-FFT trade places.
- **`dsa_full`**: the DSA / Chronoscope wide band, `21 × 512` channels.
- **`parkes_uwl`**: the Parkes UWL search, `--suite boxcar` only. It is not
  in the five-engine plots: float32 FDMT-FFT does not fit 10 GiB on this plan.

The [Benchmarks](../docs/benchmarks.md) page discusses the results.
The CohFDMT baseband search has its own configuration (`cfdmt`, below).

## Suites

**GPU: median of 3 after warm-up; CPU: one measurement.** The engine is
built and its streaming history filled (the calls a cold stream needs before
it returns whole blocks). A CPU point then times one call on one block, with
no repetitions and no warm-up repetitions. A GPU point runs untimed calls for
two seconds, then times three calls back to back and reports their median;
the first GPU point of a run warms the card for 60 s first
(`DMT_BENCH_GPU_PREHEAT` sets other seconds; `dmt_bench_suite` defaults to
`--benchmark_min_time=1x --benchmark_repetitions=1`). CPU points run 8
threads, one per core complex; GPU points are device-resident (input and
output already on the GPU, timed with events). Host-array calls are part of
the API but are not benchmarked: copying data to and from the device is the
caller's part of a pipeline.

`run_suite.py --suite <main|boxcar|cfdmt|cfdmt_boxcar> --config <preset>` runs one suite
and writes Google Benchmark JSON (machine description in its `context`) to
one directory per preset:

```text
bench/results/
├── meerkat_lband/  rtx6000ada-epyc9654/{suite_cpu,suite_cuda,boxcar_cpu,boxcar_cuda}.json  plots/
├── cryopaf_lband/  rtx6000ada-epyc9654/{suite_cpu,suite_cuda,boxcar_cpu,boxcar_cuda}.json  plots/
├── cryopaf_low/    rtx6000ada-epyc9654/{suite_cpu,suite_cuda,boxcar_cpu,boxcar_cuda}.json  plots/
├── dsa_full/       rtx6000ada-epyc9654/{suite_cpu,suite_cuda,boxcar_cpu,boxcar_cuda}.json  plots/
├── parkes_uwl/     rtx6000ada-epyc9654/{boxcar_cpu,boxcar_cuda}.json                       plots/
├── cfdmt/          rtx6000ada-epyc9654/{suite_cfdmt_cpu,suite_cfdmt_cuda}.json             plots/
├── cfdmt_boxcar/   rtx6000ada-epyc9654/{suite_cfdmt_boxcar_cpu,suite_cfdmt_boxcar_cuda}.json plots/
├── studies/        rtx6000ada-epyc9654/{cpu_*,gpu_*}.json                                 plots/
└── plots/          figures over all presets
```

**`main`** (`suite/...`): FDMT, FDMT-FFT (fractional delays), DDMT, SDMT and
DDMT-FFT (NUFFT) on the same DM grid, in three sweeps through the reference
point (32K samples, DM 0–3000, float32). The reference point is measured
once (`suite/ref/...`) and the plotters add it to every sweep:

- **nsamps**: 8K, 16K, 32K, 64K samples per block, at DM 0–3000.
- **ndms**: DM 0–250, 0–500, 0–1000, 0–2000, 0–3000 and 0–5000, at 32K samples.
- **nbits**: 1, 2, 4, 8, 16-bit packed and float32 input. Every engine takes
  packed input on both backends; FDMT-FFT and DDMT-FFT convert it to float
  as it enters.

Every engine gets `max_memory_bytes` = 10 GiB (`--max-gb`), which covers the
memory it owns and not the caller's arrays. A point that cannot fit is skipped
and recorded as such in the JSON. FDMT-FFT points record their overlap-save
segment (`segment_nsamps`), so a segment the budget shortened would show.

**`boxcar`** (`BM_fdmt_boxcar_*`): FDMTBoxcar at the preset's reference
point, sweeping subband depths `0..subband_depth` at `wtsp = 1.5` (and
`sb:0` at `wtsp = 1.0`), boxcars to 100 ms (`max_boxcar = floor(0.1 s /
tsamp)`), float32, 8-bit and 4-bit:

- CPU (`BM_fdmt_boxcar_stream`): 8 threads.
- GPU (`BM_fdmt_boxcar_cuda`): the FDMT transform alone (the floor), FDMT
  plus a separate search of the plane, FDMTBoxcar across
  `sb = 0..subband_depth`, and FDMT-FFT with FDMTFFTBoxcar (not on
  `parkes_uwl`).
- **`parkes_uwl` real-time sweep** (`BM_fdmt_boxcar_rt`, CPU at 8 threads
  and GPU): FDMTBoxcar at subband depth 4 on the UWL band at the native
  64 µs and downsampled to 256, 512 and 1024 µs, on blocks of the same
  2.097 s, each resolution with its own `generate_dm_grid` (`max_snr_loss=0.10`)
  grid and 100 ms widths: the real-time factor and memory of searching at a
  coarser resolution. Its 64 µs point is the preset's depth-4 reference
  point, measured once there.

They warm the search histories first and report the real-time factor,
working memory, chunk length and candidates per block. `DMT_BENCH_CHUNK`
overrides the automatic chunk length (tuning). Unset `DMT_BENCH_SCREEN`
benchmarks `kAuto` (`kadane` on CPU, `prefix` on GPU) without changing the
published benchmark names; `--screen-mode` (`DMT_BENCH_SCREEN`:
comma-separated from `auto`, `prefix`, `kadane`, `none`, or `all`) and
`--trapezoid` (`DMT_BENCH_TRAPEZOID`: `0`, `1` or `both`) sweep Stage-1 tile
screening and `{1, 2, 1}` trapezoid filters on both CPU and GPU.
`run_studies.py --only cpu_boxcar_screen,gpu_boxcar_screen` runs the published
A/B.

**Peak memory** is measured next to every timing, in the same run (`bench/suite/suite_memory.hpp`, `suite_memory_gpu.cuh`):

- `peak_rss_bytes`: the process's peak resident set size from the point's
  construction through warm-up and its timed blocks. On Linux the kernel's
  high-water mark is reset when the point starts (`/proc/self/clear_refs`,
  after returning freed heap with `malloc_trim`); `base_rss_bytes` is the
  resident size at that reset (the benchmark process itself). Elsewhere it
  is the monotonic `getrusage` peak (`rss_peak_resettable = 0`).
- `peak_device_bytes` (GPU): device memory in use above the point's
  starting level, sampled every millisecond (`cudaMemGetInfo`) through
  construction and warm-up, and once after the timed blocks; the sampler is
  paused while they run.
- `working_bytes` (boxcar suite): the library's own accounting,
  `get_memory_usage().total()` plus the input block.

`plot_suite.py --reference` draws them as `reference_memory.png`. CohFDMT
points also record the plan's memory estimate (`mem_mib`, a lower bound).

**`cfdmt`** (`cfdmt/...`): CohFDMT on one GUPPI node (64 × 2.93 MHz at
1.31–1.50 GHz, int8 FTPRI, t_p = 10 µs, DM 50–60;
`bench/suite/suite_cfdmt_common.hpp`), swept over t_p, input bit width, DM
range width and block length; the reference point is measured once
(`cfdmt/ref/...`).

**`cfdmt_boxcar`** (`cfdmt_boxcar/...`): GBT 820 MHz stitched GUPPI baseband
search matrix (96 × 2.93 MHz at 660.84–942.09 MHz, int8 FTPRI descending +
lower sideband, DM 500 + ΔDM, `dt_step = 1`, `max_boxcar = 128`, `wtsp = 1.5`,
`detect_thresh = 8.0`; `bench/suite/suite_cfdmt_boxcar_common.hpp`): single-stage
skewed `CohFDMTBoxcar`, two-stage `BasebandDechirp(500)` + `CohFDMTBoxcar(0, ΔDM)`,
`BasebandFilterbank` RFI/diagnostic views on a 524,288-sample block, and dense
`CohFDMT` `dt_step = 1` reference points. Drawn by
`bench/scripts/plot_cfdmt_boxcar.py`.

The Fourier-domain engines are FFT-bound, so the suite plans their FFTs
with `FFTW_MEASURE` (`--fftw-planner`), keeping the wisdom in
`<build-dir>/fftw_<machine>.wisdom` so only the first run pays the planning
time (at construction, outside the timed region).

## Reproducing the published numbers

They come from one node: an AMD EPYC 9654 (8 threads, one per CCD) and an
NVIDIA RTX 6000 Ada, results folder `rtx6000ada-epyc9654` (the runners'
default `--machine`).

```bash
# 1. Release build with benchmarks (CUDA is detected automatically)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDMT_BUILD_BENCHMARKS=ON
cmake --build build -j --target dmt_bench_suite dmt_bench

# 2. Run the suites (CPU, then GPU, for each; one thread per CCD, CCDs 1-8)
for config in meerkat_lband cryopaf_lband cryopaf_low dsa_full; do
  python bench/scripts/run_suite.py --config $config
  python bench/scripts/run_suite.py --suite boxcar --config $config
done
python bench/scripts/run_suite.py --suite boxcar --config parkes_uwl
python bench/scripts/run_suite.py --suite cfdmt
python bench/scripts/run_suite.py --suite cfdmt_boxcar
python bench/scripts/run_studies.py   # the guide's tuning studies

# 3. Plots (dmtlib importable for the operation-count plot)
pip install -e ".[bench]"
for config in meerkat_lband cryopaf_lband cryopaf_low dsa_full; do
  python bench/scripts/plot_suite.py --config $config
done
python bench/scripts/plot_suite.py --reference   # all presets side by side
python bench/scripts/plot_uwl.py
python bench/scripts/plot_cfdmt.py
python bench/scripts/plot_cfdmt_boxcar.py
python bench/scripts/plot_studies.py
```

Every plot script writes PNGs only, in both themes, under the results'
`plots/{light,dark}/`:

- `plot_suite.py --config <preset>`: `runtime_vs_nsamps.png`,
  `runtime_vs_ndms.png` (against maximum DM), `throughput_nbits.png` and, for
  `meerkat_lband`, `ops_theory.png` and `readme_highlight.png` (the README's
  figure).
- `plot_suite.py --reference`: `reference_rtf.png` and `reference_memory.png`,
  in `bench/results/plots/{light,dark}/`.
- `plot_studies.py`: `fusion_depth.png`, `input_width.png` and
  `multibeam.png` in `bench/results/studies/plots/{light,dark}/`, and
  `boxcar_cost.png` in `bench/results/plots/{light,dark}/`.

The docs reference these files directly. Brute-force DDMT takes most of a
`main` CPU run.

### Getting comparable numbers

- Release build only; `run_suite.py` warns otherwise. The JSON records the
  dmt version, and `plot_suite.py` warns when result files disagree.
- CPU threads are pinned with `OMP_PROC_BIND=true` and `OMP_PLACES='{8}:8:8'`
  (`--places`; one thread on each of CCDs 1-8; `--places none` leaves them
  unbound). Any eight idle CCDs of one socket serve. Before each CPU run the
  runner measures the busy fraction of every core complex those places touch,
  and before each GPU run the GPU's utilisation and other compute processes;
  it refuses to start when either is busy (`--ignore-gate` runs anyway). The JSON records the placement,
  the check, a SHA-256 of the benchmarked sources (`lib/`, `include/`,
  `bench/` without `bench/results/`), virtualisation and the load average
  before and after each run.
- The FDMT is L3-bound. On CPUs whose L3 is split per core complex (AMD
  EPYC: 32 MiB per 8-core CCD), `OMP_PLACES=cores` packs 8 threads into one
  CCD: the `cryopaf_low` transform (32768 samples, DM 0–3000, 8 threads)
  takes 743 ms on the eight cores of one CCD (`'{8}:8'`) against 310 ms with
  one thread per CCD (`'{8}:8:8'`; studies `cpu_place_88` and `cpu_place_888`).
- The runner starts the binaries under `setarch -R`. Google Benchmark
  re-executes itself to turn off ASLR, and the re-executed process inherits
  the one-core affinity libgomp gave the main thread. Running a binary by
  hand with `OMP_PROC_BIND` set needs `setarch -R` too.
- On a shared host, run only the GPU half (`--no-cpu`): device timings do not
  depend on host load.

### Runner options

```text
--suite main       main | boxcar | cfdmt | cfdmt_boxcar
--config NAME      meerkat_lband (default) | cryopaf_lband | cryopaf_low | parkes_uwl | dsa_full
--machine NAME     results folder (default rtx6000ada-epyc9654)
--label TEXT       display name in plots (default: the CPU / GPU model)
--build-dir DIR    CMake build directory (default: build, build2, build*)
--threads 8        CPU threads (published numbers: 8)
--places SPEC      OMP_PLACES with OMP_PROC_BIND=true (default '{8}:8:8'); none: unbound
--ignore-gate      run even when the core complexes or the GPU are busy
--max-gb GIB       every engine's max_memory_bytes and skip budget, CPU and GPU (default 10)
--no-cpu / --no-gpu (alias --no-cuda)
--filter REGEX     extra filter AND-ed with the suite (e.g. 'FDMT/')
--screen-mode SPEC boxcar screen mode(s): auto, prefix, kadane, none, all (unset: auto)
--trapezoid MODE   boxcar trapezoid sweep: 0, 1, both
```

The raw binary can also be run directly, e.g.
`DMT_BENCH_CONFIG=parkes_uwl build/bench/dmt_bench_suite
--benchmark_filter='^BM_fdmt_boxcar_rt/'`.

## Scripts

`bench/scripts/` holds the suite driver and plotters, A/B and study tools, an
output comparison for refactors, and the GUPPI RAW scripts:

| Script | Role |
|---|---|
| `run_suite.py` | Runs the published suites (`--suite main\|boxcar\|cfdmt\|cfdmt_boxcar`) |
| `run_studies.py` | Runs the developer studies behind the guide's tuning figures (fusion, packed input, placement, GPU packed, CohFDMT stages, multi-beam `BeamState`, and boxcar screening/trapezoid) into `bench/results/studies/<machine>/` |
| `bench_context.py` | Placement, idle checks and source hash shared by the two runners |
| `plot_suite.py`, `plot_uwl.py`, `plot_cfdmt.py`, `plot_cfdmt_boxcar.py`, `plot_studies.py` | Published plots, light and dark |
| `golden_outputs.py` | Captures and compares outputs bit for bit (A/B checks of refactors) |
| `validate_tail_threshold.py` | Check of `dmtlib.sensitivity`'s false-alarm threshold fit |
| `fdmt_noise.py`, `tone_recovery.py` | Noise statistics and smeared-tone recovery studies (docs tutorials and periodicity guide) |
| `guppi_raw.py`, `guppi_search.py` | Standalone GUPPI RAW reader and reference streaming baseband search driver |

The study scripts import `dmtlib` from `src/` and expect an editable build.

## Developer microbenchmarks

`dmt_bench` keeps the focused measurements behind the library's tuning
constants: FDMT CPU fusion depth and packed input (`fdmt_cpu_b.cpp`), the CUDA
packed/fusion sweep (`fdmt_cuda_b.cu`), the skewed-window CPU engine's
chunk / level / stage breakdown on the presets (`fdmt_skew_cpu_b.cpp`), and
the CohFDMT GPU stages (`cfdmt_cuda_b.cu`: fused and cuFFT coherent stages,
chunked forward FFT, the fused kernel against a device copy). `bm_skew_env`
builds one skewed engine from the `DMT_SKEW_*` environment variables listed in
`fdmt_skew_cpu_b.cpp` and prints its window summary and stage times.
`dmt_bench_mem` reports the tree and skewed-window FDMT transform's peak
memory on the preset given by `DMT_BENCH_CONFIG`: compare `peak_rss_bytes`.
