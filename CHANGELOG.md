# Changelog

All notable changes to `dmt` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Many beams on one engine:** a `BeamState` holds one beam's streaming
  state, in device, pinned host or host memory (`BeamStorage`), so a single
  `nbeams = 1` engine serves any number of beams. On all seven intensity
  engines, C++ and Python: `create_beam_state(s)`, `execute_batch()`,
  `save()` and `load_beam_state()`.
- **Memory:** `estimate_minimum_memory()` on every engine except
  `BasebandFilterbank` and `BasebandDechirp`, `stepper_state` in
  `FDMTMemoryEstimate`, `max_memory_bytes` in `DDMTMemoryEstimate`, plan
  `memory_usage`, and `==` on `FDMTBoxcarMemoryUsage`,
  `CohFDMTBoxcarMemoryUsage`, `BasebandFilterbankMemoryUsage` and
  `BasebandDechirpMemoryUsage`.
- **Path reporting:** `selected_path` on the intensity engines and their
  estimates; `direct_levels()` on `FDMT` and `FDMTBoxcar`.
- `DMT_VERSION_*` macros, `CohFDMT.config`,
  `BeamState.candidate_frontier`, and a default `boxcar_width` of 1 in the
  C++ `FDMTPlan` noise methods.
- **Benchmarks and docs:** the `dsa_full` preset, 4-bit `FDMTBoxcar` points,
  and guide pages on direct dedispersion and multi-beam searches.

### Changed

- **Breaking — `DDMT`, `SDMT` and `DDMTFFT` memory:** `max_memory_bytes`
  defaults to 10 GiB (was unlimited) and raises `MemoryBudgetError` over it.
  Pass `0` for no limit.
- **Breaking — saved histories:** `DDMT`, `SDMT`, `DDMTFFT` and `FDMTFFT` use
  a new validated format. `load_history()` rejects histories saved by 0.9.5.
- **Breaking — `CohFDMTBoxcarPlan`** (returned by
  `CohFDMTBoxcar::estimate_plan()`) is renamed `CohFDMTBoxcarPlanEstimate`.
- **Breaking — `FDMT` and `FDMTFFT` estimates:** `estimate_memory()` and
  `estimate_minimum_memory()` take a plan only. For band arguments pass
  `FDMTPlan(...)`.
- **Breaking — boxcar estimates:** `search_path` is removed; use
  `selected_path`, which is never empty.
- **Breaking — `CohFDMT` and `CohFDMTPlan`:** `buffer_size` is removed; use
  `dmt_size`.
- **Breaking — unused C++ names removed:**
  `FDMTPlan::get_fft_phasor_table()`, `FDMTPlan::get_fft_buffer_size()` and
  the `IntegralDataType` concept.
- **Breaking — keyword-only options (Python):** everything after `config`
  (`FDMTBoxcar`, `FDMTFFTBoxcar`), after `dt_step` (`FDMT`, `FDMTFFT`,
  `compute_fdmt`, `compute_fdmt_fft`) and after `dm_step`, the DM array,
  `levin` or `plan` (`DDMT`, `SDMT`, `DDMTFFT`, `DDMTPlan`).
- **Breaking — grid names (Python):** `dt_grid` and `dm_grid` everywhere;
  `dt_arr` and `dm_arr` are removed, also as `DDMTPlan.dm_arr`. In C++
  `DDMTPlan::get_dm_grid()` is removed; use `get_dm_arr()`.
- **Breaking — merged C++ overloads:** engine calls on host memory take
  `std::span` only, so a braced list such as `execute({1.0F, 2.0F}, out)` no
  longer compiles. In `CohFDMT` and `CohFDMTBoxcar` the mask is a default
  argument instead of a second overload, which matters only to code that takes
  the address of these functions.
- **Baseband memory:** `BasebandFilterbankMemoryUsage` and
  `BasebandDechirpMemoryUsage` are two names of one type,
  `BasebandMemoryUsage`.
- **Breaking — `compute_fdmt` and `compute_fdmt_fft` (Python)** return an array
  shaped like that of `execute()` instead of a flat one.
- **Breaking — methods that repeat a property (Python):**
  `get_dt_grid_final()`, `get_dm_grid_final()` and `get_candidate_frontier()`
  are removed; use `dt_grid_final`, `dm_grid_final` and `candidate_frontier`.
- **Breaking — `DDMTPlan.generate_levin_dm_grid()` and
  `generate_levin_dm_grid_piecewise()` (Python)** are removed; use
  `dmtlib.generate_levin_dm_grid(..., piecewise=...)`, whose arguments come in
  another order.
- **`import dmtlib`** loads `dmtlib.sensitivity`, and numba with it, only when
  the module is used; `from dmtlib import *` no longer imports it.
- **Breaking — `sensitivity.SearchConfig`:** `nsamps_ref`, which had no effect,
  and `as_dict()` are removed; use `dataclasses.asdict()`.
- **Breaking — `DDMTPlanContainer::delay_table`** is removed; use `delay()`,
  `fill_delays()` or `compute_delay_table()`.
- **CMake:** CUDA builds need CMake 3.25.2 or newer (older versions cannot
  compile C++20 with nvcc). `find_package(dmt 0.x)` accepts only the same
  minor version. The installed `FindFFTW.cmake` finds the float library only
  (`FLOAT_LIB`). `RelWithDebInfo` uses the Release math and CPU flags.
- **Python errors:** `compute_fdmt`, `compute_fdmt_fft` and `add_frb_track`
  reject mismatched shapes; bad notches, non-numeric `FDMT` grids and a
  negative or overflowing `stream` raise `ValueError`.
- **Baseband simulation:** `simulate_baseband()` rejects non-finite parameters
  and a negative noise level, fluence or width; `pack_baseband()` rejects a
  non-finite scale.
- **`nbeams > 1`:** GPU working memory no longer grows with the number of
  beams (the history still does); CPU engines run beams in parallel.
- **Faster:** low-bit `DDMT` and `SDMT`, `FDMTFFT`, `DDMTFFT`, the
  `FDMTBoxcar` search, `CohFDMTBoxcar` and `BasebandFilterbank`. `FDMTFFT` and
  `DDMTFFT` outputs change at the float rounding level.

### Fixed

- **`FDMT`:** padding in `execute_tail()` and histories from a different DM
  grid, both on the low-memory path for very large plans.
- **`DDMT` / `DDMTFFT`:** unsorted DM grids on the GPU, and outputs left
  unsynchronised when a call returns no samples.
- **`CohFDMT`:** automatic block length under a tight memory budget, notch and
  mask checks, and NaN samples in complex float input.
- **Boxcar search:** searches that stayed off after a NaN or Inf in the input.
- **`pack_baseband()`:** samples beyond the 32-bit integer range, which came
  out with the wrong sign, are clipped.
- **Python:** device arrays released before the GPU had read them.

## [0.9.5] - 2026-12-10

### Added

- **`CohFDMTBoxcar`:** coherent transform and boxcar search in one engine,
  raw voltages in and candidates out (CPU and GPU, host and device, Python).
  The DM-time plane is never stored; blocks are stateless, with
  `execute_tail()`, per-block masks and `estimate_plan()`.
- **`CohFDMT`:** `skewed_input` (a block covers the sweep of
  `dm_max - dm_min` only), `kill_mask` and per-call `CohFDMTMask` (channels
  and notches), `remove_dc`, `min_notch_bw_frac`, `get_block_stats()`,
  complex64 input and `execute_tail()`.
- **`CohFDMTPlan`:** `get_dm(k, r)` and `get_tsamp()` in double precision,
  `get_row_owned()`, `get_channel_frequencies()`, `get_lead_in_nsamps()`
  and `get_useful_fraction()`.
- **`BasebandFilterbank`** (intensity spectra from raw baseband) and
  **`BasebandDechirp`** (removes a fixed reference DM before `CohFDMT`), CPU
  and GPU, Python too.
- **Boxcar search:** `OverflowPolicy::kKeepBrightestByWidth` keeps narrow
  and wide candidates apart under every cap, and `RawCandidate::flags`
  marks staggered, mask-transition and trapezoid candidates.
- **Fourier engines and DM grids:** `DDMTFFT::get_dm_grid_final()`,
  `DMGridConfig::box_smearing`, and device-memory `execute_time_major()` on
  `FDMTFFT` and `DDMTFFT` (`FDMTMemoryEstimate::device_staging`).
- **Scripts and benchmarks:** a GUPPI RAW reader and search loop in
  `bench/scripts/`, and a `cfdmt_boxcar` benchmark suite.

### Changed

- **Memory budgets:** `FDMT`, `FDMTBoxcar`, `FDMTFFT`, `FDMTFFTBoxcar`,
  `CohFDMT` and `CohFDMTBoxcar` treat `max_memory_bytes = 0` as unlimited and
  raise `MemoryBudgetError` (a `ValueError`) over a positive budget.
- **Breaking — `calculate_snr_loss`:** Python now takes
  `(trial_dms, dm_test, ...)`, as in C++. Old positional calls with two
  arrays run without error and give wrong losses.
- **Breaking — candidate flags:** `RawCandidate::staggered` (the `staggered`
  field of Python candidate arrays) is replaced by `flags`.
- **Breaking — `CohFDMT` memory:** `memory_usage` is a property, and it and
  every `CohFDMT` estimate return `CohFDMTMemoryUsage` instead of a dict.
- **Python errors:** wrong dtype raises `TypeError`, wrong shape, layout or
  device `ValueError`, and an `out=` that overlaps the input `ValueError`.
  Python `BoxcarConfig` keep-brightest policies default `max_cands_per_dm`
  to 16.
- **`CohFDMT` output:** fine channels are aligned to a fraction of a sample,
  each polarisation is normalised on its own, and `CohFDMTBoxcar` noise
  tables include the `(1 - w / N)` block factor. Outputs differ from 0.9.0.
- **`CohFDMT` automatic blocks** give at least 25% valid output, and host
  staging on the GPU is allocated by the first host-memory call.

### Fixed

- **Python lifetime:** results of `finalize()` and the stepper `view_*`
  methods stay valid after the next `reset()`; host outputs are writeable.
- **GPU:** multi-stream ordering, device restoration, `DDMTFFT` cache
  eviction, and double-precision sums in direct FDMT levels.
- **Other:** `dedisperse()` DMs (`DDMTFFT`) and arrival times (negative DMs),
  FFTW on unaligned buffers, `chan_dm` tails in `drain()`, Levin grid
  termination, simulator fluence and smearing, and wheel installs.

## [0.9.0] - 2026-11-29

### Added

- **Memory estimation:** static `estimate_memory(...)` across all engines (C++
  and Python, no allocation), `FDMTBoxcar::estimate_minimum_memory()`,
  `DDMT` / `DDMTFFT` `get_memory_usage()`, and `pinned` / `host_pinned` fields
  for GPU pinned host staging.
- **DM grids and `chan_dm`:** `generate_dm_grid` and `generate_levin_dm_grid`
  (C++ `dmt/common/dm_grids.hpp`, Python `dmtlib`),
  `FDMTPlan(..., subband_max_snr_loss=...)` for pruned subband grids, and
  `FDMTPlan(..., chan_dm=...)` for coherently dedispersed channels.
- **Boxcar search (`FDMTBoxcar`, `FDMTFFTBoxcar`):** `BoxcarScreenMode`
  (`kAuto`, `kKadane`, `kPrefix`, `kNone`; lossless `kKadane` is now the CPU
  default), `OverflowPolicy::kKeepBrightest`, `max_candidates_per_plane` and
  `plane_counts`, per-call kill masks on packed input, and
  `BoxcarConfig::per_call_masks`.
- `FDMT::get_subband_variance_grid()` / `get_subband_sigma_grid()` (Python
  too), as on `FDMTFFT`: the noise of every stepper subband view with the
  engine's box smearing.
- Keyword-only `out=` on host `FDMTFFT.execute` / `execute_time_major`
  (Python) and `dmt::dispersion_delay()` in `dmt/common/types.hpp`.
- **Short final blocks:** `FDMT::execute_tail()` (valid mode) and
  `FDMTBoxcar::drain(tail, n_tail, ...)` (with optional per-call `kill_mask`)
  take a whole block of which only the first `n_tail` samples are data (host
  or device, float or packed; Python `FDMT.execute_tail(block, n_tail)` and
  `FDMTBoxcar.drain(block, n_tail=..., kill_mask=...)`). Neither the first
  `n_tail` outputs nor any returned candidate depends on the padding; the
  stream then ends.
- **`FDMTFFT` memory budget and short final block:** `max_memory_bytes` on
  every `FDMTFFT` constructor and `estimate_memory()` (the last argument;
  Python keyword-only), default 10 GiB as on the other engines: over it the
  overlap-save segments are shortened until the instance fits, else
  construction throws (`ValueError`; mode `roll` cannot be segmented).
  `FDMTFFT::execute_tail()` (valid mode; host or device, float or packed;
  Python `FDMTFFT.execute_tail(block, n_tail)`) reads the padding as zero:
  with fractional delays the interpolation looks ahead, so the outputs before
  stream time `block_start + n_tail` (`o < n_tail + output_latency`) are the
  stream's, with zero signal after its end. The stream then ends.
- **`FDMTFFTBoxcar` packed input, short final block and minimum memory:**
  packed 1/2/4/8/16-bit input (`config.input_nbits`, host or device; Python
  `uint8` arrays) is searched as the float rows `code - input_mean`, the
  same candidates as float input of those values, from a float32 block held
  inside `max_memory_bytes` (on the CPU an added copy; on a GPU the host-input
  block, plus a device copy of one packed host block). `FDMTFFTBoxcar::drain(tail, n_tail)`
  (host or device, float or packed; Python `drain(block, n_tail=...)`)
  searches a short last block whose padding reads as zero, then drains.
  `estimate_minimum_memory()` and `get_search_latency()` (Python
  `search_latency`) as on `FDMTBoxcar`. Subband search stays unsupported.
- `summary()` on `FDMTFFT`, `DDMT`, `SDMT`, `DDMTFFT` and `CohFDMT` (C++ and
  Python), as on `FDMT`: the plan, then the engine and its memory.
- **Mirrored baseband:** `BasebandFormat::descending` (subbands stored from
  the top down) and `BasebandFormat::lower_sideband` (inverted subband
  spectra), e.g. GUPPI `CHAN_BW < 0`, read directly by `CohFDMT` on the CPU
  and GPU (Python keyword-only `descending=`, `lower_sideband=`);
  `pack_baseband` writes them.
- **Python device arrays on `FDMTBoxcar` and `FDMTFFTBoxcar`:** `execute()`
  (and `drain(tail, ...)`) read PyTorch, CuPy, Numba and other
  DLPack / `__cuda_array_interface__` arrays in place, with `kill_mask=` (on
  `FDMTBoxcar`) and keyword-only `stream=`, and return host candidates.
- **Python parity:** `CohFDMTPlan.fdmt_nsamps`, `fdmt_window_start`,
  `row_offsets` and `channel_taper`; `DDMTPlan(..., kill_mask=)`;
  keyword-only `out=` on host `DDMT` / `SDMT` / `DDMTFFT` `execute` and
  `execute_time_major`; `dmtlib.dedisperse(..., device=)`.
- `CohFDMT::execute<char>` (alongside `int8_t` and `uint8_t`); the
  `dmt::ByteDataType` concept rejects other types at compile time.
- **Docs:** `FDMTBoxcar`, `FDMTFFTBoxcar`, the candidate types, build
  information and the simulation utilities in the C++ API reference;
  `FDMTBoxcar` in both quickstarts; known limits (subband candidate times,
  `CohFDMTPlan.dm_grid_final` layout, packed cold start, 32-bit GPU indices)
  and cross-compiling for login nodes and containers.

### Changed

- **`FDMTFFT` is bounded by `max_memory_bytes`:** an instance over the
  10 GiB default (0.8.0 had no budget) now shortens its overlap-save segments
  (the output moves at the float rounding level with integer delays, by the
  interpolation kernel's tail with fractional ones) or throws; pass a larger
  `max_memory_bytes` to keep the 0.8.0 segments.
- **Breaking — keyword-only Python arguments:** `nbits=` on packed `FDMT` /
  `FDMTFFT` calls, `nsamps=` on packed `DDMT` / `SDMT` / `DDMTFFT` calls, and
  `dmt=` on all `FDMT.reset` / `FDMTFFT.reset` overloads.
- **Deterministic GPU sizing and memory budgets:** engines size from arguments
  alone (fixed 96 MiB GPU `FDMT` cache target and 24 MiB `CohFDMT` chunks),
  check free device memory before allocating, and raise `std::bad_alloc`
  (`MemoryError`) on OOM. Plain float GPU `FDMT` allocates its full
  tree-history ring upfront inside `max_memory_bytes`; GPU `FDMTBoxcar` /
  `FDMTFFTBoxcar` budget device memory only (including host-input staging).
- **Breaking — `FDMTFFTBoxcar` argument order:** the constructor and
  `estimate_memory()` end with `(..., max_memory_bytes, kill_mask)` as on
  `FDMTBoxcar`; in Python `kill_mask` is keyword-only after
  `max_memory_bytes`.
- **Breaking — input shapes in Python:** `FDMT`, `FDMTFFT`, `DDMT`, `SDMT`
  and `DDMTFFT` (host and device, `execute` and `reset`) check every axis:
  a transposed, time-major `(nsamps, nchans)` array with the right element
  count raises `ValueError` instead of being read as channel-major. Wrong
  `ndim`, non-contiguous `CohFDMT` blocks and bad host `out=` buffers raise
  `ValueError` (was `RuntimeError` / `TypeError`).
- **Logging without spdlog:** debug messages go to `stderr` under a mutex
  (`[dmt] [debug] ...`); spdlog is no longer a dependency and fmt is not
  installed.

## [0.8.0] - 2026-11-11

- **Staggered subband search.** `FDMTPlan(..., subband_depth=d)` adds, at each
  depth `k = 1..d`, the `2**k - 1` subbands of the same width centred on the
  boundaries between that depth's `2**k` tree subbands. Each costs one extra
  merge of two existing nodes. `FDMTBoxcar` searches every tree and staggered
  subband to depth `d`; candidates gain a `staggered` field. A narrowband
  burst on a subband boundary is no longer split between aligned subbands.
- Every `FDMTPlan` variance and sigma method takes an optional kill mask
  (C++: a trailing `std::span<const uint8_t>`; Python: keyword-only
  `kill_mask=`) and leaves killed channels out.
- **`f_ref` for DDMT, SDMT and DDMT-FFT** (plans and engines, C++ and
  Python, and `dmtlib.dedisperse`): the reference frequency of the output
  times, either `f_min` (default) or `f_max`. Passing `f_max` gives
  PRESTO/SIGPROC-style series: output sample `t` is input sample `t` at `f_max`
  for every DM, and the incomplete samples are at the end. Only the delay
  table changes. Any other value raises `std::invalid_argument`
  (`ValueError` in Python). The FDMT engines stay referenced to `f_min`.
- **Memory budget.** `FDMT` and `FDMTBoxcar` take `max_memory_bytes`
  (default `kFDMTDefaultMaxMemory`, 10 GiB; Python keyword-only), a bound on
  everything the instance allocates. Within it the fastest streaming path
  is taken; a plan whose tree history does not fit runs the skewed-window
  path at the longest automatic chunk that fits; construction raises
  `std::invalid_argument` (`ValueError`) when nothing fits.
- **Skewed-window streaming FDMT** (`lib/dmt/fdmt_skew.hpp`, CUDA skewed
  direct levels): wide bands at fine time resolution (Parkes UWL, 6656
  channels at 64 µs to DM 2000) stream without their 10–14 GB tree history.
  FDMT output and FDMTBoxcar candidates are bit-identical to the tree path
  (float32 within rounding), and `save_history()`/`load_history()` save the
  skewed engines' own, much smaller state.
- **Subband search on the skewed path** (`subband_depth > 0`, CPU and GPU):
  every searched row is computed from the full band's windows at a fixed
  per-row lag, with the tree path's candidates and S/N. On `parkes_uwl` at
  depth 4 FDMTBoxcar drops from 17.4 GB to 6.4 GB on the CPU and from 15 GB
  to 9.9 GB on the GPU, within the default budget at every depth to 5 on
  8-bit input.
- Benchmark preset `cryopaf` is renamed `cryopaf_low`; `meerkat_lband` is
  the default preset; `parkes_uwl` searches at subband depth 4. Results
  live in `bench/results/<config>/<machine>/` for every preset
  (`bench/results/cfdmt/` for CohFDMT), and the suite no longer measures
  unplotted points (integer-delay FDMT-FFT, brute-force DDMT-FFT, host-array
  GPU rows). `dmt_bench` and `dmt_bench_mem` keep only developer
  microbenchmarks.
- **Kill mask per block on `FDMTBoxcar`** (float32 input): `execute(waterfall,
  kill_mask)` for host and device waterfalls (Python: `execute(waterfall,
  kill_mask=None)`), ANDed with the constructor mask, so a pipeline that
  flags RFI per block keeps one engine. Within a block the S/N is calibrated
  on that block's active channels. After a mask change, the first `S + W - 1`
  endpoints of each row (`S` the row's dispersion support) read samples
  under both masks and use the noise of the OR of the two: never more false
  alarms, S/N there slightly low.
- **Device arrays in Python (DLPack and CUDA array interface).** On a GPU
  backend, `FDMT`, `FDMTFFT`, `DDMT`, `SDMT`, `DDMTFFT` and `CohFDMT` accept
  PyTorch, CuPy, Numba or any other `__dlpack__` or
  `__cuda_array_interface__` array on the engine's device in `execute()` (and
  `execute_time_major()` for DDMT/SDMT), the FDMT steppers' `reset()`, and
  `save_history()`/`load_history()`.

## [0.7.0] - 2026-11-03

The first release since 0.2.0. It rebuilds `dmt` as a family of
dedispersion engines that share plans, DM grids and conventions, each running
on the CPU and on NVIDIA and AMD GPUs. Versions 0.3 to 0.6 were never released;
their changes are included here.

### Added

- **Engines.** `FDMT`, `FDMTFFT` (FDMT tree in the Fourier domain, fractional
  delays), `DDMT` (direct dedispersion), `SDMT` (direct dedispersion with
  shared partial sums), `DDMTFFT` (Fourier-domain direct dedispersion with a
  NUFFT over DM) and `CohFDMT` (coherent search of baseband voltages).
- **Backends.** One class per engine with a runtime backend: CPU (OpenMP,
  AVX2, AVX-512, NEON), CUDA and HIP.
- **Streaming.** Valid-mode overlap-save history, so consecutive blocks join
  exactly; `save_history` / `load_history`; multi-beam execution (`nbeams`).
- **Input.** Packed 1/2/4/8/16-bit samples, channel-major or time-major, read
  directly; channel kill masks.
- **DM grids.** Custom, sparse and negative delay or DM grids;
  smearing-aware and Levin grids, including a piecewise-uniform Levin grid for
  `DDMTFFT`.
- **Noise.** Exact noise variance of every DM trial from each plan, and for
  FDMT after a boxcar of any width (`get_effective_sigma_grid`).
- **Candidate search.** `FDMTBoxcar` and `FDMTFFTBoxcar` fuse the transform
  with a boxcar search and return candidates without writing the DM–time
  plane.
- **Periodicity use.** `dmtlib.dedisperse` returns complete dedispersed time
  series for any engine, with box smearing off and startup samples removed;
  `dmtlib.dispersion_delay`.
- **Time references.** `plan.f_ref` gives the frequency each engine's output
  times refer to; `startup_samples` on FDMT and FDMT-FFT gives the number of
  incomplete outputs after a cold start.
- **Memory.** Chunked valid-mode FDMT execution (`chunk_nsamps`), so the
  state no longer grows with the block length.
- Benchmark suite (`bench/`) with published results for an Intel Xeon and an
  NVIDIA L40S; noise (`fdmt_noise.py`) and signal-recovery
  (`tone_recovery.py`) analysis scripts.
- Documentation site with getting-started guides, a pipeline guide,
  tutorials and the C++/Python API.

### Changed

- **Breaking:** `FDMTCPU` and `FDMTGPU` are replaced by `FDMT(...,
  backend="cpu" | "cuda" | "hip")`.
- **Breaking:** with box smearing (the default), FDMT averages each channel's
  level-0 box instead of summing it, so the output is in box-mean units.
  Divide by `get_effective_sigma_grid()` for S/N.
- **Breaking:** `DDMT`, `SDMT` and `DDMTFFT` delay each channel from its
  centre and refer output times to the centre of the top channel. Output times
  shift by up to one sample compared with earlier development versions.
- **Breaking:** output buffers hold only the transform,
  `nbeams * plan.dmt_size` floats; working state is owned by the engine.
- Invalid input now raises instead of being used silently: non-finite or
  negative DMs, non-positive frequencies or sampling times, zero beams, and
  buffers whose size does not match the plan.
- Non-binary kill masks are normalised to 0/1, and a plan can no longer be
  modified once an engine has been built from it.

## [0.2.0] - 2024-05-29

- FDMT on the CPU (`FDMTCPU`) and GPU (`FDMTGPU`) with Python bindings.

[Unreleased]: https://github.com/pravirkr/dmt/compare/v0.9.5...HEAD
[0.9.5]: https://github.com/pravirkr/dmt/compare/v0.9.0...v0.9.5
[0.9.0]: https://github.com/pravirkr/dmt/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/pravirkr/dmt/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/pravirkr/dmt/compare/v0.2.0...v0.7.0
[0.2.0]: https://github.com/pravirkr/dmt/releases/tag/v0.2.0
