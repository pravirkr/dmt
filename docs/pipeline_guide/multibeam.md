# Multi-beam batching

All seven intensity engines (`FDMT`, `FDMTBoxcar`, `DDMT`, `SDMT`, `FDMTFFT`, `FDMTFFTBoxcar`, `DDMTFFT`) run many
beams in two ways:

| | Inline batching | Swappable `BeamState` |
| :--- | :--- | :--- |
| Engine | `nbeams > 1` | `nbeams=1`, one state per beam |
| Use it when | all beams fit in host RAM or VRAM together | hundreds or thousands of beams share a fixed VRAM budget (for example, `< 6 GiB`) |
| Candidate caps | one call-wide cap across all beams | independent per beam |
| Checkpoints | `save_history()` of the whole engine | `state.save()` per beam |

## Inline batching (`nbeams > 1`)

Set `nbeams` in the constructor and one engine processes every beam in each call, on the CPU and the GPU.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import numpy as np
from dmtlib import FDMT

fdmt = FDMT(f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
            tsamp=1e-3, dt_max=100, nbeams=16, nthreads=8)

waterfall = np.random.normal(size=(16, 256, 1024)).astype(np.float32)
dmt = fdmt.execute(waterfall)   # (nbeams, n_dm, n_times)
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
#include <dmt/dmt.hpp>

dmt::algorithms::FDMT fdmt(
    1200.0f, 1600.0f, /*nchans=*/256, /*nsamps=*/1024, 1e-3f,
    /*dt_max=*/100, /*dt_min=*/0, /*dt_step=*/1,
    /*use_box_smearing=*/true, "valid",
    dmt::Exec::cpu(/*nthreads=*/8), /*nbeams=*/16);

const size_t beam_size = fdmt.get_plan().get_dmt_size();
std::vector<float> in(16 * 256 * 1024);
std::vector<float> out(16 * beam_size);
fdmt.execute(std::span<const float>(in), std::span<float>(out));

std::span<const float> beam3(out.data() + 3 * beam_size, beam_size);
```
:::
::::

- **Output** is laid out `(nbeams, n_dm, n_times)`; see {ref}`output buffers <output-buffers>`.
- **Memory.** Beams share the plan tables and the transform buffers; only the streaming history grows with `nbeams`. On
  the CPU, working state grows up to `min(nbeams, nthreads)`.
- **CPU threads.** Beams run in parallel across `nthreads` threads, with inner parallelism when `nthreads > nbeams`.
- **Candidate limits** (`max_candidates`, `max_cands_per_dm`) on `FDMTBoxcar` and `FDMTFFTBoxcar` apply call-wide across
  all beams.

## Scaling to hundreds or thousands of beams (`BeamState`)

Construct a single-beam engine (`nbeams=1`) and hold each beam's streaming history in an external `BeamState`, for example
for 36–1,000+ phased-array or tied-array beams on a 6–10 GiB GPU.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import numpy as np
from dmtlib import BeamStorage, BoxcarConfig, FDMTBoxcar, FDMTPlan

plan = FDMTPlan(1280.0, 1530.0, nchans=1024, nsamps=4096, tsamp=1.31072e-4, dt_max=2048)
cfg = BoxcarConfig(max_boxcar=256, wtsp=1.5, detect_thresh=6.5,
                   input_nbits=4, input_mean=7.0, noise_sigma=2.0)

engine = FDMTBoxcar(plan, cfg, nbeams=1, backend="cuda", max_memory_bytes=6 << 30)
states = engine.create_beam_states(1000, storage=BeamStorage.PINNED_HOST)

# Process beams in slabs (e.g. 64 beams at a time); VRAM stays O(1) in beam count.
slab = np.zeros((64, 1024, 2048), dtype=np.uint8)
engine.execute_batch(slab, states[:64])
beam0_candidates = states[0].result.candidates

# Checkpoint and restore an individual beam's state:
blob = states[0].save()
restored = engine.load_beam_state(blob, storage=BeamStorage.PINNED_HOST)
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
#include <dmt/dmt.hpp>

dmt::algorithms::FDMTBoxcar engine(plan, cfg, /*use_box_smearing=*/true,
                                   dmt::Exec::cuda(0), /*nbeams=*/1,
                                   dmt::algorithms::kFDMTAutoFuse,
                                   /*chunk_nsamps=*/0,
                                   /*max_memory_bytes=*/size_t{6} << 30);
auto states = engine.create_beam_states(1000, dmt::BeamStorage::kPinnedHost);

// Single-beam call or batched slab call:
auto res = engine.execute(std::span<const uint8_t>(beam0_packed), states[0]);
std::vector<dmt::BeamState*> batch_ptrs = {&states[0], &states[1]};
engine.execute_batch(std::span<const uint8_t>(two_beams), batch_ptrs);
const auto* beam0_res = states[0].result();
```
:::
::::

Choose where the states live:

| `BeamStorage` | Lives in | Default on | Use it when |
| :--- | :--- | :--- | :--- |
| `DEVICE` | GPU memory, growing with every beam | GPU | all states fit: it is the fastest |
| `PINNED_HOST` | page-locked host RAM | | the states do not fit: GPU memory stays the same for any number of beams |
| `HOST` | pageable host RAM | CPU | on the CPU; on a GPU it is staged through pinned slots |

```{warning}
The states are yours and outside `max_memory_bytes`. On a GPU, `create_beam_states(1000)` without
`storage=BeamStorage.PINNED_HOST` allocates `1000 × beam_state_bytes` of VRAM.
```

- **Size your pool first** with `engine.beam_state_bytes`, `state.payload_bytes` or
  `estimate_memory().beam_state_bytes`.
- **One mode per engine.** Don't mix calls with and without a `BeamState` on one engine; call `reset_history()` to
  switch.
- **When results are ready.** An all-`DEVICE` batch of a non-boxcar engine runs asynchronously on your stream. Every other
  GPU batch synchronizes before returning.
- **Several streams.** A `DEVICE` state carries no ordering of its own: before another engine uses it on a different stream,
  synchronize the first stream.
- **CPU.** `execute_batch` runs the states one after the other with the engine's `nthreads`. Where beams need no isolation,
  inline batching runs them in parallel.
- **Candidates.** Each beam's own `BoxcarResult` is attached to `state.result`.
- **Checkpoints.** `load_beam_state()` needs the same checkpoint format version and engine configuration (`layout_id`), and
  rejects a damaged checkpoint by its checksum.

:::{dropdown} Memory outside the budget
:icon: info

- **Swap slots.** `PINNED_HOST` states swap through two lazily allocated GPU slots
  (`estimate_memory().beam_swap_slots_bytes`) on an async copy stream overlapped with compute.
- **Kill masks.** With per-call kill masks on `FDMTBoxcar`, each distinct mask caches host noise tables of
  `rows * widths * 8` bytes (`16` bytes for packed inputs) per state.
:::

For manual checkpointing of inline `nbeams >= 1` engines, see `save_history` / `load_history` in
[streaming and history](streaming_and_history.md).

## Measured scaling

```{image} ../../bench/results/studies/plots/light/multibeam.png
:class: only-light
:alt: Beams searched in real time and peak device memory against number of beams, for one batch, device beam states and host beam states, full band and subband depth 3
```
```{image} ../../bench/results/studies/plots/dark/multibeam.png
:class: only-dark
:alt: Beams searched in real time and peak device memory against number of beams, for one batch, device beam states and host beam states, full band and subband depth 3
```

`FDMTBoxcar` on one GPU, `meerkat_lband` (4096 channels, 32 768-sample blocks, 4-bit input, 6278 DM trials, width step
`wtsp = 1.5`, 10 GiB budget), on the [benchmark machine](../benchmarks.md). "One batch" is inline batching, run up to 32
beams.

- **Host states keep GPU memory below 4 GiB** at any number of beams, and run within 12% of device states in slabs of 8
  beams. Swapping one beam at a time costs over 40%.
- **Device states run out of the 48 GiB card** at 128 beams (59.9 GiB), and at 64 beams with subbands (47.1 GiB, just
  over the free memory).
- **One batch of 32 beams is slower,** because the 10 GiB budget leaves it a slower configuration.

:::{dropdown} In numbers, with the CPU
:icon: info

Studies `gpu_multibeam_meerkat` and `cpu_multibeam_meerkat`; beams searched in real time, full band and subband depth 3:

- **Host against device states,** at 32 beams or more: 475–476 against 539–540 (full band), 227–228 against 248 (depth 3).
- **Peak GPU memory of host states:** 3.70–3.80 GiB across 8–128 beams (full band), 3.44–3.51 GiB across 8–64 beams
  (depth 3).
- **Host states against one batch** at 32 beams: 1.42–1.68× faster. At depth 3 the budget shortens the batch's chunk from
  4096 to 1024 samples.
- **CPU:** an inline batch of 8 beats single-beam execution by 1.14× at full band (76.4× against 67.2× real time) and 1.20×
  at depth 3 (47.1× against 39.1×). Use `HOST` states there for per-beam isolation, checkpointing, or footprints beyond the
  inline budget.
:::
