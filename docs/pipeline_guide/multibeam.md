# Multi-beam searches

There are two ways to process several beams with one plan:

- **`nbeams > 1`:** every call takes all beams at once. Use it when the
  histories of all beams fit in memory together.
- **`BeamState`:** a single-beam engine, with each beam's history kept in its
  own object. Use it for hundreds of beams, or when beams must be independent.

Both work on `FDMT`, `FDMTFFT`, `DDMT`, `SDMT`, `DDMTFFT`, `FDMTBoxcar` and
`FDMTFFTBoxcar`.

## All beams in one call (`nbeams > 1`)

The beams share the plan and the working buffers; only the history grows with
`nbeams`. On the CPU the beams run in parallel over `nthreads`, which takes
working buffers for up to `nthreads` beams.

### Python

```python
import numpy as np
from dmtlib import FDMT

fdmt = FDMT(f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
            tsamp=1e-3, dt_max=100, nbeams=16, nthreads=8)

waterfall = np.random.normal(size=(16, 256, 1024)).astype(np.float32)
dmt = fdmt.execute(waterfall)   # (nbeams, n_dm, n_times)
```

### C++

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

The output is laid out `(nbeams, n_dm, n_times)`; see
{ref}`output buffers <output-buffers>`. On `FDMTBoxcar` and `FDMTFFTBoxcar`,
candidate limits (`max_candidates`, `max_cands_per_dm`) apply call-wide across
all `nbeams` in inline mode.

## One engine, many beams (`BeamState`)

Build the engine with `nbeams=1` and create one state per beam. The `storage`
argument says where the states live:

- **`BeamStorage.DEVICE`** (GPU default): on the GPU. Fastest, while all states
  fit on the card.
- **`BeamStorage.PINNED_HOST`**: in page-locked host memory, for many beams on
  one card. States are copied in and out while the GPU computes.
- **`BeamStorage.HOST`** (CPU default): in ordinary host memory. Meant for CPU
  engines; a GPU engine copies such states through pinned buffers.

States are yours, so the {ref}`memory budget <memory-budget>` does not count
them: `create_beam_states(1000)` on a GPU allocates 1000 states on the card.
`engine.beam_state_bytes` gives the size of one. The first call with host or
pinned states also allocates two swap slots of that size on the GPU, outside
`max_memory_bytes`.

- **Candidates.** `max_candidates` and `max_cands_per_dm` apply to each beam
  separately, so one beam full of RFI cannot use up another's quota. Each
  beam's result is in `state.result`.
- **Checkpoints.** `state.save()` returns bytes; `load_beam_state()` restores
  them on an engine with the same configuration and rejects damaged data.
- **Synchronisation.** With `DEVICE` states and device arrays,
  `execute_batch()` of a plain transform is asynchronous on your stream. Every
  other batch has finished when the call returns. Before using a `DEVICE`
  state on another stream, synchronise the first one.
- **CPU.** `execute_batch()` runs beams one after another, each on `nthreads`
  threads. `nbeams > 1` is faster when you don't need separate states.
- **Don't mix.** After the first `BeamState` call, call `reset_history()`
  before using the engine without a state.
- **Kill masks.** On `FDMTBoxcar`, every new per-call mask adds host noise
  tables of `rows × widths × 8` bytes per state (16 for packed input), outside
  `max_memory_bytes`.

### Python (`BeamState`)

```python
import numpy as np
from dmtlib import BeamStorage, BoxcarConfig, FDMTBoxcar, FDMTPlan

plan = FDMTPlan(1280.0, 1530.0, nchans=1024, nsamps=4096, tsamp=1.31072e-4, dt_max=2048)
cfg = BoxcarConfig(max_boxcar=256, wtsp=1.5, detect_thresh=6.5,
                   input_nbits=4, input_mean=7.0, noise_sigma=2.0)

engine = FDMTBoxcar(plan, cfg, nbeams=1, backend="cuda", max_memory_bytes=6 << 30)
states = engine.create_beam_states(1000, storage=BeamStorage.PINNED_HOST)

# Process beams in slabs (e.g. 64 beams at a time).
slab = np.zeros((64, 1024, 2048), dtype=np.uint8)
engine.execute_batch(slab, states[:64])
beam0_candidates = states[0].result.candidates

# Checkpoint and restore an individual beam's state:
blob = states[0].save()
restored = engine.load_beam_state(blob, storage=BeamStorage.PINNED_HOST)
```

### C++ (`BeamState`)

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

For manual checkpointing of inline `nbeams >= 1` engines, see `save_history` /
`load_history` in [streaming and history](streaming_and_history.md).

## Measured scaling

`FDMTBoxcar` on one GPU, `meerkat_lband` (4096 channels, 32 768-sample blocks,
4-bit input, 9158 DM trials, width step `wtsp = 1.5`, 10 GiB budget), on the
[benchmark machine](../benchmarks.md): how many beams one engine keeps up with in
real time, and the peak device memory.

```{image} ../../bench/results/studies/plots/light/multibeam.png
:class: only-light
:alt: Beams searched in real time and peak device memory against number of beams, for one batch, device beam states and host beam states, full band and subband depth 3
```
```{image} ../../bench/results/studies/plots/dark/multibeam.png
:class: only-dark
:alt: Beams searched in real time and peak device memory against number of beams, for one batch, device beam states and host beam states, full band and subband depth 3
```

"One batch" is an engine with `nbeams` beams, run up to 32. `DEVICE` states stop
where 47 GiB of free device memory are full (128 beams, or 64 at subband depth
3), and `PINNED_HOST` states at depth 3 at the study's limit of 72 GiB of host
memory (128 beams).

- **GPU memory.** With `PINNED_HOST` it stays below 4 GiB for the full band,
  from 8 to 128 beams (states moved in slabs of 8). `DEVICE` states need 60 GiB
  for 128 beams.
- **Speed.** Copying states in and out costs about 10% against `DEVICE`. At 32
  beams `PINNED_HOST` is 1.4–1.6× faster than one batch, whose larger history
  leaves room only for short chunks.
- **CPU.** Eight threads search about 73 beams in real time over the full band
  and 44 at subband depth 3, with `nbeams = 8`; that is 1.1–1.2× faster per beam
  than one beam at a time.
