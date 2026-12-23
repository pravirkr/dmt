# Multi-beam batching

All seven intensity engines (`FDMT`, `FDMTBoxcar`, `DDMT`, `SDMT`, `FDMTFFT`,
`FDMTFFTBoxcar`, `DDMTFFT`) support multi-beam execution in two ways:

1. **Inline batching (`nbeams > 1`)** — pass `nbeams` to the constructor when
   all beams fit comfortably in host RAM or VRAM together.
2. **Swappable `BeamState` (`nbeams == 1`)** — keep one shared single-beam
   engine and swap compact per-beam state in and out for hundreds or thousands
   of beams within a fixed VRAM budget (for example, `< 6 GiB`).

## Inline batching (`nbeams > 1`)

Set `nbeams` in the constructor and one engine processes every beam in each
call, on the CPU and the GPU.

- **One plan and `O(1)` workspace.** Plan tables and GPU transform/staging
  buffers are shared across beams; only per-beam streaming history scales with
  `nbeams` (CPU transient state scales only up to `min(nbeams, nthreads)`).
- **GPU.** Beams share the engine's budgeted transform buffers (including
  `windowed_top` on `FDMT`/`FDMTBoxcar` and 1-beam host staging), avoiding
  `O(nbeams)` VRAM growth.
- **CPU.** When `nbeams > 1`, beams run in parallel across `nthreads` threads
  (with inner parallelism used when `nthreads > nbeams`).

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

## Scaling to hundreds or thousands of beams (`BeamState`)

When streaming many beams (for example, 36–1,000+ phased-array or tied-array
beams on a 6–10 GiB GPU), construct a single-beam engine (`nbeams=1`) and hold
each beam's streaming history in an external `BeamState`.

- **Storage tiers (`BeamStorage`):**
  - `DEVICE` — beam state lives in GPU VRAM (default on GPU; caller-owned and
    outside `max_memory_bytes`, so `create_beam_states(1000)` without
    `storage=BeamStorage.PINNED_HOST` allocates `1000 × beam_state_bytes` of
    VRAM). Fastest when all states fit in VRAM.
  - `PINNED_HOST` — beam state lives in page-locked host RAM and swaps through
    two lazily allocated GPU slots (`estimate_memory().beam_swap_slots_bytes`,
    outside `max_memory_bytes`) on an async copy stream overlapped with
    compute. Keeps GPU VRAM `O(1)` in beam count across hundreds or thousands
    of beams.
  - `HOST` — pageable host RAM (default on CPU; staged through pinned bounce
    slots on GPU).
- **Synchronization and CPU execution:** On GPU, an all-`DEVICE` non-boxcar
  `execute_batch` runs asynchronously on the supplied stream; any batch with
  `PINNED_HOST` / `HOST` states (or any `FDMTBoxcar` / `FDMTFFTBoxcar`
  `BeamState` call) synchronizes before returning. On CPU, `execute_batch`
  processes states sequentially using the engine's `nthreads` (use inline
  `nbeams > 1` for coarse beam-parallel CPU execution when per-beam isolation
  is not required). A `DEVICE` state carries no ordering of its own: before
  another engine uses it on a different stream, synchronize the first stream.
- **Per-beam candidate caps and checkpoints:** Because the shared engine runs
  with `nbeams=1`, `FDMTBoxcar` and `FDMTFFTBoxcar` automatically enforce
  `max_candidates` and `max_cands_per_dm` independently per beam, attaching
  each beam's owned `BoxcarResult` to `state.result`. Binary checkpoints from
  `state.save()` require the same checkpoint format version and matching
  engine configuration (`layout_id`), and carry a checksum:
  `load_beam_state()` rejects a damaged checkpoint.
- **Mode discipline:** External `BeamState` requires an `nbeams == 1` engine
  and cannot be mixed with implicit-state calls on the same engine instance
  after the first `BeamState` call (call `reset_history()` to switch modes).
  Check `engine.beam_state_bytes`, `state.payload_bytes`, or
  `estimate_memory().beam_state_bytes` to size your pool before allocation.
  When `FDMTBoxcar` uses per-call kill masks with `BeamState`, each distinct
  mask caches host noise tables of `rows * widths * 8` bytes (`16` bytes for
  packed inputs) per state outside `max_memory_bytes`.

### Python (`BeamState`)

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

Measured with `FDMTBoxcar` on `meerkat_lband` (4096 channels, 32768 samples,
DM 0–3000, 9158 trials, 4-bit packed input, `wtsp = 1.5`, 10 GiB engine
budget; NVIDIA RTX 6000 Ada and AMD EPYC 9654 with 8 threads, one per CCD;
studies `gpu_multibeam_meerkat` and `cpu_multibeam_meerkat` in
`bench/results/studies/rtx6000ada-epyc9654/summary.md`):

| mode (`meerkat_lband`, 4-bit) | `nbeams` | ms / beam | eff. RT beams | beam state | peak VRAM / RSS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPU `inline`, `sb:0` | 8 | 40.2 | 500× | inline | 6.03 GiB VRAM |
| GPU `inline`, `sb:0` | 32 | 62.3 | 322× | inline | 6.84 GiB VRAM |
| GPU `DEVICE`, `sb:0` | 64 | 41.2 | 487× | 443 MiB | 30.67 GiB VRAM |
| GPU `PINNED_HOST`, `sb:0` (8-beam slabs) | 128 | 45.3 | 443× | 443 MiB | 3.90 GiB VRAM |
| GPU `DEVICE`, `sb:3` | 32 | 89.8 | 224× | 864 MiB | 29.27 GiB VRAM |
| GPU `PINNED_HOST`, `sb:3` (8-beam slabs) | 64 | 99.1 | 203× | 864 MiB | 4.06 GiB VRAM |
| CPU8 `inline`, `sb:0` / `sb:3` | 8 | 274.1 / 462.8 | 73.2× / 43.4× | inline | 6.26 / 10.47 GiB RSS |
| CPU8 `HOST`, `sb:0` / `sb:3` | 32 | 383.1 / 665.4 | 52.4× / 30.2× | 604 / 898 MiB | 21.63 / 31.17 GiB RSS |

- **Flat `O(1)` GPU VRAM with `PINNED_HOST`:** across 8–128 beams at `sb:0`,
  `PINNED_HOST` holds GPU peak VRAM at **3.80–3.90 GiB** (`3.97–4.06 GiB`
  across 8–64 beams at `sb:3`) while `DEVICE` scales linearly and exceeds
  48 GiB VRAM at 128 beams (`sb:0`, 60.4 GiB) and 64 beams (`sb:3`, 58.3 GiB).
- **~10% swap overhead, faster than budget-shrunk `inline`:** with 8-beam
  slabs, async DMA overlap keeps `PINNED_HOST` within 10% of `DEVICE`
  (`443×` vs `487×` at `sb:0`; `203×` vs `224×` at `sb:3`) and 1.38–1.60×
  faster than `inline` at 32 beams (where the 10 GiB inline budget forces
  shorter chunks).
- **CPU coarse beam parallelism:** inline `nbeams = 8` beats single-beam
  execution by 1.11× at `sb:0` (`73.2×` vs `65.9×`) and 1.20× at `sb:3`
  (`43.4×` vs `36.1×`); use `HOST` states when per-beam isolation,
  checkpointing, or footprints beyond the inline budget are needed.
