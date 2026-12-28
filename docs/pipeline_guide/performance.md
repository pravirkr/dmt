# Performance tuning

The FDMT rarely needs tuning. Its performance arguments default to settings
that are fast on the measured geometries, and they do not change the result by a
single bit (the automatic [GPU direct levels](#direct-levels-cuda-many-delays-per-channel)
are the one exception).

:::{admonition} In short
:class: dmt-summary

- **Leave `fuse_levels`, `int_tree` and `chunk_nsamps` automatic** unless a
  sweep on your own hardware finds better values.
- **Pass low-bit data packed.** The narrow integer tree is where the gain is; at
  16 bits it is not.
- **CPU:** on AMD EPYC, place one thread per CCD, and run one engine per socket.
- **GPU:** pass device arrays where host copies matter.
- **Memory:** size a plan with `estimate_memory()` before you build it.
:::

## Settings

| Argument | Default | What it does | When to set it |
| :--- | :--- | :--- | :--- |
| `fuse_levels` | automatic (`None`; C++ `kFDMTAutoFuse`) | computes the first tree levels on-chip in `execute()` | a sweep on your hardware finds a better depth |
| `int_tree` | `True` | stores tree levels of packed input as `uint8`/`uint16` where exact | `False` to view packed levels in the stepper |
| `chunk_nsamps` | automatic (`None`; C++ `0`) | valid mode: sizes the tree state by a chunk, not the block | shorter to save memory; `nsamps` for the stepper |
| `nthreads` | your choice | CPU threads; GPU backends ignore it | up to where the memory bus saturates |
| `nsamps` | your choice | block length; valid-mode results do not depend on it | for latency: the cost per sample stays the same |

`fuse_levels=0, int_tree=False` gives the original level-by-level float path, to
compare against or to benchmark.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
fdmt = FDMT(704.0, 1216.0, 4096, 16384, 8.192e-5, 2048, nthreads=8)
fdmt.fuse_levels          # depth chosen for this plan
fdmt.chunk_nsamps         # chunk length chosen for this plan
print(fdmt.memory_usage)  # bytes the engine holds

# explicit depth (advanced)
fdmt = FDMT(704.0, 1216.0, 4096, 16384, 8.192e-5, 2048,
            fuse_levels=4, int_tree=True)
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
// ..., exec, nbeams, fuse_levels = kFDMTAutoFuse, int_tree = true,
//      chunk_nsamps = 0 (automatic)
dmt::algorithms::FDMT fdmt(704.0F, 1216.0F, 4096, 16384, 8.192e-5F, 2048,
                           0, 1, true, "valid", dmt::Exec::cpu(8), 1,
                           dmt::algorithms::kFDMTAutoFuse, true, 0);
```
:::
::::

## Where the time goes

Every FDMT tree level is one pass of the same loop over rows of the state:

$$\text{out}[t] = \text{tail}[t] + \text{head}[t - d]$$

That is two loads and one store for one addition, so the transform is
memory-bandwidth bound: an unfused level streams its arrays like a bare
`c[i] = a[i] + b[i]` loop. The early levels dominate, because they have the most
rows, and the only way to go faster is to move fewer bytes:

- **Level fusion** keeps the early levels on-chip.
- **The integer tree** stores them in fewer bytes.

:::{dropdown} FDMT against brute force
:icon: info

The brute-force engines reuse every input sample across DM trials in cache, so
they are compute-bound. The FDMT moves 12 bytes per addition, or 16 with the
write-allocate read, through DRAM at a bandwidth that a handful of threads
saturate. It wins by needing far fewer additions.

- **FDMT cost** follows the delay range: about $\log_2 N_\text{chan}$ levels of
  $\Delta t_\text{max}$ rows.
- **Brute-force cost** is $N_\text{DM}\,N_\text{chan}$.
- **The advantage** therefore grows with the number of channels. It shrinks on
  sparse DM grids (trials many samples apart, as the Levin grid places them once
  smearing dominates).

Brute force needs 5.2× as many operations on `cryopaf_low` (512 channels), 27× on
`cryopaf_lband` (1152), 37× on `parkes_uwl` (6656), 106× on `meerkat_lband` (4096)
and 289× on `dsa_full` (10 752). These ratios come from the plans
(`FDMTPlan.total_operations` against `nchans × ndm`), not from timings; see the
[operation count](../benchmarks.md#operation-count).
:::

## Level fusion (`fuse_levels`)

```{image} ../diagrams/light/tree_levels.svg
:class: only-light dmt-diagram
:alt: Which levels of a 512-channel tree reach memory: all of them level by level; only level 3 and up with fusion depth 3; only levels 3, 4 and the trials with GPU direct levels
```
```{image} ../diagrams/dark/tree_levels.svg
:class: only-dark dmt-diagram
:alt: Which levels of a 512-channel tree reach memory: all of them level by level; only level 3 and up with fusion depth 3; only levels 3, 4 and the trials with GPU direct levels
```

The diagram uses depth 3 as an example. Level-$F$ sub-band $g$ depends only on
the $2^F$ input channels below it, so `execute()` merges one such channel group
at a time on-chip and writes only level $F$ to memory.

```{image} ../../bench/results/studies/plots/light/fusion_depth.png
:class: only-light
:alt: Time per block against fusion depth on 8 CPU threads and on the GPU, for several block lengths, with the automatic depth marked
```
```{image} ../../bench/results/studies/plots/dark/fusion_depth.png
:class: only-dark
:alt: Time per block against fusion depth on 8 CPU threads and on the GPU, for several block lengths, with the automatic depth marked
```

Time per block at every fixed depth, with the automatic one ringed (4096 channels,
`dt_max=2048`, valid mode). The automatic depth is 1.7–2.1× faster than no fusion
on 8 CPU threads. On the GPU it is 1.4× faster on float input and 1.1× on 1-bit
input, where the integer tree has already made the early levels small.

The automatic depth is the deepest $F$ that fits these limits:

| Backend and mode | One unit of work | Limit |
| :--- | :--- | :--- |
| CPU, `"valid"` (default) | a channel group, walked in time tiles of 512 samples | mean working set over 256 samples ≤ 1.75 MiB per group; at least two groups per thread |
| CPU, `"full"`, `"roll"` | a channel group over the whole block | two scratch buffers ≤ $\max(36\,\text{MiB} / n_\text{threads},\ 8\,\text{MiB})$ per thread |
| CUDA | a channel group × a time tile, in one thread block | tile of at least 128 samples in 24 KiB of shared memory; level-0 halo at most half a tile |

- **Read the depth used** with `fdmt.fuse_levels` (C++ `get_fuse_levels()`);
  `summary()` also reports the tile.
- **An explicit depth** is clamped to the plan's merge levels and, on CUDA,
  reduced until it fits shared memory.
- **The CPU limits are sized for x86 servers** (Xeon/EPYC, an L3 of ~32–36 MiB per
  socket, 1–8 threads per pipeline instance), with no hardware detection. On other
  hardware, sweep the depth with `BM_fdmt_fused` (see
  [Reproducing](#reproducing-the-numbers)).
- **The stepper** (`reset()` / `advance()`) never fuses, so every level stays
  inspectable.

:::{dropdown} How the CPU walks a block
:icon: info

**Full and roll modes.** Each thread works on one group in a cache-resident
scratch buffer holding full rows. The scratch size follows from the plan (rows per
channel group × `nsamps`), so the rule uses only the plan and the thread count. On
8 threads with 4096 channels and `dt_max=2048`, this gives depths 6 / 4 / 2 at
4K / 16K / 64K samples.

**Valid mode.** At high DM the fused groups no longer fit in cache. The
`cryopaf_low` preset (512 channels at 512 µs, DM 0–3000) has 46–65 rows per input
channel at levels 0 to 4, and a whole-chunk level of one 16-channel group is about
16 MiB. Each group is therefore walked through the chunk in time tiles:

- Each thread holds one tile of the group's fused levels in two scratch buffers.
- A merge whose delay exceeds the tile takes its head samples from its
  tree-history ring, which the previous tile of the same group has just written.
- The group's rings therefore stay cache-resident while the thread walks the
  chunk, and only level $F$ goes to main memory, written with streaming stores.
- Valid mode is independent of the block length, so the output is bit-identical
  to the unfused path.

The working set in the limit counts the two scratch tiles and the rings, in float.
:::

:::{dropdown} GPU tiles, and why depth 4 is slower
:icon: info

Each fused level is computed over the tile plus a small left halo, the sum of the
group's merge delays at the fused levels, which neighbouring tiles recompute.
Smaller tiles within the fixed 24 KiB budget are preferred over larger ones: the
fused kernel is bound by load latency and instruction issue, not by the halo it
recomputes.

At depth 4 the tile shrinks to 160 samples. 1-bit input becomes 29% slower than at
depth 3, and float 19–21%. Depth 3 is the best for both.
:::

:::{dropdown} How close the automatic CPU depth comes
:icon: info

At 8 threads the automatic depth (8) is within 2% of the best fixed depth at
16K and 64K samples, and within 4% of the best one (depth 7) at 4096. The
automatic runs build the same engine as an explicit depth 8 (same depth
and time tile). Each point is one measurement after 0.2 s of warm-up, so
differences of a few per cent are within the run-to-run scatter.
:::

:::{dropdown} Why not depth-first?
:icon: info

The standard FDMT walks the tree breadth-first, level by level across the
whole band. That is regular and parallel, but every level writes hundreds of
megabytes to DRAM and reads them back. Computing each DM trial by recursing
down to its leaf channels looks cache-friendly, but the FDMT is a DAG with
overlapping sub-band delay paths: pure recursion either repeats work
exponentially or needs memoization tables that break vectorization and do not
map to GPUs. Near the top of the tree the sub-bands span thousands of channels
and exceed the cache anyway.

Level fusion splits the difference. The first $F$ levels form disjoint binary
sub-trees of $2^F$ channels (for example 8 or 16), each merged depth-first
on-chip, so levels $0 \dots F-1$ never touch DRAM. These early levels have
the most rows, so they carry much of the transform's memory traffic. Above
level $F$ the engine returns
to breadth-first merges in memory. Both parts are flat loops, with no
recursion, dynamic allocation or redundant computation, so they vectorize
and map onto GPU thread blocks.
:::

### Direct levels (CUDA, many delays per channel)

When a band has many delays per channel, as on the `cryopaf_low` presets, the GPU
skips part of the tree (right column of the diagram). It does so by itself, in
valid mode, for float and packed input.

- **Exact** for integer-valued input, and for packed input while its sums stay
  below $2^{24}$ units.
- **Other input agrees within rounding** (a few 10⁻⁷ relative), so the last bits
  can differ from `fuse_levels=0` or between chunk lengths. In a search, that can
  still split or join an excursion, and a saturated candidate buffer does not
  promise the same survivor order.
- **To keep the tree,** pass an explicit fusion depth.

:::{dropdown} How direct levels work
:icon: info

On `cryopaf_low` (512 channels with a 32.7k-sample sweep) the lower levels hold
~3×10⁴ rows each, the tile fusion cannot get past depth 0–1, and each merge streams
two whole levels through L2 and DRAM. The ends of the tree are computed directly
instead:

- **Levels 0–3 from running sums.** A level-3 row is the sum of its 8 leaf
  boxes (channel, box length, accumulated head delay). Per chunk, one kernel
  writes every channel's running sum over the chunk and the samples before it,
  and the next stages a subband's sums in shared memory and adds two reads per
  leaf. Levels 0–2 are never materialised.
- **Trials from level 4.** Each trial is the sum of its level-4 rows at their
  accumulated delays. Every level-4 row keeps a ring of its last samples (as
  many as the largest delay any trial applies to it), read for the samples
  before the chunk. Levels 5 to the root are skipped. This needs the root to
  be the only level read, so a subband search (plan `subband_depth`) keeps
  the tree above level 3, and fusion stops below the lowest level holding
  staggered subbands.
- **History.** `save_history()` (or a stepper block) rebuilds the skipped levels'
  histories from the running-sum window and the rings, in the CPU engine's format.
  After `load_history()` the tree runs until the window and the rings have
  refilled.

Fractional-delay `FDMTFFT` has a separate guard and segmentation error.
:::

### Ultra-wide plans

When the tree does not fit the memory budget, as on `parkes_uwl`, both backends
switch to [skewed windows](skewed_window_fdmt.md), and `save_history()` saves
their compact rings directly. On the CPU they run with automatic fusion on 8-bit
to float32 input, and a packed `FDMTBoxcar` may take them even when the tree fits.

:::{dropdown} Memory and speed on `parkes_uwl`
:icon: info

Boxcar suite, with the default 10 GiB engine budget:

- **GPU, full band** (transform and boxcars): 4.6–5.3 GiB allocated, 4.2–4.9 GiB
  peak device memory, 3.6–3.9× faster than real time.
- **GPU, subband depth 4,** 8-bit input: chunk 2048, 9.51 GiB allocated, 8.88 GiB
  peak.
- **CPU, subband depth 4,** 8-bit input: chunk 4096, 9.57 GiB allocated.
- **CPU, subband depth 4,** float32 input: chunk 256, 10.78 GiB allocated,
  11.05 GiB peak RSS.

The CPU figures include the input block (0.20 GiB at 8 bits, 0.81 GiB in float32),
which is outside the budget. The time per block of every preset is on the
[Benchmarks](../benchmarks.md) page.
:::

## Packed low-bit input and the integer tree (`int_tree`)

Both backends take 1-, 2-, 4-, 8- and 16-bit samples packed, without ever making a
float copy of the waterfall. From host memory, the GPU copies only the packed bytes
over PCIe.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
import numpy as np
from dmtlib import FDMT

nchans, nsamps, nbits = 4096, 16384, 2
fdmt = FDMT(704.0, 1216.0, nchans, nsamps, 8.192e-5, 2048, nthreads=8)

# (nchans, nsamps * nbits / 8) uint8, sample 0 in the low bits of byte 0
packed = np.random.randint(0, 256, size=(nchans, nsamps * nbits // 8),
                           dtype=np.uint8)
dmt = fdmt.execute(packed, nbits=nbits) # float32 (n_dm, n_times)
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
#include "dmt/algorithms/fdmt.hpp"

dmt::algorithms::FDMT fdmt(704.0F, 1216.0F, 4096, 16384, 8.192e-5F, 2048,
                           0, 1, true, "valid", dmt::Exec::cpu(/*nthreads=*/8));
std::vector<float> dmt(fdmt.get_plan().get_dmt_size());
// packed: nchans rows of ceil(nsamps * nbits / 8) bytes
fdmt.execute(std::span<const uint8_t>(packed), /*nbits=*/2, dmt);
```
:::
::::

- **Layout:** `(nbeams, nchans, packed_row_bytes(nsamps, nbits))`, LSB-first within
  each byte below 8 bits (the DDMT convention), each row padded to a whole byte.
- **Output:** float. Without box smearing it is identical to `execute()` on the
  same values converted to float.
- **Box smearing** (the default) rounds the level-0 box means to a few fractional
  bits, so packed and float input differ slightly; see
  {ref}`box means <box-mean>`.

```{image} ../../bench/results/studies/plots/light/input_width.png
:class: only-light
:alt: FDMT speedup over float32 input against input width, with the integer and the float tree, on 8 CPU threads and on the GPU
```
```{image} ../../bench/results/studies/plots/dark/input_width.png
:class: only-dark
:alt: FDMT speedup over float32 input against input width, with the integer and the float tree, on 8 CPU threads and on the GPU
```

Speedup over float input at the automatic fusion depth. Up to 8 bits, the default
is 1.3–1.9× faster on 8 CPU threads and 1.0–1.2× on the GPU. **The gain comes from
the narrow tree state:** without the integer tree, packed input is at most 1.1×
faster. At 16 bits nearly every level stays float and the per-channel unpack becomes
a net cost (about 18% on the GPU), so pass 16-bit data as float if you already have
it in that form.

:::{dropdown} How the integer tree stays exact
:icon: info

Every tree level whose exact value bound fits is stored as `uint8` or `uint16`
instead of float, which halves or quarters its memory traffic. The bounds are
propagated exactly through the plan from level 0.

With box smearing, a level-0 row holds a rounded box mean on the plan's common scale
$2^{-F}$ ($F$ = `plan.box_mean_bits`, C++ `get_box_mean_bits()`): at most about
$\text{maxval} \cdot 2^F \sim 4\sqrt{L_{\max}}\,\text{maxval}$ in those
units, so the integer levels stay narrow even at high DM.

The bounds stay far below $2^{24}$, and the integer-to-float conversion is an exact
power-of-two scaling, so the result is bit-identical to the float tree on the same
packed input (`int_tree=False`).
:::

:::{dropdown} Fusion and the integer tree together
:icon: info

Against the original level-by-level float path (`fuse_levels=0`,
`int_tree=False`), the default configuration with 1-bit input is 3.5× faster on
8 EPYC threads (35.0 → 10.1 ms) and 1.6× on the GPU (2.90 → 1.80 ms).
:::

:::{dropdown} Streaming stores on the integer levels
:icon: info

Every CPU tree level that goes to main memory, integer or float, is written
with non-temporal (streaming) stores. Besides saving the read-for-ownership
of each output line, this matters for thread scaling: with ordinary stores
a level stays dirty in the caches of the cores that wrote it, and the next
level's threads, which read other rows, fetch those lines from other cores.
On a multi-die CPU (such as multi-CCD AMD EPYC processors) that cross-die
traffic would dominate. The streaming stores change no result bit.
:::

## Threads and placement

- **AMD EPYC:** place one thread per CCD, so that each gets its own 32 MiB L3 cache:

  ```bash
  export OMP_PLACES='{0}:8:8'
  ```

  The `cryopaf_low` FDMT (DM 0–3000, 8 threads) then takes 275 ms, against 625 ms on
  the eight cores of one CCD.
- **Several sockets:** run one engine per socket, or split the beams across sockets.
  The big buffers are first-touched in parallel with huge pages requested.
- **GPU:** compute runs on the device and the host-side work (staging host-memory
  calls) on one thread.
- **Several beams or streams:** use `nbeams > 1`, or a `BeamState` per stream; see
  [multi-beam batching](multibeam.md).

## Memory

- **Construct once,** then call `execute()` block after block. The constructor
  allocates the tree state (two levels of one chunk), the streaming history and the
  per-thread fusion/unpack scratch (on CUDA: device state, history, the plan and the
  fused-kernel tables). On the CPU, `execute()` then allocates nothing (a test
  enforces this).
- **Host arrays on a GPU** are staged in device buffers, allocated on the first host
  call and reused afterwards.
- **Reuse the output.** In Python, pass `out=` to `execute()`; otherwise every call
  allocates and page-faults a new array. The engine never uses it as scratch.
- **See what an engine holds** with `fdmt.memory_usage` (C++ `get_memory_usage()`):
  bytes per category, and the output buffer each call needs
  (`nbeams * plan.dmt_size` floats). `fdmt.summary()` prints the same with the plan.

### Estimating memory before construction

Every engine has a static `estimate_memory(...)` that returns exactly what an
instance would hold, without allocating it. The budget rules are in
{ref}`memory budget <memory-budget>`.

```python
plan = dmtlib.DDMTPlan(1200.0, 1600.0, 4096, 64e-6, 1000.0, 0.5)
est = dmtlib.DDMTFFT.estimate_memory(plan, 65536, backend="cuda")
print(est.usage.total + est.host_staging)  # bytes on the device
```

| Engine | Arguments | Reported apart from the total |
| :--- | :--- | :--- |
| `FDMT`, `FDMTBoxcar`, `FDMTFFTBoxcar` | the constructor's | `FDMT` on a GPU: `host_staging`, `host_pinned` |
| `FDMTFFT` | the constructor's | as `FDMT`, plus `device_staging` |
| `CohFDMT` | configuration and backend | `pinned`, `host_pinned`, `host_staging` |
| `DDMT`, `SDMT` | plan, call length `nsamps`, `gulp_size` | `host_staging`, `host_pinned`; time-major and packed calls |
| `DDMTFFT` | plan, call length `nsamps` | as `DDMT` |

- **`estimate_minimum_memory(...)`** (no budget) returns the estimate at the smallest
  `max_memory_bytes` that builds, in a few estimates' time. Every larger budget
  builds too: when the faster path is over it, the engine takes the smaller one.
- **`FDMTBoxcar`:** that minimum is the boxcar's buffers (mostly the carry, rows ×
  `max_boxcar`) plus the FDMT's smallest path at its shortest chunk, so `max_boxcar`
  is the main lever.
- **What was chosen:** `selected_path`, `direct_levels`, `chunk_nsamps`,
  `fuse_levels` and the `Path:` line of `summary()`.

:::{dropdown} What each estimate field means
:icon: info

- **Match.** The instance's `memory_usage` equals the estimate's `usage` (`CohFDMT`
  returns the usage itself).
- **Errors.** An estimate raises what the constructor would raise, including
  `MemoryBudgetError`; pass a larger budget or `0` for the full estimate. One byte
  below the minimum also raises it.
- **cuFFT.** On a GPU the estimate makes the cuFFT plans, but not their work areas,
  to know their exact size.
- **`host_staging`:** what the first host-memory call adds on the device.
- **`host_pinned`:** the pinned host staging that call adds when the output reaches
  the staging threshold (in `memory_usage.pinned` once allocated, not in `total()`).
- **`device_staging`:** the float block that a device-memory `execute_time_major()`
  on packed input adds to `FDMTFFT`.
- **`DDMTFFT`, `DDMT`, `SDMT`** take the call length because some buffers are made by
  the first calls that need them; the FDMT engines allocate everything at
  construction. `DDMTFFT` counts a stream from a cold start, whose first calls use a
  few extra transform lengths.
:::

(chunked-execution)=
### Chunked execution (`chunk_nsamps`)

In `mode="valid"`, each block runs in chunks, so the tree state is two levels of
rows × chunk instead of rows × `nsamps`. At high DM the plan has up to ~10⁵ level-0
rows, and the state of a whole block would be tens of GiB. When the output is
bit-identical for any chunk, and an example of the memory saved, are in
[blocks and chunks](streaming_and_history.md#blocks-and-chunks).

| `chunk_nsamps` | Chunk used |
| :--- | :--- |
| automatic, CPU | longest power of two ≥ 2048 whose two state halves (for the beams run at once) fit 2 GiB |
| automatic, GPU | longest power of two ≥ 512 whose state halves fit 96 MiB, so each merge reads the level below from cache; if even 512 does not fit, the 2 GiB rule |
| a value | rounded up to a multiple of 64 |

- **All are capped at `nsamps`,** which means whole blocks. Read the value used with
  `fdmt.chunk_nsamps` (C++ `get_chunk_nsamps()`).
- **A shorter chunk** saves memory and costs a little extra history traffic per chunk.
- **Whole blocks only:** modes `"full"` and `"roll"` (a shorter chunk raises
  `ValueError`), and the stepper, which needs `chunk_nsamps=nsamps` (see
  {ref}`stepper rules <stepper-rules>`).

On `cryopaf_low` (DM 0–3000, 32 768-sample blocks, 8 CPU threads) the whole engine
takes 8.38 GiB with whole blocks (8.11 GiB of it tree state) and 1.29 GiB (1.01 GiB)
with the automatic 4096-sample chunk.

## Reproducing the numbers

Build with benchmarks (`-DDMT_BUILD_BENCHMARKS=ON`, Release), then run from
the repository root:

```bash
# CPU fusion sweep, packed input (CPU, CUDA), thread placement
python bench/scripts/run_studies.py \
    --only cpu_fused,cpu_packed,gpu_packed,cpu_place_888,cpu_place_88
```

- **Setup:** 8 CPU threads, one per core complex of an AMD EPYC 9654, and
  device-resident data on an NVIDIA RTX 6000 Ada, each study at the geometry stated
  with it. GPU: median of 3 after warm-up. CPU: one measurement after 0.2 s of
  warm-up.
- **Output:** `run_studies.py` writes one JSON per study to
  `bench/results/studies/<machine>/`, and `plot_studies.py` draws the figures of this
  page from them.
- **Benchmark presets:** the cross-algorithm numbers on the
  [Benchmarks](../benchmarks.md) page come from the separate published suite
  (`dmt_bench_suite`, not these `dmt_bench` microbenchmarks); see
  [the benchmark configurations](https://github.com/pravirkr/dmt/blob/main/bench/README.md).
