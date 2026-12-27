# Performance tuning

The tuning measurements below come from the developer studies
(`bench/scripts/run_studies.py`, results in `bench/results/studies/`), each
at the fixed geometry stated with it (GPU: median of 3 after warm-up; CPU:
one measurement after 0.2 s of warm-up), 8 CPU
threads one per core complex of an AMD EPYC 9654, device-resident data on
an NVIDIA RTX 6000 Ada. The cross-algorithm numbers for the benchmark
presets are on the [Benchmarks](../benchmarks.md) page; see also
[the benchmark configurations](https://github.com/pravirkr/dmt/blob/main/bench/README.md).

The FDMT engine (`FDMT`, on the CPU and CUDA backends) rarely needs tuning.
Its two *performance parameters*, the constructor arguments `fuse_levels`
and `int_tree`, default to settings that are fast on the measured
geometries (the exceptions are noted below), and
neither changes the result by a single bit (the automatic GPU direct levels,
described below, are the one exception). The *memory parameter*
`chunk_nsamps` bounds the tree state of large plans, also without
changing the result. You will rarely need to set any of them. This page
explains what they do, what you control yourself (input format, threads,
block size) and how memory is allocated.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
fdmt = FDMT(704.0, 1216.0, 4096, 16384, 8.192e-5, 2048, nthreads=8)
fdmt.fuse_levels       # depth chosen for this plan (fuse_levels=None default)
fdmt = FDMT(704.0, 1216.0, 4096, 16384, 8.192e-5, 2048,
               fuse_levels=4, int_tree=True)  # explicit depth (advanced)
fdmt.chunk_nsamps         # chunk length chosen for this plan (chunk_nsamps=None)
print(fdmt.memory_usage)  # bytes the engine holds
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

That is two loads and one store per output sample, for one addition. There is
no arithmetic to optimize: the transform is memory-bandwidth bound, and
an unfused merge level streams its three arrays like a bare
`c[i] = a[i] + b[i]` loop.

Two consequences follow:

- The early levels dominate, because they have the most rows.
- The only way to go faster is to move fewer bytes. The two defaults below
  do that: one keeps the early levels on-chip (level fusion); the
  other stores them in fewer bytes (the integer tree).

## Level fusion (`fuse_levels`)

Level-$F$ sub-band $g$ depends only on the $2^F$ input channels below it. With
fusion, `execute()` processes one such channel group at a time. It builds the
group's level-0 rows and merges them up to level $F$ on-chip, then writes only
level $F$ to memory. The intermediate levels never make the round trip to
DRAM.

- **CPU:** each thread works on one group in a cache-resident scratch buffer
  holding full rows. The automatic depth (the default) is the deepest $F$
  whose two scratch buffers fit in $\max(36\,\text{MiB} / n_\text{threads},
  8\,\text{MiB})$ per thread (modes `"full"` and `"roll"`; valid mode uses
  time tiles, below). The scratch size follows from the plan
  (rows per channel group × `nsamps`), so the rule uses only the plan and
  the thread count, with no hardware detection. On 8 threads with 4096
  channels and `dt_max=2048`, this gives depths 6 / 4 / 2 at 4K / 16K / 64K
  samples.
- **CUDA:** one thread block handles a (channel group, time tile) pair in
  shared memory. Each fused level is computed over the tile plus a small
  left halo, the sum of the group's merge delays at the fused levels, which
  neighbouring tiles recompute. The automatic depth is the deepest $F$ whose
  tile of at least 128 samples fits a fixed 24 KiB per-block shared-memory
  budget, with a level-0 halo of at most half a tile.

### Direct levels (CUDA, many delays per channel)

With many delays per channel (`cryopaf_low`: 512 channels and a sweep of
32.6k samples) the lower levels have tens of thousands of rows each, and fusion
cannot get past depth 1. In valid mode the GPU then skips part of the tree:

- **Levels 0–3.** Each level-3 row is summed directly from running sums of its
  8 input channels.
- **Levels 5 to the root.** Each trial is summed directly from level-4 rows,
  which keep a short ring of past samples. A subband search needs the levels
  in between, so it keeps the tree there.
- **Very wide plans** whose tree history does not fit the budget use
  [skewed windows](skewed_window_fdmt.md).

**Rounding.** Integer-valued input, and packed input while its sums stay below
2²⁴ units, gives the tree's values exactly. Other input agrees to a few 10⁻⁷,
so the output can differ in the last bits between chunk lengths. An explicit
`fuse_levels` keeps the tree.

**History.** `save_history()` rebuilds the skipped levels. After
`load_history()` the engine runs the tree until its rings have refilled.

The time per block of every preset is on the [Benchmarks](../benchmarks.md) page.

Fusion applies to `execute()` only. The stepper (`reset()` / `advance()`)
always runs level by level, so every level stays inspectable. An explicit
depth is clamped to the plan's merge levels (and, on CUDA, reduced until it
fits shared memory). Read the depth actually used with `fdmt.fuse_levels`
(Python) or `get_fuse_levels()` (C++).

### Fusion in practice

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

Time per block at every fixed depth, with the automatic one ringed (4096
channels, `dt_max=2048`, valid mode; studies `cpu_fused` and `gpu_packed`):

```{image} ../../bench/results/studies/plots/light/fusion_depth.png
:class: only-light
:alt: Time per block against fusion depth on 8 CPU threads and on the GPU, for several block lengths, with the automatic depth marked
```
```{image} ../../bench/results/studies/plots/dark/fusion_depth.png
:class: only-dark
:alt: Time per block against fusion depth on 8 CPU threads and on the GPU, for several block lengths, with the automatic depth marked
```

- **CPU.** The automatic depth of 8 is 1.7–2.1× faster than no fusion, and at or
  near the best fixed depth at every block length.
- **GPU.** The automatic depth of 3 is the best for float and 1-bit input, the
  two that were swept: 1.4× faster than no fusion on float, 1.1× on 1-bit.
- **Packed input gains less from fusion**, because the integer tree has already
  made the early levels small. At depth 4 the tile shrinks to 160 samples, which
  slows every input down.

The defaults are sized for x86 server CPUs (Xeon/EPYC): an L3 of ~32–36 MiB
per socket and 1–8 threads per pipeline instance. Pass an explicit
`fuse_levels` if a sweep on your hardware (`BM_fdmt_fused`, see
[Reproducing](#reproducing-the-numbers)) finds a better depth.

**Valid mode: time-tiled fusion.** At high DM the fused groups no longer fit
in cache. The `cryopaf_low` preset (512 channels at 512 µs, DM 0–3000) has
54–65 rows per input channel at levels 0 to 4, and a whole-chunk level of one
16-channel group is about 16 MiB. Mode `"valid"` therefore walks each group
through the chunk in time tiles of 512 samples:

- Each thread holds one tile of the group's fused levels in two scratch
  buffers.
- A merge whose delay exceeds the tile takes its head samples from its
  tree-history ring, which the previous tile of the same group has just
  written.
- The group's rings therefore stay cache-resident while the thread walks the
  chunk, and only level $F$ goes to main memory, written with streaming
  stores.
- On the CPU, valid mode is independent of the block length, so the output is
  bit-identical to the unfused path (automatic GPU direct levels excepted).

The automatic depth is the deepest $F$ whose mean per-group working set over
256 samples is at most 1.75 MiB (two scratch tiles plus the rings, in
float), with at least two groups per thread; tiles are 512 samples.
`summary()` reports the tile.

**Valid mode on ultra-wide plans: skewed windows.** When the tree path does
not fit the memory budget (`max_memory_bytes`, 10 GiB by default; for
example `parkes_uwl`), the CPU engine (`FDMT` and
`FDMTBoxcar`, valid mode, automatic fusion, any subband depth
that leaves the fused levels below it, 8-bit through float32 input)
automatically switches to the [skewed-window engine](skewed_window_fdmt.md).
An `FDMTBoxcar` on packed input tries skewed chunks 4096 and 2048 first even
when the tree fits, whenever that chunk is at least the 4-byte-state tree's
automatic chunk (shorter blocks can favour the fused tree, e.g. `cryopaf_low`
float vs 8-bit; pass `chunk_nsamps` or float input if desired). It replaces the tree history with
per-channel raw input rings and compact
per-row causal rings, evaluates level 4 from per-subband running-sum
stripes, and fuses levels 4–8 inside each 256-channel group before merging
the upper levels. It takes the longest chunk (4096 to 256) whose estimate
fits the budget: for the `parkes_uwl` depth-4 subband search, 4096 on 8-bit
input (9.57 GiB allocated) and 256 on float32 (10.78 GiB allocated,
11.05 GiB peak RSS — both include the 0.81 GiB input block and host tables
outside the 10 GiB engine budget; boxcar suite).

The brute-force engines reuse every input sample across DM trials in cache, so
they are compute-bound. The FDMT, which is memory-bound
([above](#where-the-time-goes)), wins by its advantage in operations, which
depends strongly on the number of channels: at DM 0–3000 it needs 6.9× fewer
operations than brute force with 512 channels (`cryopaf_low`) and 150× fewer
with 4096 (`meerkat_lband`). These ratios come from the plans
(`FDMTPlan.total_operations` against `nchans × ndm`), not from timings; see the
[operation count](../benchmarks.md#operation-count).

The FDMT's cost is set by the delay range in samples, about
$\log_2 N_\text{chan}$ levels of $\Delta t_\text{max}$ rows. The brute-force
cost is $N_\text{DM}\,N_\text{chan}$. Few channels and a sparse grid
(trials many samples apart, as the Levin grid places them once smearing
dominates) shrink the FDMT's advantage.

The big buffers are first-touched in parallel with huge pages requested.
For the best throughput, run one engine per socket, or split the beams
across sockets, and on AMD EPYC CPUs place one thread per CCD
(`OMP_PLACES='{0}:8:8'`) so each thread gets its own 32 MiB L3 cache: the
`cryopaf_low` reference-point FDMT (DM 0–3000, 8 threads) takes 310 ms with
one thread per CCD against 743 ms on the eight cores of one CCD (studies
`cpu_place_888` and `cpu_place_88`).

Smaller tiles within the fixed 24 KiB shared-memory budget are preferred over
larger tiles: the fused kernel is bound by load latency and instruction issue,
not by the halo it recomputes.

## Packed low-bit input and the integer tree (`int_tree`)

Digitisers typically deliver 1-, 2-, 4-, 8- or 16-bit samples. Both engines
accept them packed, with no float copy of the waterfall ever made:

- Rows are LSB-first within each byte for fewer than 8 bits (the DDMT
  convention), padded to a whole byte.
- The layout is `(nbeams, nchans, packed_row_bytes(nsamps, nbits))`.
- The output is float. Without box smearing it is identical to `execute()`
  on the same values converted to float.
- With box smearing (the default) the level-0 box means are rounded to a few
  fractional bits, so packed and float input differ slightly; see
  {ref}`box means <box-mean>`.

With `int_tree=True` (the default), every tree level whose exact value bound
fits is stored as `uint8` or `uint16` instead of float. This halves or
quarters the memory traffic of those levels. The bounds are propagated
exactly through the plan from level 0. With box smearing a level-0 row holds
a rounded box mean, at most about $\text{maxval} \cdot 2^F \sim
4\sqrt{L_{\max}}\,\text{maxval}$ in units of $2^{-F}$ ($F$ =
`plan.box_mean_bits`), so the integer levels stay narrow even at high DM. The
bounds stay far below $2^{24}$, and the integer-to-float conversion is an
exact power-of-two scaling, so the result is bit-identical to the float tree
on the same packed input (`int_tree=False`).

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

On the CUDA backend, `execute(packed, nbits=...)` behaves the same way, and the
host overload copies only the packed bytes over PCIe.

Speedup over float input, at the automatic fusion depth (studies `cpu_packed` and
`gpu_packed`):

```{image} ../../bench/results/studies/plots/light/input_width.png
:class: only-light
:alt: FDMT speedup over float32 input against input width, with the integer and the float tree, on 8 CPU threads and on the GPU
```
```{image} ../../bench/results/studies/plots/dark/input_width.png
:class: only-dark
:alt: FDMT speedup over float32 input against input width, with the integer and the float tree, on 8 CPU threads and on the GPU
```

Packed input without the integer tree is at most 1.1× faster than float
input: **the gain comes from the narrow tree state**. At 16 bits nearly
every level stays float, so the per-channel unpack becomes a net cost
(about 15% on the GPU); pass 16-bit data as float if you already have it in
that form.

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

```{note}
Integer tree levels cannot be viewed through the stepper's `view_*` methods,
which throw at such a level. To inspect every level of a packed stepper run,
construct the engine with `int_tree=False`.
```

## Threads, block size and construction

- **Threads** (`nthreads`): on the CPU, scaling is good up to the point where
  the memory bus saturates; on AMD EPYC CPUs place the threads one per CCD
  (above). GPU backends ignore `nthreads`:
  compute runs on the device and the host-side work (staging host-memory
  calls) on one thread, so pass device arrays where host copies matter.
- **Block size** (`nsamps`): in valid mode the overlap-save history makes the
  result independent of the block size, so choose it for latency and
  throughput: the main suite's FDMT time grows linearly with the block
  (8K to 64K samples), so the per-sample cost does not depend on it. In
  valid mode the tree state does not grow with
  the block beyond the chunk
  length (see
  {ref}`below <chunked-execution>`).
- **Construction and memory:** the constructor computes the plan and
  allocates the working memory: the tree state (two levels of one chunk),
  the streaming history, and the per-thread fusion/unpack scratch (on CUDA:
  device state, history, the plan and the fused-kernel tables). On the CPU
  `execute()` then allocates nothing (a test enforces this), so a streaming
  pipeline constructs once and calls `execute()` block after block.
  `fdmt.memory_usage` (Python) / `get_memory_usage()` (C++) reports the
  bytes per category and the output buffer each call needs
  (`nbeams * plan.dmt_size` floats; the engine never uses it as scratch);
  `fdmt.summary()` prints the same breakdown together with the plan. To
  multiplex several streams on one engine, use `save_history()` /
  `load_history()` rather than building one engine per stream. On a GPU
  backend, the host-memory `execute()` overloads
  stage the input and output on the device in buffers allocated on the first
  host call and reused afterwards.
- **Multiple beams:** `nbeams > 1` shares one plan across beams. See
  [Multi-beam batching](multibeam.md).

```{tip}
In Python, pass `out=` to `execute()` to reuse the output array too;
otherwise every call allocates and page-faults a new one.
```

### Estimating memory before construction

Every engine has a static `estimate_memory(...)` that returns what an
instance would hold, computed without allocating it, so a pipeline can
check a configuration against a device before building it. It is exact:
the instance's `memory_usage` (C++ `get_memory_usage()`) equals the
estimate's `usage` (for `CohFDMT`, `estimate_memory()` returns a
`CohFDMTMemoryUsage` equal to `coh.memory_usage`). Memory follows the
arguments alone; no engine sizes itself to the free memory of the device.

The budget rules are in {ref}`memory budget <memory-budget>`. An estimate
raises what the constructor would raise, including `MemoryBudgetError` (pass a
larger budget or `0` to get the full estimate). On a GPU an estimate makes the
cuFFT plans, but not their work areas, to know their exact size.

- `FDMT`, `FDMTFFT`, `FDMTBoxcar`, `FDMTFFTBoxcar`: the constructor's
  arguments; everything is allocated at construction. On a GPU,
  `FDMT.estimate_memory(...).host_staging` and `FDMTFFT`'s are the device
  buffers the first host-memory call adds, and `host_pinned` (reported in
  `memory_usage.pinned` once allocated, excluded from `total()`) is the
  pinned host staging it adds when the output reaches the staging threshold;
  `FDMTFFT`'s `device_staging` is the float block a device-memory
  `execute_time_major()` on packed input adds;
  `FDMTBoxcar` and `FDMTFFTBoxcar` stage host input inside their budget
  (`usage`), so host calls add nothing.
- `CohFDMT`: the configuration and backend (reports `pinned` and
  `host_pinned` alongside device categories).
- `DDMTFFT`, `DDMT`, `SDMT`: the plan plus the call length `nsamps` (and
  `gulp_size` and `max_memory_bytes` for `DDMT` and `SDMT`), because some
  buffers are made by the first calls that need them and then kept. `usage` is
  what the instance holds while making calls of that length; the extra buffers
  of host-memory (`host_staging`, `host_pinned`, staged in slabs of up to
  64 MiB — at least one beam — outside the budget on the GPU for `DDMT` and
  `SDMT`), time-major or packed calls are separate
  fields. `DDMTPlan` computes delays lazily (`delay()`, `max_delay`),
  materializing `delay_table` only on demand. `DDMTFFT` counts a stream from a
  cold start: its first calls use a few extra transform lengths.

```python
plan = dmtlib.DDMTPlan(1200.0, 1600.0, 4096, 64e-6, 1000.0, 0.5)
est = dmtlib.DDMTFFT.estimate_memory(plan, 65536, backend="cuda")
print(est.usage.total + est.host_staging)  # bytes on the device
```

`FDMT.estimate_minimum_memory(plan, ...)` and
`FDMTBoxcar.estimate_minimum_memory(plan, ...)` (no budget) return the
estimate at the smallest `max_memory_bytes` the engine can be built with
(`est.max_memory_bytes`; one byte less raises `MemoryBudgetError`), in a few
estimates' time. Every larger
budget builds too: when the faster path a budget suggests is over it, the
engine takes the smaller path instead. Inspect the resolved path and
parameters on an estimate or built instance with `selected_path`,
`direct_levels`, `chunk_nsamps`, `fuse_levels`, `max_memory_bytes`,
`FDMTPlan.memory_usage`, and the `Path:` line of `summary()`. On `FDMTBoxcar`,
the minimum is the boxcar's buffers (mostly rows × `max_boxcar` of carry)
plus the FDMT's smallest path at its shortest chunk; `max_boxcar` is the
main lever.

(chunked-execution)=
### Chunked execution (`chunk_nsamps`)

In `mode="valid"`, `execute()` runs each block in chunks of `chunk_nsamps`
samples. The tree state is then two levels of rows × chunk instead of rows ×
`nsamps`. That matters at high DM: the plan has up to ~10⁵ level-0 rows, and
the state of a whole block would be tens of GiB while the block's input and
output are a few hundred MiB. Valid mode is overlap-save inside the tree.
Packed paths (on the GPU automatic direct levels while integer sums stay
below $2^{24}$ units), integer-valued input, explicit fusion depths and the
CPU tree are bit-identical for any chunk; automatic GPU direct levels
otherwise agree within float rounding (see above). Each chunk costs a little extra cross-block
history traffic.

- **Default** (`chunk_nsamps=None` in Python, `0` in C++): the longest power
  of two ≥ 2048 whose two state halves (all beams) fit 2 GiB, capped at
  `nsamps`. On a GPU the engine first tries the longest power of two ≥ 512
  whose state halves fit a fixed 96 MiB target, so each merge reads the level
  below from cache instead of DRAM; it falls back to the 2 GiB rule when even
  512 samples do not fit. Read the value used with `fdmt.chunk_nsamps` (C++
  `get_chunk_nsamps()`); `nsamps` means whole blocks.
- **Explicit** values are rounded up to a multiple of 64 and capped at
  `nsamps`. Pass a longer chunk if memory allows, or a shorter one to save
  more.
- **Full and roll modes:** `"full"` and `"roll"` always run whole blocks; a shorter `chunk_nsamps`
  raises `ValueError` there.
- **Stepper:** the stepper (`reset()` / `advance()` / `view_*`) needs whole blocks:
  construct a stepping engine with `chunk_nsamps=nsamps`. See
  {ref}`stepper rules <stepper-rules>`.

On the `cryopaf_low` preset (512 channels, 704–1216 MHz, 512 µs, DM 0–3000 in
2803 trials, 32 768-sample blocks, 8 CPU threads),
`FDMT.estimate_memory(plan, chunk_nsamps=32768, backend="cpu", nthreads=8)`
reports 8.10 GiB of tree state (8.46 GiB engine total) for whole-block
execution versus `FDMT.estimate_memory(plan, backend="cpu", nthreads=8)`
reporting 1.01 GiB of tree state (1.36 GiB engine total) at the
automatic 4096-sample chunk, with identical output.

## Summary of the performance parameters

| constructor argument | default | applies to | effect |
| :--- | :--- | :--- | :--- |
| `int_tree` | `True` | packed input, CPU + CUDA | uint8/uint16 tree levels where exact; 1.0–1.2× over float for ≤ 8-bit input on CUDA, 1.3–1.9× on 8 CPU threads |
| `fuse_levels` | automatic (`None` in Python, `kFDMTAutoFuse` in C++) | `execute()`, CPU + CUDA | first levels computed on-chip; 1.7–2.1× on 8 CPU threads, 1.1–1.4× on CUDA |
| `chunk_nsamps` | automatic (`None` in Python, `0` in C++) | `execute()` in valid mode, CPU + CUDA | tree state of one chunk instead of one block; bounds memory at high DM |

Pass `fuse_levels=0, int_tree=False` to get the level-by-level float path, for
example to compare against or to benchmark.

## Reproducing the numbers

Build with benchmarks (`-DDMT_BUILD_BENCHMARKS=ON`, Release), then run from
the repository root:

```bash
# CPU fusion sweep, CPU packed input, CUDA packed input and fusion, placement
python bench/scripts/run_studies.py --only cpu_fused,cpu_packed,gpu_packed,cpu_place_888,cpu_place_88
```

`run_studies.py` writes one JSON per study to `bench/results/studies/<machine>/`,
and `plot_studies.py` draws the figures of this page from them.

These are the tuning microbenchmarks (`dmt_bench`). The cross-algorithm
numbers on the [Benchmarks](../benchmarks.md) page come from
the separate published suite (`dmt_bench_suite`); `bench/README.md` describes
how to run it.
