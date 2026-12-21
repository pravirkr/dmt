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
  tile of at least 128 samples fits a quarter of the SM's shared memory
  (four resident blocks; at most 48 KiB), with a level-0 halo of at most
  half a tile.

### Direct levels (CUDA, many delays per channel)

When a band has many delays per channel (the `cryopaf_low` presets: 512 channels
with a 21.8k-sample sweep), every level holds ~10⁴–2×10⁴ rows, the tile
fusion cannot get past depth 0–1, and each merge streams two whole levels
through L2 and DRAM. There the automatic setting (valid mode, float or packed
input) computes the ends of the tree directly instead:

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
- **Skewed windows and subband batching (ultra-wide plans).** When the tree
  history does not fit the memory budget (`max_memory_bytes`, 10 GiB by
  default; `parkes_uwl`: 6656 channels, $\Delta t_{\max} = 253\,891$),
  full-delay rings at level 4 or full tree histories at intermediate levels
  would not fit it. Instead, every row $r$ at levels
  $K \dots k_{\text{top}}$ is evaluated on its skewed window
  $[T - s_{\text{lo}}(r) - \text{spread}(r),\; T - s_{\text{lo}}(r) + \text{chunk})$
  carrying only a causal ring of $\text{spread}(r) = s_{\text{hi}}(r) -
  s_{\text{lo}}(r)$ samples, levels $K+1 \dots k_{\text{top}}$ are merged one
  subband batch at a time (up to 24 batches balanced by $\text{rows} \times
  \text{chunk} + \text{spread}$) in a shared device ping-pong workspace, and
  `DirectTopD` reads level $k_{\text{top}}$ at relative offset $d -
  s_{\text{lo}}(r) \le \text{spread}(r)$. On `parkes_uwl` the full-band GPU
  search (transform and boxcars) then fits in 4.6–5.3 GiB allocated
  (4.2–4.9 GiB peak device memory) and runs 3.6–3.9× faster
  than real time (boxcar suite, uint8 and float32 input). A
  subband search (`subband_depth > 0`) needs the levels in between, so it
  takes the *windowed top* instead: level $k_{\text{top}}$ keeps each row's
  carried spread, and the levels above it are merged over their full windows
  with every searched row emitted at a fixed lag (see [skewed-window FDMT](skewed_window_fdmt.md#subband-search)):
  `parkes_uwl` at depth 4 runs in 8.88 GiB peak device memory (9.51 GiB
  allocated including the input block and host tables; 8-bit input, chunk 2048;
  boxcar suite), where the tree path does not fit the budget.

Integer-valued input (and packed input while its integer sums stay below
$2^{24}$ units) gives the tree's values exactly. Float input (and packed
input above $2^{24}$ units) agrees with the tree within rounding (a few 10⁻⁷
relative), so these engines are no longer bit-identical with `fuse_levels=0`
or across `chunk_nsamps`; explicit fusion depths still are. Fractional-delay FDMTFFT adds a separate guard and
segmentation error, distinct from this tree contract. Candidate agreement is
threshold-aware: a small numerical difference can split or join an excursion,
and a saturated parallel buffer does not promise the same survivor order.
The streaming history keeps the CPU engine's format on standard direct plans:
the skipped levels' tree histories are rebuilt from the running-sum window and
the rings when `save_history()` (or a stepper block) needs them, and after
`load_history()` the tree runs until the window and the rings have refilled
(on the skewed-window path, `save_history()` saves the compact raw and target
rings directly; see [skewed-window FDMT](skewed_window_fdmt.md)).

Device-resident 32 768-sample blocks, transform only, default path
(direct levels 0–3 and direct top), median of 3 after warm-up (main suite
reference point):

| preset | time per block |
| :--- | ---: |
| `cryopaf_low` | 36.7 ms |
| `cryopaf_lband` | 24.9 ms |
| `meerkat_lband` | 48.2 ms |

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

Measured on the CPU (float input, valid mode, box smearing, 4096 channels,
`dt_max=2048`; 8 threads; study `cpu_fused`, every fixed depth 0–10 and
the automatic one):

| samples | unfused | automatic (depth) | speedup | best fixed depth |
| ---: | ---: | ---: | ---: | :--- |
| 4096 | 10.8 ms | 4.97 ms (8) | 2.2× | 7: 4.63 ms |
| 16 384 | 36.9 ms | 18.3 ms (8) | 2.0× | 7: 18.0 ms |
| 65 536 | 122.7 ms | 70.3 ms (8) | 1.7× | 8: 70.3 ms |

:::{dropdown} How close the automatic depth comes
:icon: info

At 8 threads the automatic depth (8) is within 2% of the best fixed depth
at 16K samples (depth 7), matches the best depth at 64K (depth 8, 4% ahead
of depth 7), and is within 8% of the best one (depth 7) at 4096 samples. The
automatic runs build the same engine as an explicit depth 8 (same depth
and time tile). Each point is one measurement after 0.2 s of warm-up, so
differences of a few per cent are within the run-to-run scatter.
:::

The defaults are sized for x86 server CPUs (Xeon/EPYC): the whole-block
budget of $\max(36\,\text{MiB} / n_\text{threads}, 8\,\text{MiB})$ assumes
an L3 of ~32–36 MiB per socket and 1–8 threads per pipeline instance. Valid
mode's automatic budget is 1.75 MiB per group, described below. Pass an
explicit `fuse_levels` if a sweep on your hardware (`BM_fdmt_fused`, see
[Reproducing](#reproducing-the-numbers)) finds a better depth.

The budget above is for the whole-block fused path, which modes `"full"`
and `"roll"` still use; the table times valid mode, which fuses in time
tiles (below).

**Valid mode: time-tiled fusion.** At high DM the fused groups no longer fit
in cache. For the `cryopaf_low` preset (512 channels at 512 µs, DM 0–2000) the
plan has about 40 rows per input channel at every level from 0 to 4, and a
whole-chunk level of one 16-channel group is several MiB. Mode `"valid"`
therefore walks each group through the chunk in time tiles of 512 samples:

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
`FDMTBoxcar`, valid mode, `nbeams=1`, automatic fusion, any subband depth
that leaves the fused levels below it, 8-bit through float32 input)
automatically switches to the [skewed-window engine](skewed_window_fdmt.md).
An `FDMTBoxcar` on packed input takes it first even when the tree fits,
when its chunk (2048 or 4096 samples, shorter than the block) is no shorter
than the tree's automatic chunk with 4-byte state; on the presets the
tree's chunk is longer and the fused tree is faster. It replaces the tree history with
per-channel raw input rings and compact
per-row causal rings, evaluates level 4 from per-subband running-sum
stripes, and fuses levels 4–8 inside each 256-channel group before merging
the upper levels. It takes the longest chunk (4096 to 256) whose estimate
fits the budget: for the `parkes_uwl` depth-4 subband search, 4096 on 8-bit
input (9.57 GiB allocated) and 256 on float32 (10.78 GiB allocated,
11.04 GiB peak RSS — both include the 0.87 GiB input block and host tables
outside the 10 GiB engine budget; boxcar suite).

**Why the FDMT is memory-bound, and why the regime matters.**

- A merge is one addition per 12 bytes moved: two float reads and one write,
  or 16 bytes with the write-allocate read.
- An unfused level is far larger than any cache, so it streams through DRAM
  at the memory bandwidth, which a handful of threads saturate.
- The brute-force engines reuse every input sample across DM trials in
  cache, and are compute-bound.
- So the FDMT wins by its operation-count advantage divided by that
  per-operation gap. The advantage depends strongly on the configuration:

| preset (piecewise `generate_dm_grid`) | trials | FDMT rows per sample | brute force / FDMT operations |
| :--- | ---: | ---: | ---: |
| `cryopaf_low`: 512 channels, 704–1216 MHz, 512 µs, DM 0–3000, loss 0.05 | 2803 | 208k | 6.9× |
| `cryopaf_lband`: 1152 channels, 1100–1714 MHz, 455.6 µs, DM 0–3000, loss 0.05 | 4192 | 130k | 37.2× |
| `parkes_uwl`: 6656 channels, 704–4032 MHz, 64 µs, DM 0–2000, loss 0.10 | 12002 | 2149k | 37.2× |
| `meerkat_lband`: 4096 channels, 856–1712 MHz, 612.48 µs, DM 0–3000, loss 0.05 | 9158 | 251k | 149.7× |

Rows and operation ratios come from the plans (`FDMTPlan.total_operations`
against `nchans × ndm`), not from timings.

The FDMT's cost is set by the delay range in samples, about
$\log_2 N_\text{chan}$ levels of $\Delta t_\text{max}$ rows. The brute-force
cost is $N_\text{DM}\,N_\text{chan}$. Few channels and a sparse grid
(trials many samples apart, as the Levin grid places them once smearing
dominates) shrink the FDMT's advantage.

The big buffers are first-touched in parallel with huge pages requested.
For the best throughput, run one engine per socket, or split the beams
across sockets, and on AMD EPYC CPUs place one thread per CCD
(`OMP_PLACES='{0}:8:8'`) so each thread gets its own 32 MiB L3 cache: the
`cryopaf_low` reference-point FDMT (DM 0–3000, 8 threads) takes 317 ms with
one thread per CCD against 742 ms on the eight cores of one CCD (studies
`cpu_place_888` and `cpu_place_88`).

On CUDA (device-resident, 4096 channels, `dt_max=2048`, valid mode; study
`gpu_packed`):

| input | samples | unfused | automatic (depth 3) | speedup | best fixed depth |
| :--- | ---: | ---: | ---: | ---: | :--- |
| float | 16 384 | 2.99 ms | 2.31 ms | 1.3× | 3: 2.32 ms |
| float | 32 768 | 5.96 ms | 4.66 ms | 1.3× | 3: 4.65 ms |
| 1-bit, `int_tree` | 16 384 | 1.96 ms | 1.85 ms | 1.1× | 3: 1.85 ms |
| 1-bit, `int_tree` | 32 768 | 3.91 ms | 3.70 ms | 1.1× | 3: 3.70 ms |

Fusion saves less on packed input, because the integer tree has already made
the early levels small. Deeper tiles also cost more there: at depth 4 the
tile shrinks to 160 samples, and 1-bit input becomes 29% *slower* than at
depth 3 (float 25–26%). Depth 3 is the best for every input.

Smaller tiles at four resident blocks per SM are preferred over larger
tiles at two: the fused kernel is bound by load latency and instruction
issue, not by the halo it recomputes.

## Packed low-bit input and the integer tree (`int_tree`)

Digitisers typically deliver 1-, 2-, 4-, 8- or 16-bit samples. Both engines
accept them packed, with no float copy of the waterfall ever made:

- Rows are LSB-first within each byte for fewer than 8 bits (the DDMT
  convention), padded to a whole byte.
- The layout is `(nbeams, nchans, packed_row_bytes(nsamps, nbits))`.
- The output is float. Without box smearing it is identical to `execute()`
  on the same values converted to float.
- With box smearing (the default) each level-0 box mean of $L$ samples is
  rounded to $f(L)$ fractional bits, the smallest $f$ with $3 \cdot 4^f \ge
  50 L$, and held on the plan's common fixed-point scale $2^{-F}$ ($F$ =
  `plan.box_mean_bits`, C++ `get_box_mean_bits()`). The rounding noise is at
  most 2% of the box-mean noise for input with $\sigma \ge 0.5$ LSB (S/N loss
  ≤ 0.5%). Packed input therefore differs from float input with the same
  values by at most $\sum_c 2^{-(f(L_c)+1)}$ per output sample; packed
  results are bit-identical with `int_tree` on and off, and across backends
  while integer sums on the GPU automatic direct levels stay below $2^{24}$
  units (above $2^{24}$ units, and on wide plans run by the GPU's
  skewed-window path, GPU output agrees within float rounding; see
  [skewed-window FDMT](skewed_window_fdmt.md)).
  See {ref}`box means <box-mean>`.

With `int_tree=True` (the default), every tree level whose exact value bound
fits is stored as `uint8` or `uint16` instead of float. This halves or
quarters the memory traffic of those levels. The bounds are propagated
exactly through the plan from level 0. With box smearing a level-0 row holds
a rounded box mean, at most about $\text{maxval} \cdot 2^F \sim
4\sqrt{L_{\max}}\,\text{maxval}$ in units of $2^{-F}$, so the integer levels
stay narrow even at high DM. The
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

Speedup over float input, both at the default configuration (automatic
fusion, `int_tree` on; 4096 channels, `dt_max=2048`, 16 384 samples;
studies `cpu_packed` and `gpu_packed`):

| input | AMD EPYC 9654, 8 threads | RTX 6000 Ada (device-resident) |
| :--- | ---: | ---: |
| 1-bit | 1.8× | 1.2× |
| 2-bit | 1.7× | 1.2× |
| 4-bit | 1.5× | 1.2× |
| 8-bit | 1.2× | 1.1× |
| 16-bit | 1.0× | 0.9× |

Packed input without the integer tree runs at about the speed of float
input: **the gain comes from the narrow tree state**. At 16 bits nearly
every level stays float, so the per-channel unpack becomes a small net
cost; pass 16-bit data as float if you already have it in that form.
Against the original level-by-level float path (`fuse_levels=0`,
`int_tree=False`), the default configuration with 1-bit input is 3.5×
faster on 8 EPYC threads (34.2 → 9.92 ms) and 1.6× on the GPU
(2.99 → 1.85 ms).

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

Across all eight budgeted engines (`FDMT`, `FDMTBoxcar`, `FDMTFFT`,
`FDMTFFTBoxcar`, `CohFDMT`, `CohFDMTBoxcar`, `DDMT`, `SDMT`),
`max_memory_bytes = 0` means unlimited (default 10 GiB), and exceeding a
positive budget raises `MemoryBudgetError` (a `std::invalid_argument` /
`ValueError` subclass with `required_bytes` and `budget_bytes`). An estimate
raises what the constructor would raise, including `MemoryBudgetError` when
nothing fits `max_memory_bytes` (pass a larger budget or `0` to get the full
estimate). On a GPU an estimate makes the cuFFT plans, but not their work
areas, to know their exact size.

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
  of host-memory (`host_staging`, `host_pinned`, staged one beam at a time on
  the GPU for `DDMT` and `SDMT`), time-major or packed calls are separate
  fields. `DDMTPlan` computes delays lazily (`delay()`, `max_delay`),
  materializing `delay_table` only on demand. `DDMTFFT` counts a stream from a
  cold start: its first calls use a few extra transform lengths.

```python
plan = dmtlib.DDMTPlan(1200.0, 1600.0, 4096, 64e-6, 1000.0, 0.5)
est = dmtlib.DDMTFFT.estimate_memory(plan, 65536, backend="cuda")
print(est.usage.total + est.host_staging)  # bytes on the device
```

`FDMT.estimate_minimum_memory(...)` and `FDMTBoxcar.estimate_minimum_memory(...)`
(same arguments, no budget) return the estimate at the smallest
`max_memory_bytes` the engine can be built with (`est.max_memory_bytes`; one
byte less raises `MemoryBudgetError`), in a few estimates' time. Every larger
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
  whose state halves fit the device's queried L2 cache size (clamped to
  16–128 MiB), so each merge reads the level below from L2 instead of DRAM;
  it falls back to the 2 GiB rule when even 512 samples do not fit. Read the
  value used with `fdmt.chunk_nsamps` (C++ `get_chunk_nsamps()`); `nsamps`
  means whole blocks.
- **Explicit** values are rounded up to a multiple of 64 and capped at
  `nsamps`. Pass a longer chunk if memory allows, or a shorter one to save
  more.
- **Full and roll modes:** `"full"` and `"roll"` always run whole blocks; a shorter `chunk_nsamps`
  raises `ValueError` there.
- **Stepper:** the stepper (`reset()` / `advance()` / `view_*`) needs whole blocks:
  construct a stepping engine with `chunk_nsamps=nsamps`. See
  {ref}`stepper rules <stepper-rules>`.

Engine memory for the `cryopaf_low` preset (512 channels, 704–1216 MHz, 512 µs,
DM 0–2000 in 1545 trials) with 32 768-sample blocks (16.8 s), CPU with 8
threads (`FDMT.estimate_memory`, equal to `fdmt.memory_usage`);
`bench/scripts/bench_chunking.py` adds the timings and peak RSS on your
machine:

| execution | chunk | tree state | tree history | engine total |
| :--- | ---: | ---: | ---: | ---: |
| whole block | 32 768 | 5.46 GiB | 0.11 GiB | 5.63 GiB |
| chunked | 16 384 | 2.73 GiB | 0.11 GiB | 2.90 GiB |
| chunked, automatic | 8192 | 1.36 GiB | 0.11 GiB | 1.54 GiB |
| chunked | 4096 | 0.68 GiB | 0.11 GiB | 0.85 GiB |
| chunked | 2048 | 0.34 GiB | 0.11 GiB | 0.51 GiB |

The output is identical in every row, and the time per block changes little
(the fusion depth adapts to the chunk). The state of a whole block grows with
the block length (and with the DM range, through the rows of the first
levels); the chunked state does not.

## Summary of the performance parameters

| constructor argument | default | applies to | effect |
| :--- | :--- | :--- | :--- |
| `int_tree` | `True` | packed input, CPU + CUDA | uint8/uint16 tree levels where exact; 1.1–1.2× over float for ≤ 8-bit input on CUDA, 1.2–1.8× for ≤ 8-bit input on 8 CPU threads |
| `fuse_levels` | automatic (`None` in Python, `kFDMTAutoFuse` in C++) | `execute()`, CPU + CUDA | first levels computed on-chip; 1.7–2.2× on 8 CPU threads, 1.1–1.3× on CUDA |
| `chunk_nsamps` | automatic (`None` in Python, `0` in C++) | `execute()` in valid mode, CPU + CUDA | tree state of one chunk instead of one block; bounds memory at high DM |

Pass `fuse_levels=0, int_tree=False` to get the original level-by-level float
path, for example to compare against or to benchmark.

## Reproducing the numbers

Build with benchmarks (`-DDMT_BUILD_BENCHMARKS=ON`, Release), then run from
the repository root:

```bash
# CPU fusion sweep, CPU packed input, CUDA packed input and fusion, placement
python bench/scripts/run_studies.py --only cpu_fused,cpu_packed,gpu_packed,cpu_place_888,cpu_place_88
# Plan traffic model and fusion sweep from Python
python bench/scripts/fdmt_cache_benchmark.py --section reuse --nchans 4096 --dt-max 2048
python bench/scripts/fdmt_cache_benchmark.py --section fusion --nchans 4096 --dt-max 2048
```

`run_studies.py` writes one JSON per study and a `summary.md` table to
`bench/results/studies/<machine>/`; the fusion depth column is the depth
actually used.

These are the tuning microbenchmarks (`dmt_bench`). The cross-algorithm
numbers on the [Benchmarks](../benchmarks.md) page come from
the separate published suite (`dmt_bench_suite`); `bench/README.md` describes
how to run it.
