# Streaming FDMT on skewed windows

When the FDMT tree does not fit the memory budget (`max_memory_bytes`, 10 GiB by
default), `FDMT` and `FDMTBoxcar` switch by themselves to *skewed windows*. Each row is
computed on its own shifted stretch of time, so it carries only a short overlap from one
chunk to the next instead of a history per merge. `parkes_uwl` needs this path.

:::{admonition} In short
:class: dmt-summary

- **You don't choose it.** The engine takes it when the budget calls for it, and first for
  packed `FDMTBoxcar` input on the CPU; `selected_path` and `summary()` say when it did.
- **Same results.** Bit-identical to the tree for packed and integer-valued input within the
  limits under [Exactness](#exactness), otherwise equal within float rounding.
- **Subband candidates come later**, by up to `search_latency` samples. End the stream with
  `drain()`, not `flush()`.
- **No stepper:** `reset()` / `advance()` need whole-block chunks.
:::

## The problem

The [streaming tree](streaming_and_history.md) keeps, at every merge, the last `delay`
samples of its head input, so its history is the sum of all merge delays
(`plan.tree_history_size`). That grows as $0.755\,\Delta t_{\max}^2$ floats on a dense delay
grid, and as trials $\times \Delta t_{\max}$ on piecewise grids.

On `parkes_uwl` (12 002 trials, $\Delta t_{\max} \approx 254\,000$) it is 17.9 GiB, and twice
that on a GPU: the tree does not fit 10 GiB at any chunk length. The chunk state (two levels
of `rows × chunk` floats) adds 2.0 GiB at chunk 1024 and 7.9 GiB at 4096 (CPU, 8 threads;
`FDMT.estimate_memory`).

## The idea

Walk the plan top-down, from a root row read at delay 0:

- A merge at level $l$ with head delay $d$ passes its delay range $[s_{lo}, s_{hi}]$ to its
  tail child and $[s_{lo} + d, s_{hi} + d]$ to its head child; a copy passes its own.
- Row $r$ then has $s_{lo}(r)$ and $s_{hi}(r)$, the smallest and largest accumulated head
  delay over every path to a trial that reads it.

For an output chunk $[T, T + n)$ the row is needed exactly on its *skewed window*

$$[T - s_{hi}(r),\; T + n - s_{lo}(r)).$$

A parent computed on its own window finds both children inside theirs. A chunk therefore
needs nothing of the past except the overlap $s_{hi} - s_{lo}$, the row's *spread*. The row
keeps it as a short ring: every chunk computes $n$ new samples per row and carries the last
`spread` over.

```{image} ../diagrams/light/skew_windows.svg
:class: only-light dmt-diagram
:alt: Samples held for one output chunk. Tree path: every merge keeps its own delay history. Skewed windows: rows are shifted back by s_lo, one level keeps a short spread, levels above recompute their overlap, and each channel keeps a raw input ring that reaches furthest back near f_max
```
```{image} ../diagrams/dark/skew_windows.svg
:class: only-dark dmt-diagram
:alt: Samples held for one output chunk. Tree path: every merge keeps its own delay history. Skewed windows: rows are shifted back by s_lo, one level keeps a short spread, levels above recompute their overlap, and each channel keeps a raw input ring that reaches furthest back near f_max
```

A row's spread is set by how many trials read it. It is about $\Delta t_{\max}$ at level 0 and
roughly halves with every level up the tree, so from level 4 on it is on average small against
a chunk. The levels below a *leaf level* $K$ (4, or lower on the CPU) are therefore never
stored: rows at level $K$ are summed straight from each channel's raw input ring.

:::{dropdown} Leaf levels
:icon: info

A level-0 row (one channel at one box length) is read by every trial, hence its spread. Low
and high levels cannot be mixed: a level-4 row evaluated in the past needs its children in the
past. So with $K = 4$ levels 0–3 are never materialised. A level-4 row is the sum of its 16
leaves (channel, box length, accumulated delay; the tables of `fdmt_direct.hpp`, which the CUDA
direct path also uses), each read as a difference of the channel's running sum.

$K$ need not be 4. Below the fusion level $F$ every row is computed on a *local* window (placed
inside its level-$F$ ancestor's), so a lower $K$ is possible: its rows have fewer leaves (2 at
$K = 1$) and the levels between $K$ and $F$ become the tree's cheap binary merges inside the
group scratch, at the cost of recomputing a larger local overlap and a little more group memory.
On the CPU the leaf gathers dominate float input (double running sums, 16 leaves per row at
$K = 4$), so the engine picks the leaf level [with the chunk](#memory-budget-and-chunk-length).
:::

:::{dropdown} Keeping the rings and the chunk state small
:icon: info

1. **Per-channel causal raw input rings and narrow running-sum stripes.** Channel $c$ is only
   ever read up to its own largest leaf lookback
   $\text{hist}(c) = \max_{r \ni c}(s_{hi}(r) + d_{\text{acc}} + L_0)$, which for positive DMs
   increases from the bottom of the band ($f_{\min}$) to the top ($f_{\max}$). Allocation per
   channel is $R(c) = \text{hist}(c) + n$, saving $1.68\times$ of raw-ring memory on
   `parkes_uwl`. Likewise, within each level-4 subband $s$, all rows have delays inside
   $[s_{lo,\min}(s), s_{hi,\max}(s)]$, so its running-sum stripe only covers a window of length
   $n + (s_{hi,\max}(s) - s_{lo,\min}(s)) + e_{\max}(s)$ ($8.5\times$ narrower on `parkes_uwl`).
2. **Group fusion across levels $K \dots F$.** Each level-$F$ subband group ($F = 8$ on
   `parkes_uwl`, 256 channels) is independent. Each thread evaluates its group's level-$K$
   subbands and merges levels $K+1 \dots F$ inside per-thread group scratch (`grp_a_`,
   `grp_b_`), placing `out_f` in the tail of the group scratch after level $F-1$'s head/tail
   inputs, and only levels $F \dots L-1$ use the full-band ping-pong buffers (`state_a_`,
   `state_b_`). On `parkes_uwl` the widest full-band level drops from 240 636 rows (level 4) to
   28 284 rows (level 9), an $8.5\times$ reduction in full-band state memory.
3. **Subband batching and target-ring `DirectTopD` on CUDA.** On the GPU, `fdmt_direct.hpp`
   evaluates level $K$ on skewed windows directly from the sliding running-sum window, merges
   levels $K+1 \dots k_{\text{top}}$ one subband batch at a time (up to 24 batches, balanced by
   rows × chunk + spread) in a shared ping-pong workspace using compact per-row causal rings, and
   reads level $k_{\text{top}}$ in `DirectTopD` at relative offset
   $d - s_{lo}(r) \le \text{spread}(r)$.
:::

### Exactness

- **Bit-identical to the tree,** for any chunk length and any switch level: packed input, and
  float input holding integers (a filterbank), while level-4 row values stay below $2^{24}$ on
  the plan's scale (true for 8-bit data on all five presets) and every level-0 box sum below
  $2^{31}$. For the GPU exception, see [the limits](#scope-and-current-limits).
- **Other float input** agrees within float rounding (measured: within $1.5 \times 10^{-7}$ of
  the output scale on the `cryopaf_lband` and `meerkat_lband` geometry).

:::{dropdown} Why, and how it is tested
:icon: info

Levels 0–$K$ are summed in integer arithmetic (uint32 running sums, exact box sums, the plan's
box-mean recipes for packed input) and converted once to float at level $K$, the tree's own
int → float conversion. The merges above are the tree's additions with the tree's operand order.
Non-integer float input is summed in double running sums on the CPU and in compensated float
pairs on the GPU.

The unit test checks bit identity on the `cryopaf_lband` and `meerkat_lband` geometry over three
consecutive blocks, float and packed, with and without box smearing, at levels 3, 4 and 5, at leaf
levels 1 and 2 below fusion from level 4, and with uneven chunks. The hidden `[.skew_preset]` case
does so on the full presets (DM 0–2000, 32 768-sample blocks).
:::

## Subband search

A subband search reads rows below the root: at depth $d$, every row of levels
$\text{root} - d \dots \text{root} - 1$, tree and staggered, also at delays the full-band grid
never reads. Each such row has a window and a fixed **lag**: at the chunk whose root samples are
$[T, T + n)$, the row is emitted for stream samples $[T - \text{lag}, T - \text{lag} + n)$.

- **Little extra memory.** The subband rows ride on the full band's windows, so the state grows
  only by the extra rows.
- **Late candidates.** The lag is about the dispersion delay from the subband down to the bottom
  of the band: zero for the lowest subbands, up to the whole 16 s sweep for the top ones. A subband
  candidate arrives at about the time the full-band search would report the same burst.
- **Same candidates.** Sample indices, S/N and widths are the tree path's; only the call that
  returns them moves.
- **End of stream.** `flush()` adds no samples. `FDMTBoxcar::drain()` searches the last `lag`
  samples of each subband row; endpoints after the last sample are not searched, and the rows
  before it do not depend on the padding.

:::{dropdown} How the lag is chosen
:icon: info

`compute_skew_windows(plan, level, d)` (`lib/internal/fdmt_skew_windows.hpp`) gives each row its
window and lag; the emitted samples are a slice of the row's own window
$[T - s_{hi}, T + n - s_{lo})$.

- A row the root already reads takes $\text{lag} = s_{lo}$: its window is unchanged.
- Any other row takes the lag that grows its children's windows least. Its tail must be read at
  $[\text{lag}, \text{lag}]$ and its head at $[\text{lag} + d, \text{lag} + d]$; where both fall
  inside the children's existing windows, nothing grows. Ties go to the previous row of the same
  subband, since adjacent delays have nearly equal lags. A staggered row's two children are
  consistent in this sense whenever a DM exists that uses both, so its lag fits them.
:::

:::{dropdown} CPU and GPU implementation
:icon: info

- **CPU:** `FDMTSkewCpu(..., search_depth)` keeps the fused levels below the searched ones
  (`plan.max_fuse_levels`) and hands each searched level to the sink right after its merge
  (`FDMTSearchInput::row_offset` / `row_lag`).
- **GPU (windowed top):** the skewed direct levels and the subband-batched mid levels compute only
  level $k_{top}$'s $n$ newest samples (local windows); each level-$k_{top}$ row carries the rest of
  its window, $\text{spread}(r)$ samples, over from the previous chunk. Levels
  $k_{top} + 1 \dots \text{root}$ are merged over their full windows in the state halves, with no
  history and no target rings. The local windows of levels 3–6 are still wide, comparable to a
  1024-sample chunk, so the windowed top runs best at long chunks.
- **GPU kernel:** the skewed level-3 kernel stages each slice's channels once for up to 16 rows; a
  slice groups rows whose shifts lie within 1024 samples. Under the default 10 GiB budget, the
  depth-4 search at 64 µs on `parkes_uwl` runs at chunk 512 for float32 input and chunk 2048 for
  8-bit input (boxcar suite).
- **Tests:** both against the tree path (`tests/cpp/fdmt_skew_cpu_t.cpp`, `[skew][boxcar]`):
  identical candidates and S/N at depths 1, 3 and 5, float and packed, CPU and GPU.
:::

## Memory budget and chunk length

`FDMT` and `FDMTBoxcar` take the first path and chunk in this order that fits
`max_memory_bytes`:

```{image} ../diagrams/light/path_choice.svg
:class: only-light dmt-diagram
:alt: The order in which each case tries its path and chunk: CPU float, CPU packed search, GPU subband search, GPU full band. The first within max_memory_bytes is built, else MemoryBudgetError
```
```{image} ../diagrams/dark/path_choice.svg
:class: only-dark dmt-diagram
:alt: The order in which each case tries its path and chunk: CPU float, CPU packed search, GPU subband search, GPU full band. The first within max_memory_bytes is built, else MemoryBudgetError
```

- **A fixed rule, not an optimum.** A budget that just fits a short direct chunk can be slower than
  a smaller budget on the skewed path.
- **More budget** switches back to the direct or tree path, without latency, once it fits. The
  streaming history (`usage.history`) dominates the footprint in `estimate_memory()`.
- **Packed blocks through a bare `FDMT`** are slower here than through a packed `FDMTBoxcar`: the
  engine is built for float input and keeps that choice.
- **An explicit `chunk_nsamps`** is kept; the CPU takes the fastest leaf level that fits it.

Measured memory and throughput on `parkes_uwl` are on the
[Benchmarks](../benchmarks.md#parkes-uwl-search) page.

:::{dropdown} CPU: chunks and leaf levels
:icon: info

Each candidate (chunk, leaf) engine is sized without allocating it (its tables are planned, its
buffers deferred), with no headroom, and the first that fits is allocated.

Packed input (an `FDMTBoxcar` with input bits) and an automatic chunk tries the skewed chunks 4096
and 2048 (shorter than the block) before the tree, when no shorter than the 4-byte-state tree's
automatic chunk. The skewed path takes the first pair that fits from a list in speed order
(`FDMTCpuEngine::skew_candidates`):

| Ring | Chunk 4096 | Chunk 2048 | Chunks 1024, 512, 256 |
| :--- | :--- | :--- | :--- |
| float | $K = 1$ | $K = 1$ | $K = 1$, then $K = 0$ |
| packed | $K = 2$, then $K = 4$ | $K = 4$ | $K = 0$ |

Integer running sums make the leaves cheap on a packed ring. The ring width is known at construction
only for an `FDMTBoxcar` with a packed configuration (`BoxcarConfig` input bits). A bare `FDMT` keeps
the float choice ($K = 1$) when it is later fed packed blocks, which is slower on them than $K = 2$.
:::

:::{dropdown} GPU: the search list
:icon: info

The GPU builds engines deferred (sized, not allocated) and measures them. A subband search
(`FDMTBoxcar`, `subband_depth > 0`) takes the first that fits of (`detail::gpu_search_list`,
`lib/internal/gpu_search_list.hpp`):

1. direct, at the plan's 96 MiB cache-target chunk when it has one;
2. direct, from chunk 4096 down to `max_boxcar / 8` (at least 256);
3. skewed, from 4096 down to 256;
4. direct, at the shorter chunks.

Each path's memory grows with the chunk (not linearly: a longer chunk can move the direct top's
level), so the list is walked in runs of one path: one engine rejects a run whose shortest chunk does
not fit, else a bisection finds its longest fitting chunk (one to about five engines in all).

Full-band searches and plain `FDMT` keep the
{ref}`automatic chunk <chunked-execution>` and halve it while over budget.
:::

:::{dropdown} What each path holds
:icon: info

| Path | Backend | Holds |
| :--- | :--- | :--- |
| Tree | GPU | a cache-target chunk with narrow u8/u16 tree intermediates, direct low levels (`DirectFloat2` / u32) and the direct top |
| Tree | CPU | the fused time-tiled tree with SIMD/SWAR sub-byte unpack |
| Skewed | both | the raw channel ring (narrow u8/u16 for packed input, `DirectFloat2`/f32 for float) and a zero-copy kill mask via `set_search_keep` (`nbeams * nchans` bytes) |
| Skewed | GPU | per-batch tight shared memory and a per-subband `cpass` |
| Skewed | CPU | smooth fused levels up to 8 with hugepage rings |

`FDMTBoxcar` gives the FDMT the budget minus its own carry, peak, candidate and threshold buffers, and
halves an automatic chunk again if the measured total is still over.
:::

## Scope and current limits

| Feature | On the skewed path |
| :--- | :--- |
| Mode | valid mode with automatic fusion (CPU: any `fuse_levels` except 0) |
| Subband depth | needs `niters >= depth + 5` |
| Stepper | not available |
| `save_history()` / `load_history()` | works on both backends; the state is far smaller than the tree history, and loads only into the same plan, chunk and (CPU) thread count |
| Switching input type mid-stream | works; rows near the switch can differ from the tree's by half an LSB per channel |
| Packed input on the GPU | agrees with the CPU within float rounding once a level's sums exceed $2^{24}$ units |

Outside these limits the tree path is taken, and construction throws if it does not fit the budget.

:::{dropdown} Details of the limits
:icon: info

- **Subband depth.** The leaf and fused levels must stay below the searched ones; the GPU bound is
  with the direct levels at 3.
- **Saved history.** The state is the skewed engine's own: the raw input ring, the level-F (CPU),
  target or carried level-$k_{top}$ (GPU) rings and the stream position. A shared engine resumes on
  the fast path at once.
- **Its size** follows the input on the CPU, where the raw ring is saved at its own width: while only
  packed blocks have arrived, three 8-bit samples go into one exact 24-bit integer float word, or
  three 16-bit samples into two. The `parkes_uwl` checkpoint (8 threads) is then 0.46 GiB after 8-bit
  blocks instead of 1.37 GiB. `history_state_size()` reports the compact size, then the float size
  after a float block or before any input; `load_history()` accepts either layout.
- **Loading.** The CPU needs the same thread count because it can change the fusion level. Anything
  else, an altered word or a tree-format buffer raises `invalid_argument`.
- **Switching input type** keeps the history. Rows that straddle the switch are recomputed with the
  new block's box-mean convention, where the tree keeps the old one. The difference, at most the
  packed-input rounding, lasts up to `dt_max` samples (and to the end of that chunk).
- **Packed input on the GPU** uses the tree's rounded box means, but the direct top sums its leaves in
  a different order. The $2^{24}$ limit is in units of $2^{-F}$, and `parkes_uwl` exceeds it. Float
  input carries the same caveat as every GPU direct path.
:::

:::{dropdown} Where the code is
:icon: info

- **CPU:** `lib/internal/fdmt_skew.hpp` (`FDMTSkewCpu`) and
  `lib/internal/fdmt_skew_windows.hpp` (`compute_skew_windows`).
- **CUDA:** `lib/internal/fdmt_direct.hpp` and `lib/cuda/fdmt_direct.cuh`.
- **Tests:** `tests/cpp/fdmt_skew_cpu_t.cpp`.
- **Benchmarks:** `bench/fdmt_skew_cpu_b.cpp`, `bench/fdmt_skew_mem_b.cpp` and the `parkes_uwl`
  boxcar suite.
:::
