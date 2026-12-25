# Streaming FDMT on skewed windows

The skewed-window path runs a valid-mode FDMT without its tree history, for
wide bands at fine time resolution. `FDMT` and `FDMTBoxcar` select it when the
tree path does not fit the memory budget (`max_memory_bytes`, 10 GiB by
default), as on `parkes_uwl`, and on the CPU also first for packed
`FDMTBoxcar` input ([below](#memory-budget-and-chunk-length)). It supports the
subband search (`subband_depth > 0`) as well as the full band.

## The problem

The streaming tree ([streaming and history](streaming_and_history.md))
keeps, at every merge, the last `delay` samples of its head input, so the
tree history is the sum of all merge delays (`plan.tree_history_size`). On a
dense delay grid that grows as $0.755\,\Delta t_{\max}^2$ floats, and on
piecewise grids as trials $\times \Delta t_{\max}$. On `parkes_uwl`
(12 002 trials, $\Delta t_{\max} \approx 254\,000$) it is 17.9 GiB, and
twice that on a GPU, so the tree does not fit a 10 GiB budget at any chunk
length. The chunk state (two levels of `rows × chunk` floats) adds 2.0 GiB at
chunk 1024 and 7.9 GiB at 4096 (CPU, 8 threads; `FDMT.estimate_memory`).

## The idea

Walk the plan top-down. A root row is read at delay 0. A merge at level
$l$ with head delay $d$ passes its delay range $[s_{lo}, s_{hi}]$ to its
tail child and $[s_{lo} + d, s_{hi} + d]$ to its head child; a copy passes
its own. Row $r$ then has $s_{lo}(r)$ and $s_{hi}(r)$, the smallest and
largest accumulated head delay over every path to a trial that reads it.
For an output chunk $[T, T + n)$ the row is needed exactly on

$$[T - s_{hi}(r),\; T + n - s_{lo}(r)),$$

its *skewed window*. A parent computed on its own window finds both
children inside theirs, so a chunk needs nothing of the past except the
window overlap $s_{hi} - s_{lo}$, the row's *spread*, which the row keeps as
a short ring: every chunk computes $n$ new samples per row and carries the
last `spread` over. The per-row rings replace the per-merge histories.

A row's spread is set by how many trials read it. A level-0 row (one
channel at one box length) is read by every trial, so its spread is about
$\Delta t_{\max}$. The spread roughly halves with every level up the tree, so
from level 4 on it is on average small against a chunk. Low and high levels
cannot be mixed: a level-4 row evaluated in the past needs its children in the
past. So levels 0–3 are never materialised. A level-4 row is the sum of its 16
leaves (channel, box length, accumulated delay), each read as a difference of
the channel's running sum.

The *leaf level* $K$ at which rows are read from the raw ring need not be
4. Below the fusion level $F$ every row is computed on a *local* window
(placed inside its level-$F$ ancestor's), so a lower $K$ is possible: its
rows have fewer leaves (2 at $K = 1$) and the levels between $K$ and $F$
become the tree's cheap binary merges inside the group scratch, at the cost
of recomputing a larger local overlap and a little more group memory. On
the CPU the leaf gathers dominate float input (double running sums, 16
leaves per row at $K = 4$), so the engine picks the leaf level with the
chunk (below).

Three further observations make the chunk state and raw input ring compact
too:

1. **Per-channel causal raw input rings and narrow running-sum stripes.**
   Channel $c$ is only ever read up to its own largest leaf lookback
   $\text{hist}(c) = \max_{r \ni c}(s_{hi}(r) + d_{\text{acc}} + L_0)$,
   which increases from the top of the band ($f_{\max}$) to the bottom
   ($f_{\min}$). Allocation per channel is $R(c) = \text{hist}(c) + n$,
   saving $1.68\times$ of raw-ring memory on `parkes_uwl`. Likewise, within
   each level-4 subband $s$, all rows have delays inside $[s_{lo,\min}(s),
   s_{hi,\max}(s)]$, so its running-sum stripe only covers a window of
   length $n + (s_{hi,\max}(s) - s_{lo,\min}(s)) + e_{\max}(s)$ ($8.5\times$
   narrower on `parkes_uwl`).
2. **Group fusion across levels $K \dots F$.** Each level-$F$ subband group
   ($F = 8$ on `parkes_uwl`, 256 channels) is independent. Each thread
   evaluates its group's level-$K$ subbands and merges levels $K+1 \dots F$
   inside per-thread group scratch (`grp_a_`, `grp_b_`), placing `out_f` in
   the tail of the group scratch after level $F-1$'s head/tail inputs, and
   only levels $F \dots L-1$ use the full-band ping-pong buffers (`state_a_`,
   `state_b_`). On `parkes_uwl` the widest full-band level drops from
   240 636 rows (level 4) to 28 284 rows (level 9), an $8.5\times$ reduction
   in full-band state memory.
3. **Subband batching and target-ring `DirectTopD` on CUDA.** The GPU
   evaluates level $K$ on skewed windows directly from the
   sliding running-sum window, merges levels $K+1 \dots k_{\text{top}}$ one
   coordinate-weighted subband batch at a time (up to 24 batches) in a shared
   ping-pong workspace using compact per-row causal rings, and reads level
   $k_{\text{top}}$ in `DirectTopD` at relative offset $d - s_{lo}(r) \le
   \text{spread}(r)$.

**Exactness.** Levels 0–$K$ are summed in integer arithmetic (uint32
running sums, exact box sums, the plan's box-mean recipes for packed input)
and converted once to float at level $K$, the tree's own int → float
conversion.
The merges above are the tree's additions with the tree's operand order.
So for packed input and for float input holding integers (a filterbank),
while the level-4 row values stay below $2^{24}$ on the plan's scale (true
for 8-bit data on all five presets) and every level-0 box sum below
$2^{31}$, the output is bit-identical to the streaming tree engine for any
chunk length and any switch level. Non-integer float input is summed
in double running sums on the CPU (float on the GPU) and agrees within float
rounding (measured: within $1.5 \times 10^{-7}$ of the output scale on the
`cryopaf_lband` and `meerkat_lband` geometry).

## Subband search

A subband search reads rows below the root: at depth $d$ every row of
levels $\text{root} - d \dots \text{root} - 1$, tree and staggered, also
the delays the full-band grid never reads. Each such row gets a window
and a fixed **lag**: at the chunk whose root samples are $[T, T + n)$, the
row is emitted for stream samples $[T - \text{lag}, T - \text{lag} + n)$,
a slice of its own window $[T - s_{hi}, T + n - s_{lo})$.

- A row the root already reads takes $\text{lag} = s_{lo}$: its window is
  unchanged.
- Any other row takes the lag that grows its children's windows least.
  Its tail must be read at $[\text{lag}, \text{lag}]$ and its head at
  $[\text{lag} + d, \text{lag} + d]$; where both fall inside the children's
  existing windows, nothing grows. Ties go to the previous row of the same
  subband, since adjacent delays have nearly equal lags. A staggered row's
  two children are consistent in this sense whenever a DM exists that uses
  both, so its lag fits them.

The subband rows therefore ride on the full band's windows: their window
spreads are close to the full-band search's, and the state grows only by
the extra rows. The lag of a row is about the dispersion delay from
its subband down to the bottom of the band: zero for the lowest subbands,
up to the whole 16 s sweep for the top ones. A subband candidate thus
arrives at about the time the full-band search would report the same burst,
with the tree path's sample indices, S/N and widths; only the call that
returns it moves. `flush()` adds no samples; `FDMTBoxcar::drain()` ends a
stream by searching the last `lag` samples of each subband row (endpoints
after the last sample are not searched, and the FDMT rows before it do not
depend on the padding it pushes through).

- **CPU:** `FDMTSkewCpu(..., search_depth)` keeps the fused levels below
  the searched ones (`plan.max_fuse_levels`) and hands each searched level
  to the sink right after its merge (`FDMTSearchInput::row_offset` /
  `row_lag`).
- **GPU (windowed top):** the skewed direct levels and the subband-batched
  mid levels compute only level $k_{top}$'s $n$ newest samples (local
  windows); each level-$k_{top}$ row carries the rest of its window,
  $\text{spread}(r)$ samples, over from the previous chunk. Levels
  $k_{top} + 1 \dots \text{root}$ are merged over their full windows in the
  state halves, with no history and no target rings. The local windows of
  levels 3–6 are still wide, comparable to a 1024-sample chunk, so the
  windowed top runs best at long chunks.
  The skewed level-3 kernel stages each slice's channels once for up to 16
  rows; a slice groups rows whose shifts lie within 1024 samples. Under the
  default 10 GiB budget, the depth-4 search at 64 µs on `parkes_uwl` runs at
  chunk 512 for float32 input and chunk 2048 for 8-bit input (boxcar suite).

## Memory budget and chunk length

`FDMT` and `FDMTBoxcar` choose their path and chunk within
`max_memory_bytes` (10 GiB by default):

- **CPU:** each candidate (chunk, leaf) engine is sized without allocating
  it (its tables are planned, its buffers deferred), with no headroom, and
  the first that fits is allocated.
  Float input takes the tree path when it fits. Packed input (an
  `FDMTBoxcar` with input bits) and an automatic chunk tries the skewed
  chunks 4096 and 2048 (shorter than the block) before the tree when no
  shorter than the 4-byte-state tree's automatic chunk, then the tree, then
  the shorter skewed chunks. The skewed path takes
  the first (chunk, leaf level) that fits from a list in speed order
  (`FDMTCpuEngine::skew_candidates`). A float ring prefers $K = 1$ at 4096, then $K = 2$, then $K = 1$ at 2048
  ahead of $K \ge 3$ at 4096; an 8-bit ring prefers $K = 2$ (its integer
  running sums make the leaves cheap). Chunks of 1024 and below follow.
  An explicit `chunk_nsamps` takes the fastest leaf level that fits it.
  The ring width is known at construction only for an `FDMTBoxcar` with a
  packed configuration (`BoxcarConfig` input bits). A bare `FDMT` is built
  for float input and keeps the float choice ($K = 1$) when it is later fed
  packed blocks, which is slower on them than $K = 2$.
- **GPU:** by building engines (deferred: sized, not allocated) and
  measuring them. A subband search (`FDMTBoxcar`, `subband_depth > 0`)
  takes the first that fits of: direct at the plan's 96 MiB cache-target
  chunk when it has one; direct from chunk 4096 down to `max_boxcar / 8` (at
  least 256); skewed from 4096 down to 256; shorter direct chunks. This is
  a simple rule, not an optimum: a budget that just fits a short direct
  chunk can be slower than a smaller budget on the skewed path.

  Each path's memory grows with the chunk (not linearly: a longer chunk can
  move the direct top's level), so the list is walked in runs of one path:
  one engine rejects a run whose shortest chunk does not fit, else a
  bisection finds its longest fitting chunk (one to about five engines in
  all). Full-band searches and plain `FDMT` keep the automatic chunk
  (fixed 96 MiB cache-target chunk, else 1024) and halve it while over budget.
- **FDMTBoxcar** gives the FDMT the budget minus its own carry, peak,
  candidate and threshold buffers, and halves an automatic chunk again if
  the measured total is still over.
- Raising `max_memory_bytes` switches back to the tree path once it fits.

## Scope and current limits

- **Automatic selection:** valid mode, automatic fusion (CPU:
  `fuse_levels != 0`), and for a subband search a depth that leaves the
  leaf and fused levels below the searched ones (CPU: `niters >= depth +
  5`; GPU: `niters >= depth + 5` with the direct levels at 3). Otherwise
  the tree path is taken, and construction throws if it does not fit the
  budget.
- **Stepper:** `reset()` / `advance()` need whole-block chunks, so they are
  not available on the skewed path.
- **History serialization:** `save_history()` / `load_history()` work on both
  backends. The saved state is the skewed engine's own: the raw input ring,
  the level-F (CPU), target or carried level-$k_{top}$ (GPU) rings and the
  stream position. That is far smaller than the tree history it replaces,
  and a shared engine resumes on the fast path at once. On the CPU the raw
  ring is saved at its own width: while only packed 8- or 16-bit blocks
  have arrived, three samples go into one (8-bit) or two (16-bit) exact
  24-bit integer float words, so the checkpoint of an `FDMT` on the
  `parkes_uwl` plan (8 threads) is 0.46 GiB after 8-bit blocks instead of
  1.37 GiB (float layout). `history_state_size()`
  therefore follows the input (compact, then the float size after a float
  block or before any input); `load_history()` accepts either layout and
  rejects altered words. A buffer is accepted
  only by an engine with the same skewed layout: the same plan and
  `chunk_nsamps`, and on the CPU the same thread count, which can change the
  fusion level. Anything else raises `invalid_argument`, as does a
  tree-format buffer.
- **Switching input type mid-stream** (float and packed blocks on one engine)
  keeps the history. Rows that straddle the switch are recomputed from the
  raw samples with the new block's box-mean convention. The tree instead keeps
  the previous block's convention for rows it had already stored. So for up to
  `dt_max` samples after a switch (and to the end of that chunk), the two
  differ by at most the packed-input rounding (half an LSB per channel), and
  every later sample is identical.
- **Packed input on the GPU skewed path** uses the tree's rounded box means.
  The direct top sums its leaves in a different order than the tree, though,
  so once a level's sums exceed $2^{24}$ units of $2^{-F}$ (as on
  `parkes_uwl`), packed output agrees with the CPU within float rounding
  rather than bit for bit. Float input carries the same caveat as every GPU
  direct path.
