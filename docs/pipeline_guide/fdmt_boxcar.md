# Fused FDMT and boxcar search

`FDMTBoxcar` and `FDMTFFTBoxcar` search normalized waterfalls and return raw
detections. The dedispersed rows are scored while they are still on chip or in
cache, so the DM–time output is never stored. Use them when a boxcar search is
all you would do with that output.

:::{admonition} In short
:class: dmt-summary

- **Normalize first:** zero mean and one known noise sigma for every channel.
  The search does not estimate them.
- **One call per block**, without overlap, and one `drain()` at the end of the
  stream.
- **Keep `max_boxcar` at about 100 ms or less:** wider boxes mostly add
  red-noise candidates.
- **Memory:** set `max_memory_bytes` and leave `chunk_nsamps` automatic.
:::

| | `FDMTBoxcar` | `FDMTFFTBoxcar` |
| :--- | :--- | :--- |
| Transform | time-domain FDMT tree (integer delays) | Fourier-domain FDMT tree (fractional delays by default) |
| Fused into the search | the root merge (the full DM–time plane is never stored) | each overlap-save segment's inverse transform |
| Input | float32, or packed 1/2/4/8/16-bit (exact integer search) | float32, or packed 1/2/4/8/16-bit (converted to float32 `code - input_mean`) |
| Subband search | plan `subband_depth` (any depth below the root), with staggered subbands | full band only |
| Kill mask | yes, in the noise model of every subband row; also per block | yes |
| Latency | none, or `search_latency` samples for subband rows on the skewed path | `output_latency` samples (64 with fractional delays) |

```{image} ../diagrams/light/boxcar_flow.svg
:class: only-light dmt-diagram
:alt: Data flow of one block through FDMTBoxcar: for each chunk, read the channels, run the FDMT tree, screen and score the rows; the FDMT history, boxcar carry and open excursions are kept for the next chunk and block
```
```{image} ../diagrams/dark/boxcar_flow.svg
:class: only-dark dmt-diagram
:alt: Data flow of one block through FDMTBoxcar: for each chunk, read the channels, run the FDMT tree, screen and score the rows; the FDMT history, boxcar carry and open excursions are kept for the next chunk and block
```

## Running a search

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from dmtlib import FDMTPlan, FDMTBoxcar, BoxcarConfig, PeakFindingMode

plan = FDMTPlan(700.0, 1200.0, 256, 4096, 0.001, 512, subband_depth=2)
config = BoxcarConfig(
    max_boxcar=256,
    wtsp=1.5,
    detect_thresh=6.0,
    peak_mode=PeakFindingMode.CONTIGUOUS_PEAK_PER_WIDTH,
)
search = FDMTBoxcar(plan, config, nthreads=8)

# Each block is a normalized float32 array of shape (256, 4096).
for block in blocks:
    result = search.execute(block)
    consume(result.candidates)  # Owned structured NumPy array.
    if result.overflowed:
        report_drops(result.dropped_global, result.dropped_per_dm)
consume(search.drain().candidates)  # end of stream
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
#include <dmt/dmt.hpp>

dmt::plans::FDMTPlan plan(700.0F, 1200.0F, 256, 4096, 0.001F, 512);
dmt::BoxcarConfig config{.max_boxcar = 256};
dmt::algorithms::FDMTBoxcar search(plan, config, true, dmt::Exec::cpu(4));
auto result = search.execute(waterfall); // std::span<const float>
// Consume result.candidates before the next result-changing operation.
auto last = search.drain(); // end of stream
```
:::
::::

- **Configuration.** `BoxcarConfig` is an aggregate in C++ (use designated
  initialisers). In Python it takes keywords, and its fields stay editable until you
  construct the search, which validates them against the plan. `config` and
  `search_plans` return copies: editing them does not change the engine.
- **GPU.** Pass `backend="cuda", device=0` in a CUDA build. NumPy input is staged on
  the device; device arrays (`__dlpack__` / `__cuda_array_interface__`) are read in
  place on `stream=`. Both block until the candidates are on the host. No full root
  plane is copied to the host.

## Input and statistical contract

| | Requirement |
| :--- | :--- |
| Array | finite, contiguous float32 `(nbeams, nchans, nsamps)`, or [packed](#packed-integer-input); Python also takes `(nchans, nsamps)` for one beam |
| Channels | low to high frequency |
| Blocks | consecutive, not overlapping |
| Plan | valid mode; delay grids regular, signed or custom |

A physical DM grid is snapped to integer band delays, and the plan reports the DMs of
those delays.

```{warning}
**The search does not estimate a baseline or RMS.** Prepare the waterfall upstream:
remove the baseline and normalize to zero mean and one known noise sigma for every
channel (`noise_sigma`, default 1). The S/N assumes input noise that is independent
between channels and samples; normalizing alone does not make it so. Channel masking
other than `kill_mask`, common-mode subtraction, temporal filtering and residual
correlations can change the variance and need upstream calibration.
```

Sigma accounts for the actual FDMT box means and temporal covariance, including each
subband's tree lineage. `FDMTPlan.get_effective_sigma_grid(width)` already gives it for
the raw full-band sum, so **do not multiply it by the number of channels**.

### Red noise and wide boxcars

Slow variation that survives upstream (gain drift, baseline wander, zero-DM power, red
noise from the receiver or RFI) makes wide boxes cross the threshold on plain noise, in
every DM row. The search cannot correct for it, so do it upstream:

- **Detrend each channel** before normalizing, on a timescale several times longer
  than the widest box: subtract a running median or mean, or high-pass filter.
  Zero-DM subtraction alone misses drifts that differ between channels.
- **Keep `max_boxcar` at about 100 ms or less** (`0.1 / tsamp` samples) unless the
  input is known to be white on longer timescales. Wider bursts are rare, and every
  extra width adds red-noise candidates.
- **Check on data without a burst.** On white input the S/N distribution follows the
  model at every width; red noise shows up as a tail that grows with width.
- **Protect narrow bursts** with
  [`KEEP_BRIGHTEST_BY_WIDTH`](#candidate-limits). `KEEP_BRIGHTEST` does not help: wide
  red-noise candidates can be brighter than a real burst.

:::{dropdown} Why the search cannot correct for it
:icon: info

The sigma of a width-`W` box assumes white input noise. Slow variation is correlated
over many samples, so a box's real variance grows faster than its sigma, and the excess
grows with `W`. The running state per row is only the last `max_boxcar` samples, so the
search cannot see trends longer than the widest box. Reserving slots for narrow widths
does not replace detrending, which is also what keeps wide bursts detectable.
:::

## Kill masks

Pass `kill_mask=` (Python, keyword-only; C++: the trailing `std::span<const uint8_t>`
constructor argument) to drop channels flagged as RFI: one bool or integer per channel,
low frequency first, **0 for a killed channel**.

- **What it does.** Killed channels read as zero (code 0 for packed input), whatever
  the block holds there, and are left out of every row's noise model and packed mean.
- **S/N stays calibrated** on the channels that remain. A pulse across all `N`
  channels with `k` of them killed scores `sqrt((N - k) / N)` of its unmasked S/N. The
  sigma is `FDMTPlan.get_subband_sigma_grid(..., kill_mask=mask)`.
- **Zeroing channels upstream is not the same.** The noise model still counts them, so
  sigma is too high by `sqrt(N / (N - k))` (5% S/N for a 10% mask).
- **A wholly killed subband** has no noise and never detects.

### A mask per block

A real-time pipeline flags RFI per gulp, so `execute()` also takes a mask for its block:
`search.execute(block, kill_mask=mask)` in Python, `execute(waterfall, kill_mask)` in
C++ (host or device waterfall; the mask is a host span, read before the call returns).

- **Same format** as the constructor's mask, and ANDed with it: keep static zaps in the
  constructor and pass the dynamic flags per call. It applies to every beam and sample
  of the block.
- **No mask** (`None`, an empty span) means the constructor mask alone, not the
  previous block's.
- **The stream carries on.** History, boxcar carry and open excursions survive mask
  changes, and samples keep the mask they were read with. A wholly killed block still
  closes the excursions of the block before it.
- **S/N is exact while the mask stays the same,** and slightly low, never high, just
  after a change: a change adds no false alarms.
- **Packed input** needs an integer `input_mean` for this.
- **Reserve the memory** with `BoxcarConfig(per_call_masks=True)`. The noise tables are
  then checked at construction and counted by `estimate_memory()`. Otherwise the first
  per-call mask makes them, and raises (`ValueError`; C++ `std::invalid_argument`),
  leaving the stream unchanged, if they do not fit `max_memory_bytes`.

:::{dropdown} Variance after a mask change
:icon: info

The endpoints whose input windows reach back before their block, the first `S + W - 1`
of each row (`S` the row's FDMT support with every channel active, `W` the boxcar width),
mix samples read under several masks. They use the variance of the **history mask**: the
block's channels and every channel live within `R = S_max + max_boxcar - 1` samples
before it. For blocks of at least `R` samples that is the OR of the previous and the
current mask.

It is an upper bound of their true variance. S/N there is low by at most
`sqrt(V_history / V_true)`, about `1 - k / 2G` when `k` of `G` similar channels flip.

**Short blocks.** Any block length works, down to one sample, and the memory of the masks
does not grow with the number of blocks a window spans: one timestamp per channel
records when it was last live. Paths with a search latency (the skewed subband search)
keep the blocks a call still searches. When the blocks are shorter than that needs, the
oldest block kept stands for the older ones with a single **catch-all** table (every
channel live within `R` samples before the oldest endpoint still searched), again an
upper bound. Short blocks with masks that change often therefore score most high-DM
endpoints with the history or catch-all variance, and computing the tables of new masks
costs time per call.
:::

:::{dropdown} Mask tables: memory, cost and cache
:icon: info

- **Keep table.** On both backends the FDMT reads killed rows as zero (or the mean code
  under packed per-call masks) from a table of one byte per beam and channel. No backend
  copies the input block, and device and host input under a mask need no block-sized
  staging buffer: `memory_usage.staging` holds only `nbeams * nchans` bytes. Without a
  mask there is no keep table.
- **Noise tables.** On the CPU: the noise model, a few table sets of
  `rows x widths x 8` bytes (16 for packed input), and the keep table if the constructor
  had no mask. On GPUs: the device copies of the tables (the host-side model and tables
  are in `memory_usage.host`).
- **Cost.** The tables of a new mask are computed on the host when it first appears, with
  the instance's `nthreads` (one thread on GPUs). The cost grows with the number of
  searched rows. A change needs a set for the new mask and, unless it only kills or only
  revives channels, one for the OR. The last three masks are cached.
- **Other calls.** `skip_cold_prefix` keeps the constructor mask's warm-up.
  `reset_history()` clears the mask state, and `drain()` pads with the last block's mask.
  `search_plans` (`get_search_plans()`) shows the constructor mask's tables only.
:::

:::{dropdown} Per-block masks on packed input
:icon: info

This holds for Python `search.execute(codes, kill_mask=mask)` with uint8 bytes and C++
`execute(waterfall, kill_mask)`, for host and device input, on both backends and every
screen.

Channels that the block's mask kills, but the constructor's keeps, read the code
`input_mean` instead of 0, which is why it must be an integer. Every window's expected
sum is then exactly the constructor plan's, and only the cutoffs and S/N scales change
with the mask, by the same rules as on float32 input. Without box smearing the
candidates equal those of the float32 search on `code - input_mean`. Channels killed by
the constructor's mask read as code 0. Per-width peaks whose samples use different
tables are ranked by S/N, then by the raw sum.
:::

## Packed integer input

Set `input_nbits` to 1, 2, 4, 8 or 16, and give `input_mean` and `noise_sigma` in the
input's code units. For 8-bit data with mean 127 and standard deviation 12:

```python
config = BoxcarConfig(input_nbits=8, input_mean=127.0, noise_sigma=12.0)
search = FDMTBoxcar(plan, config)
result = search.execute(uint8_block)
```

- **Calibrated.** One mean (it may be fractional) and one sigma for all channels. The
  engine does not estimate them.
- **Fixed.** A constructed engine has one input type. The default is float32
  (`input_nbits=32`, `input_mean=0`).
- **Layout.** `uint8` bytes, also for 16-bit samples. Each channel row takes
  `ceil(nsamps * input_nbits / 8)` bytes and is padded on its own. Sub-byte samples are
  LSB-first, 16-bit samples little-endian; pass a native little-endian contiguous
  `uint16` array as `.view(np.uint8)`.
- **C++** takes `std::span<const uint8_t>` or `DeviceSpan<const uint8_t>` with the same
  layout, on CPU and GPU.
- **`FDMTFFTBoxcar`** takes the same configuration and layout, but has no integer
  search: see [below](#fdmtfftboxcar).

**Speed.** On the GPU, 4-bit input is the fastest at every depth and 8-bit is close to
float32. On the CPU, 4-bit is about as fast as float32, or faster, except on
`cryopaf_low` (see [Performance](#performance)).

:::{dropdown} Packed against float32, in numbers
:icon: info

Search time against float32 input (boxcar suite):

- **8-bit, GPU:** 0.89–0.96× of the float32 time at depth 0 across the four presets, and
  0.92–1.04× across depths 1–3.
- **4-bit, GPU:** 0.73–0.96× at depth 0 (36.4 ms / 551× real time on `meerkat_lband`,
  21.9 ms / 683× on `cryopaf_lband`, 32.1 ms / 522× on `cryopaf_low`) and 0.81–0.96× at
  depth 3 (259–350× real time). It beats 8-bit because tighter value bounds keep more
  tree levels in `uint8`/`uint16`, and it halves the input buffer.
- **8 CPU threads, `meerkat_lband` and `cryopaf_lband`:** 8-bit takes 1.01–1.03× at
  depth 0 and 1.05–1.15× at depths 1–3; 4-bit 0.93–1.03× across depths 0–3. The packed
  search fuses its first tree levels, with `uint16` low levels where bounds fit.
- **CPU, `cryopaf_low` and `dsa_full`:** packed input switches to the compact skewed
  path. On `cryopaf_low` that cuts memory from 1.36 to 0.49 GiB at 2.2× the float32
  time (617–619 ms against 285 ms at depth 0). On `dsa_full` it cuts memory from 3.2 to
  1.2–1.3 GiB and is also faster: by 8–12% at depth 0, and by 4% (8-bit) and 25% (4-bit)
  at depth 3. Pass float input or `chunk_nsamps` to stay on the tree path.
:::

:::{dropdown} Integer arithmetic and thresholds
:icon: info

- **Exact sums.** The packed search keeps exact dyadic FDMT weights, sums, merge histories
  and boxcar prefixes in uint64. It does not add the level-0 rounding used by the packed
  `FDMT` API, which preserves a linear expected baseline and avoids a
  distribution-dependent rounding bias when only input mean and sigma are known. Its
  numerical reference is float-input FDMT on centered codes, subject to float precision.
- **Thresholds** include the expected baseline and are rounded up to inclusive integer
  cutoffs. Per-width peak comparisons remain integer until emission; across-width
  reduction evaluates normalized S/N at threshold crossings, because different widths
  have different baselines and noise scales.
- **Tree state.** Accumulator bounds are checked at construction, including prefix
  workspace. The state is uint32 when the plan bounds every tree value below 2^32, else
  uint64.
- **GPU.** Levels 0–3 come directly from integer running sums and, where the plan allows,
  the upper levels' rows are summed straight from a lower level (the
  [direct levels](performance.md#direct-levels-cuda-many-delays-per-channel) of the float
  transform), all in exact integers.
:::

## Search settings

### Widths

Widths start at 1 and end at `max_boxcar`. Each next width is
`max(previous + 1, ceil(previous * wtsp))`.

| `wtsp` | Bank |
| :--- | :--- |
| `2` | powers of two; `max_boxcar=9` gives 1, 2, 4, 8, 9 |
| `1.5` | a denser geometric grid |
| `1` | every integer |

- **Full resolution.** Every width is searched at the original time resolution, without a
  32-filter cap. `dmtlib.generate_box_width_trials(max_boxcar, wtsp)` returns the bank.
- **Tuned up to 4096 samples** (262 ms at 64 µs). Wider boxes, up to 2^20 samples, give
  exact results with no speed promise, in banks of at most 4096 widths (so `wtsp` must
  exceed 1).
- **Memory.** Each DM row carries `max_boxcar` samples, counted in the budget.
- **Pulses much wider than about 100 ms:** downsample the data in time and search
  narrower boxes. It is much faster, and
  [red noise](#red-noise-and-wide-boxcars) grows with the width.

:::{dropdown} Wide boxes on a GPU
:icon: info

Beyond 4096 samples the prefix rings move from shared to device memory. The same happens
below 4096 on GPUs with little shared memory per block, after the search first drops the
width screen and then uses smaller blocks. The search path then ends in `(boxcar: ...)`.
:::

### Trapezoid filters

`use_trapezoid=True` replaces the boxcar of each width `W >= 3` with a trapezoid of the
same full width: an edge of `w_edge = (W + 1) // 4` samples at weight 1/2 on each side of
a flat core at weight 1.

- **It matches** pulses with soft edges, or not aligned with the sample grid. A narrow
  pulse that straddles samples gains about 6% S/N (the off-phase `[0.5, 1, 0.5]` profile
  at `W = 3`).
- **It costs** about 5% on a flat pulse aligned with the boxcar (`W = 8`).
- **Calibrated.** The noise model includes the taper exactly, so S/N scale and thresholds
  are unchanged. The reported `width` is the full support `W`.
- **Same number of filters.** The trapezoids replace the boxcars (the default); they are
  not searched alongside them. Packed input works too, with the filter weight
  `2 (W - w_edge)` in the integer thresholds.

### Peak modes

| `peak_mode` (`PeakFindingMode`) | Emits |
| :--- | :--- |
| `CONTIGUOUS_PEAK_PER_WIDTH` | one peak per contiguous excursion above threshold, for each DM and width |
| `CONTIGUOUS_PEAK_ACROSS_WIDTHS` | one peak per contiguous excursion of the highest S/N across widths, with the winning width |
| `ALL_ABOVE_THRESHOLD` | every DM, width and endpoint above threshold |

- **Ties.** Comparisons use `>=`. Equal peaks select the earliest endpoint, then the
  narrower width.
- **Raw detections.** There is no gap bridging, across-DM clustering, subband
  deduplication or rate limiting.
- **Indices.** `peak_sample`, `begin_sample` and `end_sample` are absolute uint64 stream
  indices of **trailing-window endpoints**; the end is inclusive. For width `W`, the
  filter at endpoint `t` covers `[t-W+1, t]` and is centred on `t - (W-1)/2.0`. Excursion
  bounds describe endpoints, not the union of their input windows.

### Width screen

`screen_mode` (`dmtlib.BoxcarScreenMode`, C++ `dmt::BoxcarScreenMode`) selects how quiet
tiles are rejected before the widths are scored. Leave it on `AUTO`: every mode is
lossless and emits identical candidates, up to `max_boxcar` $2^{20}$.

| Mode | Screen | Default on |
| :--- | :--- | :--- |
| `AUTO` | the fastest of the backend | everywhere |
| `KADANE` | a biased Kadane scan per bucket of widths | CPU |
| `PREFIX` | a prefix sum against a running minimum, per group of widths | GPU |
| `NONE` | none: scores every width on every tile | |

:::{dropdown} How the screens and the scorer work
:icon: info

Both backends score rows tile by tile and run full peak bookkeeping only on tiles with a
threshold crossing or an open excursion; on noise, almost every tile stops after Stage 1.

- **`KADANE`** splits the width bank into up to three convex-hull buckets and runs a biased
  Kadane scan per bucket (plus a bounded `LagWindow` for `{1, 2, 1}` trapezoid edge lags). A
  bucket that never reaches its cut cannot cross any filter threshold in it; quiet tiles
  skip the Stage-2 prefix sums. It screens sparse banks (`wtsp >= 1.5`) and trapezoids
  equally well.
- **`PREFIX`** bounds groups of widths with $w_{\mathrm{hi}} < 2 w_{\mathrm{lo}}$ by the
  running prefix sum at `t` minus a sparse-table range minimum over
  $[t - w_{\mathrm{hi}}, t - w_{\mathrm{lo}}]$. Widths are grouped only on dense banks
  (`wtsp=1`), where groups plus range-minimum levels are fewer than half the widths;
  `wtsp >= 1.5` and trapezoids stay ungrouped.
- **CPU (`AUTO` $\to$ `KADANE`).** Batches of rows are transposed in SIMD registers
  (`float32`, or exact clamped `int32` for packed input when bounds fit) across 256-sample
  tiles and scanned by the multi-bucket Kadane gate. Quiet tiles never build a Stage-2
  prefix array; only rows whose gate fires or that carry an open excursion build lazy
  `double` (`uint64` for packed input) running prefixes and run exact `score_tile`
  bookkeeping. Explicit `PREFIX` / `NONE` instead slide `double` / `uint64` prefixes across
  1024–4096 sample tiles.
- **GPU (`AUTO` $\to$ `PREFIX`).** One thread block per (beam, DM) row. The prefix of each
  1024-sample tile is a warp-shuffle scan into a float32 ring in shared memory (a power of
  two of at least `max_boxcar + 1024` entries), rebased after every tile so values stay near
  the magnitude of one tile, with sparse range-minimum screening on dense banks. Width and
  threshold tables are staged in shared memory, and tiles with a crossing or an open
  excursion run the exact ordered run summaries. Explicit `KADANE` runs a warp/block
  tropical-monoid Kadane gate before Stage-2 prefix scoring.
:::

```{note}
Candidate semantics match across backends; S/N is compared with tolerances, not promised
bit-identical. Arithmetic near an exact threshold or near-equal peak can affect selection.
```

## Candidates along the stream

| Call | Searches | Open excursions | Afterwards |
| :--- | :--- | :--- | :--- |
| `execute(block)` | the new samples, except the last `search_latency` | stay open | carry on |
| `drain()` | the samples still behind the latency | emitted | `execute()` raises until `reset_history()` |
| `drain(block, n_tail=n)` | a short last block: pass it whole, with its data length `n` | emitted | as `drain()` |
| `flush()` | nothing more | emitted, and split there if the input continues | carry on |
| `reset_history()` | nothing | discarded, with all histories | restarts at sample 0 |

- **End the stream with one `drain()`,** not `flush()`, which leaves the last
  `search_latency` samples unsearched.
- **Cold start.** Windows are skipped until their complete FDMT support and boxcar
  lookback are available, which can span several blocks. `skip_cold_prefix=False`
  searches the zero-padded response with the stationary sigma table, which does not
  describe it.
- **Across blocks.** Boxcar carry and pending peaks survive chunk and block boundaries, so
  a returned peak may refer to an earlier block.
- **Watermark.** An excursion is emitted only when it ends, however long that takes. To
  release grouped candidates, use `candidate_frontier`, not a fixed lag.

:::{dropdown} Details of `drain()` and `flush()`
:icon: info

- **Latency.** The samples behind it are the last `search_latency` of the skewed subband
  search, or the last `output_latency` of `FDMTFFTBoxcar` with fractional delays; none
  otherwise (C++ `get_search_latency()`, `get_output_latency()`).
- **`drain()`** emits no candidate past the last sample. The padding of a short last block
  reads as zero. A narrow candidate that `max_candidates` evicts during `drain()` is not
  recovered.
- **`flush()`** adds no samples, and repeated flushes return nothing more.
- **`searched_nsamps`** (C++ `get_searched_nsamps()`) gives the samples every row has
  searched so far.
:::

:::{dropdown} The candidate frontier
:icon: info

Nothing limits how long an excursion stays open, so a later call can return a candidate far
older than `dt_max + max_boxcar` samples (persistent RFI, a long bright event).
`candidate_frontier` (C++ `get_candidate_frontier()`) gives the oldest `begin_sample` a
later call can still emit, or `searched_nsamps` when no excursion is open.

- It never decreases between resets. After `flush()` or `drain()` it reaches the full
  searched frontier, and `reset_history()` sets it to 0.
- With `ALL_ABOVE_THRESHOLD` it equals `searched_nsamps` (minus
  `FDMTPlan::get_level0_causal_delay()`, clamped at 0, when `chan_dm != 0`).
- After device calls, synchronise their stream before reading it.
- `FDMTFFTBoxcar` has the same method.
:::

## Subbands

The plan's `subband_depth` sets the search depth (default 0: full band only; it must be
below `plan.niters`). Depth `k` searches the `2**k` equal subbands the tree already
computes, plus `2**k - 1` **staggered** ones of the same width centred on their boundaries.

```{image} ../diagrams/light/subbands.svg
:class: only-light dmt-diagram
:alt: Tree and staggered subbands of a 1152-channel band at depths 0 to 3, with a 200-channel burst that straddles tree subband edges and fits inside one staggered quarter
```
```{image} ../diagrams/dark/subbands.svg
:class: only-dark dmt-diagram
:alt: Tree and staggered subbands of a 1152-channel band at depths 0 to 3, with a 200-channel burst that straddles tree subband edges and fits inside one staggered quarter
```

- **Why staggered.** A narrowband burst on a boundary is split between two tree subbands. A
  200-channel burst anywhere in a 1152-channel band keeps at worst 0.42 of its matched S/N
  with tree subbands to depth 2, 0.72 with the staggered ones added, and 0.83 to depth 3.
- **What they cost.** A staggered subband is one extra merge of two adjacent subbands from
  the level below that have different parents: about one merge level's work, not a separate
  dedispersion.
- **Duplicates.** Overlapping subbands detect the same burst more than once. Group
  candidates downstream, for example by time and DM, keeping the highest S/N.
- **Candidate fields.** `subband_level` (the depth), `subband_idx` (tree subbands first,
  then staggered ones), `flags` (with `CANDIDATE_FLAG_STAGGERED`), half-open input channel
  extents and physical frequency edges. All planes share the candidate buffer.

:::{dropdown} Subband widths, noise and fusion
:icon: info

- **Widths.** The tree halves the band top-down, so the subbands at any depth differ by at
  most one channel (exactly equal when the depth divides the channel count: 1152 channels
  stay equal down to 9-channel subbands). In the diagram the halves have 576 channels, the
  quarters 288 and the eighths 144; the staggered half is [288, 864) and the staggered
  quarters [144, 432), [432, 720) and [720, 1008).
- **Noise.** Each row's sigma follows its own channels and tree lineage.
- **Fusion.** The lower tree is still fused into channel groups on the CPU and GPU, but only
  below the lowest level that holds staggered subbands (`plan.max_fuse_levels`), since a
  staggered merge crosses group boundaries.
:::

### Subband DM grids

A narrow subband sweeps less, so it needs fewer DM trials than the tree computes for it.
`FDMTPlan(..., subband_max_snr_loss=0.1)` (off at 0) scores only the rows a subband needs
at that loss.

- **It saves** scored rows, and with them the boxcar's carried samples and the scoring
  time. The tree's own rows are unchanged, the full band is never pruned, and building the
  plan takes longer (one grid per subband).
- **It loses** on average 1–4% more S/N on pulses confined to one subband. The worst ones
  lose up to about 1.5 times `subband_max_snr_loss` (0.10–0.15 at 0.1, on CRYO-PAF,
  CRYO-PAF L-band and MeerKAT L-band).
- **For a firm bound,** ask for about 0.65 times the loss you can accept.

:::{dropdown} How the rows are chosen
:icon: info

Each staggered subband gets its own `generate_dm_grid` trials at that loss (one-sample
pulses), and the search scores only the tree-subband rows nearest such a grid; the tree
still computes every row its parents need. Each plane lists the subband trials it scores in
`coord_indices` (the plan grid's `search_rows`), and `dm_idx` indexes the plane's own
`dm_grid`.

The grids inherit the limits of `generate_dm_grid`'s S/N model: narrow subbands are dominated
by intra-channel smearing, where it is optimistic.
:::

## Candidate limits

`max_cands_per_dm` caps every plane, beam and DM row per call (0 removes the cap), and
`max_candidates` caps the whole call. `overflow_policy` decides what survives:

| `OverflowPolicy` | Keeps | Mind |
| :--- | :--- | :--- |
| `DROP_NEW` (default) | first come, in practice the earliest candidates of the call | an RFI storm at the start of a block can hide a bright burst later in it |
| `KEEP_BRIGHTEST` | exactly the highest S/N, per row and then per call (or per plane, with `max_candidates_per_plane`) | `max_cands_per_dm` must be in 1..1024; each row stores that many, in the budget |
| `KEEP_BRIGHTEST_BY_WIDTH` | the same, with half of every quota reserved for narrow boxes (`width^2 <= max_boxcar`) | the per-row store doubles |

- **Counting.** `total_detected = emitted_count + dropped_per_dm + dropped_global` counts
  closed excursions (points in `ALL_ABOVE_THRESHOLD`). The counters reset at every execute
  or flush call.
- **After saturation** scanning and history updates continue. The order of parallel
  candidates is unspecified.
- **Fewer candidates in a storm:** `CONTIGUOUS_PEAK_ACROSS_WIDTHS` emits one candidate per
  excursion instead of one per width, which cuts the count by about the number of widths.

:::{dropdown} How the brightest are kept
:icon: info

- **Ties** go to the earlier peak sample, then beam, subband, DM row and width, so the result
  is deterministic.
- **Keep the per-row cap small** (Python defaults to 16 with this policy): 4096 per row would
  be about 47 GiB on the `parkes_uwl` depth-4 search (384 839 rows × 4096 × 32 bytes; on the
  CPU an entry is a full candidate).
- **On GPUs** the scoring kernel fills the stores, and a radix select picks the global
  brightest when they can exceed `max_candidates`.
- **By width.** Every quota is split at the geometric midpoint: `ceil(cap / 2)` slots for
  narrow and `floor(cap / 2)` for wide boxes, and unused ones are lent to the other side. It
  applies per row (whose store is `2 × max_cands_per_dm`), then per plane or call, and in
  `drain()` and `CohFDMTBoxcar`.
:::

## Planning memory

| Argument | Sets | Advice |
| :--- | :--- | :--- |
| `max_memory_bytes` | the only memory setting; default 10 GiB | what you give dmt on your machine or card |
| `nsamps` (plan) | your I/O unit: input memory, latency, and what one call covers (`max_candidates`, per-block masks) | any length works; the search's own memory does not depend on it |
| `chunk_nsamps` | an expert override | leave it at 0; a forced chunk can raise where the automatic one fits |

To plan, estimate before you build (nothing is allocated):

```python
est = dmtlib.FDMTBoxcar.estimate_memory(
    plan, config, backend="cuda", max_memory_bytes=budget)
est.usage.budgeted   # what dmt holds on the device
est.chunk_nsamps, est.selected_path, est.search_latency
low = dmtlib.FDMTBoxcar.estimate_minimum_memory(plan, config, backend="cuda")
low.max_memory_bytes # the smallest budget that builds
```

- **Your total** is `est.usage.budgeted` plus your own input blocks (and, on a GPU,
  `est.usage.host` of host memory).
- **To need less,** lower `max_boxcar` (each searched row carries that many samples) or raise
  `subband_max_snr_loss`. Both change what is searched. Packed input also needs less.
- **`est.search_latency > 0`** means the [skewed path](skewed_window_fdmt.md): subband rows
  return their candidates up to that many samples later, about when the full-band search
  would report the same burst. The candidates and S/N are the tree path's.
- **The same candidates on every configuration,** to float precision.
  (`FDMTFFTBoxcar` with fractional delays differs a little more: see
  [below](#fdmtfftboxcar).)
- **A larger budget is not always faster.** The path and chunk come from a short list in
  measured speed order, without a timing trial, and in narrow windows a budget first fits a
  short chunk of the faster path.

The budget rules, and what is not counted, are in {ref}`memory budget <memory-budget>`.
Nothing allocates during the stream.

:::{dropdown} Example: a Parkes UWL search, depth 4
:icon: info

6656 channels at 64 µs, DM 100–1100 on the piecewise Levin grid at tolerance 1.6 (3135
trials), `max_boxcar` 4096, 8-bit input, 65536-sample blocks; estimates for an RTX 6000 Ada. This
plan is smaller than the `parkes_uwl` benchmark preset (12 002 trials), which takes the
skewed path at 10 GiB.

| Budget | Path |
| :--- | :--- |
| 10 GiB (default) | direct, no search latency |
| below 8.8 GiB | skewed, with a latency of 138 786 samples (8.9 s) |
| 3.35 GiB | the minimum, also at 262144-sample blocks |

The minimum falls to 2.03 GiB with `max_boxcar` 1536, and to 1.41 GiB with
`subband_max_snr_loss` 0.2 as well. Float input needs at least 5.54 GiB.
:::

:::{dropdown} When a search takes the skewed path
:icon: info

GPU subband searches take it when the budget gives it. CPU subband searches on packed input
take it first when its chunk is no shorter than the tree's automatic chunk (it is faster
there on `parkes_uwl` at 64 and 256 µs). How the path and the chunk are chosen is in
[skewed windows](skewed_window_fdmt.md#memory-budget-and-chunk-length).
:::

:::{dropdown} What the instance holds
:icon: info

- The FDMT state and history.
- Each searched row's `max_boxcar` carried samples (float32, or uint32 for packed input when
  every tree value fits 32 bits) and pending peaks.
- The candidate buffers and a bounded scoring workspace. The root merge is fused into
  scoring, and the intermediate subbands are searched in their FDMT buffers before the next
  merge.
- On a GPU, a `beams x nchans x chunk` buffer that copies host input one chunk at a time,
  reserved at construction and counted in the budget (`parkes_uwl`, chunk 4096: 26 MiB for
  8-bit, 104 MiB for float32).

`memory_usage` reports these categories. `budgeted` is the part that `max_memory_bytes`
bounds: everything on the CPU, device memory on a GPU, where the host plan copies, host result
storage and the per-call mask noise model are in `host` (included in `total`). Python's owned
output copies are not counted.

On a GPU, construction (never an estimate) checks the chosen configuration against the free
memory of the device and raises `MemoryError` (C++ `std::bad_alloc`) before it allocates
anything.
:::

## Performance

```{image} ../../bench/results/plots/light/boxcar_cost.png
:class: only-light
:alt: Time per block of FDMT, of FDMTBoxcar over the full band and of FDMTBoxcar at subband depth 3, for float32 and 4-bit input on four presets, CPU and GPU
```
```{image} ../../bench/results/plots/dark/boxcar_cost.png
:class: only-dark
:alt: Time per block of FDMT, of FDMTBoxcar over the full band and of FDMTBoxcar at subband depth 3, for float32 and 4-bit input on four presets, CPU and GPU
```

Time per block on noise, with warmed histories, on the
[benchmark machine](../benchmarks.md), at each preset's reference point with widths up to
100 ms. The `FDMT` bars write the DM–time plane.

- **The full-band search is almost free:** it adds 3–12% to the float32 transform on the GPU,
  where it saves storing the root merge, and up to 4% on the CPU.
- **Subband depth 3** (64–163 MHz subbands) takes 1.6–2.6× the transform time on the GPU and
  1.7–1.9× on the CPU.
- **Options not in the figure:** every integer width (`wtsp=1`) costs 2–4% more on the GPU and
  up to 17% on the CPU. `use_trapezoid=True` adds 2% at full band and 17% at depth 4 on the
  GPU.

The `parkes_uwl` depth-4 search is on the [Benchmarks](../benchmarks.md#parkes-uwl-search)
page.

:::{dropdown} Why the full band is cheap, and what the screen saves
:icon: info

- **Full band.** On the GPU the saved root merge costs about as much as scoring a dozen
  widths. On the CPU the scorer is a separate pass over each chunk.
- **Screen.** On a 4-bit wide-band depth-4 search (studies `gpu_boxcar_screen` and
  `cpu_boxcar_screen` in `bench/results/studies/`), `screen_mode="auto"` gives a 2.5× GPU and
  20× CPU speedup at threshold 6, and still 2.0× GPU / 6.2× CPU at threshold 4 with about
  $10^6$ detections per block.
- **Memory in the results.** `working_bytes` is the allocation plus the input block, not
  process RSS.
:::

## FDMTFFTBoxcar

```python
from dmtlib import FDMTPlan, FDMTFFTBoxcar, BoxcarConfig

plan = FDMTPlan(704.0, 1216.0, 512, 32768, 512e-6, dm_grid=dm_trials)
search = FDMTFFTBoxcar(plan, BoxcarConfig(max_boxcar=195, wtsp=1.5),
                       backend="cuda")
for block in blocks:
    consume(search.execute(block).candidates)
consume(search.drain().candidates)  # searches the last output_latency samples
```

`FDMTFFTBoxcar` takes the same `BoxcarConfig`, returns the same candidates and result views,
and has the same streaming, flush and overflow rules. It differs in these points:

- **Full band only** (plan `subband_depth=0`).
- **Latency.** With fractional delays a block searches the input samples
  `[block_start - 64, block_end - 64)`. `output_latency` reports the lag (0 with
  `fractional_delays=False`; also `search_latency`, as on `FDMTBoxcar`). Candidate sample
  indices are still input-stream indices.
- **End of stream.** `drain()` searches the last `output_latency` samples.
- **Blocks.** With fractional delays, blocked and unblocked runs differ by the truncation of
  the interpolation kernel (below 0.5% of the row peak), so a near-threshold point can move
  between them. With integer delays they agree to float rounding.
- **Memory** depends on the block length, because it transforms whole blocks. The
  `parkes_uwl` plan needs more than the default 10 GiB, except for 8-bit input on the CPU.

:::{dropdown} How FDMTFFTBoxcar works
:icon: info

- **Scoring.** It runs `FDMTFFT` in valid mode and hands the DM rows of each overlap-save
  segment to the scorer straight from the inverse transform. On the GPU the scorer reads the
  cuFFT output buffer in place of the copy into a DM–time plane; on the CPU it scores one
  beam's segment from a buffer of `ndm × segment` samples.
- **Noise model.** A merge's shift, integer or fractional, is an all-pass operation: it leaves
  each channel's noise spectrum unchanged. A row's boxcar variance therefore depends only on
  its channels' level-0 boxes, as for `FDMTBoxcar`, and the same analytical sigma applies.
  Channels with `kill_mask[c] = 0` read as zero and are left out of it.
- **Look-ahead.** The fractional-delay transform needs 64 samples of it. Cold windows also wait
  for the interpolation guard behind each row's support, and the padding of a short last block
  (`drain(block, n_tail=n)`) reads as zero.
- **Packed input.** Each packed block is decoded as the float rows `code - input_mean` inside
  each overlap-save segment, producing the same candidates bit for bit without a full-block
  float32 copy.
- **Why no subbands.** The engine inverse-transforms only each segment's root rows. Searching
  subbands would need every searched level's rows too, each an extra inverse transform.
:::

:::{dropdown} FDMTFFTBoxcar and the memory budget
:icon: info

Over the {ref}`memory budget <memory-budget>` the overlap-save segments are shortened (each try
halves the transform length; `chunk_nsamps` reports the segment), which changes the rows as
blocking does: they move by a few hundredths of sigma. On a GPU one host block, float or packed,
is staged on the device inside the budget.

The `parkes_uwl` plan (64 µs, `max_snr_loss = 0.10`, 32 768-sample blocks, `max_boxcar = 1562`,
`wtsp = 1.5`) needs at least 14.14 GiB on 8 CPU threads and 15.34 GiB on the GPU for float32
input, and 9.42 and 10.01 GiB for packed 8-bit input.
:::

## C++ and device pipelines

On GPU backends, `execute(DeviceSpan<const float>, Stream)` and `flush_device(Stream)` return
asynchronous device views.

- **Counts.** The candidate span has capacity `max_candidates`, not the emitted length. Its
  one-element `counts` span contains `CandidateCounts`: consume the first `emitted_count`
  candidates after stream completion.
- **To the host.** `copy_result(stream)` waits and returns a host view of the latest result.
- **Lifetime.** Device and host views are engine-owned and invalidated by the next
  result-changing operation. Python arrays own copies.
- **Streams.** Order operations on one stream, and synchronize before changing streams on an
  instance. Instances are not safe for concurrent calls.
- **Blocking.** Host execute/flush calls block; GPU `reset_history()` is ordered asynchronously
  on its supplied stream. CPU engines reject device calls.
- **Allocation.** GPU host-input staging is reserved at construction. Warm CPU execution and
  flush allocate no working memory.

## Tests and benchmarks

CPU tests compare against materialized FDMT (or FDMT-FFT) and independent direct float64 window
sums, impulse-response energy, Gaussian noise, streaming boundaries, overflow and allocation
checks. GPU tests are tagged `[gpu][boxcar]`.

:::{dropdown} Building and running the GPU tests
:icon: info

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDMT_GPU=CUDA -DDMT_BUILD_TESTING=ON -DDMT_BUILD_PYTHON=OFF
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
for bin in dmt_tests dmt_internal_tests; do
  compute-sanitizer --tool memcheck "build-cuda/tests/cpp/$bin" '[gpu][boxcar]'
  compute-sanitizer --tool racecheck "build-cuda/tests/cpp/$bin" '[gpu][boxcar]'
  compute-sanitizer --tool synccheck "build-cuda/tests/cpp/$bin" '[gpu][boxcar]'
done
```
:::

:::{dropdown} Running the benchmarks
:icon: info

Build with `DMT_BUILD_BENCHMARKS=ON`. The FDMTBoxcar benchmarks are the `boxcar` suite of
`dmt_bench_suite`, at the reference point of each preset (`bench/README.md`) with widths up to
100 ms (`max_boxcar = floor(0.1 s / tsamp)`) and the default memory budget:

```bash
python bench/scripts/run_suite.py --suite boxcar \
    --config meerkat_lband          # or cryopaf_lband, cryopaf_low, dsa_full, parkes_uwl
```
:::

```{seealso}
- [Noise calibration](noise_calibration.md): the exact per-trial sigma.
- [Benchmarks: Parkes UWL search](../benchmarks.md#parkes-uwl-search).
- [Streaming and history](streaming_and_history.md).
```
