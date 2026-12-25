# Streaming and history

Engines keep a short history between calls, so a dispersed pulse that crosses
a block boundary is not cut in two. You can cut a stream into blocks anywhere.

## FDMT in `mode="valid"`

**Rules:**

- **One engine, one call per block.** Each `execute()` (or stepper `reset()`)
  consumes one block and returns `nsamps` outputs (`plan.dmt_nsamps`).
- **Contiguous, non-overlapping blocks.** Don't overlap blocks yourself; the
  history supplies the past. Concatenated outputs equal one full-mode
  transform of the whole stream: bit for bit, or within float rounding on the
  paths named under "Output" below.
- **Any block size.** `nsamps` may be smaller than $\Delta t_{\max}$; the
  history then spans several blocks. Pick it for latency and throughput.
- **The first block starts cold.** After construction or `reset_history()`
  the history is zero, and the first `fdmt.startup_samples` outputs (C++
  `plan.get_startup_samples()`) are partial sums. They are written, not
  withheld: mask or drop them. This is usually
  $\max(|\Delta t_{\min}|, |\Delta t_{\max}|)$, slightly more for FDMT-FFT.
- **Finish a stepped block before the next.** Otherwise the engine raises (see
  {ref}`stepper rules <stepper-rules>`).

```{warning}
Call `reset_history()` when the stream breaks (a new observation, dropped
data), **never between consecutive blocks**.
```

`mode="full"` and `mode="roll"` keep no history; each block stands alone.

### Blocks and chunks

A block (`nsamps`) is what one `execute()` consumes. Inside it the engine runs
the tree in chunks of `chunk_nsamps`, joined by the same history, so the
working state is sized by the chunk, not the block.

- **Default chunk.** The longest power of two ≥ 2048 whose state fits in
  2 GiB, capped at `nsamps`, and shorter on a GPU when that keeps the state
  within a fixed 96 MiB cache target. For a 512-channel, DM 3000 plan with
  32 768-sample blocks on the CPU, the tree state is 8.1 GiB for the whole
  block and 1.0 GiB with the automatic 4096-sample chunk.
- **Output.** Bit-identical for any chunk on the CPU tree and with an explicit
  `fuse_levels`. Two paths the engine picks by itself are exact for packed or
  integer-valued input while the sums stay below $2^{24}$ units, and
  otherwise agree within float rounding: automatic GPU *direct levels* (for
  plans with many delays per channel, the GPU sums some tree levels directly),
  and the *skewed-window path* (a low-memory path the engine picks for very
  large plans).
- **Stepper.** It runs whole blocks: construct it with `chunk_nsamps=nsamps`.

:::{dropdown} What the history holds
:icon: info

Both parts are kept per beam.

- **Level-0 input history** (`plan.history_size`, C++ `get_history_size()`):
  the last `dt0_max` samples of every channel, `nchans × dt0_max` floats.
- **Tree history** (`plan.tree_history_size`): the last `delay` samples of
  each merge node's head input (overlap-save, node by node). A ring buffer on
  the CPU, double-buffered on a GPU.
:::

### Candidate frontier

`FDMTBoxcar` and `FDMTFFTBoxcar` return a candidate when its excursion ends,
possibly many blocks after it began. `get_candidate_frontier()` is the oldest
`begin_sample` a later call can still return. Release or group candidates
older than it, instead of waiting a fixed lag (see the
[Python API](../api/python_api.md)).

## DDMT

`DDMT`, `SDMT` and `DDMTFFT` always stream. For `DDMT` and `SDMT`, the history
is the raw input tail, the last $\Delta t_{\max}$ samples of every beam and
channel; `DDMTFFT` keeps overlap-save FFT guard segments instead.

- **Withheld samples.** Incomplete samples are withheld, not written:
  `get_output_nsamps(n)` is `n - max_delay` on a cold start, `n` once warm.
- **Exact.** For `DDMT` and `SDMT`, concatenated outputs equal one call on the
  whole stream, bit for bit (`DDMTFFT` uses FFT guard segments and matches one
  whole-stream call within floating-point / NUFFT tolerance).
- **Time reference.** Output sample `k` is the pulse arriving at `plan.f_ref`
  at input sample `k + plan.time_offset`.
- **One history for every overload.** Channel- and time-major input (on a
  packed plan), and host and device input, share it; you can mix them in one
  stream. Float or packed is fixed by the plan's `nbits`.
- **GPU.** The history stays on the device. `DDMT` and `SDMT` stream
  host-memory calls through the device in parts. `DDMTFFT` copies them one beam at a
  time, and transforms in overlap-save segments that keep it within the
  {ref}`memory budget <memory-budget>`.
- **Snapshots.** `save_history()` works at any point of the stream, also before
  the history is full. `DDMT` and `SDMT` snapshots are interchangeable.

## Several streams through one engine

To run many beams through one engine, give each a `BeamState`:
`create_beam_states()` makes them and `execute_batch()` runs them, on every
intensity engine, including `FDMTBoxcar` and `FDMTFFTBoxcar` (see
[multi-beam searches](multibeam.md)).

`save_history()` and `load_history()` are the lower-level snapshots of the
engines that return a DM–time plane. Use them to checkpoint a stream, to move
it between CPU and GPU, or to swap streams by hand:

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
histories = {}

def process(beam_id, block):
    if beam_id in histories:
        fdmt.load_history(histories[beam_id])
    else:
        fdmt.reset_history()
    out = fdmt.execute(block)
    histories[beam_id] = fdmt.save_history()
    return out
```
:::
:::{tab-item} C++
:sync: cpp

```cpp
std::vector<float> beam0(fdmt.history_state_size());
fdmt.save_history(std::span<float>(beam0));
fdmt.load_history(std::span<const float>(beam0));
```
:::
::::

- **Size.** Only the history is saved (`history_state_size()` floats), not
  the working buffers.
- **Portable.** CPU and GPU use the same format, so a stream saved on one
  continues on the other. Chunk length, `fuse_levels` and thread count don't
  change it.
- **Checked.** `load_history()` raises (`std::invalid_argument`, Python
  `ValueError`) on a buffer from a different DM grid or tree, beam count, box
  smearing or skewed-window layout, and on one without a header, such as a
  zeroed buffer. Start a new stream with `reset_history()`.
- **`CohFDMT`** is stateless across blocks and needs none of this.
- **For beams that arrive together**, `nbeams > 1` processes them in one call
  (see [multi-beam searches](multibeam.md)).

:::{dropdown} Format details and GPU caveats
:icon: info

- **Device memory.** The C++ `DeviceSpan` overloads are asynchronous on the
  given stream, except that `load_history()` first copies the header to the
  host to check it. The host overloads copy synchronously.
- **Skewed-window path.** Large plans that run on it save that engine's own,
  much smaller, backend-specific state. Only an engine with the same plan and
  `chunk_nsamps` (on the CPU also the same thread count) accepts it. On the
  CPU, 8- and 16-bit input is kept at its own width while only packed blocks
  have arrived, so the size changes: ask `history_state_size()` at each save
  (Python `save_history()` does).
- **GPU direct levels.** They keep state the saved format does not hold. After
  `load_history()` the engine runs the plain tree (same output) until that
  state refills, which takes up to nearly the whole sweep of the largest DM.
  If that cost matters, give each stream its own engine.
:::

```{seealso}
[Periodicity searches](periodicity.md) for what the startup ramp does to a
power spectrum.
```
