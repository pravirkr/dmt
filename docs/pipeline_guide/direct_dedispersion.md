# Direct dedispersion (DDMT and SDMT)

`DDMT` and `SDMT` evaluate the exact integer delay-and-sum

$$
O[b, d, t] = \sum_{c \in \mathcal{A}} X\bigl[b, c, t + \Delta(d, c)\bigr]
$$

on arbitrary non-negative DM grids (uniform, S/N-loss, or custom unsorted) and
bit widths (`1`, `2`, `4`, `8`, `16`-bit unsigned packed LSB-first, or
`float32`). Unlike tree-based FDMT, streaming memory scales as
$\mathcal{O}(N_{\text{beams}} N_{\text{chan}} \Delta t_{\max})$ and does not
grow with $N_{\text{DM}}$.

## Execution architecture

```text
  DDMTPlan (lazy delays: O(N_DM + N_chan) host memory)
     │
     ▼
  Two-segment stream view: [ history tail (<= max_delay) | current block ]
     │
     ├── GPU host calls: double-buffered slabs of up to 64 MiB (at least 1
     │                   beam), outside max_memory_bytes; auto-gulp shortened
     │                   to fit where it can (explicit gulp used as given)
     │
     └── Internal DM sort (restored on output write via dm_order)
            │
            ├── DDMT
            │     ├── 1/2-bit (large band): full-depth Harley-Seal bit-sliced CSA
            │     ├── 4/8-bit: narrow uint8/uint16 SWAR (GPU) / AVX-512BW+AVX2 (CPU)
            │     └── 16/32-bit: tiled SMEM / vector delay-and-sum
            │
            └── SDMT
                  ├── Two-level exact subband sharing (4-ch L1 -> 16-ch L2)
                  └── Falls back to DDMT when op-ratio does not pay
```

## Bit-width kernels and path selection

Inspect the chosen path on any engine instance with `engine.selected_path`
(C++ `selected_path()`):

- **GPU `DDMT`**: `tiled_bitslice` for 1-bit and 2-bit inputs with at least 128
  active channels; otherwise `tiled_wide` or `tiled_narrow` depending on the
  per-tile delay spread and device shared-memory budget.
- **GPU `SDMT`**: `shared_sums` when two-level subband sharing beats direct
  summation, falling back to `DDMT`'s `tiled_bitslice` / `tiled_wide` /
  `tiled_narrow` when the channel-sharing ratio does not pay.
- **CPU `DDMT`**: `direct` (bit-sliced on AVX-512 for large 1-bit/2-bit bands,
  SIMD packed/float delay-and-sum otherwise).
- **CPU `SDMT`**: `shared_sums` when subband sharing pays, or `direct` when it
  falls back.

Notes:
- **Exactness.** All packed widths (`1..16`-bit) accumulate without overflow
  and produce bit-identical `int32` outputs across DDMT, SDMT, CPU, and GPU.
- **Portability.** GPU tiling uses a fixed 48 KiB preferred shared-memory
  budget capped by each kernel's `dynamic_smem_limit` (no per-SM shared-memory
  queries or chip rate tables). CPU bit-slicing compiles cleanly on non-AVX-512
  targets (falling back to AVX2 / portable 64-bit SWAR unpack).
- **Custom unsorted DM grids.** Both CPU and GPU sort trials internally for
  delay locality and scatter outputs back into the caller's DM order.

## Memory budget and streaming

- **Lazy `DDMTPlan`.** Per-channel delays are evaluated on the fly (`delay()`,
  `max_delay`); `plan.delay_table` (C++ `compute_delay_table()`) materializes
  the full table only when requested.
- **`max_memory_bytes` (default 10 GiB; `0` = unlimited).** Enforced at
  construction on both CPU and GPU (raising `MemoryBudgetError` if fixed state
  exceeds the budget). On GPU host-memory calls (`execute()` with NumPy or host
  spans), host staging uses double-buffered slabs of up to 64 MiB (at least one
  beam), outside the budget; the automatic gulp is shortened to fit the budget
  where it can, while an explicit `set_gulp_size()` is used as given.
  Device-array (`DeviceSpan` / DLPack) calls add no host staging.
- **Streaming history.** Incomplete cold-start samples are withheld
  (`get_output_nsamps(n) = max(0, hist_len + n - max_delay)`). Once warm, each
  `n`-sample block emits `n` contiguous outputs with zero drops.
- **Validated snapshots.** `save_history()` / `load_history()` carry a 64-byte
  header (magic, version, layout hash, `hist_len`, `row_bytes`), work at cold
  start, partial warmup, and warm state, and are portable across CPU↔GPU and
  DDMT↔SDMT for matching plan and beam count. See
  [streaming and history](streaming_and_history.md).
