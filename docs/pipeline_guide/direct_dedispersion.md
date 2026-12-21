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
     ├── GPU host calls: 1 beam at a time, double-buffered auto-gulp
     │                   (binary-searched to fit max_memory_bytes)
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

| Width | GPU DDMT | GPU SDMT | CPU DDMT | CPU SDMT |
| :--- | :--- | :--- | :--- | :--- |
| **1-bit** | `tiled_bitslice` (`W=4`, 32 samples/word, `>=128` active ch) | `tiled_bitslice` unless op-ratio `>= 8.5×`, else `shared_sums` | AVX-512 bit-sliced CSA (512 samples/vec, `>=64` ch); `uint8` fallback | `shared_sums` (64-wide `uint8` Stage B) |
| **2-bit** | `tiled_bitslice` (`W=2`, de-interleaved `b0`/`b1` planes, `>=128` ch) | `shared_sums` (`uint8` arena, 1365-subband `u16` flush) | AVX-512 weighted bit-sliced CSA (`>=1024` ch); `uint8` fallback | `shared_sums` (single-pass `<=5` byte / widen) |
| **4-bit** | `tiled_wide`/`tiled_narrow` (1-op `uint8` SWAR, 4 samples/word) | `shared_sums` (`BT=256, TDM=128`, 1-byte arena, 256-subband flush) | Fused `uint8 -> uint16` (`vpaddb`, 64-wide AVX-512BW / 32-wide AVX2) | `shared_sums` (`uint8` leaves -> `uint16`) |
| **8-bit** | `tiled_wide`/`tiled_narrow` (2-way `uint16` SWAR) | `shared_sums` (`uint32` arena, conflict-free) | `uint16` SIMD (`vpaddw`) | `shared_sums` (`uint16` leaves) |
| **16/32-bit** | `tiled_wide`/`tiled_narrow` (`uint64`/`float2` `LDS.64`) | `shared_sums` (`uint32`/`float`) | `uint32`/`float` SIMD (`kChanGroup=10`) | `shared_sums` (`uint32`/`float`) |

Notes:
- **Exactness.** All packed widths (`1..16`-bit) accumulate without overflow
  and produce bit-identical `int32` outputs across DDMT, SDMT, CPU, and GPU.
- **Portability.** GPU tiling queries `MaxSharedMemoryPerMultiprocessor` and
  `dynamic_smem_limit` at plan time (no hardcoded SMEM caps or chip rate
  tables). CPU bit-slicing compiles cleanly on non-AVX-512 targets (falling
  back to AVX2 / portable 64-bit SWAR unpack).
- **Custom unsorted DM grids.** Both CPU and GPU sort trials internally for
  delay locality and scatter outputs back into the caller's DM order.

## Memory budget and streaming

- **Lazy `DDMTPlan`.** Per-channel delays are evaluated on the fly (`delay()`,
  `max_delay`); `plan.delay_table` (C++ `compute_delay_table()`) materializes
  the full table only when requested.
- **`max_memory_bytes` (default 10 GiB; `0` = unlimited).** Enforced at
  construction on both CPU and GPU (raising `MemoryBudgetError` if fixed state
  exceeds the budget). On GPU host-memory calls (`execute()` with NumPy or host
  spans), the engine stages one beam at a time and automatically shrinks the
  gulp (binary-searched down to 8-sample multiples) to stay inside the budget.
  Device-array (`DeviceSpan` / DLPack) calls add no host staging.
- **Streaming history.** Incomplete cold-start samples are withheld
  (`get_output_nsamps(n) = max(0, hist_len + n - max_delay)`). Once warm, each
  `n`-sample block emits `n` contiguous outputs with zero drops.
- **Validated snapshots.** `save_history()` / `load_history()` carry a 64-byte
  header (magic, version, layout hash, `hist_len`, `row_bytes`), work at cold
  start, partial warmup, and warm state, and are portable across CPU↔GPU and
  DDMT↔SDMT for matching plan and beam count. See
  [streaming and history](streaming_and_history.md).
