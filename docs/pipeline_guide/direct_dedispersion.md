# Direct dedispersion (DDMT and SDMT)

`DDMT` and `SDMT` evaluate the exact integer delay-and-sum

$$
O[b, d, t] = \sum_{c \in \mathcal{A}} X\bigl[b, c, t + \Delta(d, c)\bigr]
$$

on arbitrary non-negative DM grids (uniform, S/N-loss, or custom unsorted) and bit widths (`1`, `2`, `4`, `8`,
`16`-bit unsigned packed LSB-first, or `float32`). Unlike tree-based FDMT, streaming memory scales as
$\mathcal{O}(N_{\text{beams}} N_{\text{chan}} \Delta t_{\max})$ and does not grow with $N_{\text{DM}}$. For other
choices see {ref}`which engine <which-engine>`.

- **Exact.** All packed widths (`1..16`-bit) accumulate without overflow and produce bit-identical `int32` outputs
  across DDMT, SDMT, CPU, and GPU.
- **Any order of DMs.** Trials are sorted internally for delay locality (`dm_order`) and written back in the caller's
  order.

## Compute paths

The engine picks its path; read it with `engine.selected_path` (C++ `selected_path()`):

| Engine | Path | Chosen when |
| :--- | :--- | :--- |
| `DDMT`, GPU | `tiled_bitslice` | 1- and 2-bit input, normally, with at least 128 active channels and a channel sum that fits 16 bits |
| | `tiled_wide`, `tiled_narrow` | otherwise, by the delay spread per tile and the shared-memory budget |
| | `direct` | no tile fits |
| `SDMT`, GPU | `shared_sums` | sharing channel sums between DMs beats direct summation |
| | the `DDMT` paths | it does not |
| `DDMT`, CPU | `direct` | always |
| `SDMT`, CPU | `shared_sums`, else `direct` | as on the GPU |

:::{dropdown} The kernels
:icon: info

Each call works on two segments: the history tail (at most `max_delay` samples) and the current block.

- **`DDMT`, 1/2-bit (large band):** a full-depth Harley-Seal bit-sliced carry-save adder; on the CPU with AVX-512.
- **`DDMT`, 4/8-bit:** narrow uint8/uint16 sums, SWAR on the GPU and AVX-512BW or AVX2 on the CPU.
- **`DDMT`, 16/32-bit:** delay-and-sum, tiled in shared memory on the GPU and vectorised on the CPU.
- **`SDMT`:** exact subband sharing on two levels (4 channels, then 16).
- **Portability.** GPU tiling uses a fixed 48 KiB preferred shared-memory budget capped by each kernel's
  `dynamic_smem_limit` (no per-SM shared-memory queries or chip rate tables). CPU bit-slicing compiles cleanly on
  non-AVX-512 targets (falling back to AVX2 / portable 64-bit SWAR unpack).
:::

## Memory and streaming

- **Budget.** `max_memory_bytes` is enforced at construction on both CPU and GPU: `MemoryBudgetError` if the fixed state
  exceeds it (see {ref}`memory budget <memory-budget>`).
- **Host arrays on a GPU** go through double-buffered slabs of up to 64 MiB (at least one beam), outside the budget. The
  automatic gulp is shortened to fit the budget where it can; an explicit `set_gulp_size()` is used as given. Device
  arrays (`DeviceSpan` / DLPack) add no host staging.
- **Lazy `DDMTPlan`.** Delays are evaluated on the fly (`delay()`, `max_delay`), so the plan needs only
  $\mathcal{O}(N_{\text{DM}} + N_{\text{chan}})$ host memory. `plan.delay_table` (C++ `compute_delay_table()`)
  materializes the full table only when requested.
- **Streaming.** Incomplete cold-start samples are withheld:
  `get_output_nsamps(n) = max(0, hist_len + n - max_delay)`. Once warm, each `n`-sample block emits `n` contiguous
  outputs. History, snapshots and time reference are in [streaming and history](streaming_and_history.md#ddmt).
