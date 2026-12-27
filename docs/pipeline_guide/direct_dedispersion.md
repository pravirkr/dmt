# Direct dedispersion (DDMT and SDMT)

`DDMT` shifts every channel by its own delay, rounded once to a whole sample,
and sums over channels:

$$
O[d, t] = \sum_{c} X\bigl[c,\, t + \Delta(d, c)\bigr].
$$

`SDMT` computes the same sums, sharing partial sums over groups of up to 16
channels between neighbouring DMs. When a grid is too sparse for sharing to
pay, it runs the `DDMT` kernel. The two agree exactly on packed input and to
float rounding on float32.

Use them for a handful of DMs, for bands of a few hundred channels, or as the
reference for FDMT. Unlike FDMT, the streaming history does not grow with the
number of DM trials: it is the last `max_delay` input samples of each channel.
For other choices see {ref}`which engine <which-engine>`.

- **DM grid.** Any non-negative DMs, in any order. The engine sorts them
  internally and returns rows in your order.
- **Input.** float32, or packed unsigned 1, 2, 4, 8 or 16-bit samples
  (LSB-first).
- **Output.** `float32` for float input, `int32` for packed input. Packed
  sums are exact, and identical on the CPU and the GPU.
- **Streaming.** Samples that are not complete yet are withheld, so a cold
  start returns `n - max_delay` samples and later blocks return `n`. See
  [streaming and history](streaming_and_history.md#ddmt).
- **Memory.** See {ref}`memory budget <memory-budget>`. `plan.max_delay` and
  `plan.delay()` are computed on the fly; `plan.delay_table` builds the full
  table.

## Which kernel runs

`engine.selected_path` (C++ `selected_path()`) names it. The choice changes
the speed, not the packed result.

- **`DDMT` on the CPU:** always `direct`.
- **`DDMT` on a GPU:** 1- and 2-bit input normally takes `tiled_bitslice`,
  given 128 or more active channels and a channel sum that fits 16 bits. Other
  input takes `tiled_wide` or `tiled_narrow`, by how far the delays of
  neighbouring DMs spread. `direct` is the fallback when no tile fits.
- **`SDMT`:** `shared_sums` when sharing pays, otherwise the `DDMT` path.
