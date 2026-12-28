# Python quickstart

From one waterfall to a streaming engine in `dmtlib`. The
[pipeline guide](../pipeline_guide/index.md) covers the details.

## One-shot dedispersion

```python
import numpy as np
from dmtlib import compute_fdmt

# (nchans, nsamps)
waterfall = np.random.normal(size=(256, 1024)).astype(np.float32)

dmt, plan = compute_fdmt(
    waterfall,
    f_min=1200.0,   # bottom edge of the band (MHz)
    f_max=1600.0,   # top edge of the band (MHz)
    nchans=256,
    nsamps=1024,
    tsamp=1e-3,     # sampling interval (s)
    dt_max=150,     # largest delay trial (samples)
)
# dmt has shape (n_dm, n_times)
dms = plan.dm_grid_final                    # DM of each row (pc cm^-3)
```

## Streaming with the `FDMT` engine

For a stream of blocks, construct the engine once and call it per block:

```python
from dmtlib import FDMT

fdmt = FDMT(f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
            tsamp=1e-3, dt_max=150, nthreads=4)  # backend="cuda" for a GPU

out = np.empty(fdmt.nbeams * fdmt.plan.dmt_size, dtype=np.float32)
for block in stream:  # contiguous (256, 1024) float32 blocks
    dmt_plane = fdmt.execute(block, out=out)
    process(dmt_plane)
```

- **Blocks join exactly.** The engine keeps the history between calls
  (`mode="valid"`, the default). Call `fdmt.reset_history()` only when the
  stream breaks. See [streaming](../pipeline_guide/streaming_and_history.md).
- **`out=` is reused.** The result is a view of `out`, overwritten by the next
  call; `.copy()` what you keep.
- **S/N.** With box smearing (the default) the output is in box-mean units and
  the noise differs per DM trial. Divide by `fdmt.get_effective_sigma_grid()`;
  see [noise calibration](../pipeline_guide/noise_calibration.md).

## Candidate search with `FDMTBoxcar`

`FDMTBoxcar` runs the FDMT and a boxcar (matched-filter) search together and
returns candidates instead of the DM–time plane:

```python
from dmtlib import BoxcarConfig, FDMTBoxcar, FDMTPlan

# f_min, f_max, nchans, nsamps, tsamp, dt_max
plan = FDMTPlan(1200.0, 1600.0, 256, 1024, 1e-3, 150)
# Boxcars up to 64 samples, S/N >= 7
config = BoxcarConfig(64, detect_thresh=7.0)
search = FDMTBoxcar(plan, config, nthreads=4)  # backend="cuda" for a GPU

for block in stream:  # contiguous (256, 1024) float32 blocks
    res = search.execute(block)
    # structured array: peak_sample, snr, dm, width, ...
    keep(res.candidates)
keep(search.drain().candidates)            # end of stream
```

- **Input.** Each channel zero mean with a common sigma (`config.noise_sigma`,
  default 1); detrend upstream. Packed input: `BoxcarConfig(...,
  input_nbits=8, input_mean=..., noise_sigma=...)` and `uint8` blocks.
- **Times.** `peak_sample` counts from the start of the stream, at the
  arrival at the lower edge `f_low_mhz` of the candidate's own subband (the
  full band's `f_min` unless the plan has `subband_depth > 0`).
- **Last block.** A final block shorter than `nsamps` goes in as a whole
  block whose first `n` samples are data: `search.drain(block, n_tail=n)`.
- **Device arrays** (CuPy, PyTorch, Numba) are searched in place on a GPU
  backend; the candidates come back as NumPy arrays.

## Search a filterbank file

The same search on a whole file. dmt does not read files: use your own reader, or
a package such as `sigpyproc` or `your`. The example needs `fch1`, `foff`,
`nchans` and `tsamp` from the header and the samples as an array `data` of shape
`(nsamps, nchans)`, the order of a `.fil` file. Here they are simulated:

```python
import numpy as np
import dmtlib
from dmtlib import BoxcarConfig, FDMTBoxcar, FDMTPlan
from dmtlib.simulate import generate_frb

# Stand-in for your reader: a burst at DM 150, highest channel first
fch1, foff, nchans, tsamp = 1599.21875, -1.5625, 256, 1e-3
wf = generate_frb(f_min=1200.0, f_max=1600.0, nchans=nchans, nsamps=10_000,
                  tsamp=tsamp, dm=150.0, amp=1.0, offset=6000,
                  noise_rms=1.0)
data = 100.0 + 10.0 * wf[::-1].T  # (nsamps, nchans)

# (nchans, nsamps), lowest channel first,
# each channel zero mean and unit sigma
band = dmtlib.sigproc_band(fch1, foff, nchans)
wf = np.ascontiguousarray(dmtlib.to_ascending(data.T, band),
                          dtype=np.float32)
wf -= wf.mean(axis=1, keepdims=True)
sigma = wf.std(axis=1, keepdims=True)
wf /= np.where(sigma > 0, sigma, 1.0)  # dead channels stay zero

nsamps = 2048  # samples per block
dms = dmtlib.generate_dm_grid(band.f_min, band.f_max, nchans, tsamp,
                              0.0, 500.0)
plan = FDMTPlan(band.f_min, band.f_max, nchans, nsamps, tsamp, dm_grid=dms)
# Boxcars up to 64 samples, S/N >= 7
config = BoxcarConfig(64, detect_thresh=7.0)
search = FDMTBoxcar(plan, config, nthreads=4)  # backend="cuda" for a GPU

found = []
total = wf.shape[1]
for start in range(0, total, nsamps):
    block = wf[:, start:start + nsamps]
    n = block.shape[1]
    if start + n < total:
        res = search.execute(np.ascontiguousarray(block))
    else:  # last block: pad it, then finish
        last = np.zeros((nchans, nsamps), dtype=np.float32)
        last[:, :n] = block
        res = search.drain(last, n_tail=n)
    found.append(res.candidates.copy())

cands = np.concatenate(found)
for c in cands[np.argsort(cands["snr"])[::-1]][:5]:
    print(f"S/N {c['snr']:.1f}  DM {c['dm']:.1f}  "
          f"sample {c['peak_sample']}  width {c['width']}")
```

## Inputs and outputs

| input | call |
| :--- | :--- |
| float32 `(nchans, nsamps)` or `(nbeams, nchans, nsamps)` | `execute(waterfall)` |
| packed `uint8` `(nchans, row_bytes)` or `(nbeams, nchans, row_bytes)` | `execute(packed, nbits=...)` |

- **Output.** float32, `(n_dm, n_times)` or `(nbeams, n_dm, n_times)`, with
  `n_dm = plan.dmt_ndms` and `n_times = plan.dmt_nsamps`.
- **Packed input.** `nbits` ∈ {1, 2, 4, 8, 16}, samples LSB-first within a
  byte, `row_bytes = ceil(nsamps * nbits / 8)`. Up to 8 bits, pass
  digitiser output as is: it is faster than converting to float, with the same
  result up to the rounding of the box means (S/N loss at most about 1%). Pass
  16-bit data as float if you already have it in that form.
- **GPU.** `backend="cuda"` (and `device=`) takes the same arguments.
  `dmtlib.available_backends()` lists what your build has. Arrays already on
  the GPU (PyTorch, CuPy, Numba, DLPack) go straight in; see the
  {doc}`zero-copy GPU tutorial <../tutorials/08_gpu_zero_copy_arrays>`.

```python
nbits = 2
row_bytes = 1024 * nbits // 8
packed = np.random.randint(0, 256, size=(256, row_bytes), dtype=np.uint8)
dmt_plane = fdmt.execute(packed, nbits=nbits)
```

Arrays must be C-contiguous with the exact dtype. dmt raises an error rather than
silently copying or casting:

| you pass | raises |
| :--- | :--- |
| a wrong size or `nbits` | `ValueError` |
| a transposed (time-major `(nsamps, nchans)`) array | `ValueError` |
| a non-contiguous view | `ValueError` |
| a dtype other than `float32`, or `uint8` for packed input | `TypeError` |
| a `uint8` array without `nbits` | `TypeError` |

(channel-order)=
## Channel order and band edges

- **Ascending rows.** Row 0 is the lowest channel. Flip descending data before
  it reaches dmt; the wrong order dedisperses the sweep backwards and finds
  nothing at positive DM.
- **Band edges.** `f_min` and `f_max` are edges, not channel centres: channel
  `c` covers `[f_min + c * df, f_min + (c + 1) * df)`.
- **Time reference.** Output times refer to `f_min` (`plan.f_ref`); see
  [periodicity searches](../pipeline_guide/periodicity.md) for `f_ref=f_max`.

SIGPROC headers give `fch1` (the first channel's centre) and a usually
negative `foff`. Convert them and flip the data with:

```python
import dmtlib

band = dmtlib.sigproc_band(hdr["fch1"], hdr["foff"], hdr["nchans"])
# data and wf are (nchans, nsamps)
wf = np.ascontiguousarray(dmtlib.to_ascending(data, band))
fdmt = dmtlib.FDMT(band.f_min, band.f_max, band.nchans, nsamps,
                   tsamp, dt_max)
```

[Search a filterbank file](#search-a-filterbank-file) is a full example.

## Custom trial grids

Pass your own delays (`dt_grid=`, samples) or DMs (`dm_grid=`, pc cm⁻³)
instead of `dt_max`. For a search, let `generate_dm_grid` space the trials for
a given S/N loss:

```python
import dmtlib

dms = dmtlib.generate_dm_grid(1200.0, 1600.0, 256, 1e-3, 0.0, 500.0,
                              max_snr_loss=0.05)
fdmt = FDMT(1200.0, 1600.0, 256, 1024, 1e-3, dm_grid=dms)
fdmt.plan.dm_grid_final
```

## Next

- [Multi-beam batching](../pipeline_guide/multibeam.md): `nbeams=` for several
  beams per call.
- [Quirks and gotchas](../pipeline_guide/quirks_and_gotchas.md): output
  modes, the stepper, logging.
- [Python API reference](../api/python_api.md).
