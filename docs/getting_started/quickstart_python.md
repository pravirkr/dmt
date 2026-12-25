# Python quickstart

From one waterfall to a streaming engine in `dmtlib`. The
[pipeline guide](../pipeline_guide/index.md) covers the details.

## One-shot dedispersion

```python
import numpy as np
from dmtlib import compute_fdmt
from dmtlib.simulate import generate_frb

# A burst at DM 150 in noise, shape (nchans, nsamps), float32
waterfall = generate_frb(
    f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024, tsamp=1e-3,
    dm=150.0, amp=3.0, offset=200, noise_rms=1.0,
)

dmt, plan = compute_fdmt(
    waterfall,
    f_min=1200.0,   # bottom edge of the band (MHz)
    f_max=1600.0,   # top edge of the band (MHz)
    nchans=256,
    nsamps=1024,
    tsamp=1e-3,     # sampling interval (s)
    dt_max=256,     # largest delay trial (samples)
)
dmt_plane = dmt.reshape(plan.dmt_ndms, plan.dmt_nsamps)   # (n_dm, n_times)
dms = plan.dm_grid_final                                  # DM of each row (pc cm^-3)

i_dm, t = np.unravel_index(np.argmax(dmt_plane), dmt_plane.shape)
print(f"Burst at DM {dms[i_dm]:.1f} pc cm^-3, sample {t}")
```

## Streaming with the `FDMT` engine

For a stream of blocks, construct the engine once and call it per block:

```python
from dmtlib import FDMT

fdmt = FDMT(f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
            tsamp=1e-3, dt_max=150, nthreads=4)   # backend="cuda" for a GPU

out = np.empty(fdmt.nbeams * fdmt.plan.dmt_size, dtype=np.float32)
for block in stream:                        # contiguous (256, 1024) float32 blocks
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

## Inputs and outputs

| input | call |
| :--- | :--- |
| float32 `(nchans, nsamps)` or `(nbeams, nchans, nsamps)` | `execute(waterfall)` |
| packed `uint8` `(nchans, row_bytes)` or `(nbeams, nchans, row_bytes)` | `execute(packed, nbits=...)` |

- **Output.** float32, `(n_dm, n_times)` or `(nbeams, n_dm, n_times)`, with
  `n_dm = plan.dmt_ndms` and `n_times = plan.dmt_nsamps`.
- **Arrays** must be C-contiguous with exact dtype (`float32`, or `uint8` for
  packed input); a wrong dtype raises `TypeError` and a non-contiguous view
  raises `ValueError`, rather than silently copying or casting.
- **Packed input.** `nbits` ∈ {1, 2, 4, 8, 16}, samples LSB-first within a
  byte, `row_bytes = ceil(nsamps * nbits / 8)`. Pass digitiser output as is:
  it is faster than converting to float, with the same result up to the
  rounding of the box means (S/N loss at most about 1%).
- **Errors.** Wrong sizes or `nbits` raise `ValueError`, as does a transposed
  (time-major `(nsamps, nchans)`) array; a `uint8` array without `nbits`
  raises `TypeError`.
- **GPU.** `backend="cuda"` (and `device=`) takes the same arguments.
  `dmtlib.available_backends()` lists what your build has. Arrays already on
  the GPU (PyTorch, CuPy, Numba, DLPack) go straight in; see the
  {doc}`zero-copy GPU tutorial <../tutorials/08_gpu_zero_copy_arrays>`.

```python
nbits = 2
packed = np.random.randint(0, 256, size=(256, 1024 * nbits // 8), dtype=np.uint8)
dmt_plane = fdmt.execute(packed, nbits=nbits)
```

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
negative `foff`. `dmtlib.sigproc_band` converts them to band edges and
`dmtlib.to_ascending` flips the data; see
[the example below](#search-a-filterbank-file).

## Custom trial grids

Pass your own delays (`dt_grid=`, samples) or DMs (`dm_grid=`, pc cm⁻³)
instead of `dt_max`. For a search, let `generate_dm_grid` space the trials for
a given S/N loss:

```python
import dmtlib

dms = dmtlib.generate_dm_grid(1200.0, 1600.0, 256, 1e-3, 0.0, 500.0, max_snr_loss=0.05)
fdmt = FDMT(1200.0, 1600.0, 256, 1024, 1e-3, dm_grid=dms)
fdmt.plan.dm_grid_final
```

## Search a filterbank file

`FDMTBoxcar` runs the FDMT and a boxcar (matched-filter) search together and
returns candidates instead of the DM–time plane. dmt does not read files: use
your own reader, or a package such as `sigpyproc` or `your`. The example needs
`fch1`, `foff`, `nchans` and `tsamp` from the header and the samples as an
array `data` of shape `(nsamps, nchans)`, the order of a `.fil` file. Here
they are simulated:

```python
import numpy as np
import dmtlib
from dmtlib import BoxcarConfig, FDMTBoxcar, FDMTPlan
from dmtlib.simulate import generate_frb

# Stand-in for your reader: a burst at DM 150, highest channel first
fch1, foff, nchans, tsamp = 1599.21875, -1.5625, 256, 1e-3
wf = generate_frb(f_min=1200.0, f_max=1600.0, nchans=nchans, nsamps=10_000,
                  tsamp=tsamp, dm=150.0, amp=1.0, offset=6000, noise_rms=1.0)
data = 100.0 + 10.0 * wf[::-1].T                            # (nsamps, nchans)

# (nchans, nsamps), lowest channel first, each channel zero mean and unit sigma
band = dmtlib.sigproc_band(fch1, foff, nchans)
wf = np.ascontiguousarray(dmtlib.to_ascending(data.T, band), dtype=np.float32)
wf -= wf.mean(axis=1, keepdims=True)
sigma = wf.std(axis=1, keepdims=True)
wf /= np.where(sigma > 0, sigma, 1.0)                       # dead channels stay zero

nsamps = 2048                                               # samples per block
dms = dmtlib.generate_dm_grid(band.f_min, band.f_max, nchans, tsamp, 0.0, 500.0)
plan = FDMTPlan(band.f_min, band.f_max, nchans, nsamps, tsamp, dm_grid=dms)
config = BoxcarConfig(64, detect_thresh=7.0)                # boxcars up to 64 samples, S/N >= 7
search = FDMTBoxcar(plan, config, nthreads=4)               # backend="cuda" for a GPU

found = []
total = wf.shape[1]
for start in range(0, total, nsamps):
    block = wf[:, start:start + nsamps]
    n = block.shape[1]
    if start + n < total:
        res = search.execute(np.ascontiguousarray(block))
    else:                                                   # last block: pad it, then finish
        last = np.zeros((nchans, nsamps), dtype=np.float32)
        last[:, :n] = block
        res = search.drain(last, n_tail=n)
    found.append(res.candidates.copy())

cands = np.concatenate(found)
for c in cands[np.argsort(cands["snr"])[::-1]][:5]:
    print(f"S/N {c['snr']:.1f}  DM {c['dm']:.1f}  sample {c['peak_sample']}  width {c['width']}")
```

- **Input.** Each channel needs zero mean and a common sigma
  (`config.noise_sigma`, default 1); remove slow baseline drifts first. For
  packed input, use `BoxcarConfig(..., input_nbits=8, input_mean=...,
  noise_sigma=...)` and `uint8` blocks.
- **Times.** `peak_sample` counts from the start of the stream, at the
  arrival at the lower edge `f_low_mhz` of the candidate's own subband (the
  full band's `f_min` unless the plan has `subband_depth > 0`).
- **Last block.** `drain(block, n_tail=n)` takes a whole block whose first
  `n` samples are data. `drain()` without a block ends a stream that stopped
  at a block boundary.
- **Device arrays** (CuPy, PyTorch, Numba) are searched in place on a GPU
  backend; the candidates come back as NumPy arrays.

## Next

- [Multi-beam batching](../pipeline_guide/multibeam.md): `nbeams=` for several
  beams per call.
- [Quirks and gotchas](../pipeline_guide/quirks_and_gotchas.md): output
  modes, the stepper, logging.
- [Python API reference](../api/python_api.md).
