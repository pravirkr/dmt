# Getting started

Install the Python package or the C++ library, then dedisperse a first
waterfall. The example below is the whole idea in a few lines.

```{toctree}
:maxdepth: 1
:hidden:

installation
quickstart_python
quickstart_cpp
example
```

## A first example

```python
import numpy as np
from dmtlib import compute_fdmt
from dmtlib.simulate import generate_frb

# A simulated FRB in a 256-channel filterbank
waterfall = generate_frb(
    f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
    tsamp=1e-3, dm=150.0, amp=3.0, offset=200, noise_rms=1.0,
)

# Dedisperse with FDMT
dmt, plan = compute_fdmt(
    waterfall, f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
    tsamp=1e-3, dt_max=256, mode="valid"
)

# Find the peak in the DM-time plane
peak_dm_idx, peak_time = np.unravel_index(np.argmax(dmt), dmt.shape)
peak_dm = plan.dm_grid_final[peak_dm_idx]
print(f"Detected FRB at DM {peak_dm:.2f} pc cm^-3, sample {peak_time}")
```

(which-engine)=
## Which engine

```{image} ../diagrams/light/which_engine.svg
:class: only-light dmt-diagram
:alt: Flowchart from your data and what you want to the engine to use; the list below gives the same choices
```
```{image} ../diagrams/dark/which_engine.svg
:class: only-dark dmt-diagram
:alt: Flowchart from your data and what you want to the engine to use; the list below gives the same choices
```

- **Single-pulse search:** `FDMTBoxcar`. It runs the FDMT and a boxcar search
  together and returns candidates.
- **DM–time plane:** `FDMT`.
- **Time series for a periodicity search:** `dmtlib.dedisperse` with
  `engine="fdmt_fft"`; see
  [periodicity searches](../pipeline_guide/periodicity.md).
- **A few DMs, or exact sums:** `DDMT` or `SDMT`. Both give the same sums;
  `SDMT` shares work between neighbouring DMs.
- **Float data on a GPU:** also try `FDMTFFT` (`FDMTFFTBoxcar` for a search),
  which is often faster than `FDMT` there.
- **Baseband voltages:** `CohFDMT` for the DM–time plane, `CohFDMTBoxcar` for
  candidates.

The [benchmarks](../benchmarks.md) compare the engines on several surveys.

## Next

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

Compilers, FFTW, OpenMP and the GPU builds.
:::

:::{grid-item-card} Python quickstart
:link: quickstart_python
:link-type: doc

Streaming, candidate search and a filterbank example.
:::

:::{grid-item-card} C++ quickstart
:link: quickstart_cpp
:link-type: doc

`dmt::algorithms::FDMT` in a C++ pipeline.
:::

:::{grid-item-card} Worked example
:link: example
:link-type: doc

Draws the waterfall and DM–time figures shown in the README.
:::
::::
