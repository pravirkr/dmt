# Getting started

Install the Python package or the C++ library, then dedisperse a first
waterfall.

```{toctree}
:maxdepth: 1
:hidden:

installation
quickstart_python
quickstart_cpp
example
```

(which-engine)=
## Which engine

- **Single-pulse search:** `FDMTBoxcar`. It runs the FDMT and a boxcar search
  together and returns candidates.
- **DM–time plane:** `FDMT`.
- **Time series for a periodicity search:** `dmtlib.dedisperse` with
  `engine="fdmt_fft"`; see
  [periodicity searches](../pipeline_guide/periodicity.md).
- **A few DMs, or exact sums:** `DDMT` or `SDMT`. Both give the same sums;
  `SDMT` shares work between neighbouring DMs.
- **Float data on a GPU:** also time `FDMTFFT` (`FDMTFFTBoxcar` for a search),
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

The engine classes, streaming, and the stepper.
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
