# dmt: Dispersion Measure Transform

```{raw} html
<div class="dmt-hero-card">
  <img class="dmt-hero-mark only-light" src="_static/logo/dmt-mark.svg" alt="">
  <img class="dmt-hero-mark only-dark" src="_static/logo/dmt-mark-dark.svg" alt="">
  <div class="dmt-hero-body">
  <p class="dmt-hero-lede">
    Fast dedispersion for radio astronomy: FDMT, direct and Fourier-domain
    transforms in one library. A <strong>C++20</strong> core that runs on CPUs
    (<strong>OpenMP</strong>, SIMD) and GPUs (<strong>CUDA</strong>, <strong>HIP</strong>),
    with <strong>Python</strong> bindings for NumPy and GPU arrays (PyTorch,
    CuPy, Numba).
  </p>
  </div>
</div>
```

```bash
git clone https://github.com/pravirkr/dmt.git
cd dmt
pip install .
```

## Engines

- **FDMT**, **FDMT-FFT**: the fast tree transform, in the time or Fourier
  domain.
- **DDMT**, **SDMT**, **DDMT-FFT**: direct dedispersion, by brute force, with
  partial sums shared between DMs, or in the Fourier domain.
- **CohFDMT**: a coherent search of baseband voltages.
- **FDMTBoxcar**, **FDMTFFTBoxcar**, **CohFDMTBoxcar**: the same transforms
  with a boxcar search, returning candidates.

{ref}`Which engine <which-engine>` says which one to use.

## Highlights

- **One interface.** All engines share DM grids and conventions, so you
  can swap engines and compare them on the same data.
- **Streaming.** Consecutive blocks join without a seam. One engine can serve
  many beams.
- **Low-bit input.** Packed 1–16 bit samples are read directly.
- **Known noise.** The plan gives the exact sigma of every DM trial, so S/N
  needs no calibration run.
- **Time series.** `dmtlib.dedisperse` returns white-noise time series for
  periodicity searches.

## Where to go

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting Started
:link: getting_started/index
:link-type: doc

Install the Python package or the C++ library, and dedisperse your first waterfall in a few lines.
:::

:::{grid-item-card} Pipeline Guide
:link: pipeline_guide/index
:link-type: doc

Putting `dmt` in a pipeline: streaming history, noise normalisation, periodicity searches, multi-beam batching, and the quirks to know about.
:::

:::{grid-item-card} Interactive Tutorials
:link: tutorials/index
:link-type: doc

Notebooks from dispersion basics to the FDMT tree, DM grids, FDMT versus DDMT, baseband search, streaming and noise statistics.
:::

:::{grid-item-card} Benchmarks
:link: benchmarks
:link-type: doc

Every engine on one shared cluster node (AMD EPYC 9654 CPU, NVIDIA RTX 6000 Ada GPU), for four survey presets.
:::

::::

```{toctree}
:maxdepth: 1
:hidden:
:caption: User Guide

getting_started/index
tutorials/index
pipeline_guide/index
benchmarks
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: API Reference

api/index
```

## References

- **FDMT, FDMT-FFT, CohFDMT:** Zackay & Ofek (2017), *ApJ*, 835, 11
  ([arXiv:1411.5373](https://arxiv.org/abs/1411.5373))
- **DDMT:** Barsdell et al. (2012), *MNRAS*, 422, 379
  ([doi:10.1111/j.1365-2966.2012.20622.x](https://doi.org/10.1111/j.1365-2966.2012.20622.x))
- **SDMT:** Naidu et al. (2024), AT-RASC 2024
  ([doi:10.46620/ursiatrasc24/hbrq1825](http://dx.doi.org/10.46620/ursiatrasc24/hbrq1825))
- **DDMT-FFT:** Bassa et al. (2022), *A&A*, 657, A46; NUFFT kernel from
  Barnett, Magland & af Klinteberg (2019), *SIAM J. Sci. Comput.*, 41, C479

To cite `dmt`, see the [README](https://github.com/pravirkr/dmt#citing).
