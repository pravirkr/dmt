# Dispersion Measure Transform

```{raw} html
<div class="dmt-hero-card">
  <img class="dmt-hero-mark only-light" src="_static/logo/dmt-mark.svg" alt="">
  <img class="dmt-hero-mark only-dark" src="_static/logo/dmt-mark-dark.svg" alt="">
  <div class="dmt-hero-body">
  <p class="dmt-hero-lede">
    Fast dedispersion for radio astronomy: FDMT, direct and Fourier-domain
    transforms in one library. A <strong>C++20</strong> core that runs on CPUs
    (<strong>OpenMP</strong>, SIMD) and GPUs (<strong>CUDA</strong>, <strong>HIP</strong>),
    with <strong>Python</strong> bindings that work on NumPy arrays without copies.
  </p>
  <div>
    <span class="dmt-badge dmt-badge-blue">C++20</span>
    <span class="dmt-badge dmt-badge-purple">Python 3.12+</span>
    <span class="dmt-badge dmt-badge-green">CUDA &amp; HIP</span>
    <span class="dmt-badge dmt-badge-blue">Zero-Copy NumPy</span>
    <span class="dmt-badge dmt-badge-purple">Real-Time Streaming</span>
  </div>
  </div>
</div>
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item}
```{image} _static/waterfall.png
:class: only-light
:alt: Waterfall of a simulated dispersed pulse
```
```{image} _static/waterfall_dark.png
:class: only-dark
:alt: Waterfall of a simulated dispersed pulse
```
:::

:::{grid-item}
```{image} _static/dmt.png
:class: only-light
:alt: DM-time plane after FDMT, with the pulse as one bright point
```
```{image} _static/dmt_dark.png
:class: only-dark
:alt: DM-time plane after FDMT, with the pulse as one bright point
```
:::

::::

---

## Key Features

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Algorithm Suite
:class-card: sd-shadow-sm dmt-feature-card

- **FDMT, FDMT-FFT**: fast tree
- **DDMT, SDMT, DDMT-FFT**: direct sum
- **CohFDMT**: coherent, from baseband
- **FDMTBoxcar**: fused candidate search
:::

:::{grid-item-card} Hardware Acceleration
:class-card: sd-shadow-sm dmt-feature-card

- **CPU**: OpenMP, AVX2, AVX-512, NEON
- **GPU**: CUDA and HIP
- **Low-bit input**: packed 1–16 bit
- **Transfers**: pinned and overlapped
:::

:::{grid-item-card} Pipeline Integration
:class-card: sd-shadow-sm dmt-feature-card

- **Streaming**: blocks join exactly
- **Multi-beam**: one engine, many beams
- **DM grids**: custom, sparse, negative
- **Noise**: exact sigma per DM trial
:::

:::{grid-item-card} Python & C++ Parity
:class-card: sd-shadow-sm dmt-feature-card

- **C++20 core**: RAII plans and engines
- **`dmtlib`**: same engines, from Python
- **Tested**: CPU and GPU cross-checked
- **Documented**: tutorials and guides
:::

::::

---

## Quick Navigation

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

:::{grid-item-card} Python API
:link: api/python_api
:link-type: doc

The `dmtlib` package: engines, candidate search, baseband, plans and utilities.
:::

:::{grid-item-card} C++ API
:link: api/cpp_api
:link-type: doc

The `dmt` namespaces: backend selection, engines, plans and utilities.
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

---

## Algorithm References

The algorithms in `dmt` come from the following papers:

| Algorithm | Method & Description | Literature References |
| :--- | :--- | :--- |
| **FDMT** | Fast Dispersion Measure Transform ($O(2 N_t N_f + N_t N_{\Delta t} \log_2 N_f)$, $N_{\Delta t}$ the maximum delay in samples) | Zackay, B. & Ofek, E. O. (2017), *The Astrophysical Journal*, 835(1), 11. [arXiv:1411.5373](https://arxiv.org/abs/1411.5373) |
| **DDMT** | Direct Dedispersion (brute-force delay-and-sum, DM-tiled GPU & CPU) | Barsdell, B. R. et al. (2012), *MNRAS*, 422(1), 379–392. [doi:10.1111/j.1365-2966.2012.20622.x](https://doi.org/10.1111/j.1365-2966.2012.20622.x); AstroAccelerate (Dimoudi et al. 2018) |
| **SDMT** | Subband-shared direct dedispersion (exact partial sums shared between DMs) | Naidu et al. (2024), AT-RASC 2024 ([doi:10.46620/ursiatrasc24/hbrq1825](http://dx.doi.org/10.46620/ursiatrasc24/hbrq1825)) |
| **CohFDMT** | Coherent dedispersion within channels, then incoherent FDMT | Zackay, B. & Ofek, E. O. (2017), *The Astrophysical Journal*, 835(1), 11. [arXiv:1411.5373](https://arxiv.org/abs/1411.5373) |
| **DDMT-FFT** | Direct dedispersion in the Fourier domain, with a non-uniform FFT over DM | Bassa, C. G. et al. (2022), *A&A*, 657, A46; Barnett, A. H., Magland, J. & af Klinteberg, L. (2019), *SIAM J. Sci. Comput.*, 41, C479 |
| **FDMT-FFT** | The FDMT tree in the Fourier domain, with fractional (phase-ramp) delays | Zackay, B. & Ofek, E. O. (2017), *The Astrophysical Journal*, 835(1), 11. [arXiv:1411.5373](https://arxiv.org/abs/1411.5373) |

## Citation

If `dmt` is useful in your research or pipeline, please cite:

1. **Zackay, B. & Ofek, E. O. (2017)**. *An Accurate and Efficient Algorithm for Detection of Radio Bursts with an Unknown Dispersion Measure, for Single-Dish Telescopes and Interferometers*. [The Astrophysical Journal](https://doi.org/10.3847/1538-4357/835/1/11), 835(1), 11. [arXiv:1411.5373](https://arxiv.org/abs/1411.5373)
2. **Kumar, P. & Zackay, B. (2026)**. *dmt: Fast Dispersion Measure Transform Library*. GitHub: [https://github.com/pravirkr/dmt](https://github.com/pravirkr/dmt)
