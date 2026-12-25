<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo/dmt-logo-tagline-dark.svg">
    <img alt="dmt: Dispersion Measure Transform" src="docs/_static/logo/dmt-logo-tagline.svg" width="480">
  </picture>
</p>

<div align="center">

[![Documentation Status](https://readthedocs.org/projects/dmt/badge/?version=latest)](https://dmt.readthedocs.io/en/latest/?badge=latest)
[![GitHub CI](https://github.com/pravirkr/dmt/actions/workflows/ci.yml/badge.svg)](https://github.com/pravirkr/dmt/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/pravirkr/dmt/graph/badge.svg?token=17BGN5IIM9)](https://codecov.io/gh/pravirkr/dmt)
[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-20-blue)](include/dmt)
[![CUDA](https://img.shields.io/badge/CUDA-12.2%2B-green)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

**`dmt`** is a C++20 library with Python bindings for dedispersing radio data
on CPUs and on NVIDIA and AMD GPUs.

- **FDMT**, **FDMT-FFT**: the fast tree transform, in the time or Fourier
  domain.
- **DDMT**, **SDMT**, **DDMT-FFT**: direct dedispersion, by brute force, with
  partial sums shared between DMs, or in the Fourier domain.
- **CohFDMT**: a coherent search of baseband voltages.
- **FDMTBoxcar**, **FDMTFFTBoxcar**, **CohFDMTBoxcar**: the same transforms
  with a boxcar search, returning candidates.

[Which engine](https://dmt.readthedocs.io/en/latest/getting_started/index.html#which-engine)
says which one to use.

**[Documentation](https://dmt.readthedocs.io)** ·
[Getting started](https://dmt.readthedocs.io/en/latest/getting_started/index.html) ·
[Tutorials](https://dmt.readthedocs.io/en/latest/tutorials/index.html) ·
[Benchmarks](https://dmt.readthedocs.io/en/latest/benchmarks.html)

| Dispersed waterfall $I(\nu, t)$ | DM–time plane after FDMT |
| :---: | :---: |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/waterfall_dark.png"><img alt="Waterfall of a simulated dispersed pulse" src="docs/_static/waterfall.png"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/_static/dmt_dark.png"><img alt="DM-time plane with the pulse as one bright point" src="docs/_static/dmt.png"></picture> |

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

## Quickstart

### Python

```python
import numpy as np
from dmtlib import compute_fdmt
from dmtlib.simulate import generate_frb

# A dispersed burst (DM 150) in a 256-channel, 1 ms filterbank.
waterfall = generate_frb(
    f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024, tsamp=1e-3,
    dm=150.0, amp=3.0, offset=200, noise_rms=1.0,
)

# Dedisperse over delays of 0-256 samples across the band (DM 0-203).
dmt, plan = compute_fdmt(
    waterfall, f_min=1200.0, f_max=1600.0, nchans=256, nsamps=1024,
    tsamp=1e-3, dt_max=256, mode="valid",
)

dmt_plane = dmt.reshape(plan.dmt_ndms, plan.dmt_nsamps)
i_dm, t = np.unravel_index(np.argmax(dmt_plane), dmt_plane.shape)
print(f"Burst at DM {plan.dm_grid_final[i_dm]:.1f} pc cm^-3, sample {t}")
```

For a dedispersed time series to Fourier transform, one call keeps the noise
white and drops the startup samples
([periodicity guide](https://dmt.readthedocs.io/en/latest/pipeline_guide/periodicity.html)):

```python
import dmtlib

dms = np.arange(0.0, 200.0, 1.0)
r = dmtlib.dedisperse(waterfall, 1200.0, 1600.0, 1e-3, dms, engine="fdmt_fft")
r.data  # (n_dm, n_out) time series; r.dms, r.f_ref, r.arrival_times()
```

Waterfalls are `(nchans, nsamps)` in **ascending** frequency (row 0 is the
lowest channel) with `f_min`/`f_max` the band edges. Output times refer to
`f_min` by default; DDMT, SDMT and DDMT-FFT also accept `f_ref=f_max` (for
time series that start at the file's first sample). For SIGPROC data (`foff < 0`), use
`dmtlib.sigproc_band(fch1, foff, nchans)` and `dmtlib.to_ascending()`.

### C++

```cpp
#include <dmt/dmt.hpp>

#include <iostream>
#include <span>
#include <vector>

int main() {
    dmt::algorithms::FDMT fdmt(
        /*f_min=*/1200.0F, /*f_max=*/1600.0F, /*nchans=*/256, /*nsamps=*/1024,
        /*tsamp=*/1e-3F, /*dt_max=*/256, /*dt_min=*/0, /*dt_step=*/1,
        /*use_box_smearing=*/true, /*mode=*/"valid",
        dmt::Exec::cpu(/*nthreads=*/4)  // or dmt::Exec::cuda(0), dmt::Exec::hip(0)
    );

    const auto& plan = fdmt.get_plan();
    std::vector<float> waterfall(256 * 1024, 0.0F);
    std::vector<float> dmt_out(plan.get_dmt_size());  // (ndms, dmt_nsamps), row-major

    fdmt.execute(std::span<const float>(waterfall), std::span<float>(dmt_out));
    std::cout << "Dedispersed " << plan.get_dmt_ndms() << " DM trials\n";
}
```

## Installation

```bash
git clone https://github.com/pravirkr/dmt.git
cd dmt
pip install .          # or: uv pip install .
```

The build picks up a GPU toolchain if it finds one (CUDA first, then ROCm).
To require one, pass `CMAKE_ARGS="-DDMT_GPU=CUDA"` (or `HIP`). It targets the
build machine; for login nodes and containers see the
[installation guide](https://dmt.readthedocs.io/en/latest/getting_started/installation.html).

As a C++ library:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build
```

```cmake
find_package(dmt REQUIRED)
target_link_libraries(my_pipeline PRIVATE dmt::dmt)
```

Requirements, CMake options and development installs are in the
[installation guide](https://dmt.readthedocs.io/en/latest/getting_started/installation.html).

## Benchmarks

Measured on one node: an AMD EPYC 9654 (8 threads, one per CCD) and an NVIDIA
RTX 6000 Ada (device-resident data). Each preset is a survey setup, searched
from DM 0 to 3000 pc cm⁻³ (5% max S/N loss) on a stream of 32 768-sample blocks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="bench/results/plots/dark/reference_rtf.png">
  <img alt="Real-time factor of FDMT, FDMT-FFT, DDMT, SDMT and DDMT-FFT on four presets, on 8 CPU threads and on the GPU" src="bench/results/plots/light/reference_rtf.png">
</picture>

On `meerkat_lband` (4096 channels) FDMT is the fastest engine: 68× real time
on 8 CPU threads (23× faster than brute-force DDMT) and 417× on the GPU (7×
faster than DDMT). With fewer channels the order changes. The
[Benchmarks](https://dmt.readthedocs.io/en/latest/benchmarks.html) page has
the other presets, input widths, the Parkes UWL search and CohFDMT;
[`bench/README.md`](bench/README.md) shows how to reproduce them.

## Citing

If you use `dmt` in your research, please cite the library and the FDMT paper:

```bibtex
@software{kumar2026dmt,
  author = {Kumar, Pravir and Zackay, Barak},
  title  = {{dmt: Fast Dispersion Measure Transform Library}},
  url    = {https://github.com/pravirkr/dmt},
  year   = {2026}
}

@ARTICLE{2017ApJ...835...11Z,
  author  = {{Zackay}, Barak and {Ofek}, Eran O.},
  title   = "{An Accurate and Efficient Algorithm for Detection of Radio Bursts
             with an Unknown Dispersion Measure, for Single-dish Telescopes and
             Interferometers}",
  journal = {\apj},
  year    = 2017,
  volume  = {835},
  number  = {1},
  eid     = {11},
  pages   = {11},
  doi     = {10.3847/1538-4357/835/1/11},
  eprint  = {1411.5373},
  adsurl  = {https://ui.adsabs.harvard.edu/abs/2017ApJ...835...11Z}
}
```

The algorithms build on:

- **FDMT, FDMT-FFT, CohFDMT:** Zackay & Ofek (2017), *ApJ*, 835, 11
  ([arXiv:1411.5373](https://arxiv.org/abs/1411.5373))
- **DDMT:** Barsdell et al. (2012), *MNRAS*, 422, 379
  ([doi:10.1111/j.1365-2966.2012.20622.x](https://doi.org/10.1111/j.1365-2966.2012.20622.x))
- **SDMT:** Naidu et al. (2024), AT-RASC 2024
  ([doi:10.46620/ursiatrasc24/hbrq1825](http://dx.doi.org/10.46620/ursiatrasc24/hbrq1825))
- **DDMT-FFT:** Bassa et al. (2022), *A&A*, 657, A46 (Fourier-domain
  dedispersion); NUFFT kernel from Barnett, Magland & af Klinteberg (2019),
  *SIAM J. Sci. Comput.*, 41, C479

## License

MIT. See [LICENSE](LICENSE).
