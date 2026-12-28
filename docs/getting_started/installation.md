# Installation

You can use `dmt` as a Python library (`dmtlib`), as a C++20 library found
with CMake `find_package(dmt)`, or both.

## System requirements

| Component | Minimum | Notes |
| :--- | :--- | :--- |
| CPU | x86_64 with AVX2/AVX-512, or Apple Silicon (ARM64 with NEON) | |
| C++20 compiler | GCC 11 or Clang 17 | GCC 11+ is the system compiler of Ubuntu 22.04, Debian 12 and RHEL 9 |
| CMake | 3.18 | 3.21+ for the presets and HIP, 3.25.2+ for CUDA; with Ninja or Make |
| Python | 3.12 | |
| FFTW | 3.3 | `libfftw3-dev` on Ubuntu/Debian |
| OpenMP runtime | | `libomp` on macOS; included with GCC on Linux |

A GPU is optional. Each build has one GPU toolchain, and every algorithm runs on
it:

| Toolchain | GPU | Notes |
| :--- | :--- | :--- |
| CUDA Toolkit 12.2+ | NVIDIA, compute capability 7.0+ (7.5+ with CUDA 13) | a 12.x build runs on driver R525 or newer |
| ROCm 6.2+ with hipFFT and rocThrust | AMD, supported by ROCm (HIP) | libhipcxx is used when installed |

::::{tab-set}
:::{tab-item} Ubuntu/Debian
:sync: linux

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build \
  libfftw3-dev libomp-dev
```
:::
:::{tab-item} macOS (Homebrew)
:sync: macos

```bash
brew install cmake ninja fftw libomp
```
:::
:::{tab-item} conda (no root)
:sync: conda

For clusters and other machines without root access, or with a system
compiler older than GCC 11, `environment.yml` provides the compiler, FFTW,
CMake and Python from conda-forge:

```bash
conda env create -f environment.yml   # or mamba / micromamba
conda activate dmt
```

Then install from the clone as below (`pip install .`).
:::
::::

## Python package

### From source with `uv` or `pip`

`dmtlib` builds from source. Clone the repository and install into your
active Python environment:

```bash
git clone https://github.com/pravirkr/dmt.git
cd dmt
```

::::{tab-set}
:::{tab-item} Install
:sync: install

```bash
# Build with scikit-build-core and install
uv pip install .
```
:::
:::{tab-item} Editable (development)
:sync: editable

```bash
# Or an editable install with the development extras
uv pip install -e ".[develop,docs,tests]"
```
:::
::::

### GPU builds

`uv pip install .` already builds the GPU backend when it finds a toolchain
(`DMT_GPU=AUTO`: CUDA first, then ROCm). To require one:

::::{tab-set}
:::{tab-item} CUDA
:sync: cuda

```bash
CMAKE_ARGS="-DDMT_GPU=CUDA" uv pip install .   # NVIDIA
```
:::
:::{tab-item} HIP (AMD ROCm)
:sync: hip

```bash
CMAKE_ARGS="-DDMT_GPU=HIP" uv pip install .    # AMD (ROCm)
```
:::
::::

(login-nodes)=
#### Login nodes, containers and mixed clusters

By default the build targets the machine it runs on: `-march=native` for
the CPU and the GPU it finds. On an HPC login node (often no GPU, and a
different CPU from the compute nodes), in a container image or for a shared
cluster install, name the targets instead, or the build stops at the GPU check or produces code that
dies with `SIGILL` on other nodes:

```bash
CMAKE_ARGS="-DDMT_ENABLE_NATIVE_ARCH=OFF -DDMT_CPU_ARCH=x86-64-v3 \
  -DDMT_GPU=CUDA -DDMT_GPU_CHECK_DEVICE=OFF \
  -DDMT_CUDA_ARCHITECTURES='80;89;90'" uv pip install .
```

`x86-64-v3` (AVX2/FMA) runs on x86 CPUs since Haswell / Zen; use
`x86-64-v4` only where every node has AVX-512. List the compute capability
of each GPU model the jobs will use (`80` A100, `89` L40S/RTX Ada, `90`
H100).

For C++ builds, the `portable` CMake preset sets `x86-64-v3`, turns the GPU
check off and lists the compute capabilities `75`, `80`, `86`, `89` and `90`. It
leaves `DMT_GPU=AUTO`; add `-DDMT_GPU=CUDA` to require CUDA.

### Check the install

```python
import dmtlib

print(dmtlib.__version__)
print(dmtlib.available_backends())   # e.g. ['cpu'] for a CPU-only build
```

## C++ library

### Build and install

```bash
mkdir build && cd build
```

Configure for your backend:

::::{tab-set}
:::{tab-item} CPU
:sync: cpu

```bash
# Configure a CPU-only build
cmake .. -DCMAKE_BUILD_TYPE=Release -DDMT_GPU=OFF
```
:::
:::{tab-item} CUDA
:sync: cuda

```bash
# Configure a CUDA build
cmake .. -DCMAKE_BUILD_TYPE=Release -DDMT_GPU=CUDA \
  -DDMT_CUDA_ARCHITECTURES=native
```
:::
:::{tab-item} HIP (AMD ROCm)
:sync: hip

```bash
# Configure a HIP (ROCm) build
cmake .. -DCMAKE_BUILD_TYPE=Release -DDMT_GPU=HIP \
  -DDMT_HIP_ARCHITECTURES="gfx90a;gfx942"
```
:::
::::

Then build, test and install:

```bash
# Build and run the unit tests
cmake --build . -j
ctest --output-on-failure

# Install to the system or a prefix
cmake --install .
```

### With CMake presets

`CMakePresets.json` (CMake 3.21+) names the common configurations. Each one
configures, builds and tests in its own directory:

```bash
cmake --preset release            # or cuda, hip, portable, asan, ...
cmake --build --preset release
ctest --preset release
```

:::{dropdown} Test threads and labels
:icon: info

Every test runs on one thread, apart from a few CPU tests that use two; ctest
runs them in parallel. Tests use small examples. A test that needs a long run to
exercise its logic gets the label `slow`: the `ci`, `asan` and `coverage` test
presets skip it, and a plain `ctest` or `ctest --preset release` runs it too. The
`coverage` preset also skips the group `cpu-long`.
:::

(find-package)=
### Using `find_package(dmt)`

Once installed, link `dmt::dmt` in your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_telescope_pipeline CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(dmt REQUIRED)

add_executable(search_engine main.cpp)
target_link_libraries(search_engine PRIVATE dmt::dmt)
```

The installed headers are the same for every build and include no GPU
runtime header; `dmt::available_backends()` reports the backends at run time.
Static and shared installs both work: where a static `dmt` needs them, the
package config finds FFTW, OpenMP and the GPU libraries (CUDA Toolkit, or
HIP, hipFFT and rocThrust) for you.

### Using dmt as a dependency

To build `dmt` inside your own project instead of installing it, use
FetchContent, CPM or `add_subdirectory`. As a subproject, `dmt` defaults
`DMT_BUILD_PYTHON` and `DMT_BUILD_TESTING` to `OFF`, so only the library is
built. FFTW 3 (float) and OpenMP must be installed on the system.

```cmake
include(FetchContent)
FetchContent_Declare(
  dmt
  GIT_REPOSITORY https://github.com/pravirkr/dmt.git
  GIT_TAG main            # pin a tag or commit in production
)
set(DMT_GPU OFF CACHE STRING "" FORCE)   # or AUTO / CUDA / HIP
FetchContent_MakeAvailable(dmt)

target_link_libraries(my_pipeline PRIVATE dmt::dmt)
```

With CPM: `CPMAddPackage("gh:pravirkr/dmt#main")`. With a vendored copy:
`add_subdirectory(external/dmt)`. Then continue with the [C++ quickstart](quickstart_cpp.md).

## CMake options

| CMake option | Default | Description |
| :--- | :--- | :--- |
| `DMT_BUILD_PYTHON` | `ON` under `pip install` (scikit-build-core), else `OFF` | Build Python bindings via pybind11 (the presets that need them set it) |
| `DMT_BUILD_TESTING` | `ON` (top level), `OFF` (subproject) | Build the Catch2 C++ unit tests |
| `DMT_GPU` | `AUTO` | GPU backend: `AUTO` (CUDA if nvcc is found, else HIP if ROCm is found), `CUDA`, `HIP` (require one), `OFF`. One per build |
| `DMT_GPU_CHECK_DEVICE` | `ON` | With `DMT_GPU=CUDA`/`HIP`, require a visible GPU at configure time (`OFF` for build-only machines) |
| `DMT_CUDA_ARCHITECTURES` | `native` | CUDA architectures, e.g. `80` or `86;90` (passed to `CMAKE_CUDA_ARCHITECTURES`) |
| `DMT_HIP_ARCHITECTURES` | `gfx90a;gfx942` | AMD architectures (passed to `CMAKE_HIP_ARCHITECTURES`), e.g. `gfx1100` for RDNA3 |
| `DMT_ENABLE_NATIVE_ARCH`| `ON` | `-march=native` in Release builds. Turn `OFF` for binaries or wheels that must run on other CPUs |
| `DMT_CPU_ARCH` | (empty) | Fixed Release `-march` value that overrides native, e.g. `x86-64-v3` (AVX2), `x86-64-v4` (AVX-512) |
| `BUILD_SHARED_LIBS` | `OFF` | Build shared library (`ON`) or static library (`OFF`) |

:::{dropdown} Benchmarks, docs, coverage and dependency options
:icon: info

| CMake option | Default | Description |
| :--- | :--- | :--- |
| `DMT_BUILD_BENCHMARKS` | `OFF` | Build the benchmark programs (see `bench/README.md`) |
| `DMT_BUILD_DOCS` | `OFF` | Add the `docs` target, which builds this site (needs Sphinx and Doxygen) |
| `DMT_ENABLE_IPO` | `OFF` | Link-time optimization in Release builds |
| `DMT_USE_SYSTEM_DEPS` | `OFF` | Prefer compatible system packages over the pinned bundled dependencies (fmt) |
| `DMT_ENABLE_COVERAGE` | `OFF` | Coverage instrumentation |
:::

```{warning}
`DMT_ENABLE_NATIVE_ARCH=OFF` without `DMT_CPU_ARCH` builds for the baseline CPU
(SSE2 on x86-64). The SIMD kernels are chosen at compile time, so this leaves out
the AVX2 and AVX-512 paths. For binaries that must run on other CPUs, set both:
see {ref}`login nodes and containers <login-nodes>`.
```
