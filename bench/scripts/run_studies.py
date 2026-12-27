"""Run the developer studies behind the guide's tuning figures, once each.

The studies use ``dmt_bench`` (developer microbenchmarks) and points of
``dmt_bench_suite``, run like the published suites (method:
bench/README.md). A CPU point is one measurement after 0.2 s of untimed
calls, because the cores need tens of milliseconds of load to reach full
clock and the study calls are short.

    python bench/scripts/run_studies.py                 # CPU, then GPU
    python bench/scripts/run_studies.py --no-gpu --only cpu_fused,cpu_packed

Studies (JSON in ``bench/results/studies/<machine>/``, drawn by
``plot_studies.py``):

- ``cpu_fused``: FDMT level fusion, every fixed depth 0-10 and the automatic
  depth, at 4096, 16384 and 65536 samples (``BM_fdmt_fused``): how close
  the automatic rule comes to the best depth at 8 threads.
- ``cpu_packed``: FDMT packed input, every width, integer tree on and off,
  unfused and automatic fusion (``BM_fdmt_packed``).
- ``cpu_place_888`` / ``cpu_place_88``: the ``cryopaf_low`` reference-point
  FDMT with one thread per core complex (``{8}:8:8``) against eight cores of
  one complex (``{8}:8``).
- ``gpu_packed``: the CUDA FDMT on packed input and fusion depths
  (``BM_fdmt_execute_cuda_packed``).
- ``gpu_cfdmt_stages``: the CohFDMT GPU stages (``BM_cfdmt_cuda_*``).
- ``{cpu,gpu}_multibeam_{meerkat,dsa}``: multi-beam FDMTBoxcar, inline beams
  against one engine with swapped ``BeamState``.
- ``{cpu,gpu}_boxcar_screen``: boxcar screening modes, and trapezoid against
  rectangular filters.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_context import DEFAULT_PLACES, cpu_gate, gpu_gate, source_tree_sha256
from run_suite import (
    MACHINE,
    REPO,
    build_type,
    cpu_model,
    dmt_version,
    find_binary,
    gpu_model,
    ram_gb,
    run_benchmark,
    stale_reason,
)

# Untimed warm-up before each CPU study point (seconds): the worker cores idle
# near 1.5 GHz and need ~40 ms of load to reach full clock.
CPU_WARMUP_S = 0.2

# name -> (kind, binary, filter, extra environment)
STUDIES: dict[str, tuple[str, str, str, dict[str, str]]] = {
    "cpu_fused": (
        "cpu",
        "dmt_bench",
        r"/BM_fdmt_fused/(4096|16384|65536)/8/",
        {},
    ),
    "cpu_packed": ("cpu", "dmt_bench", r"/BM_fdmt_packed/", {}),
    "cpu_place_888": (
        "cpu",
        "dmt_bench_suite",
        r"^suite/ref/FDMT/cpu8/",
        {"DMT_BENCH_CONFIG": "cryopaf_low", "OMP_PLACES": DEFAULT_PLACES},
    ),
    "cpu_place_88": (
        "cpu",
        "dmt_bench_suite",
        r"^suite/ref/FDMT/cpu8/",
        {"DMT_BENCH_CONFIG": "cryopaf_low", "OMP_PLACES": "{8}:8"},
    ),
    "gpu_packed": ("gpu", "dmt_bench", r"/BM_fdmt_execute_cuda_packed/", {}),
    "gpu_cfdmt_stages": (
        "gpu",
        "dmt_bench",
        r"^BM_cfdmt_cuda_(execute|stage_)",
        {},
    ),
    "cpu_multibeam_meerkat": (
        "cpu",
        "dmt_bench_suite",
        r"^BM_multibeam/meerkat_lband/cpu",
        {"DMT_BENCH_CONFIG": "meerkat_lband"},
    ),
    "gpu_multibeam_meerkat": (
        "gpu",
        "dmt_bench_suite",
        r"^BM_multibeam/meerkat_lband/(cuda|hip)",
        {"DMT_BENCH_CONFIG": "meerkat_lband"},
    ),
    "cpu_multibeam_dsa": (
        "cpu",
        "dmt_bench_suite",
        r"^BM_multibeam/dsa_full/cpu",
        {"DMT_BENCH_CONFIG": "dsa_full"},
    ),
    "gpu_multibeam_dsa": (
        "gpu",
        "dmt_bench_suite",
        r"^BM_multibeam/dsa_full/(cuda|hip)",
        {"DMT_BENCH_CONFIG": "dsa_full"},
    ),
    "cpu_boxcar_screen": (
        "cpu",
        "dmt_bench_suite",
        r"^BM_fdmt_boxcar_stream/dsa_full/uint4/wtsp:1\.5/sb:(0|4)/",
        {
            "DMT_BENCH_CONFIG": "dsa_full",
            "DMT_BENCH_SCREEN": "none,auto",
            "DMT_BENCH_TRAPEZOID": "both",
            "DMT_BENCH_THRESH": "6,4",
        },
    ),
    "gpu_boxcar_screen": (
        "gpu",
        "dmt_bench_suite",
        r"^BM_fdmt_boxcar_cuda/dsa_full/fused_uint4/wtsp:1\.5/sb:(0|4)/",
        {
            "DMT_BENCH_CONFIG": "dsa_full",
            "DMT_BENCH_SCREEN": "none,auto",
            "DMT_BENCH_TRAPEZOID": "both",
            "DMT_BENCH_THRESH": "6,4",
        },
    ),
}


def run_study(name: str, build: Path, out_dir: Path, ctx: dict[str, str]) -> bool:
    """Run one study into out_dir/<name>.json; False when nothing matched."""
    kind, binary, regex, extra = STUDIES[name]
    exe = build / "bench" / binary
    env = {**os.environ, **extra}
    if kind == "cpu":
        env.update(
            OMP_NUM_THREADS="8",
            OMP_PROC_BIND="true",
            OMP_PLACES=extra.get("OMP_PLACES", DEFAULT_PLACES),
            DMT_BENCH_THREADS="8",
        )
    out = out_dir / f"{name}.json"
    warmup = [f"--benchmark_min_warmup_time={CPU_WARMUP_S}"] if kind == "cpu" else []
    print(f"[{name}] {binary} -> {out}", flush=True)
    start = time.monotonic()
    study_ctx = {**ctx, "omp_places": env.get("OMP_PLACES", "-")}
    if not run_benchmark(exe, regex, out, env, study_ctx, *warmup, quiet=True):
        print(f"[{name}] no benchmark matched; {out.name} left unchanged")
        return False
    print(f"[{name}] done in {time.monotonic() - start:.0f} s")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--machine", default=MACHINE, help=f"results folder (default {MACHINE})"
    )
    ap.add_argument("--build-dir", help="CMake build directory (default: auto)")
    ap.add_argument("--cpu", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--only", default="", help=f"comma-separated subset of {', '.join(STUDIES)}"
    )
    ap.add_argument(
        "--ignore-gate", action="store_true", help="run on busy cores / GPU"
    )
    ap.add_argument(
        "--allow-stale", action="store_true", help="run binaries older than the sources"
    )
    ap.add_argument(
        "--results",
        help="output directory (default bench/results/studies/<machine>)",
    )
    args = ap.parse_args()

    out_dir = (
        Path(args.results).resolve()
        if args.results
        else REPO / "bench" / "results" / "studies" / args.machine
    )
    wanted = [s.strip() for s in args.only.split(",") if s.strip()] or list(STUDIES)
    unknown = [s for s in wanted if s not in STUDIES]
    if unknown:
        ap.error(f"unknown studies: {', '.join(unknown)}")
    wanted = [
        s
        for s in wanted
        if (STUDIES[s][0] == "cpu" and args.cpu)
        or (STUDIES[s][0] == "gpu" and args.gpu)
    ]
    build = find_binary(args.build_dir, "dmt_bench").parent.parent
    for binary in sorted({STUDIES[s][1] for s in wanted}):
        stale = stale_reason(build / "bench" / binary)
        if stale and not args.allow_stale:
            sys.exit(f"{binary} is stale: {stale} (rebuild, or --allow-stale)")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = {
        "machine": args.machine,
        "cpu_model": cpu_model(),
        "gpu_model": gpu_model("cuda") or gpu_model("hip"),
        "ram_gb": f"{ram_gb():.0f}",
        "dmt_version": dmt_version(),
        "build_type": build_type(build / "bench" / "dmt_bench"),
        "threads": "8",
        "source_tree_sha256": source_tree_sha256(),
        "fftw_planner": "measure",
    }
    os.environ.setdefault("DMT_FFTW_PLANNER", "measure")
    os.environ.setdefault("DMT_FFTW_WISDOM", str(build / f"fftw_{args.machine}.wisdom"))
    gates: dict[str, tuple[bool, str]] = {}
    for name in wanted:
        kind = STUDIES[name][0]
        if kind not in gates:
            gates[kind] = cpu_gate(DEFAULT_PLACES) if kind == "cpu" else gpu_gate()
            print(f"[{kind}] gate: {gates[kind][1]}", flush=True)
        ok, gate = gates[kind]
        if not ok and not args.ignore_gate:
            sys.exit(f"[{name}] not started: {gate} (--ignore-gate runs anyway)")
        run_study(name, build, out_dir, {**base, "gate": gate})
    print("Next: python bench/scripts/plot_studies.py")


if __name__ == "__main__":
    main()
