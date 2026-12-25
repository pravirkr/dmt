"""Run the developer studies behind the guide's tuning tables, once each.

The studies use ``dmt_bench`` (developer microbenchmarks) and one
``dmt_bench_suite`` point, like the published suites (GPU: median of 3
after warm-up; CPU: one measurement after 0.2 s of untimed calls, because
the cores need tens of milliseconds of load to reach full clock and the
study calls are short): CPU on 8 threads, one per core
complex (``OMP_PLACES='{8}:8:8'``, ``OMP_PROC_BIND=true``, ``setarch -R``),
GPU device-resident, each part started only when its core complexes or the
GPU are idle (``--ignore-gate``).

    python bench/scripts/run_studies.py                 # CPU, then GPU
    python bench/scripts/run_studies.py --no-gpu --only fused,packed
    python bench/scripts/run_studies.py --summary-only  # rewrite summary.md

Studies (JSON in ``bench/results/studies/<machine>/``):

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
- ``multibeam``: multi-beam inline vs ``BeamState`` scaling across backends.
- ``boxcar_screen``: boxcar screening modes and trapezoid vs rectangular studies.

``summary.md`` next to them lists every point's time (and fusion depth) in a
table; the guide pages quote these numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_context import DEFAULT_PLACES, cpu_gate, gpu_gate, source_tree_sha256
from run_suite import (
    MACHINE,
    REPO,
    build_type,
    compact_benchmark_json,
    context_arg,
    cpu_model,
    dmt_version,
    gpu_model,
    ram_gb,
    stale_reason,
)

# name -> (kind, binary, filter, extra environment)
# Untimed warm-up before each CPU study point (seconds): the worker cores idle
# near 1.5 GHz and need ~40 ms of load to reach full clock.
CPU_WARMUP_S = 0.2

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
_UNIT_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}


def find_build(build_dir: str | None) -> Path:
    candidates = (
        [Path(build_dir)]
        if build_dir
        else [REPO / "build", REPO / "build2", *sorted(REPO.glob("build*"))]
    )
    for cand in candidates:
        base = cand if cand.is_absolute() else REPO / cand
        if (base / "bench" / "dmt_bench").is_file():
            return base
    sys.exit("dmt_bench not found; build with -DDMT_BUILD_BENCHMARKS=ON or pass "
             "--build-dir")  # fmt: skip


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
    tmp = out.with_name(out.name + ".partial")
    setarch = shutil.which("setarch") if sys.platform == "linux" else None
    cmd = [
        *([setarch, "-R"] if setarch else []),
        str(exe),
        f"--benchmark_filter={regex}",
        "--benchmark_repetitions=1",
        "--benchmark_min_time=1x",
        *([f"--benchmark_min_warmup_time={CPU_WARMUP_S}"] if kind == "cpu" else []),
        f"--benchmark_out={tmp}",
        "--benchmark_out_format=json",
        "--benchmark_context="
        + context_arg({**ctx, "omp_places": env.get("OMP_PLACES", "-")}),
    ]
    print(f"[{name}] {binary} -> {out}", flush=True)
    start = time.monotonic()
    subprocess.run(cmd, check=True, env=env, cwd=REPO, stdout=subprocess.DEVNULL)  # noqa: S603
    data = json.loads(tmp.read_text()) if tmp.is_file() else {}
    if not data.get("benchmarks"):
        tmp.unlink(missing_ok=True)
        print(f"[{name}] no benchmark matched; {out.name} left unchanged")
        return False
    tmp.write_text(json.dumps(data))
    compact_benchmark_json(tmp)
    tmp.replace(out)
    print(f"[{name}] done in {time.monotonic() - start:.0f} s")
    return True


def _rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    return [
        b
        for b in data.get("benchmarks", [])
        if b.get("run_type") != "aggregate" and not b.get("error_occurred")
    ]


def _all_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    return [b for b in data.get("benchmarks", []) if b.get("run_type") != "aggregate"]


def _fmt_mem(b: float) -> str:
    gib = b / (1024**3)
    return f"{gib:.2f} GiB" if gib >= 1.0 else f"{b / (1024**2):.0f} MiB"


def _clean_bench_name(name: str) -> str:
    return re.sub(r"/(min_warmup_time:[\d.]+/)?(real|manual)_time$", "", name)


def summary_md(out_dir: Path) -> str:
    """One table per study: every point's time per call (and key counters)."""
    out = ["<!-- generated by bench/scripts/run_studies.py; do not edit -->", ""]
    for name in STUDIES:
        path = out_dir / f"{name}.json"
        if not path.is_file():
            continue
        ctx = json.loads(path.read_text()).get("context", {})
        model = ctx.get("cpu_model" if name.startswith("cpu") else "gpu_model", "-")
        sha = ctx.get("dmt_build_git_sha", "-")[:12]
        method = (
            f"one measurement per point after {CPU_WARMUP_S} s of warm-up"
            if name.startswith("cpu")
            else "median of 3 after warm-up"
        )
        out += [
            f"### {name}",
            "",
            (
                f"`{STUDIES[name][1]}`, {method}; {model}, "
                f"OMP_PLACES `{ctx.get('omp_places', '-')}`, dmt "
                f"{ctx.get('dmt_version', '-')} ({sha})."
            ),
            "",
        ]
        if "multibeam" in name:
            is_gpu = name.startswith("gpu")
            peak_col = "peak VRAM" if is_gpu else "peak RSS"
            out += [
                f"| benchmark | batch (ms) | ms/beam | eff. RT beams | beam state | {peak_col} |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for b in _all_rows(path):
                name_b = _clean_bench_name(b["name"])
                if b.get("error_occurred"):
                    msg = b.get("error_message", "skipped")
                    out.append(f"| `{name_b}` | *{msg}* | — | — | — | — |")
                    continue
                t = b["real_time"] * _UNIT_MS[b.get("time_unit", "ns")]
                nb = float(b.get("nbeams", 1.0))
                rtf = float(b.get("realtime_factor", 0.0))
                bs = float(b.get("beam_state_bytes", 0.0))
                pk = float(
                    b.get("peak_device_bytes" if is_gpu else "peak_rss_bytes", 0.0)
                )
                bs_str = _fmt_mem(bs) if bs > 0 else "inline"
                out.append(
                    f"| `{name_b}` | {t:.1f} | {t / nb:.1f} | {rtf:.1f}× "
                    f"| {bs_str} | {_fmt_mem(pk)} |"
                )
        elif "boxcar_screen" in name:
            out += [
                "| benchmark | time (ms) | RTF | detected | emitted |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
            for b in _rows(path):
                name_b = _clean_bench_name(b["name"])
                t = b["real_time"] * _UNIT_MS[b.get("time_unit", "ns")]
                rtf = float(b.get("realtime_factor", 0.0))
                det = int(b.get("total_detected", 0))
                em = int(b.get("candidates_per_block", 0))
                out.append(f"| `{name_b}` | {t:.2f} | {rtf:.1f}× | {det:,} | {em:,} |")
        else:
            out += [
                "| benchmark | time (ms) | fusion depth |",
                "| :--- | ---: | ---: |",
            ]
            for b in _rows(path):
                name_b = _clean_bench_name(b["name"])
                t = b["real_time"] * _UNIT_MS[b.get("time_unit", "ns")]
                fuse = f"{b['fuse']:.0f}" if "fuse" in b else "—"
                out.append(f"| `{name_b}` | {t:.3f} | {fuse} |")
        out.append("")
    return "\n".join(out)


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
        "--summary-only", action="store_true", help="only rewrite summary.md"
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
    if not args.summary_only:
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
        build = find_build(args.build_dir)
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
        os.environ.setdefault(
            "DMT_FFTW_WISDOM", str(build / f"fftw_{args.machine}.wisdom")
        )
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
    if not out_dir.is_dir():
        sys.exit(f"no studies under {out_dir}")
    (out_dir / "summary.md").write_text(summary_md(out_dir))
    print(f"wrote {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
