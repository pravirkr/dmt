"""Summarise the GUPPI baseband search matrix suite (``--suite cfdmt_boxcar``).

Reads ``bench/results/cfdmt_boxcar/<machine>/suite_cfdmt_boxcar_*.json`` written
by ``run_suite.py --suite cfdmt_boxcar`` and writes Markdown runtime and memory
matrix tables to:

    bench/results/cfdmt_boxcar/plots/cfdmt_boxcar_summary.md

Usage:
    python bench/scripts/summarize_cfdmt_boxcar.py
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
UNIT_S = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
DMW_ORDER = (20, 5, 2)
MUL = "\u00d7"
EN_DASH = "\u2013"
EM_DASH = "\u2014"


@dataclass
class Row:
    machine: str
    section: str
    backend: str
    params: dict[str, str]
    time_s: float = float("nan")
    peak_bytes: float = float("nan")
    counters: dict[str, float] = field(default_factory=dict)
    skipped: str = ""

    @property
    def is_gpu(self) -> bool:
        return not self.backend.startswith("cpu")

    @property
    def rtf(self) -> float:
        return self.counters.get("rtf", float("nan"))


def _fmt_time(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "-"
    ms = seconds * 1e3
    if ms < 100.0:
        return f"{ms:.2f} ms"
    if ms < 1000.0:
        return f"{ms:.1f} ms"
    return f"{seconds:.3f} s"


def _fmt_rtf(rtf: float) -> str:
    if not math.isfinite(rtf):
        return "-"
    if rtf >= 100.0:
        return f"{rtf:.0f}{MUL}"
    if rtf >= 10.0:
        return f"{rtf:.1f}{MUL}"
    return f"{rtf:.2f}{MUL}"


def _fmt_mem_mib(mib: float) -> str:
    if not math.isfinite(mib):
        return "-"
    if mib >= 1024.0:
        return f"{mib / 1024.0:.2f} GiB"
    if mib < 10.0:
        return f"{mib:.2f} MiB"
    return f"{mib:.0f} MiB"


def _backend_label(backend: str) -> str:
    if backend.startswith("cpu"):
        return f"CPU ({backend[3:]} thr.)"
    return "GPU"


def _parse_entry(machine: str, entry: dict[str, Any]) -> Row | None:
    if entry.get("run_type") == "aggregate":
        return None
    parts = entry["name"].split("/")
    if len(parts) < 4 or parts[0] != "cfdmt_boxcar":
        return None
    params = dict(tok.split(":", 1) for tok in parts[3:] if ":" in tok)
    row = Row(machine=machine, section=parts[1], backend=parts[2], params=params)
    if entry.get("error_occurred") or entry.get("skipped"):
        row.skipped = entry.get("error_message", "skipped")
        return row
    row.time_s = float(entry["real_time"]) * UNIT_S[entry.get("time_unit", "ms")]
    row.counters = {
        k: float(v)
        for k, v in entry.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    row.peak_bytes = float(
        entry.get("peak_device_bytes", entry.get("peak_rss_bytes", float("nan")))
    )
    return row


def load(results_dir: Path) -> tuple[list[Row], dict[str, dict[str, str]]]:
    rows: list[Row] = []
    contexts: dict[str, dict[str, str]] = {}
    for path in sorted(results_dir.glob("*/suite_cfdmt_boxcar_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        machine = path.parent.name
        ctx = contexts.setdefault(machine, {})
        for k, v in data.get("context", {}).items():
            if v and v != "-":
                ctx[k] = str(v)
        for b in data.get("benchmarks", []):
            row = _parse_entry(machine, b)
            if row is not None:
                rows.append(row)
    return rows, contexts


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _matrix_table(rows: list[Row], nps: list[int], *, is_gpu: bool) -> list[str]:
    by_key = {
        (int(r.params["np"]), int(r.params["dmw"])): r
        for r in rows
        if r.is_gpu == is_gpu and "np" in r.params and "dmw" in r.params
    }
    lines = [
        _md_row(
            [
                "$n_p$",
                r"$t_{\mathrm{samp}}$",
                r"$n_{\mathrm{ch}}$",
                "ΔDM = 20",
                "ΔDM = 5",
                "ΔDM = 2",
            ]
        ),
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n_p in nps:
        sample = next(
            (
                by_key[(n_p, d)]
                for d in DMW_ORDER
                if (n_p, d) in by_key and not by_key[(n_p, d)].skipped
            ),
            None,
        )
        tsamp = (
            f"{sample.counters.get('tsamp_us', float('nan')):.2f} µs"
            if sample is not None
            else f"{n_p / 2.9296875:.2f} µs"
        )
        nch = (
            f"{int(sample.counters.get('nchans', 0))}"
            if sample is not None
            else f"{96 * n_p}"
        )
        cells = [str(n_p), tsamp, nch]
        for dmw in DMW_ORDER:
            r = by_key.get((n_p, dmw))
            if r is None:
                cells.append(EM_DASH)
            elif r.skipped:
                cells.append("over budget")
            else:
                path = "fused" if r.counters.get("fused", 0.0) > 0.5 else "cuFFT"
                suffix = f" ({path})" if is_gpu else ""
                cells.append(f"**{_fmt_rtf(r.rtf)}** / {_fmt_time(r.time_s)}{suffix}")
        lines.append(_md_row(cells))
    return lines


def _render_single_details(rows: list[Row]) -> list[str]:
    cols = [
        "backend",
        "$n_p$",
        r"$t_{\mathrm{samp}}$",
        "ΔDM",
        r"$n_{\mathrm{ch}}$",
        r"$m_{\mathrm{bin}}$",
        "kernel",
        "coarse / fine DMs",
        "stride",
        "time / block",
        "RTF",
        "engine",
        "peak",
    ]
    lines = [
        _md_row(cols),
        "|:---|---:|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        rows,
        key=lambda r: (
            0 if r.is_gpu else 1,
            -int(r.params["np"]),
            -int(r.params["dmw"]),
        ),
    )
    for r in ordered:
        b = _backend_label(r.backend)
        n_p = int(r.params["np"])
        dmw = int(r.params["dmw"])
        if r.skipped:
            lines.append(
                _md_row(
                    [
                        b,
                        str(n_p),
                        f"{n_p / 2.9296875:.2f} µs",
                        str(dmw),
                        str(96 * n_p),
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                        "skipped",
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                    ]
                )
            )
            continue
        c = r.counters
        kernel = (
            "fused"
            if (r.is_gpu and c.get("fused", 0.0) > 0.5)
            else ("cuFFT" if r.is_gpu else "FFTW")
        )
        lines.append(
            _md_row(
                [
                    b,
                    str(n_p),
                    f"{c['tsamp_us']:.2f} µs",
                    str(dmw),
                    str(int(c["nchans"])),
                    str(int(c["mbin"])),
                    kernel,
                    f"{int(c['ndm_coh'])} / {int(c['ndm'])}",
                    f"{c['stride_s']:.3f} s",
                    _fmt_time(r.time_s),
                    _fmt_rtf(r.rtf),
                    _fmt_mem_mib(c["engine_mib"]),
                    _fmt_mem_mib(r.peak_bytes / (1024**2)),
                ]
            )
        )
    return lines


def _render_twostage_details(rows: list[Row], single_rows: list[Row]) -> list[str]:
    single_rtf = {
        (r.is_gpu, int(r.params["np"]), int(r.params["dmw"])): r.rtf
        for r in single_rows
        if not r.skipped
    }
    cols = [
        "backend",
        "$n_p$",
        r"$t_{\mathrm{samp}}$",
        "ΔDM",
        r"$m_{\mathrm{bin}}$",
        "data / iter",
        "stage 1",
        "stage 2",
        "total",
        "RTF",
        "vs single",
        "engine (S1+S2)",
        "peak",
    ]
    lines = [
        _md_row(cols),
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        rows,
        key=lambda r: (
            0 if r.is_gpu else 1,
            -int(r.params["np"]),
            -int(r.params["dmw"]),
        ),
    )
    for r in ordered:
        b = _backend_label(r.backend)
        n_p = int(r.params["np"])
        dmw = int(r.params["dmw"])
        if r.skipped:
            lines.append(
                _md_row(
                    [
                        b,
                        str(n_p),
                        f"{n_p / 2.9296875:.2f} µs",
                        str(dmw),
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                        "skipped",
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                        EM_DASH,
                    ]
                )
            )
            continue
        c = r.counters
        ref = single_rtf.get((r.is_gpu, n_p, dmw))
        speedup = (
            f"{r.rtf / ref:.2f}{MUL}"
            if ref and math.isfinite(ref) and ref > 0
            else EM_DASH
        )
        lines.append(
            _md_row(
                [
                    b,
                    str(n_p),
                    f"{c['tsamp_us']:.2f} µs",
                    str(dmw),
                    str(int(c["mbin"])),
                    f"{c['data_s']:.3f} s",
                    _fmt_time(c["stage1_ms"] * 1e-3),
                    _fmt_time(c["stage2_ms"] * 1e-3),
                    _fmt_time(r.time_s),
                    _fmt_rtf(r.rtf),
                    speedup,
                    _fmt_mem_mib(c["engine_mib"]),
                    _fmt_mem_mib(r.peak_bytes / (1024**2)),
                ]
            )
        )
    return lines


def _render_filterbank(rows: list[Row]) -> list[str]:
    view_order = {"time_3072": 0, "time_768": 1, "line_4096": 2}
    cols = [
        "view",
        "backend",
        "$n_v$",
        "tscrunch",
        r"$n_{\mathrm{ch}}$",
        r"$n_{\mathrm{time}}$",
        "time / 179 ms block",
        "RTF",
        "engine",
        "output",
        "peak",
    ]
    lines = [
        _md_row(cols),
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        rows,
        key=lambda r: (
            view_order.get(r.params.get("view", ""), 99),
            0 if r.is_gpu else 1,
        ),
    )
    for r in ordered:
        c = r.counters
        lines.append(
            _md_row(
                [
                    f"`{r.params.get('view', '?')}`",
                    _backend_label(r.backend),
                    str(int(c["n_v"])),
                    str(int(c["tscrunch"])),
                    str(int(c["nchans"])),
                    str(int(c["ntime"])),
                    _fmt_time(r.time_s),
                    _fmt_rtf(r.rtf),
                    _fmt_mem_mib(c["engine_mib"]),
                    f"{c['output_mib']:.2f} MiB",
                    _fmt_mem_mib(r.peak_bytes / (1024**2)),
                ]
            )
        )
    return lines


def _render_dense_ref(rows: list[Row]) -> list[str]:
    cols = [
        "config",
        "backend",
        r"$n_{\mathrm{ch}}$",
        r"$m_{\mathrm{bin}}$",
        "coarse / fine DMs",
        "block",
        "useful",
        "time / block",
        "RTF",
        "engine",
        "peak",
    ]
    lines = [
        _md_row(cols),
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        rows, key=lambda r: (r.params.get("cfg", ""), 0 if r.is_gpu else 1)
    )
    for r in ordered:
        c = r.counters
        lines.append(
            _md_row(
                [
                    f"`{r.params.get('cfg', '?')}`",
                    _backend_label(r.backend),
                    str(int(c["nchans"])),
                    str(int(c["mbin"])),
                    f"{int(c['ndm_coh'])} / {int(c['ndm'])}",
                    f"{c['block_s']:.3f} s",
                    f"{100.0 * c['efficiency']:.0f}%",
                    _fmt_time(r.time_s),
                    _fmt_rtf(r.rtf),
                    _fmt_mem_mib(c["engine_mib"]),
                    _fmt_mem_mib(r.peak_bytes / (1024**2)),
                ]
            )
        )
    return lines


def _render_matrix_section(
    title: str,
    rows: list[Row],
    threads: str,
    gpu_sub: str,
    cpu_sub: str,
) -> list[str]:
    out = [title, ""]
    gpu_nps = sorted({int(r.params["np"]) for r in rows if r.is_gpu}, reverse=True)
    cpu_nps = sorted({int(r.params["np"]) for r in rows if not r.is_gpu}, reverse=True)
    if gpu_nps:
        out.extend([gpu_sub, "", *_matrix_table(rows, gpu_nps, is_gpu=True), ""])
    if cpu_nps:
        out.extend(
            [
                cpu_sub.format(threads=threads),
                "",
                *_matrix_table(rows, cpu_nps, is_gpu=False),
                "",
            ]
        )
    return out


def render(results_dir: Path, out_path: Path) -> None:
    rows, contexts = load(results_dir)
    if not rows:
        msg = f"no cfdmt_boxcar results found under {results_dir}"
        raise SystemExit(msg)

    machine = min(contexts)
    ctx = contexts[machine]
    cpu_model = ctx.get("cpu_model", "unknown CPU")
    gpu_model = ctx.get("gpu_model", "unknown GPU")
    threads = ctx.get("threads", "8")
    places = ctx.get("placement", "-")
    sha = ctx.get("dmt_build_git_sha", ctx.get("source_head", "unknown"))[:12]
    dirty = ctx.get("dmt_build_git_dirty", "no")
    budget = ctx.get("max_gib", "10")
    planner = ctx.get("fftw_planner", "measure")

    single = [r for r in rows if r.section == "single"]
    twostage = [r for r in rows if r.section == "twostage"]
    fb = [r for r in rows if r.section == "filterbank"]
    dense = [r for r in rows if r.section == "dense_ref"]

    lines: list[str] = [
        "<!-- generated by bench/scripts/summarize_cfdmt_boxcar.py; do not edit -->",
        "",
        (
            f"Machine `{machine}`: {cpu_model} ({threads} threads, "
            f"`OMP_PLACES={places}`), {gpu_model}; commit `{sha}` (dirty: {dirty}); "
            f"memory budget {budget} GiB; FFTW planner `{planner}`. GPU points are "
            "device-resident (median of 3 after pre-heat and warm-up); CPU points "
            "are one steady-state measurement."
        ),
        "",
        (
            f"Geometry: stitched GBT 820 MHz GUPPI baseband (`96 {MUL} 2.9296875 MHz`, "
            f"`660.84{EN_DASH}942.09 MHz`, int8 `FTPRI`, `descending=True`, "
            "`lower_sideband=True`, `dm_min = 500 pc cm^-3`, `dt_step = 1`, "
            "`max_boxcar = 128`, `wtsp = 1.5`, `detect_thresh = 8.0`). *RTF*: "
            f"seconds of baseband searched per wall second (> 1{MUL} is faster than "
            "real time). *engine*: library-reported allocated bytes (`budgeted()` on "
            "GPU, `total()` on CPU); *peak*: measured peak device bytes (GPU) or "
            "process peak RSS (CPU)."
        ),
        "",
    ]

    if single:
        lines.extend(
            _render_matrix_section(
                (
                    "### Single-stage `CohFDMTBoxcar` runtime matrix "
                    "(skewed, DM 500 + ΔDM)"
                ),
                single,
                threads,
                "#### GPU (`RTF / time per block`)",
                "#### CPU, {threads} threads (`RTF / time per block`)",
            )
        )
        lines.extend(
            [
                "#### Single-stage detailed breakdown",
                "",
                *_render_single_details(single),
                "",
            ]
        )

    if twostage:
        lines.extend(
            _render_matrix_section(
                (
                    "### Two-stage `BasebandDechirp(500)` + "
                    "`CohFDMTBoxcar(0, ΔDM)` runtime matrix"
                ),
                twostage,
                threads,
                "#### GPU (`RTF / time per iteration`, device-to-device)",
                "#### CPU, {threads} threads (`RTF / time per iteration`)",
            )
        )
        lines.extend(
            [
                "#### Two-stage detailed breakdown",
                "",
                *_render_twostage_details(twostage, single),
                "",
            ]
        )

    if fb:
        lines.extend(
            [
                (
                    "### `BasebandFilterbank` diagnostic / RFI views "
                    f"(96 {MUL} 524,288 GUPPI block)"
                ),
                "",
                *_render_filterbank(fb),
                "",
            ]
        )

    if dense:
        lines.extend(
            [
                "### Dense `CohFDMT` `dt_step = 1` reference points",
                "",
                *_render_dense_ref(dense),
                "",
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {out_path.relative_to(REPO)} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--results",
        type=Path,
        default=REPO / "bench" / "results" / "cfdmt_boxcar",
        help="directory containing <machine>/suite_cfdmt_boxcar_*.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output Markdown path (default: <results>/plots/cfdmt_boxcar_summary.md)",
    )
    args = ap.parse_args()
    out = args.out or (args.results / "plots" / "cfdmt_boxcar_summary.md")
    render(args.results, out)


if __name__ == "__main__":
    main()
