"""Plot the tuning studies the guide quotes, and the cost of FDMTBoxcar.

Reads ``bench/results/studies/<machine>/*.json`` (run_studies.py) and writes,
for both themes, to ``bench/results/studies/plots/{light,dark}/``

    fusion_depth.png  time per block against fuse_levels
    input_width.png   FDMT speedup over float32 input against input width
    multibeam.png     real-time beams and peak memory against number of beams

and from the suites of every preset (run_suite.py)

    bench/results/plots/{light,dark}/boxcar_cost.png

GPU: median of 3 after warm-up, device-resident; CPU: one measurement, on 8
threads.

    python bench/scripts/plot_studies.py [--results bench/results]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_suite import (
    _UNIT,
    BACKEND_MARKERS,
    GIB,
    REFERENCE_CONFIGS,
    REPO,
    Theme,
    finish,
    fmt_factor,
    fmt_seconds,
    load_rows,
    preset_label,
    save_themed,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# dmt_bench packed-input points: samples / [threads /] bits / int_tree / depth
# (depth -1: automatic). The fused-CPU study is float32: samples / threads / depth.
CPU_FUSED = re.compile(r"/BM_fdmt_fused/(\d+)/8/(-?\d+)/")
CPU_PACKED = re.compile(r"/BM_fdmt_packed/(\d+)/8/(\d+)/(\d)/(-?\d+)/")
GPU_PACKED = re.compile(r"/BM_fdmt_execute_cuda_packed/(\d+)/(\d+)/(\d)/(-?\d+)/")
MULTIBEAM = re.compile(
    r"^BM_multibeam/meerkat_lband/cuda/(\w+)/uint4/sb:(\d)/nbeams:(\d+)/"
)
BOXCAR = re.compile(
    r"^BM_fdmt_boxcar_(?:stream|cuda)/\w+/(?:fused/|fused_)?(?:(uint4)/)?"
    r"wtsp:1\.5/sb:([03])/"
)
SUITE_FDMT = re.compile(
    r"^suite/(?:ref|nbits)/FDMT/\w+/nsamps:32768/dmmax:3000/nbits:(4|32)/"
)
STORAGE = {
    "inline": "one batch",
    "device": "BeamState on the device",
    "pinned_host": "BeamState in host memory",
}


def seconds(b: dict[str, Any]) -> float:
    """Time per call of a benchmark row."""
    return b["real_time"] * _UNIT[b["time_unit"]]


def fusion_figure(studies: Path, theme: Theme) -> Figure:
    """Time per block against fusion depth; the automatic depth is ringed."""
    lines: dict[tuple[str, int, str], dict[int, float]] = defaultdict(dict)
    auto: dict[tuple[str, int, str], tuple[float, float]] = {}
    points = [
        ("CPU", b, m[1], "32", m[2])
        for b in load_rows(studies, "cpu_fused.json")
        if (m := CPU_FUSED.search(b["name"]))
    ] + [
        ("GPU", b, m[1], m[2], m[4])
        for b in load_rows(studies, "gpu_packed.json")
        if (m := GPU_PACKED.search(b["name"]))
        and (m[2], m[3]) in {("32", "0"), ("1", "1")}
    ]  # fmt: skip
    for kind, b, nsamps, nbits, depth in points:
        key = (kind, int(nsamps), nbits)
        if depth == "-1":
            auto[key] = (b["fuse"], seconds(b))
        else:
            lines[key][int(depth)] = seconds(b)
    sizes = {"CPU": [4096, 16384, 65536], "GPU": [16384, 32768]}
    shades = dict(zip((4096, 16384, 65536), theme["steps"]["FDMT"], strict=True))
    shades[32768] = shades[65536]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, (kind, names) in zip(axes, sizes.items(), strict=True):
        for (k, nsamps, nbits), pts in sorted(lines.items()):
            if k != kind:
                continue
            x, y = zip(*sorted(pts.items()), strict=True)
            packed = nbits == "1"
            ax.plot(x, y, "--" if packed else "-", color=shades[nsamps],
                    marker=BACKEND_MARKERS[kind],
                    markerfacecolor=theme["surface"] if packed
                    else shades[nsamps])  # fmt: skip
            ax.plot(*auto[(k, nsamps, nbits)], "o", ms=12, mfc="none",
                    mec=theme["ink"], mew=1.2)  # fmt: skip
        ax.set_title("CPU, 8 threads" if kind == "CPU" else "GPU")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_seconds))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel("fuse_levels")
        ax.set_xticks(range(0, 11, 2) if kind == "CPU" else range(6))
        ax.legend(
            handles=[
                Line2D([], [], color=shades[n], marker=BACKEND_MARKERS[kind],
                       label=f"{n} samples")
                for n in names
            ],
            loc="upper center",
            ncol=len(names),
            columnspacing=1.0,
            handletextpad=0.4,
        )  # fmt: skip
    axes[0].set_ylim(4e-3, 0.4)  # room for the legends
    axes[1].set_ylim(1.5e-3, 8.5e-3)
    axes[1].set_yticks([2e-3, 3e-3, 4e-3, 6e-3])
    axes[0].set_ylabel("time per block")
    ink = theme["ink2"]
    finish(
        fig,
        theme,
        "4096 channels, dt_max 2048, valid mode",
        [
            Line2D([], [], color=ink, label="float32"),
            Line2D([], [], color=ink, ls="--", label="1-bit, integer tree"),
            Line2D([], [], color=theme["ink"], marker="o", ls="none", ms=10,
                   mfc="none", label="automatic depth"),
        ],
    )  # fmt: skip
    return fig


def width_figure(studies: Path, theme: Theme) -> Figure:
    """Speedup over float32 input at the default fusion, by input width."""
    times: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for kind, name, regex in (
        ("GPU", "gpu_packed.json", GPU_PACKED),
        ("CPU", "cpu_packed.json", CPU_PACKED),
    ):
        for b in load_rows(studies, name):
            m = regex.search(b["name"])
            if m and m[1] == "16384" and m[4] == "-1":
                times[(kind, m[3])][int(m[2])] = seconds(b)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    color = theme["algo"]["FDMT"]
    widths = [1, 2, 4, 8, 16]
    for kind in ("GPU", "CPU"):
        # Float input has no integer tree: its only point is the int_tree = 0 one.
        base = times[(kind, "0")].get(32) or times[(kind, "1")][32]
        for tree, style, face in (("1", "-", color), ("0", "--", theme["surface"])):
            row = times[(kind, tree)]
            ws = [w for w in widths if w in row]  # not every width has both trees
            ax.plot([widths.index(w) for w in ws], [base / row[w] for w in ws], style,
                    color=color, marker=BACKEND_MARKERS[kind], markerfacecolor=face,
                    label=f"{kind}, {'integer' if tree == '1' else 'float'} tree",
                    )  # fmt: skip
    ax.axhline(1.0, color=theme["muted"], lw=1.0, label="float32 input")
    ax.set_xticks(range(len(widths)), [f"{w}-bit" for w in widths])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
    ax.set_xlabel("input sample width")
    ax.set_ylabel("speedup over float32 input")
    finish(
        fig,
        theme,
        "4096 channels, dt_max 2048, 16384-sample blocks, automatic fusion",
        ax.get_legend_handles_labels()[0],
        ncol=3,
    )
    return fig


def multibeam_figure(studies: Path, theme: Theme) -> Figure:
    """GPU real-time beams and peak device memory against number of beams."""
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for b in load_rows(studies, "gpu_multibeam_meerkat.json"):
        if m := MULTIBEAM.match(b["name"]):
            rows[(m[1], m[2])].append(b)
    shades = dict(zip(STORAGE, theme["steps"]["FDMT"], strict=True))
    markers = dict(zip(STORAGE, ("o", "s", "^"), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for (storage, depth), bs in rows.items():
        bs.sort(key=lambda b: b["nbeams"])
        full = depth == "0"
        for ax, ys in (
            (axes[0], [b["realtime_factor"] for b in bs]),
            (axes[1], [b["peak_device_bytes"] / GIB for b in bs]),
        ):
            ax.plot([b["nbeams"] for b in bs], ys, "-" if full else "--",
                    color=shades[storage], marker=markers[storage],
                    markerfacecolor=shades[storage] if full
                    else theme["surface"])  # fmt: skip
    for ax, label in zip(
        axes, ("beams searched in real time", "peak device memory (GiB)"), strict=True
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 32, 64, 128], ["1", "8", "32", "64", "128"])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("number of beams")
        ax.set_ylabel(label)
    ink = theme["ink2"]
    finish(
        fig,
        theme,
        "FDMTBoxcar, meerkat_lband, 4-bit; BeamState lines stop where memory runs out",
        [
            *(
                Line2D([], [], color=shades[s], marker=markers[s], label=label)
                for s, label in STORAGE.items()
            ),
            Line2D([], [], color=ink, label="full band"),
            Line2D([], [], color=ink, ls="--", label="subband depth 3"),
        ],
        ncol=3,
    )
    return fig


def boxcar_figure(root: Path, theme: Theme) -> Figure:
    """Time per block of FDMT and of FDMTBoxcar, per preset and backend."""
    names = ["FDMT", "FDMTBoxcar, full band", "FDMTBoxcar, subband depth 3"]
    shades = dict(zip(names, theme["steps"]["FDMT"], strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, (title, suffix) in zip(
        axes, (("CPU, 8 threads", "cpu"), ("GPU", "cuda")), strict=True
    ):
        for g, config in enumerate(REFERENCE_CONFIGS):
            bars: dict[tuple[str, bool], float] = {}
            for b in load_rows(root / config, f"suite_{suffix}.json"):
                if m := SUITE_FDMT.match(b["name"]):
                    bars[(names[0], m[1] == "4")] = seconds(b)
            for b in load_rows(root / config, f"boxcar_{suffix}.json"):
                if m := BOXCAR.match(b["name"]):
                    bars[(names[1 if m[2] == "0" else 2], bool(m[1]))] = seconds(b)
            for (name, packed), t in bars.items():
                i = 2 * names.index(name) + packed
                ax.bar(g + (i - 2.5) * 0.14, t * 1e3, 0.125, color=shades[name],
                       hatch="////" if packed else "",
                       edgecolor=theme["surface"], linewidth=0)  # fmt: skip
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(REFERENCE_CONFIGS)),
                      [preset_label(c) for c in REFERENCE_CONFIGS])  # fmt: skip
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("time per block (ms)")
    ink = theme["ink2"]
    finish(
        fig,
        theme,
        "32768-sample blocks, DM 0-3000, boxcars to 100 ms, wtsp 1.5. "
        "FDMT is the suite's reference point and writes the DM-time plane",
        [
            *(Patch(color=c, label=n) for n, c in shades.items()),
            Patch(facecolor=ink, label="float32"),
            Patch(facecolor=ink, edgecolor=theme["surface"], hatch="////", lw=0,
                  label="4-bit"),
        ],
    )  # fmt: skip
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=REPO / "bench" / "results")
    root = ap.parse_args().results
    studies = root / "studies"
    if not list(studies.glob("*/*.json")):
        sys.exit(f"no studies under {studies}")
    save_themed(
        studies / "plots",
        lambda theme: {
            "fusion_depth": fusion_figure(studies, theme),
            "input_width": width_figure(studies, theme),
            "multibeam": multibeam_figure(studies, theme),
        },
    )
    save_themed(root / "plots", lambda t: {"boxcar_cost": boxcar_figure(root, t)})


if __name__ == "__main__":
    main()
