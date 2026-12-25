"""Plot the parkes_uwl search (run_suite.py --suite boxcar --config parkes_uwl).

Reads ``bench/results/parkes_uwl/*/boxcar_*.json`` and writes

    bench/results/parkes_uwl/plots/{light,dark}/uwl_realtime.png

The figure is the real-time sweep (``BM_fdmt_boxcar_rt``): FDMTBoxcar at
subband depth 4 on the 6656-channel, 704-4032 MHz band, DM 0-2000, at the
native 64 us and downsampled to 256, 512 and 1024 us, on 2.097 s blocks,
as a real-time factor (block duration / time per block; above 1 keeps up).
GPU: median of 3 after warm-up; CPU: one measurement.

    python bench/scripts/plot_uwl.py [--results bench/results/parkes_uwl]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_suite import (
    BACKEND_MARKERS,
    REPO,
    Theme,
    finish,
    fmt_factor,
    load_rows,
    save_themed,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

RT = re.compile(
    r"^BM_fdmt_boxcar_rt/parkes_uwl/tsamp_us:(\d+)/(uint8|float32)/sb:\d+/([a-z]+)(\d*)"
)
# (backend, thread count or "", input) -> {time resolution in us: real-time factor}
Sweep = dict[tuple[str, str, str], dict[int, float]]


def load(results_dir: Path) -> Sweep:
    """Real-time factors of the sweep, one series per backend and input."""
    out: Sweep = defaultdict(dict)
    for b in load_rows(results_dir, "boxcar_*.json"):
        if m := RT.match(b["name"]):
            kind = "CPU" if m[3] == "cpu" else "GPU"
            out[(kind, m[4], m[2])][int(m[1])] = float(b["realtime_factor"])
    return out


def figure(sweep: Sweep, theme: Theme) -> Figure:
    """Real-time factor against time resolution, one line per backend and input."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    color = theme["algo"]["FDMT"]  # one engine: the marker is the backend
    for (kind, threads, nbits), pts in sorted(sweep.items(), reverse=True):
        x, y = zip(*sorted(pts.items()), strict=True)
        packed = nbits == "uint8"
        label = f"{kind}, {threads} threads, {nbits}" if threads else f"{kind}, {nbits}"
        ax.plot(x, y, "-" if packed else "--", color=color, label=label,
                marker=BACKEND_MARKERS[kind],
                markerfacecolor=color if packed else theme["surface"])  # fmt: skip
    ax.axhline(1.0, color=theme["muted"], lw=1.0, label="real time")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    tsamps = sorted({t for pts in sweep.values() for t in pts})
    ax.set_xticks(tsamps, [f"{t} µs" for t in tsamps])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
    ax.set_xlabel("search time resolution")
    ax.set_ylabel("real-time factor (data s / compute s)")
    finish(
        fig,
        theme,
        "FDMTBoxcar, 6656 channels, 704-4032 MHz, DM 0-2000, subband depth 4, "
        "boxcars to 100 ms",
        ax.get_legend_handles_labels()[0],
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=str(REPO / "bench" / "results" / "parkes_uwl"))
    results_dir = Path(ap.parse_args().results)
    sweep = load(results_dir)
    if not sweep:
        sys.exit(f"no parkes_uwl results under {results_dir}/*/boxcar_*.json")
    save_themed(
        results_dir / "plots", lambda theme: {"uwl_realtime": figure(sweep, theme)}
    )


if __name__ == "__main__":
    main()
