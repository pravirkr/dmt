"""Plot the CohFDMT section of the dmt benchmark suite.

Reads every ``bench/results/cfdmt/<machine>/suite_cfdmt_*.json`` written by
``run_suite.py --suite cfdmt`` and writes, for both themes,

    bench/results/cfdmt/plots/{light,dark}/cfdmt_rtf.png

GPU: median of 3 after warm-up, device-resident; CPU: one measurement. The
reference point is measured once (sweep ``ref``) and drawn in every panel.
CohFDMT searches baseband voltages (one GUPPI node, 64 x 2.93 MHz at
1312.5-1500 MHz, int8, t_p = 10 us, DM 50-60, see
bench/suite/suite_cfdmt_common.hpp), so it has its own figure and is not
compared with the filterbank algorithms. The input-width sweep is in the JSON
files only.

    python bench/scripts/plot_cfdmt.py [--results bench/results/cfdmt]
"""

from __future__ import annotations

import argparse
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
    TIMES,
    Theme,
    finish,
    fmt_factor,
    load_rows,
    save_themed,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Sweep (and its key in the benchmark name) -> x label.
SWEEPS = {
    "tp": "target resolution $t_p$ (µs)",
    "dmw": "DM range width (pc cm$^{-3}$)",
    "block": "block length (raw samples per subband)",
}
# (sweep, series label) -> {parameter value: real-time factor}
Points = dict[tuple[str, str], dict[int, float]]


def load(results_dir: Path) -> Points:
    """Real-time factors of the plotted sweeps, the reference point in each."""
    out: Points = defaultdict(dict)
    for b in load_rows(results_dir, "suite_cfdmt_*.json"):
        parts = b["name"].split("/")
        params = {k: int(v) for k, v in (p.split(":", 1) for p in parts[3:7])}
        cpu = parts[2].startswith("cpu")
        label = f"CPU, {parts[2][3:]} threads" if cpu else "GPU"
        for sweep in SWEEPS if parts[1] == "ref" else [parts[1]]:
            if sweep in SWEEPS:
                out[(sweep, label)][params[sweep]] = float(b["rtf"])
    return out


def rtf_figure(points: Points, theme: Theme) -> Figure:
    """Real-time factor along each sweep, one line per backend."""
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(10.5, 3.8), sharey=True)
    color = theme["algo"]["CohFDMT"]
    for ax, (sweep, xlabel) in zip(axes, SWEEPS.items(), strict=True):
        ticks = sorted({v for (s, _), d in points.items() if s == sweep for v in d})
        for (s, label), pts in sorted(points.items(), reverse=True):
            if s == sweep:
                # Evenly spaced: the automatic block length has no size.
                ax.plot([ticks.index(v) for v in sorted(pts)],
                        [pts[v] for v in sorted(pts)], "-", color=color,
                        marker=BACKEND_MARKERS[label[:3]], label=label)  # fmt: skip
        ax.axhline(1.0, color=theme["muted"], lw=1.0, label="real time")
        ax.set_xticks(range(len(ticks)), [tick_label(sweep, v) for v in ticks])
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
        ax.margins(x=0.08)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("real-time factor (data s / compute s)")
    finish(
        fig,
        theme,
        f"64 {TIMES} 2.93 MHz at 1.31-1.50 GHz, int8. Each panel varies one "
        "parameter of $t_p$ = 10 µs, DM 50-60, automatic block",
        axes[0].get_legend_handles_labels()[0],
    )
    return fig


def tick_label(sweep: str, value: int) -> str:
    """Tick label of a sweep value: block lengths as 512K, 1M, ..."""
    if sweep != "block":
        return str(value)
    if not value:
        return "auto"
    return f"{value >> 20}M" if value >= 1 << 20 else f"{value >> 10}K"


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot the CohFDMT benchmark suite.")
    ap.add_argument("--results", default=str(REPO / "bench" / "results" / "cfdmt"))
    results_dir = Path(ap.parse_args().results)
    points = load(results_dir)
    if not points:
        sys.exit(f"no CohFDMT results under {results_dir}/*/suite_cfdmt_*.json")
    save_themed(
        results_dir / "plots", lambda theme: {"cfdmt_rtf": rtf_figure(points, theme)}
    )


if __name__ == "__main__":
    main()
