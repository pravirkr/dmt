"""Plot the GUPPI baseband search matrix (run_suite.py --suite cfdmt_boxcar).

Reads ``bench/results/cfdmt_boxcar/<machine>/suite_cfdmt_boxcar_*.json`` and
writes, for both themes,

    bench/results/cfdmt_boxcar/plots/{light,dark}/cfdmt_boxcar.png

Real-time factor (top) and engine memory (bottom) against time resolution on
the GPU and the CPU, one line per DM range: solid for CohFDMTBoxcar alone,
dashed for BasebandDechirp followed by CohFDMTBoxcar. The BasebandFilterbank
and dense CohFDMT points of the suite are in the JSON files only.

    python bench/scripts/plot_cfdmt_boxcar.py [--results bench/results/cfdmt_boxcar]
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

NAME = re.compile(r"^cfdmt_boxcar/(single|twostage)/([a-z]+)(\d*)/np:\d+/dmw:(\d+)/")
# (panel title, stage, DM range) -> rows by time resolution
Series = dict[tuple[str, str, int], list[dict[str, Any]]]


def load(results_dir: Path) -> Series:
    """Measured points, one series per backend, search and DM range."""
    out: Series = defaultdict(list)
    for b in load_rows(results_dir, "suite_cfdmt_boxcar_*.json"):
        if m := NAME.match(b["name"]):
            title = f"CPU, {m[3]} threads" if m[2] == "cpu" else "GPU"
            out[(title, m[1], int(m[4]))].append(b)
    for rows in out.values():
        rows.sort(key=lambda b: b["tsamp_us"])
    return out


def figure(series: Series, theme: Theme) -> Figure:
    """Real-time factor and engine memory against time resolution."""
    titles = sorted({t for t, _, _ in series}, reverse=True)
    dmws = sorted({w for _, _, w in series})
    shades = dict(zip(dmws, theme["steps"]["CohFDMT"], strict=True))
    fig, axes = plt.subplots(2, len(titles), figsize=(4.8 * len(titles), 6.2),
                             sharex=True, sharey="row", squeeze=False)  # fmt: skip
    ticks = sorted({b["tsamp_us"] for rows in series.values() for b in rows})
    for (title, stage, dmw), rows in sorted(series.items()):
        col = titles.index(title)
        for ax, ys in (
            (axes[0][col], [b["rtf"] for b in rows]),
            (axes[1][col], [b["engine_mib"] / 1024 for b in rows]),
        ):
            ax.plot([b["tsamp_us"] for b in rows], ys,
                    "-" if stage == "single" else "--", color=shades[dmw],
                    marker=BACKEND_MARKERS[title[:3]],
                    markerfacecolor=shades[dmw] if stage == "single"
                    else theme["surface"])  # fmt: skip
    for col, title in enumerate(titles):
        axes[0][col].set_title(title)
        axes[0][col].axhline(1.0, color=theme["muted"], lw=1.0)
        axes[0][col].set_yscale("log")
        axes[0][col].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
        axes[1][col].set_ylim(bottom=0)
        axes[1][col].set_xscale("log", base=2)
        axes[1][col].set_xticks(ticks, [f"{t:.3g}" for t in ticks])
        axes[1][col].set_xlabel("time resolution (µs)")
    axes[0][0].set_ylabel("real-time factor (data s / compute s)")
    axes[1][0].set_ylabel("engine memory (GiB)")
    ink = theme["ink2"]
    handles = [
        *(Line2D([], [], color=shades[w], label=f"DM 500-{500 + w}") for w in dmws),
        Line2D([], [], color=ink, label="one stage"),
        Line2D([], [], color=ink, ls="--", label="two stages"),
        Line2D([], [], color=theme["muted"], lw=1.0, label="real time"),
    ]
    finish(
        fig,
        theme,
        f"96 {TIMES} 2.93 MHz at 661-942 MHz, int8, boxcars to 128 samples",
        handles,
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default = REPO / "bench" / "results" / "cfdmt_boxcar"
    ap.add_argument("--results", type=Path, default=default)
    results_dir = ap.parse_args().results
    series = load(results_dir)
    if not series:
        sys.exit(f"no results under {results_dir}/*/suite_cfdmt_boxcar_*.json")
    save_themed(
        results_dir / "plots", lambda theme: {"cfdmt_boxcar": figure(series, theme)}
    )


if __name__ == "__main__":
    main()
