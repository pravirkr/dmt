"""Plot the published dmt benchmark suite.

Reads ``bench/results/<config>/<machine>/suite_*.json`` written by run_suite.py
and writes, for both a light and a dark theme,

    bench/results/<config>/plots/{light,dark}/runtime_vs_nsamps.png
    bench/results/<config>/plots/{light,dark}/runtime_vs_ndms.png
    bench/results/<config>/plots/{light,dark}/throughput_nbits.png
    bench/results/meerkat_lband/plots/{light,dark}/ops_theory.png  (needs dmtlib)
    bench/results/meerkat_lband/plots/{light,dark}/readme_highlight.png

GPU: median of 3 after warm-up, device-resident; CPU: one measurement after
the history fill, on the run's threads (8 in the published suite). The
reference point is measured once (sweep ``ref``) and drawn in every sweep.

    python bench/scripts/plot_suite.py [--config meerkat_lband] [--no-ops]

``--reference`` instead plots the reference point of every preset side by side,
real-time factor and peak memory per engine, to
``bench/results/plots/{light,dark}/reference_{rtf,memory}.png``.

Only matplotlib and numpy are required (``pip install -e ".[bench]"``). The
other plot scripts take their theme, colours and figure layout from here.
Colour is the engine in every figure. The marker is the engine too, except in
figures of a single engine, where it is the backend (CPU circle, GPU square).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

REPO = Path(__file__).resolve().parents[2]
TIMES = "\N{MULTIPLICATION SIGN}"
GIB = 1024.0**3

# Suite configurations (bench/suite/suite_common.hpp). main() installs the
# selected geometry and trial-grid reference in the module constants below.
CONFIGS: dict[str, dict[str, Any]] = {
    "cryopaf_low": {
        "F_MIN": 704.0,
        "F_MAX": 1216.0,
        "TSAMP": 5.12e-4,
        "NCHANS": 512,
        "MAX_SNR_LOSS": 0.10,
        "DM_MAX_REF": 3000.0,
        "NDMS_REF": 1930,
        "DM_MAX_SWEEP": [60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0],
    },
    "cryopaf_lband": {
        "F_MIN": 1100.0,
        "F_MAX": 1714.0,
        "TSAMP": 455.6e-6,
        "NCHANS": 1152,
        "MAX_SNR_LOSS": 0.10,
        "DM_MAX_REF": 3000.0,
        "NDMS_REF": 2873,
        "DM_MAX_SWEEP": [60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0],
    },
    "parkes_uwl": {
        "F_MIN": 704.0,
        "F_MAX": 4032.0,
        "TSAMP": 64e-6,
        "NCHANS": 6656,
        "MAX_SNR_LOSS": 0.10,
        "DM_MAX_REF": 2000.0,
        "NDMS_REF": 12002,
        "DM_MAX_SWEEP": [125.0, 250.0, 500.0, 1000.0, 2000.0],
    },
    "meerkat_lband": {
        "F_MIN": 856.0,
        "F_MAX": 1712.0,
        "TSAMP": 612.48e-6,
        "NCHANS": 4096,
        "MAX_SNR_LOSS": 0.10,
        "DM_MAX_REF": 3000.0,
        "NDMS_REF": 6278,
        "DM_MAX_SWEEP": [60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0],
    },
    "dsa_full": {
        "F_MIN": 700.0,
        "F_MAX": 2000.0,
        "TSAMP": 1.0e-3,
        "NCHANS": 10752,
        "MAX_SNR_LOSS": 0.10,
        "DM_MAX_REF": 3000.0,
        "NDMS_REF": 8078,
        "DM_MAX_SWEEP": [60.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0],
    },
}
F_MIN: float = CONFIGS["meerkat_lband"]["F_MIN"]
F_MAX: float = CONFIGS["meerkat_lband"]["F_MAX"]
TSAMP: float = CONFIGS["meerkat_lband"]["TSAMP"]
NSAMPS_REF = 32768
NSAMPS_TICKS = [8192, 16384, 32768, 65536]
NCHANS: int = CONFIGS["meerkat_lband"]["NCHANS"]
MAX_SNR_LOSS: float = CONFIGS["meerkat_lband"]["MAX_SNR_LOSS"]
DM_MAX_REF: float = CONFIGS["meerkat_lband"]["DM_MAX_REF"]
NDMS_REF: int = CONFIGS["meerkat_lband"]["NDMS_REF"]
DM_MAX_SWEEP: list[float] = CONFIGS["meerkat_lband"]["DM_MAX_SWEEP"]
NBITS = [1, 2, 4, 8, 16, 32]
NBITS_LABELS = [f"{b}-bit" if b < 32 else "float32" for b in NBITS]

Theme = dict[str, Any]
# The five engines compared. FDMT-FFT is the Fourier-domain engine with
# fractional delays, registered in the suite as "FDMT-FFT-frac".
ALGOS = ["FDMT", "FDMT-FFT", "DDMT", "SDMT", "DDMT-FFT"]
ALGO_MARKERS = dict(zip(ALGOS, ["o", "s", "^", "D", "v"], strict=True))
# Marker by backend, for figures of a single engine.
BACKEND_MARKERS = {"CPU": "o", "GPU": "s"}
# Validated categorical slots 1-5 (blue, orange, aqua, yellow, magenta) for
# each theme, in fixed order; CohFDMT, never drawn with the others, is violet.
# Slot 4 sits below 3:1 on the light surface, so every engine also has its own
# marker. "steps" are three ordered shades of one engine's colour, for figures
# of a single engine.
THEMES: dict[str, Theme] = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "algo": {
            "FDMT": "#2a78d6",
            "FDMT-FFT": "#eb6834",
            "DDMT": "#1baf7a",
            "SDMT": "#eda100",
            "DDMT-FFT": "#e87ba4",
            "CohFDMT": "#6a4ce2",
        },
        "steps": {
            "FDMT": ["#7fb2ec", "#2a78d6", "#123f7c"],
            "CohFDMT": ["#a99af0", "#6a4ce2", "#3c2596"],
        },
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "algo": {
            "FDMT": "#3987e5",
            "FDMT-FFT": "#d95926",
            "DDMT": "#199e70",
            "SDMT": "#c98500",
            "DDMT-FFT": "#d55181",
            "CohFDMT": "#9887ef",
        },
        "steps": {
            "FDMT": ["#b6d5f8", "#3987e5", "#1f5fae"],
            "CohFDMT": ["#cfc6fa", "#9887ef", "#6a4ce2"],
        },
    },
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@dataclass
class Result:
    """One benchmark point on one machine (its measurement, or a skip)."""

    machine: str
    sweep: str
    algo: str
    backend: str  # cpu<N>, cuda, hip (device-resident)
    nsamps: int
    dm_max: float
    nbits: int
    times: list[float] = field(default_factory=list)  # seconds per block
    skipped: str = ""
    ndms: int = 0  # trials of the point's grid (benchmark counter)
    # Peak memory (bytes): process peak RSS, and device memory above the
    # point's starting level on the GPU.
    peak_rss: list[float] = field(default_factory=list)
    peak_device: list[float] = field(default_factory=list)

    @property
    def time(self) -> float:
        return statistics.median(self.times) if self.times else float("nan")

    @property
    def rtf(self) -> float:
        """Real-time factor: seconds of data processed per second of compute."""
        return self.nsamps * TSAMP / self.time

    @property
    def peak_memory(self) -> float:
        """Peak bytes of the point: device memory on a GPU, else RSS."""
        vals = self.peak_device if self.backend in GPU_KINDS else self.peak_rss
        return max(vals) if vals else float("nan")


@dataclass
class Machine:
    """One results folder and its benchmark context."""

    name: str
    context: dict[str, str] = field(default_factory=dict)

    def platform(self, kind: str) -> str:
        """Short display name of this machine's CPU or GPU."""
        ctx = self.context
        if kind in GPU_KINDS:
            name = ctx.get("gpu_model") or f"{self.name} GPU"
        else:
            name = ctx.get("label") or ctx.get("cpu_model") or self.name
        return short_model(name)


def short_model(name: str) -> str:
    """Return "EPYC 9654" for "AMD EPYC 9654 96-Core Processor"."""
    return re.sub(r"^(AMD|NVIDIA) | \d+-Core Processor$| Generation$", "", name)


# GPU backends (device-resident input and output).
GPU_KINDS = ("cuda", "hip")
# Sweeps drawn in the figures; the "ref" point belongs to all three.
SWEEPS = ("nsamps", "ndms", "nbits")

_UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
_CONTEXT_KEYS = ("label", "cpu_model", "gpu_model", "dmt_version")


def validate_geometry(path: Path, benchmark: dict[str, Any]) -> None:
    """Reject mismatched or mixed geometries before labeling a result."""
    geometry = {
        "nchans": NCHANS,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "tsamp": TSAMP,
        "max_snr_loss": MAX_SNR_LOSS,
    }
    for field_name, expected in geometry.items():
        if field_name in benchmark and not np.isclose(
            benchmark[field_name], expected, rtol=1e-6, atol=0
        ):
            msg = (
                f"{path}: {field_name}={benchmark[field_name]} does not match "
                f"selected preset ({expected}); rerun the suite for this preset."
            )
            raise ValueError(msg)


def load(results_dir: Path) -> tuple[list[Result], dict[str, Machine]]:  # noqa: C901
    """Parse every suite JSON; names carry the point, errors mark skips."""
    results: dict[tuple[str, str, str, str, int, float, int], Result] = {}
    machines: dict[str, Machine] = {}
    for path in sorted(results_dir.glob("*/suite_*.json")):
        if path.name.startswith("suite_cfdmt_"):
            continue  # CohFDMT has its own plots (plot_cfdmt.py)
        data = json.loads(path.read_text())
        mname = path.parent.name
        mach = machines.setdefault(mname, Machine(mname))
        ctx = data.get("context", {})
        for key in _CONTEXT_KEYS:
            if ctx.get(key) and ctx[key] != "-":
                mach.context.setdefault(key, ctx[key])
        for b in data.get("benchmarks", []):
            parts = b["name"].split("/")
            if b.get("run_type") == "aggregate" or len(parts) < 7:
                continue
            if parts[0] != "suite":
                continue
            validate_geometry(path, b)
            kv = dict(p.split(":", 1) for p in parts[4:7])
            algo = parts[2].removesuffix("-frac")
            key = (
                mname,
                parts[1],
                algo,
                parts[3],
                int(kv["nsamps"]),
                float(kv["dmmax"]),
                int(kv["nbits"]),
            )
            res = results.setdefault(key, Result(*key))
            if b.get("error_occurred"):
                res.skipped = b.get("error_message", "skipped")
                continue
            res.times.append(b["real_time"] * _UNIT[b.get("time_unit", "ns")])
            res.ndms = int(b.get("ndms", res.ndms))
            if "peak_rss_bytes" in b:
                res.peak_rss.append(float(b["peak_rss_bytes"]))
            if "peak_device_bytes" in b:
                res.peak_device.append(float(b["peak_device_bytes"]))
    versions = {m.context.get("dmt_version") for m in machines.values()} - {None}
    if len(versions) > 1:
        print(f"warning: results come from different dmt versions: {sorted(versions)}")
    return with_ref_in_sweeps(list(results.values())), machines


def with_ref_in_sweeps(results: list[Result]) -> list[Result]:
    """Add the reference point (measured once) to every sweep."""
    out: list[Result] = []
    for r in results:
        out += [replace(r, sweep=s) for s in SWEEPS] if r.sweep == "ref" else [r]
    return out


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
def style(theme: Theme) -> None:
    """Apply the theme's surfaces, ink and hairline chrome."""
    mpl.rcParams.update(
        {
            "figure.facecolor": theme["surface"],
            "axes.facecolor": theme["surface"],
            "savefig.facecolor": theme["surface"],
            "axes.edgecolor": theme["axis"],
            "axes.labelcolor": theme["ink2"],
            "axes.titlecolor": theme["ink"],
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "axes.grid.which": "major",
            "grid.color": theme["grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": theme["muted"],
            "ytick.color": theme["muted"],
            "xtick.labelcolor": theme["ink2"],
            "ytick.labelcolor": theme["ink2"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": theme["ink2"],
            "text.color": theme["ink"],
            "font.family": "sans-serif",
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
        }
    )


def fmt_rtf(v: float) -> str:
    """Bar label of a real-time factor: one decimal below 10."""
    return f"{v:.{0 if v >= 10 else 1}f}{TIMES}"


def pow2_axis(
    ax: Axes, values: Sequence[int], label: str, ticklabels: list[str] | None = None
) -> None:
    """Log2 x axis with ticks at `values`.

    Multiples of 1024 are labelled 8K, 16K, ...; other values as they are.
    """

    def short(v: int) -> str:
        if v >= 1024 and v % 1024 == 0:
            return f"{v // 1024}K"
        return str(v)

    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels(ticklabels or [short(int(v)) for v in values])
    ax.minorticks_off()
    ax.set_xlabel(label)


def fmt_seconds(y: float, _pos: int | None = None) -> str:
    """Format a duration in s, ms or µs with 3 significant figures."""
    if y >= 1:
        return f"{y:.3g} s"
    if y >= 1e-3:
        return f"{y * 1e3:.3g} ms"
    return f"{y * 1e6:.3g} µs"


def fmt_factor(v: float, _pos: int | None = None) -> str:
    return f"{v:g}{TIMES}"


def plot_line(
    ax: Axes, theme: Theme, x: Sequence[float], y: Sequence[float], algo: str
) -> None:
    """Draw one engine's series in its colour and marker."""
    ax.plot(x, y, "-", color=theme["algo"][algo], marker=ALGO_MARKERS[algo])


def engine_legend(
    theme: Theme, algos: Sequence[str] = ALGOS, *, realtime: bool = True
) -> list[Artist]:
    """Legend entries of the engines, and of the real-time line."""
    handles: list[Artist] = [
        Line2D([], [], color=theme["algo"][a], marker=ALGO_MARKERS[a], label=a)
        for a in algos
    ]
    if realtime:
        handles.append(Line2D([], [], color=theme["muted"], lw=1.0, label="real time"))
    return handles


def finish(
    fig: Figure, theme: Theme, caption: str, handles: Sequence[Artist], ncol: int = 0
) -> None:
    """Shared figure chrome: one caption line above, one legend below.

    `ncol` is the number of legend columns (default: one row).
    """
    h = fig.get_figheight()
    ncol = ncol or len(handles)
    rows = -(-len(handles) // ncol)
    fig.legend(handles=handles, loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    fig.text(0.5, 1 - 0.2 / h, caption, ha="center", color=theme["ink2"], fontsize=9)
    fig.tight_layout(rect=(0, (0.15 + 0.2 * rows) / h, 1, 1 - 0.25 / h))


def save_themed(out_root: Path, make: Callable[[Theme], dict[str, Figure]]) -> None:
    """Draw the figures of `make` in both themes: out_root/<theme>/<name>.png."""
    for name, theme in THEMES.items():
        style(theme)
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        figs = make(theme)
        for fname, fig in figs.items():
            fig.savefig(out / f"{fname}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    print(f"wrote {', '.join(figs)} {TIMES} {len(THEMES)} themes to {out_root}")


# --------------------------------------------------------------------------
# Data selection
# --------------------------------------------------------------------------
def select(
    results: list[Result], machine: str, sweep: str, algo: str, backend: str
) -> list[Result]:
    """Measured (not skipped) points of one series."""
    return [
        r
        for r in results
        if r.machine == machine
        and r.sweep == sweep
        and r.algo == algo
        and r.backend == backend
        and r.times
    ]


def platforms(results: list[Result]) -> list[tuple[str, str]]:
    """Ordered (machine, "cpu" | GPU kind) panels: CPU machines, then GPUs."""
    cpu = sorted({r.machine for r in results if r.backend.startswith("cpu")})
    panels = [(m, "cpu") for m in cpu]
    for kind in GPU_KINDS:
        gpu = sorted({r.machine for r in results if r.backend.startswith(kind)})
        panels += [(m, kind) for m in gpu]
    return panels


def cpu_backends(results: list[Result], machine: str) -> list[str]:
    """Return the machine's CPU backends, fewest threads first."""
    threads = {
        int(r.backend[3:])
        for r in results
        if r.machine == machine and r.backend.startswith("cpu")
    }
    return [f"cpu{t}" for t in sorted(threads)]


def panel(
    results: list[Result], machines: dict[str, Machine], mname: str, kind: str
) -> tuple[str, str]:
    """Return a panel's backend (the largest CPU thread count) and its title."""
    name = machines[mname].platform(kind)
    if kind in GPU_KINDS:
        return kind, f"GPU · {name}"
    backend = cpu_backends(results, mname)[-1]
    return backend, f"CPU · {name}, {backend[3:]} threads"


def skipped_note(results: list[Result]) -> str:
    """Caption text naming every point skipped for memory ("" when none is)."""
    # Once per point (the reference point appears in every sweep).
    names = {
        f"{r.algo} {r.backend} ({r.nsamps} samples, DM {r.dm_max:g}, {r.nbits}-bit)"
        for r in results
        if r.skipped and not r.times
    }
    return f"\nOver the memory budget: {', '.join(sorted(names))}" if names else ""


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def new_panels(n: int) -> tuple[Figure, list[Axes]]:
    fig, axes = plt.subplots(
        1, max(n, 1), figsize=(max(4.4 * n, 6.8), 4.4), sharey=True, squeeze=False
    )
    return fig, list(axes[0])


def runtime_figure(
    results: list[Result],
    machines: dict[str, Machine],
    theme: Theme,
    *,
    sweep: str,
    xlabel: str,
    caption: str,
) -> Figure:
    """Time per block along one sweep; one panel per CPU/GPU platform."""
    xkey = "nsamps" if sweep == "nsamps" else "dm_max"
    xticks = NSAMPS_TICKS if sweep == "nsamps" else DM_MAX_SWEEP
    panels = platforms(results)
    fig, axes = new_panels(len(panels))
    for ax, (mname, kind) in zip(axes, panels, strict=False):
        backend, title = panel(results, machines, mname, kind)
        ax.set_title(title)
        for algo in ALGOS:
            pts = sorted(
                (getattr(r, xkey), r.time)
                for r in select(results, mname, sweep, algo, backend)
            )
            if pts:
                plot_line(ax, theme, *zip(*pts, strict=True), algo)
        if xkey == "nsamps":
            xs = np.array(xticks, dtype=float)
            ax.plot(xs, xs * TSAMP, "-", color=theme["muted"], lw=1.0)
        else:
            ax.axhline(NSAMPS_REF * TSAMP, color=theme["muted"], lw=1.0)
        pow2_axis(ax, xticks, xlabel)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_seconds))
        ax.margins(x=0.05)
    axes[0].set_ylabel("time per block")
    finish(fig, theme, caption + skipped_note(results), engine_legend(theme))
    return fig


def throughput_figure(
    results: list[Result], machines: dict[str, Machine], theme: Theme
) -> Figure:
    """Real-time factor vs input width; one panel per CPU/GPU platform."""
    panels = platforms(results)
    fig, axes = new_panels(len(panels))
    for ax, (mname, kind) in zip(axes, panels, strict=False):
        backend, title = panel(results, machines, mname, kind)
        ax.set_title(title)
        for algo in ALGOS:
            pts = sorted(
                (NBITS.index(r.nbits), r.rtf)
                for r in select(results, mname, "nbits", algo, backend)
            )
            if pts:
                plot_line(ax, theme, *zip(*pts, strict=True), algo)
        ax.axhline(1.0, color=theme["muted"], lw=1.0)
        ax.set_xticks(range(len(NBITS)))
        ax.set_xticklabels(NBITS_LABELS)
        ax.set_xlabel("input sample width")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
        ax.margins(x=0.05)
    axes[0].set_ylabel("real-time factor (data s / compute s)")
    caption = (
        f"{NCHANS} channels, {NSAMPS_REF} samples {TIMES} {NDMS_REF} DM trials;"
        f" above 1{TIMES} keeps up with the telescope"
    )
    finish(fig, theme, caption + skipped_note(results), engine_legend(theme))
    return fig


def highlight_figure(  # noqa: C901
    results: list[Result], machines: dict[str, Machine], theme: Theme
) -> Figure:
    """README: time per block vs DM trials (left), input width (right).

    The left panel stops at the reference DM range and leaves out DM 2000,
    whose trial count is close to the reference's. The top axis gives the
    DM range of each point.
    """

    def shown(r: Result) -> bool:
        return r.dm_max <= DM_MAX_REF and r.dm_max != 2000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    handles: list[Artist] = [
        Line2D([], [], color=theme["algo"][a], marker="o", label=a) for a in ALGOS
    ]
    ends: list[tuple[str, int, float]] = []  # right panel: label, x, y
    for mname, kind in platforms(results):
        marker = BACKEND_MARKERS["CPU" if kind == "cpu" else "GPU"]
        backend = cpu_backends(results, mname)[-1] if kind == "cpu" else kind
        name = machines[mname].platform(kind)
        if kind == "cpu":
            name += f", {backend[3:]} threads"
        handles.append(
            Line2D([], [], color=theme["muted"], marker=marker, ls="none", label=name)
        )
        for algo in ALGOS:
            pts = sorted(
                (r.ndms, r.time)
                for r in select(results, mname, "ndms", algo, backend)
                if shown(r)
            )
            if pts:
                x, y = zip(*pts, strict=True)
                ax1.plot(x, y, "-", color=theme["algo"][algo], marker=marker)
        for algo in ("FDMT", "DDMT"):
            pts = sorted(
                (NBITS.index(r.nbits), r.rtf)
                for r in select(results, mname, "nbits", algo, backend)
            )
            if pts:
                x, y = zip(*pts, strict=True)
                ax2.plot(x, y, "-", color=theme["algo"][algo], marker=marker)
                label = f"{algo}, {'CPU' if kind == 'cpu' else 'GPU'}"
                ends.append((label, x[-1], y[-1]))
    for label, x_end, y_end in ends:
        # Shift each label away from the nearest other curve's end.
        others = [np.log(y / y_end) for name, _, y in ends if name != label]
        up = not others or min(others, key=abs) < 0
        ax2.annotate(label, (x_end, y_end), xytext=(6, 4 if up else -4),
                     textcoords="offset points", va="center", fontsize=8,
                     color=theme["ink2"])  # fmt: skip
    dm_of = {
        r.ndms: r.dm_max for r in results if r.sweep == "ndms" and r.ndms and shown(r)
    }
    trials = sorted(dm_of)
    pow2_axis(ax1, trials, "number of DM trials")
    top = ax1.secondary_xaxis("top")
    top.set_xticks(trials, [f"{dm_of[n]:g}" for n in trials])
    top.minorticks_off()
    top.set_xlabel("maximum DM (pc cm$^{-3}$)")
    for ax in (ax1, top):
        ax.tick_params(axis="x", labelsize=8)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_seconds))
    ax1.set_ylabel(f"time per {NSAMPS_REF // 1024}K-sample block")
    ax1.set_title(f"{NCHANS} channels, {NSAMPS_REF * TSAMP:.1f} s blocks")
    ax2.set_xticks(range(len(NBITS)))
    ax2.set_xticklabels(NBITS_LABELS)
    ax2.set_xlim(-0.4, len(NBITS) + 0.3)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
    ax2.set_ylabel("real-time factor")
    ax2.set_title(f"Throughput, {NDMS_REF} DM trials")
    for ax, x_end, y_end in (
        (ax1, trials[-1], NSAMPS_REF * TSAMP),
        (ax2, len(NBITS) - 1, 1.0),
    ):
        ax.axhline(y_end, color=theme["muted"], lw=1.0)
        ax.annotate("real time", (x_end, y_end), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, ha="right",
                    color=theme["muted"])  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def ops_model(dm_max: float, nchans: int, nsamps: int = NSAMPS_REF) -> dict[str, float]:
    """Operations per output time sample (summed over DM trials)."""
    from dmtlib import FDMTPlan, generate_dm_grid  # noqa: PLC0415 - optional dependency

    grid = generate_dm_grid(
        F_MIN,
        F_MAX,
        nchans,
        TSAMP,
        0.0,
        dm_max,
        pulse_width=TSAMP,
        max_snr_loss=MAX_SNR_LOSS,
        piecewise=True,
        box_smearing=True,
    )
    plan = FDMTPlan(F_MIN, F_MAX, nchans, nsamps, TSAMP, dm_grid=np.asarray(grid))
    ndms = plan.dmt_ndms
    nfft = nsamps + 2 * plan.dt_max  # valid-mode FFT length (model)
    nodes = float(sum(plan.nodes_by_iteration))
    return {
        "ndms": float(ndms),
        "FDMT": float(plan.total_operations),
        "FDMT-FFT": 2.5 * np.log2(nfft) * (nchans + ndms) + 4.0 * nodes * nfft / nsamps,
        "DDMT": float(nchans * ndms),
    }


def ops_figure(theme: Theme) -> Figure:
    """Theoretical operation count vs DM range and vs channels."""
    algos = ["FDMT", "FDMT-FFT", "DDMT"]  # SDMT's count depends on the grid
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    by_dms = [ops_model(dm, NCHANS) for dm in DM_MAX_SWEEP]
    chans = [256, 512, 1024, 2048, 4096]
    by_chans = [ops_model(DM_MAX_REF, c) for c in chans]
    for ax, xs, rows, xlabel in (
        (ax1, DM_MAX_SWEEP, by_dms, "maximum DM (pc cm$^{-3}$)"),
        (ax2, chans, by_chans, "number of channels"),
    ):
        for algo in algos:
            plot_line(ax, theme, xs, [r[algo] for r in rows], algo)
        pow2_axis(ax, xs, xlabel)
        ax.set_yscale("log")
        ax.margins(x=0.05)
    ax1.set_title(f"{NCHANS} channels")
    ax2.set_title(f"DM 0-{DM_MAX_REF:g}")
    ax1.set_ylabel("operations per output sample")
    finish(
        fig,
        theme,
        "Operations per output time sample, summed over all DM trials",
        engine_legend(theme, algos, realtime=False),
    )
    return fig


REFERENCE_CONFIGS = ["meerkat_lband", "dsa_full", "cryopaf_lband", "cryopaf_low"]
# (preset, panel title) -> engine -> result at the reference point
Reference = dict[tuple[str, str], dict[str, Result]]


def load_reference(results_root: Path) -> Reference:
    """Reference-point results of every preset, CPU and GPU.

    Uses each preset's largest CPU thread count and its device-resident GPU
    series, like the per-preset figures.
    """
    out: Reference = {}
    for config in REFERENCE_CONFIGS:
        globals().update(CONFIGS[config])  # load() checks the geometry
        results, machines = load(results_root / config)
        for mname, kind in platforms(results):
            backend, title = panel(results, machines, mname, kind)
            out[(config, title)] = {
                r.algo: r
                for r in results
                if r.machine == mname
                and r.backend == backend
                and r.sweep == "ndms"
                and r.dm_max == DM_MAX_REF
                and r.times
            }
    return out


def preset_label(config: str) -> str:
    """Tick label of a preset: its name and channel count."""
    return f"{config}\n{CONFIGS[config]['NCHANS']} ch"


def reference_figure(
    ref: Reference,
    theme: Theme,
    value: Callable[[str, Result], float],
    fmt: Callable[[float], str],
) -> tuple[Figure, list[Axes]]:
    """Draw grouped bars of one quantity for every engine on every preset.

    One panel per platform (CPU, then GPU), one group per preset, one bar per
    engine, labelled with its value.
    """
    titles = list(dict.fromkeys(t for _, t in ref))
    configs = [c for c in REFERENCE_CONFIGS if any(k[0] == c for k in ref)]
    fig, axes = plt.subplots(1, len(titles), figsize=(5.6 * len(titles), 4.4),
                             sharey=True, squeeze=False)  # fmt: skip
    width = 0.8 / len(ALGOS)
    for ax, title in zip(axes[0], titles, strict=True):
        for g, config in enumerate(configs):
            for algo, res in ref.get((config, title), {}).items():
                x = g + (ALGOS.index(algo) - (len(ALGOS) - 1) / 2) * width
                v = value(config, res)
                ax.bar(x, v, width * 0.92, color=theme["algo"][algo])
                ax.annotate(fmt(v), (x, v),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8,
                            color=theme["ink2"], rotation=90)  # fmt: skip
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([preset_label(c) for c in configs])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    return fig, list(axes[0])


def reference_figures(ref: Reference, theme: Theme) -> dict[str, Figure]:
    """Real-time factor and peak memory at the reference point."""
    handles = [Patch(color=theme["algo"][a], label=a) for a in ALGOS]
    point = f"{NSAMPS_REF}-sample blocks, DM 0-{DM_MAX_REF:g}, float32"

    def rtf(config: str, res: Result) -> float:
        return NSAMPS_REF * CONFIGS[config]["TSAMP"] / res.time

    fig, axes = reference_figure(ref, theme, rtf, fmt_rtf)
    top = max(rtf(c, r) for (c, _), d in ref.items() for r in d.values())
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylim(1.0, top * 4)  # room for the labels
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt_factor))
    axes[0].set_ylabel("real-time factor (data s / compute s)")
    finish(fig, theme, f"{point}; 1{TIMES} is real time", handles)

    mem, axes = reference_figure(
        ref, theme, lambda _c, r: r.peak_memory / GIB, lambda v: f"{v:.1f}"
    )
    for ax in axes:
        ax.margins(y=0.15)
    axes[0].set_ylabel("peak memory (GiB)")
    note = "CPU: resident set of the process; GPU: device memory in use"
    finish(mem, theme, f"{point}. {note}", handles)
    return {"reference_rtf": fig, "reference_memory": mem}


def load_rows(results_dir: Path, pattern: str) -> list[dict[str, Any]]:
    """Measured rows of every results_dir/<machine>/<pattern> JSON."""
    return [
        b
        for path in sorted(results_dir.glob(f"*/{pattern}"))
        for b in json.loads(path.read_text()).get("benchmarks", [])
        if b.get("run_type") != "aggregate" and not b.get("error_occurred")
    ]


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Plot the dmt benchmark suite.")
    ap.add_argument(
        "--config",
        default="meerkat_lband",
        choices=sorted(c for c in CONFIGS if c != "parkes_uwl"),
        help="suite configuration (default meerkat_lband); reads "
        "bench/results/<config>/*/suite_*.json and writes "
        "bench/results/<config>/plots/ unless --results is given",
    )
    ap.add_argument("--results", help="results root (default: bench/results/<config>)")
    ap.add_argument("--no-ops", action="store_true", help="skip the dmtlib ops plot")
    ap.add_argument(
        "--reference",
        action="store_true",
        help="instead, plot the reference point of every preset side by side "
        "(reads bench/results/<preset>/, writes bench/results/plots/)",
    )
    args = ap.parse_args()
    if args.reference:
        root = Path(args.results) if args.results else REPO / "bench" / "results"
        ref = load_reference(root)
        if not ref:
            sys.exit(f"no reference-point results under {root}")
        save_themed(root / "plots", lambda theme: reference_figures(ref, theme))
        return
    globals().update(CONFIGS[args.config])
    default = REPO / "bench" / "results" / args.config
    results_dir = Path(args.results) if args.results else default
    try:
        results, machines = load(results_dir)
    except ValueError as exc:
        ap.error(str(exc))
    if not results:
        sys.exit(f"no suite results under {results_dir}/*/suite_*.json")
    trials = sorted({r.ndms for r in results if r.sweep == "ndms" and r.ndms})

    def make(theme: Theme) -> dict[str, Figure]:
        figs = {
            "runtime_vs_nsamps": runtime_figure(
                results,
                machines,
                theme,
                sweep="nsamps",
                xlabel="samples per block",
                caption=f"{NCHANS} channels, {NDMS_REF} DM trials "
                f"(DM 0-{DM_MAX_REF:g}), float32; below the grey line keeps up",
            ),
            "runtime_vs_ndms": runtime_figure(
                results,
                machines,
                theme,
                sweep="ndms",
                xlabel="maximum DM (pc cm$^{-3}$)",
                caption=f"{NCHANS} channels, {NSAMPS_REF} samples "
                f"({NSAMPS_REF * TSAMP:.1f} s), {trials[0]} to {trials[-1]} DM "
                "trials, float32; below the grey line keeps up",
            ),
            "throughput_nbits": throughput_figure(results, machines, theme),
        }
        if args.config == "meerkat_lband":
            figs["readme_highlight"] = highlight_figure(results, machines, theme)
        if args.config == "meerkat_lband" and not args.no_ops:
            try:
                figs["ops_theory"] = ops_figure(theme)
            except ImportError:
                print("dmtlib not importable; skipping ops_theory (use --no-ops)")
        return figs

    save_themed(results_dir / "plots", make)


if __name__ == "__main__":
    main()
