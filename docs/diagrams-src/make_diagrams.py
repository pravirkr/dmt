# ruff: noqa: RUF001
"""Draw the diagrams of the docs as SVG, in a light and a dark version.

Usage::

    python docs/diagrams-src/make_diagrams.py

Writes ``docs/diagrams/{light,dark}/<name>.svg``: not in ``_static``, which is
published whole, also for pages that are not. Needs only the standard library.
Text uses the reader's own fonts, as the docs pages do, so
boxes leave room for wider ones.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "diagrams"

SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
MONO = "ui-monospace, 'Cascadia Code', Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    """Colours of one version, matched to the docs theme."""

    text: str
    muted: str
    line: str
    fill: str
    border: str
    accent: str
    accent_fill: str
    second: str
    second_fill: str


THEMES = {
    "light": Theme(
        text="#222832",
        muted="#48566b",
        line="#8a94a3",
        fill="#f6f7f9",
        border="#c5cbd3",
        accent="#2456e8",
        accent_fill="#eef3fe",
        second="#b45309",
        second_fill="#fff4e3",
    ),
    "dark": Theme(
        text="#e3e8ee",
        muted="#a9b2bf",
        line="#7d8898",
        fill="#1d222b",
        border="#48566b",
        accent="#7196ff",
        accent_fill="#18213a",
        second="#eda64e",
        second_fill="#30240f",
    ),
}


@dataclass(frozen=True)
class Box:
    """A rectangle placed by its left edge and vertical centre."""

    x: float
    cy: float
    w: float
    h: float

    @property
    def right(self) -> float:
        """The x of the right edge."""
        return self.x + self.w

    @property
    def top(self) -> float:
        """The y of the top edge."""
        return self.cy - self.h / 2

    @property
    def bottom(self) -> float:
        """The y of the bottom edge."""
        return self.cy + self.h / 2


@dataclass
class Canvas:
    """SVG elements of one diagram in one theme."""

    theme: Theme
    parts: list[str] = field(default_factory=list)

    def text(
        self,
        x: float,
        y: float,
        label: str,
        *,
        size: float = 14,
        color: str | None = None,
        weight: int = 400,
        mono: bool = False,
        anchor: str = "start",
    ) -> None:
        """Write one line of text with its baseline at ``y``."""
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-family="{MONO if mono else SANS}" '
            f'font-size="{size:g}" font-weight="{weight}" text-anchor="{anchor}" '
            f'fill="{color or self.theme.text}">{escape(label)}</text>'
        )

    def box(
        self,
        box: Box,
        title: str,
        note: str = "",
        *,
        accent: bool = False,
        tone: str = "plain",
    ) -> None:
        """Draw a labelled box; accent boxes hold code names.

        ``note`` may have several lines. ``tone`` colours a box with an
        ordinary title.
        """
        t = self.theme
        fill, edge = self.tones("accent" if accent else tone)
        lines = note.split("\n") if note else []
        self.parts.append(
            f'<rect x="{box.x:g}" y="{box.top:g}" width="{box.w:g}" '
            f'height="{box.h:g}" rx="8" fill="{fill}" '
            f'stroke="{edge}" stroke-width="1.5"/>'
        )
        y = box.cy + 5 - 8.5 * len(lines) + (0.5 if lines else 0)
        self.text(
            box.x + 14,
            y,
            title,
            size=14.5,
            color=t.accent if accent else t.text,
            weight=600,
            mono=accent,
        )
        for k, line in enumerate(lines):
            self.text(box.x + 14, y + 18 + 16 * k, line, size=12.5, color=t.muted)

    def tones(self, tone: str) -> tuple[str, str]:
        """Return the fill and edge colours of a tone."""
        t = self.theme
        return {
            "plain": (t.fill, t.border),
            "accent": (t.accent_fill, t.accent),
            "second": (t.second_fill, t.second),
            "ghost": ("none", t.line),
        }[tone]

    def bar(
        self,
        x0: float,
        x1: float,
        y: float,
        h: float,
        tone: str,
        label: str = "",
        *,
        mono: bool = False,
    ) -> None:
        """Draw a stretch of samples from ``x0`` to ``x1``; ghosts are dashed."""
        fill, edge = self.tones(tone)
        dash = ' stroke-dasharray="4 3"' if tone == "ghost" else ""
        self.parts.append(
            f'<rect x="{x0:g}" y="{y:g}" width="{x1 - x0:g}" height="{h:g}" '
            f'rx="3" fill="{fill}" stroke="{edge}" stroke-width="1.5"{dash}/>'
        )
        if label:
            self.text(
                (x0 + x1) / 2,
                y + h / 2 + 4.5,
                label,
                size=12.5,
                mono=mono,
                anchor="middle",
            )

    def line(self, path: str, *, dash: bool = False) -> None:
        """Draw a thin line along an SVG path."""
        extra = ' stroke-dasharray="4 4"' if dash else ""
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{self.theme.line}" '
            f'stroke-width="1.25"{extra}/>'
        )

    def span(
        self, x0: float, x1: float, y: float, label: str, *, mono: bool = True
    ) -> None:
        """Mark the length from ``x0`` to ``x1`` with its name above."""
        self.parts.append(
            f'<path d="M{x0 + 2:g} {y:g}H{x1 - 2:g}" fill="none" '
            f'stroke="{self.theme.line}" stroke-width="1.25" '
            'marker-start="url(#tip)" marker-end="url(#tip)"/>'
        )
        self.text(
            (x0 + x1) / 2,
            y - 6,
            label,
            size=12.5,
            color=self.theme.muted,
            mono=mono,
            anchor="middle",
        )

    def legend(self, x: float, y: float, items: list[tuple[str, str, float]]) -> None:
        """Draw a key; each item is a tone, a label and the width it takes."""
        for tone, label, width in items:
            self.bar(x + 1, x + 21, y - 11, 13, tone)
            self.text(x + 28, y, label, size=12.5, color=self.theme.muted)
            x += width

    def arrow(self, src: Box, dst: Box) -> None:
        """Join two boxes, right edge to left edge, with rounded corners."""
        x0, y0, x1, y1 = src.right, src.cy, dst.x - 3, dst.cy
        mid = (src.right + dst.x) / 2
        dy = y1 - y0
        if abs(dy) < 1:
            path = f"M{x0:g} {y0:g}H{x1:g}"
        else:
            r = min(8.0, abs(dy) / 2)
            s = r if dy > 0 else -r
            path = (
                f"M{x0:g} {y0:g}H{mid - r:g}Q{mid:g} {y0:g} {mid:g} {y0 + s:g}"
                f"V{y1 - s:g}Q{mid:g} {y1:g} {mid + r:g} {y1:g}H{x1:g}"
            )
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{self.theme.line}" '
            'stroke-width="1.5" marker-end="url(#tip)"/>'
        )

    def down(self, src: Box, dst: Box) -> None:
        """Join two stacked boxes, bottom edge to top edge."""
        x = src.x + src.w / 2
        self.parts.append(
            f'<path d="M{x:g} {src.bottom:g}V{dst.top - 3:g}" fill="none" '
            f'stroke="{self.theme.line}" stroke-width="1.5" '
            'marker-end="url(#tip)"/>'
        )

    def exchange(self, a: Box, b: Box) -> None:
        """Join two boxes side by side with an arrow at both ends."""
        self.parts.append(
            f'<path d="M{a.right + 3:g} {a.cy:g}H{b.x - 3:g}" fill="none" '
            f'stroke="{self.theme.line}" stroke-width="1.5" '
            'marker-start="url(#tip)" marker-end="url(#tip)"/>'
        )

    def frame(self, x: float, y: float, w: float, h: float) -> None:
        """Draw a dashed frame around a group of boxes."""
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="12" '
            f'fill="none" stroke="{self.theme.line}" stroke-width="1.25" '
            'stroke-dasharray="5 4"/>'
        )

    def render(self, width: float, height: float, title: str) -> str:
        """Return the SVG document."""
        body = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" '
            f'height="{height:g}" viewBox="0 0 {width:g} {height:g}" role="img">\n'
            f"<title>{escape(title)}</title>\n"
            '<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" '
            'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M0 0L8 4L0 8z" fill="{self.theme.line}"/></marker></defs>\n'
            f"{body}\n</svg>\n"
        )


def which_engine(theme: Theme) -> str:
    """Draw the choice of engine from the input and the wanted output."""
    groups = [
        (
            ("Filterbank", "detected power"),
            [
                (
                    ("Single-pulse candidates", ""),
                    ("FDMTBoxcar", "For float data on a GPU, try FDMTFFTBoxcar"),
                ),
                (
                    ("DM–time plane", ""),
                    ("FDMT", "For float data on a GPU, try FDMTFFT"),
                ),
                (
                    ("Time series", "for a periodicity search"),
                    ("dmtlib.dedisperse", 'with engine="fdmt_fft"'),
                ),
                (
                    ("A few DMs, or exact sums", ""),
                    ("DDMT or SDMT", "Same sums; SDMT shares work between DMs"),
                ),
            ],
        ),
        (
            ("Baseband", "complex voltages"),
            [
                (("Single-pulse candidates", ""), ("CohFDMTBoxcar", "")),
                (("DM–time plane", ""), ("CohFDMT", "")),
            ],
        ),
    ]
    width, pitch, high, group_gap = 760.0, 60.0, 46.0, 18.0
    columns = [(1.0, 138.0), (187.0, 208.0), (443.0, 316.0)]
    c = Canvas(theme)
    for (x, _), head in zip(
        columns, ("Your data", "What you want", "Use"), strict=True
    ):
        c.text(x + 1, 15, head, size=13, color=theme.muted, weight=600)
    top = 28.0
    for source, rows in groups:
        centres = [top + high / 2 + i * pitch for i in range(len(rows))]
        src = Box(columns[0][0], (centres[0] + centres[-1]) / 2, columns[0][1], high)
        for cy, (want, engine) in zip(centres, rows, strict=True):
            mid = Box(columns[1][0], cy, columns[1][1], high)
            dst = Box(columns[2][0], cy, columns[2][1], high)
            c.arrow(src, mid)
            c.arrow(mid, dst)
            c.box(mid, *want)
            c.box(dst, *engine, accent=True)
        c.box(src, *source)
        top = centres[-1] + pitch - high / 2 + group_gap
    height = top - group_gap - (pitch - high) + 2
    return c.render(width, height, "Which dmt engine to use")


def boxcar_flow(theme: Theme) -> str:
    """Draw one block through FDMTBoxcar, and the state kept for the next."""
    steps = [
        ("Block", "normalized float32, or packed 1–16 bit"),
        ("Read the channels", "unpack, and apply the kill mask"),
        ("FDMT tree", "low levels on chip, then one merge level at a time"),
        ("Rows to search", "each subband level after its merge, then the full band"),
        ("Screen", "only tiles with a crossing or an open excursion go on"),
        ("Exact scoring", "S/N of every width, and the peak of each excursion"),
        ("result.candidates", "within the per-row and per-call limits"),
    ]
    kept = {
        2: ("FDMT history", "delayed samples the tree reads again"),
        4: ("Boxcar carry", "last max_boxcar samples of each row"),
        5: ("Open excursions", "the peak of each one so far"),
    }
    width, high, pitch, gap = 760.0, 46.0, 62.0, 22.0
    c = Canvas(theme)
    c.text(17, 15, "Each block", size=13, color=theme.muted, weight=600)
    c.text(
        473,
        15,
        "Kept for the next chunk and block",
        size=13,
        color=theme.muted,
        weight=600,
    )
    boxes = []
    cy = 28 + high / 2
    for i in range(len(steps)):
        # Room for the frame's edge and label around steps 1 to 5.
        cy += (gap if i == 1 else 0) + (gap - 8 if i == len(steps) - 1 else 0)
        boxes.append(Box(16, cy, 378, high))
        cy += pitch
    c.frame(1, boxes[1].top - 26, 408, boxes[5].bottom - boxes[1].top + 40)
    c.text(
        401,
        boxes[1].top - 10,
        "for each chunk",
        size=12.5,
        color=theme.muted,
        anchor="end",
    )
    for a, b in itertools.pairwise(boxes):
        c.down(a, b)
    for i, label in kept.items():
        state = Box(472, boxes[i].cy, 287, high)
        c.exchange(boxes[i], state)
        c.box(state, *label)
    for i, (box, label) in enumerate(zip(boxes, steps, strict=True)):
        c.box(box, *label, accent=i == len(steps) - 1)
    return c.render(width, boxes[-1].bottom + 2, "One block through FDMTBoxcar")


def subbands(theme: Theme) -> str:
    """Draw the subbands of a 1152-channel band searched at depths 0 to 3."""
    nchans, left, span = 1152, 104.0, 654.0
    width, strip, top = 760.0, 24.0, 50.0
    burst = (476, 676)
    names = ("full band", "halves", "quarters", "eighths")

    def x_of(channel: float) -> float:
        return left + span * channel / nchans

    c = Canvas(theme)
    y = top
    bars = []
    for depth, name in enumerate(names):
        size = nchans >> depth
        aligned = [k * size for k in range(2**depth)]
        staggered = [k * size + size // 2 for k in range(2**depth - 1)]
        bars.append((y, depth, name, size, aligned, staggered))
        y += strip + (strip + 4 if staggered else 0) + 18
    bottom = y - 18
    for start, depth, name, size, aligned, staggered in bars:
        c.text(1, start + 11, f"Depth {depth}", size=13.5, weight=600)
        c.text(1, start + 27, name, size=12.5, color=theme.muted)
        for row, begins in enumerate((aligned, staggered)):
            edge = theme.second if row else theme.accent
            fill = theme.second_fill if row else theme.accent_fill
            dash = ' stroke-dasharray="5 3"' if row else ""
            y0 = start + row * (strip + 4)
            for k, begin in enumerate(begins):
                c.parts.append(
                    f'<rect x="{x_of(begin) + 1.5:g}" y="{y0:g}" '
                    f'width="{span * size / nchans - 3:g}" height="{strip:g}" '
                    f'rx="5" fill="{fill}" stroke="{edge}" '
                    f'stroke-width="1.5"{dash}/>'
                )
                c.text(
                    x_of(begin + size / 2),
                    y0 + 16.5,
                    str(k + row * len(aligned)),
                    size=12.5,
                    color=edge,
                    weight=600,
                    mono=True,
                    anchor="middle",
                )
    x0, x1 = (x_of(b) for b in burst)
    c.parts.append(
        f'<rect x="{x0:g}" y="{top - 14:g}" width="{x1 - x0:g}" '
        f'height="{bottom - top + 22:g}" fill="{theme.text}" fill-opacity="0.13"/>'
    )
    c.text(
        (x0 + x1) / 2,
        top - 21,
        "a 200-channel burst",
        size=12.5,
        color=theme.text,
        weight=600,
        anchor="middle",
    )
    axis = bottom + 16
    c.parts.append(
        f'<path d="M{left:g} {axis:g}H{left + span:g}" stroke="{theme.line}" '
        'stroke-width="1.5"/>'
    )
    for channel in range(0, nchans + 1, nchans // 4):
        x = x_of(channel)
        c.parts.append(
            f'<path d="M{x:g} {axis:g}v5" stroke="{theme.line}" stroke-width="1.5"/>'
        )
        anchor = {0: "start", nchans: "end"}.get(channel, "middle")
        c.text(x, axis + 19, str(channel), size=12.5, color=theme.muted, anchor=anchor)
    c.text(1, axis + 19, "Channel", size=12.5, color=theme.muted)
    key = axis + 46
    for x, label, edge, fill, dash in (
        (left, "tree subbands", theme.accent, theme.accent_fill, ""),
        (
            left + 140,
            "staggered subbands",
            theme.second,
            theme.second_fill,
            ' stroke-dasharray="5 3"',
        ),
    ):
        c.parts.append(
            f'<rect x="{x + 1:g}" y="{key - 11:g}" width="20" height="13" rx="3" '
            f'fill="{fill}" stroke="{edge}" stroke-width="1.5"{dash}/>'
        )
        c.text(x + 28, key, label, size=12.5, color=theme.muted)
    c.text(
        left + span,
        key,
        "numbers: subband_idx at that depth",
        size=12.5,
        color=theme.muted,
        anchor="end",
    )
    return c.render(width, key + 8, "Subbands searched at each depth")


def skew_windows(theme: Theme) -> str:
    """Draw the samples held for one chunk: tree path and skewed windows."""
    c = Canvas(theme)
    t0, t1, h = 470.0, 620.0, 22.0

    def label(y: float, text: str, note: str = "") -> None:
        c.text(1, y + (h / 2 + 4.5 if not note else 8), text, size=13)
        if note:
            c.text(1, y + 24, note, size=12.5, color=theme.muted)

    bottom = 366.0
    for x, name, anchor in ((t0, "T", "middle"), (t1, "T + n", "middle")):
        c.line(f"M{x:g} 34V{bottom:g}", dash=True)
        c.text(x, 28, name, size=13, color=theme.muted, anchor=anchor)
    c.text(
        (t0 + t1) / 2, 12, "output chunk", size=12.5, color=theme.muted, anchor="middle"
    )

    c.text(1, 28, "Tree path", size=14, weight=600)
    for k, (name, delay) in enumerate(
        (("root merge", 270.0), ("next merges", 150.0), ("lower merges", 80.0))
    ):
        y = 44 + 30.0 * k
        label(y, name)
        c.bar(t0 - delay, t0, y, h, "second", "its delay" if k < 2 else "")
        c.bar(t0, t1, y, h, "accent")

    c.text(1, 160, "Skewed windows", size=14, weight=600)
    label(174, "trials (root)")
    c.bar(t0, t1, 174, h, "accent")
    label(206, "levels above")
    c.bar(394, 410, 206, h, "ghost")
    c.bar(410, 560, 206, h, "accent")
    label(240, "carried level", "")
    c.bar(285, 335, 240, h, "second")
    c.bar(335, 485, 240, h, "accent")
    c.span(485, t1, 251, "s_lo")
    c.span(285, 335, 278, "", mono=False)
    c.text(310, 293, "spread", size=12.5, color=theme.muted, anchor="middle")
    label(310, "raw input", "one ring per channel")
    for k, back in enumerate((290.0, 220.0, 140.0, 50.0)):
        c.bar(t0 - back, t1, 308 + 14.0 * k, 9, "plain")
    c.text(t1 + 10, 317, "near f_max", size=12.5, color=theme.muted)
    c.text(t1 + 10, 359, "near f_min", size=12.5, color=theme.muted)
    c.line(f"M150 {bottom:g}H{t1 + 60:g}")
    c.text(t1 + 68, bottom + 4, "time", size=12.5, color=theme.muted)
    c.legend(
        1,
        396,
        [
            ("second", "kept from the last chunk", 188),
            ("accent", "computed for this chunk", 184),
            ("ghost", "overlap, recomputed", 160),
            ("plain", "raw input", 100),
        ],
    )
    return c.render(760, 404, "Samples held for one output chunk")


def path_choice(theme: Theme) -> str:
    """Draw the order in which each case tries its path and chunk."""
    cases = [
        (
            ("CPU", "float32 input"),
            [
                ("Tree", "automatic chunk", "accent"),
                ("Skewed", "4096 down to 256", "second"),
            ],
        ),
        (
            ("CPU", "packed FDMTBoxcar"),
            [
                (
                    "Skewed",
                    "4096, then 2048, if as\nlong as the tree's chunk",
                    "second",
                ),
                ("Tree", "automatic chunk", "accent"),
                ("Skewed", "the shorter chunks", "second"),
            ],
        ),
        (
            ("GPU", "subband search"),
            [
                (
                    "Direct",
                    "cache-target chunk, 4096\ndown to max_boxcar / 8",
                    "accent",
                ),
                ("Skewed", "4096 down to 256", "second"),
                ("Direct", "the shorter chunks", "accent"),
            ],
        ),
        (
            ("GPU", "full band, or FDMT"),
            [
                (
                    "Tree or direct",
                    "automatic chunk, halved\nwhile over budget",
                    "accent",
                ),
                ("Skewed", "halved the same way", "second"),
            ],
        ),
    ]
    c = Canvas(theme)
    first, wide, gap, high, pitch = 150.0, 184.0, 19.0, 62.0, 76.0
    for k, head in enumerate(("Case", "Tried first", "Then", "Then")):
        x = 2 if k == 0 else first + gap + (k - 1) * (wide + gap) + 1
        c.text(x, 15, head, size=13, color=theme.muted, weight=600)
    for row, (case, tries) in enumerate(cases):
        cy = 28 + high / 2 + row * pitch
        last = Box(1, cy, first - 1, high)
        c.box(last, *case)
        for k, (title, note, tone) in enumerate(tries):
            box = Box(first + gap + k * (wide + gap), cy, wide, high)
            c.arrow(last, box)
            c.box(box, title, note, tone=tone)
            last = box
    y = 28 + len(cases) * pitch + 8
    c.text(
        1,
        y,
        "The first one within max_memory_bytes is built. If none fits, "
        "construction raises MemoryBudgetError.",
        size=12.5,
        color=theme.muted,
    )
    return c.render(760, y + 6, "How the path and chunk are chosen")


def coherent_stages(theme: Theme) -> str:
    """Draw one block through CohFDMT."""
    steps = [
        ("Baseband block", "block_nsamps raw samples of every subband"),
        ("Forward FFT", "once per block; also gives each channel's noise"),
        ("Coherent dedispersion", "n_p channels per subband, at the coarse DM"),
        ("Inverse FFT and detection", "Stokes I at tsamp, normalised per channel"),
        ("Channel alignment", "delays between channels, at the coarse DM"),
        ("Fine FDMT", "the residual DM, from −Δ to +Δ"),
        ("CohFDMT output", "all rows, (plan.ndm, plan.output_nsamps)"),
    ]
    high, pitch, gap = 46.0, 62.0, 22.0
    c = Canvas(theme)
    boxes = []
    cy = 2 + high / 2
    for i in range(len(steps)):
        cy += (gap if i == 2 else 0) + (gap - 8 if i == len(steps) - 1 else 0)
        boxes.append(Box(16, cy, 378, high))
        cy += pitch
    c.frame(1, boxes[2].top - 26, 408, boxes[5].bottom - boxes[2].top + 40)
    c.text(
        401,
        boxes[2].top - 10,
        "for each coarse DM",
        size=12.5,
        color=theme.muted,
        anchor="end",
    )
    for a, b in itertools.pairwise(boxes):
        c.down(a, b)
    side = Box(472, boxes[5].cy, 287, high)
    c.arrow(boxes[5], side)
    c.box(side, "CohFDMTBoxcar", "searches these rows as they are made", accent=True)
    for i, (box, label) in enumerate(zip(boxes, steps, strict=True)):
        c.box(box, *label, accent=i == len(steps) - 1)
    return c.render(760, boxes[-1].bottom + 2, "One block through CohFDMT")


def coherent_blocks(theme: Theme) -> str:
    """Draw how consecutive CohFDMT blocks overlap while their outputs tile."""
    left, lead, stride, trail, h = 92.0, 116.0, 170.0, 24.0, 28.0
    whole = lead + stride + trail
    c = Canvas(theme)
    c.span(left, left + whole, 22, "block_nsamps")
    tops = [32 + 46.0 * k for k in range(3)]
    out = tops[-1] + 58
    for k, y in enumerate(tops):
        x = left + k * stride
        c.text(1, y + h / 2 + 4.5, f"Block {k + 1}", size=13)
        c.bar(x, x + lead, y, h, "second", "sweep + margin")
        c.bar(x + lead, x + lead + stride, y, h, "accent", "valid output")
        c.bar(x + lead + stride, x + whole, y, h, "second")
        c.bar(x + lead, x + lead + stride, out, h, "accent", f"from block {k + 1}")
    for k in range(4):
        x = left + lead + k * stride
        c.line(f"M{x:g} {tops[min(k, 2)] + h + 2:g}V{out - 2:g}", dash=True)
    c.text(1, out + h / 2 + 4.5, "Output", size=13)
    c.span(left, left + stride, tops[1] + 22, "stride_nsamps")
    c.span(left + 2 * stride, left + stride + whole, tops[2] + h + 18, "")
    c.text(
        left + 2 * stride - 8,
        tops[2] + h + 22,
        "overlap_nsamps",
        size=12.5,
        color=theme.muted,
        mono=True,
        anchor="end",
    )
    c.text(
        1,
        out + h + 24,
        "Not to scale. Time runs to the right; outputs sit at "
        "their arrival time at f_min.",
        size=12.5,
        color=theme.muted,
    )
    return c.render(760, out + h + 32, "Consecutive CohFDMT blocks")


def predechirp(theme: Theme) -> str:
    """Draw the one-stage and two-stage coherent searches."""
    c = Canvas(theme)
    wide, gap, high = 163.0, 36.0, 62.0
    xs = [1 + k * (wide - 0.5 + gap) for k in range(4)]
    rows = [
        (
            "One stage: coarse and moderate time resolution",
            [
                (0, "Baseband", "raw voltages", False),
                (2, "CohFDMTBoxcar", "dm_min to dm_max", True),
                (3, "Candidates", "", False),
            ],
        ),
        (
            "Two stages: high DM at very fine time resolution (n_p ≤ 4)",
            [
                (0, "Baseband", "raw voltages", False),
                (1, "BasebandDechirp", "removes dm_min from\neach subband", True),
                (2, "CohFDMTBoxcar", "0 to delta_dm, on\ncomplex64 voltages", True),
                (3, "Candidates", "", False),
            ],
        ),
    ]
    y = 15.0
    for head, items in rows:
        c.text(2, y, head, size=13, color=theme.muted, weight=600)
        cy = y + 13 + high / 2
        boxes = [Box(xs[k], cy, wide - 1, high) for k, *_ in items]
        for a, b in itertools.pairwise(boxes):
            c.arrow(a, b)
        for box, (_, title, note, code) in zip(boxes, items, strict=True):
            c.box(box, title, note, accent=code)
        y = cy + high / 2 + 32
    return c.render(760, y - 30, "One-stage and two-stage coherent search")


def tree_levels(theme: Theme) -> str:
    """Draw which levels of a 512-channel tree reach main memory."""
    c = Canvas(theme)
    levels, h, pitch, top = 10, 21.0, 25.0, 40.0
    left, wide, gap = 112.0, 205.0, 16.0

    def y_of(level: int) -> float:
        return top + (levels - 1 - level) * pitch

    for level in range(levels):
        name = f"level {level}" + {0: " (channels)", 9: " (trials)"}.get(level, "")
        c.text(1, y_of(level) + 15, name, size=12.5, color=theme.muted)
    columns = [
        ("Level by level", "fuse_levels=0", ["plain"] * levels, {5: "in memory"}),
        (
            "Level fusion",
            "fuse_levels=3",
            ["accent"] * 3 + ["plain"] * 7,
            {1: "on chip", 6: "in memory"},
        ),
        (
            "GPU direct levels",
            "automatic",
            ["ghost"] * 3 + ["plain"] * 2 + ["ghost"] * 4 + ["plain"],
            {
                2: "never stored: level 3",
                1: "comes from the channels'",
                0: "running sums",
                7: "skipped: each trial",
                6: "sums its level-4 rows",
            },
        ),
    ]
    for k, (title, setting, tones, labels) in enumerate(columns):
        x = left + k * (wide + gap)
        c.text(x + 1, 13, title, size=13.5, weight=600)
        c.text(x + 1, 30, setting, size=12.5, color=theme.muted, mono=k < 2)
        for level, tone in enumerate(tones):
            c.bar(x, x + wide, y_of(level), h, tone, labels.get(level, ""))
    y = top + levels * pitch + 18
    c.legend(
        left,
        y,
        [
            ("plain", "written to memory", 160),
            ("accent", "kept in cache or shared memory", 226),
            ("ghost", "not computed as rows", 170),
        ],
    )
    return c.render(760, y + 8, "Which tree levels reach memory")


def stream_blocks(theme: Theme) -> str:
    """Draw how blocks, chunks and the history join in valid mode."""
    c = Canvas(theme)
    left, block, h = 104.0, 218.0, 28.0
    edges = [left + k * block for k in range(4)]
    chunk = block / 4
    rows = [24.0, 72.0, 120.0, 168.0]
    for k, x in enumerate(edges):
        c.line(f"M{x:g} {rows[0] - 8:g}V{rows[-1] + h + 8:g}", dash=True)
        if k < 3:
            c.bar(x, x + block, rows[0], h, "plain", f"block {k + 1}")
    for y, name in zip(
        rows, ("Input", "Chunks", "Chunk 2 reads", "Output"), strict=True
    ):
        c.text(1, y + h / 2 + 4.5, name, size=13)
    c.span(edges[0], edges[1], 14, "nsamps")
    for k in range(4):
        x = edges[1] + k * chunk
        c.bar(x, x + chunk, rows[1], h, "plain", str(k + 1))
    c.text(
        edges[2] + 10,
        rows[1] + h / 2 + 4.5,
        "chunk_nsamps each",
        size=12.5,
        color=theme.muted,
    )
    x = edges[1] + chunk
    c.bar(x - 150, x, rows[2], h, "second", "history")
    c.bar(x, x + chunk, rows[2], h, "accent", "2")
    c.bar(edges[0], edges[0] + 124, rows[3], h, "ghost", "startup_samples", mono=True)
    c.bar(edges[0] + 124, edges[1], rows[3], h, "accent", "block 1")
    for k in (1, 2):
        c.bar(edges[k], edges[k + 1], rows[3], h, "accent", f"block {k + 1}")
    y = rows[3] + h + 32
    c.legend(
        1,
        y,
        [
            ("second", "kept between chunks and blocks", 236),
            ("accent", "computed", 100),
            ("ghost", "partial sums at the cold start", 200),
        ],
    )
    return c.render(760, y + 8, "Blocks, chunks and history in valid mode")


def tree_merge(theme: Theme) -> str:
    """Draw how a 64-channel tree merges neighbouring subbands in pairs."""
    c = Canvas(theme)
    h, left, right = 32.0, 92.0, 620.0
    # Level -> (row centre, boxes); each half of the band keeps its own side.
    half, gap = 250.0, 28.0
    starts = (left, left + half + gap)
    rows = {0: 24.0, 1: 84.0, 2: 144.0, 6: 246.0}
    names = {
        0: ["0", "1", "2", "3", "60", "61", "62", "63"],
        1: ["0\u20131", "2\u20133", "60\u201361", "62\u201363"],
        2: ["0\u20133", "60\u201363"],
    }
    prev: list[Box] = []
    for level, labels in names.items():
        cy, per_side = rows[level], len(labels) // 2
        w = (half - 6 * (per_side - 1)) / per_side
        boxes = [
            Box(x0 + k * (w + 6), cy, w, h) for x0 in starts for k in range(per_side)
        ]
        for child in prev:
            x = child.x + child.w / 2
            c.line(f"M{x:g} {child.bottom:g}V{cy - h / 2:g}")
        for box, label in zip(boxes, labels, strict=True):
            c.bar(box.x, box.right, box.top, h, "plain", label)
        c.text(
            starts[1] - gap / 2, cy + 4, "\u2026", color=theme.muted, anchor="middle"
        )
        prev = boxes
    top = rows[6] - h / 2
    for child in prev:
        x = child.x + child.w / 2
        c.line(f"M{x:g} {child.bottom:g}V{top:g}", dash=True)
    c.text(
        starts[1] - gap / 2,
        (rows[2] + rows[6]) / 2 + 4,
        "levels 3 to 5",
        size=12.5,
        color=theme.muted,
        anchor="middle",
    )
    c.bar(left, right, top, h, "accent", "0\u201363: the DM\u2013time plane")
    counts = {0: "64 channels", 1: "32 subbands", 2: "16 subbands", 6: "1 band"}
    for level, cy in rows.items():
        c.text(1, cy + 4.5, f"Level {level}", size=13, weight=600)
        c.text(right + 14, cy + 4.5, counts[level], size=12.5, color=theme.muted)
    return c.render(760, rows[6] + h / 2 + 4, "How the FDMT tree merges 64 channels")


DIAGRAMS = {
    "which_engine": which_engine,
    "boxcar_flow": boxcar_flow,
    "subbands": subbands,
    "skew_windows": skew_windows,
    "path_choice": path_choice,
    "coherent_stages": coherent_stages,
    "coherent_blocks": coherent_blocks,
    "predechirp": predechirp,
    "tree_levels": tree_levels,
    "tree_merge": tree_merge,
    "stream_blocks": stream_blocks,
}


def main() -> None:
    """Write every diagram in both themes."""
    for name, draw in DIAGRAMS.items():
        for mode, theme in THEMES.items():
            path = OUT / mode / f"{name}.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(draw(theme), encoding="utf-8")
            print(path.relative_to(OUT.parent))


if __name__ == "__main__":
    main()
