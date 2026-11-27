#!/usr/bin/env python3
"""paperfig: figure helpers for a computer-vision or machine-learning paper.

Part of the nekopaper skill (see references/05-figures.md). The module turns the figure rules of the house
style into checks that raise. A figure that fails a check never replaces the good PDF.

Dependencies
  Required   Python 3.8 or newer and matplotlib (imported lazily, numpy comes with it).
  Optional   cairosvg (SVG diagrams to PDF and PNG), the pdffonts tool from poppler (font report),
             Pillow (comes with matplotlib, used for thumbnails in diagrams).

Matplotlib data plots
  mpl_style()               rcParams block: Type 42 fonts, 7 pt base text, 6 pt ticks, white background
  new_figure()              figure built at print width (column or page), never stretched afterwards
  legend_below()            one shared legend inside the canvas under all panels, room reserved
  capitalize_label()        capital first letter with a protect list (mIoU, mAP, px, units)
  color_marker_registry()   one stable color and one stable marker per model name
  kept_style(), withheld_style(), trajectory()   the marks grammar (KEPT_ALPHA, WITHHELD_DASH, LINE_WIDTHS)
  read_macros(), read_summary()   generated numbers for an annotation, never typed
  mpl_check_layout()        text overlap, text outside the canvas (right-edge crop), legend over data, tiny type
  check_capitalization()    every label starts with a capital letter
  check_identity()          series never differ by color alone
  check_status_words()      no TODO, TBD, PLACEHOLDER, pending or draft drawn in the figure
  fonts_report()            pdffonts parsed, Type 3 and unembedded fonts counted, a missing file is an error
  save_plot()               runs every check, writes PDF and PNG (and a CSV), raises FigureCheckError

Hand laid SVG diagrams
  SvgCanvas                 tiny SVG writer in pt units that records every element for check_layout(), checks
                            the font on construction, refuses stretched or low resolution thumbnails
  finish()                  check the layout, write SVG, PDF and PNG through cairosvg, check fonts, raise

Command line
  python3 paperfig.py --selftest              build synthetic figures and assert that every check works
  python3 paperfig.py --fonts a.pdf b.pdf     font report, exit status 1 on Type 3, unembedded or no fonts, or
                                              a file that could not be read
  python3 paperfig.py --caps "omission: missed object"
  python3 paperfig.py --registry model_a model_b model_c
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------------------------- palette
# Okabe-Ito colorblind-safe palette. Gray is the ninth entry of the house table, not one of the original eight.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "gray": "#999999",
}
# Default order in which class colors are handed out. Black stays free for ink.
CLASS_COLOR_ORDER = ("blue", "orange", "sky_blue", "bluish_green", "vermilion", "reddish_purple", "yellow", "gray")
# Default slots for models, each a (color name, marker). Slot i is always the same pair, so identity never
# rests on color alone. Yellow gets a dark marker edge because it has low contrast on white.
MODEL_SLOTS = (
    ("blue", "o"), ("sky_blue", "s"), ("vermilion", "^"), ("bluish_green", "D"), ("black", "v"),
    ("reddish_purple", "P"), ("orange", "X"), ("yellow", "*"), ("gray", "h"),
)

# Neutral ink, one pair per paper.
INK, INK_MUTED, LINE = "#2A2E33", "#6B7178", "#555555"
GRID = "#DDDDDD"
PLACEHOLDER_FILL, EDGE = "#EEF0F2", "#B9C0C6"
WHITE = "#FFFFFF"
DRAFT_RED = "#D62728"

# Semantic hues for diagrams. A hue marks one space or one role and nothing else. Record the role of each
# hue in a comment of the figure script and reuse the same assignment in every script that draws the role.
ROLE_HUES = {
    "plum": "#7B3F8C",
    "teal": "#127A73",
    "ochre": "#9C6F0E",
    "slate": "#3D4F5C",
    "wine": "#9B2C4B",
}

# ---------------------------------------------------------------------------------------------- marks grammar
# One visual grammar in every figure (references/05-figures.md, marks table). This helper holds the style and
# no figure script redefines an alpha, a dash pattern or a line width.
KEPT_ALPHA = 0.35                 # solid outline with this fill alpha means kept or released
WITHHELD_ALPHA = 0.12             # dashed outline with this faint fill means withheld or rejected by a gate
WITHHELD_DASH = (2.4, 1.2)        # matplotlib dash pattern of a withheld outline
ASYNC_DASH = "4 3"                # SVG dash string of an asynchronous or opt-in stage (dashed box or arrow)
LINE_WIDTHS = {
    "axes": 0.5,                  # axis spines and ticks
    "outline": 0.7,               # entity outlines, 0.6 to 0.8
    "data": 1.0,                  # plotted lines
    "errorbar": 0.5,
    "trajectory": 1.5,            # map trajectory, 1.3 to 1.5
    "halo": 3.2,                  # white halo under a trajectory
    "connector": 1.0,             # gray data flow arrow in a diagram
    "front_edge_factor": 1.6,     # the front edge of a 2.5D block is this much thicker than its other edges
}

MIN_PT = 5.5            # smallest type at print size
MIN_PT_SCHEMATIC = 6.5  # smallest label of the overview schematic [profile]
COLUMN_IN, PAGE_IN = 3.25, 6.875   # CVF kit column and text width in inches [profile]. Set the venue values.

# Same list as lint_prose.py DEFAULT_PROTECT plus the common units, so the two scripts agree on every token.
DEFAULT_PROTECT = ("mIoU", "mAP", "mAR", "mAcc", "mDice", "px", "pt", "dpi", "fps", "ms", "km", "cm", "mm", "nm",
                   "kg", "dB", "eV", "pH", "Hz", "kHz", "MHz", "GHz", "kB", "MB", "GB", "kWh",
                   "nuScenes", "iNaturalist", "arXiv", "iOS", "macOS", "u-blox")
_SMALL_WORDS = frozenset({"a", "an", "the", "and", "or", "but", "nor", "of", "on", "in", "at", "to", "for", "with",
                          "by", "vs", "per", "as", "from", "into"})


class FigureCheckError(RuntimeError):
    """Raised by save_plot() and finish() when a figure fails a check. The list is in .problems."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__(f"{len(self.problems)} figure problem(s):\n  " + "\n  ".join(self.problems))


def tint(hex_color: str, amount: float = 0.88) -> str:
    """Blend a hex color toward white. amount 0 keeps the color, 1 gives white. Used for flat panel fills."""
    r, g, b = _hex_rgb(hex_color)
    mix = lambda c: int(round(c + (255 - c) * amount))  # noqa: E731
    return "#{:02X}{:02X}{:02X}".format(mix(r), mix(g), mix(b))


def _hex_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def kept_style(color: str) -> dict:
    """Patch keyword arguments of a kept or released entity: solid outline, fill at KEPT_ALPHA."""
    r, g, b = (v / 255 for v in _hex_rgb(color))
    return dict(facecolor=(r, g, b, KEPT_ALPHA), edgecolor=color, linewidth=LINE_WIDTHS["outline"], linestyle="-")


def withheld_style(color: str) -> dict:
    """Patch keyword arguments of a withheld or rejected entity: dashed outline, faint fill at WITHHELD_ALPHA."""
    r, g, b = (v / 255 for v in _hex_rgb(color))
    return dict(facecolor=(r, g, b, WITHHELD_ALPHA), edgecolor=color, linewidth=LINE_WIDTHS["outline"],
                linestyle=(0, WITHHELD_DASH))


def trajectory(ax, x, y, color: str, start_label: str | None = None, *, label: str | None = None):
    """A map trajectory: a LINE_WIDTHS trajectory line over a white halo, and a bold numbered marker at the start.
    Returns the trajectory line. The halo is excluded from the legend."""
    halo, = ax.plot(x, y, color=WHITE, linewidth=LINE_WIDTHS["halo"], solid_capstyle="round", zorder=2,
                    label="_nolegend_")
    line, = ax.plot(x, y, color=color, linewidth=LINE_WIDTHS["trajectory"], solid_capstyle="round", zorder=3,
                    label=label if label is not None else "_nolegend_")
    if start_label is not None:
        ax.plot([x[0]], [y[0]], marker="o", markersize=7, color=color, markeredgecolor=WHITE, markeredgewidth=0.6,
                linestyle="none", zorder=4, label="_nolegend_")
        ax.text(x[0], y[0], str(start_label), ha="center", va="center", fontsize=MIN_PT, color=WHITE,
                fontweight="bold", zorder=5)
    return line


# ---------------------------------------------------------------------------------------------- generated numbers
def read_macros(path: str | Path) -> dict[str, str]:
    """Name to value mapping of the \\newcommand{\\Name}{value} lines of a generated macros file.

    A number drawn in a figure (an annotation, a legend title, a count in a label) is read here from the same
    generated file as the text and never typed, so the figure and the text cannot disagree. A \\dryvalue{...}
    wrapper around a draft value is stripped. \\providecommand lines and \\xspace are read the same way."""
    text = Path(path).read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"\\(?:newcommand|renewcommand|providecommand)\*?\{\\([A-Za-z@]+)\}\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        value = text[m.end():i - 1]
        inner = re.fullmatch(r"\s*\\dryvalue\{(.*)\}\s*", value, flags=re.S)
        if inner:
            value = inner.group(1)
        out[m.group(1)] = value.replace("\\xspace", "").strip()
    return out


def read_summary(path: str | Path):
    """The JSON summary written by the analysis script, the second source of every number drawn in a figure.
    Numbers in a figure come from here or from read_macros(), never from the keyboard."""
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------------------------- labels
def capitalize_label(text: str, protect: Iterable[str] = DEFAULT_PROTECT, title_after_colon: bool = True) -> str:
    """Return the label with a capital first letter on its first line.

    Tokens of the protect list keep their canonical spelling (mIoU, mAP, px, units). The leading run of letters
    of a token is looked up, so mAP@50, mIoU-based and px/m keep their spelling too. A token with an inner
    capital such as nuScenes or dB is a deliberate spelling and is left alone. Words after a colon on the
    first line are Title Case, so omission: missed object becomes Omission: Missed Object. Bracketed words such
    as (points), numbers, single letters and math are left alone. Lines after the first are exempt.
    """
    canon = {p.lower(): p for p in protect}
    lines = text.split("\n")
    lines[0] = _cap_line(lines[0], canon, title_after_colon)
    return "\n".join(lines)


def _cap_line(line: str, canon: Mapping[str, str], title_after_colon: bool) -> str:
    out, seen_colon, first = [], False, True
    for tok in re.split(r"(\s+)", line):
        if not tok or tok.isspace():
            out.append(tok)
            continue
        m = re.match(r"^([^\w$]*)(.*?)([^\w$]*)$", tok)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        if core and not any(ch in lead for ch in "([{"):
            # Look up the leading run of letters (with its hyphenated tail first, for u-blox) in the canon map
            # and restore its case. The rest of the token (@50, -based, /m) is left as written.
            letters = re.match(r"^[^\W\d_]+", core).group(0) if re.match(r"^[^\W\d_]", core) else ""
            hyphenated = re.match(r"^[^\W\d_]+(?:-[^\W\d_]+)+", core)
            run = next((r for r in ((hyphenated.group(0) if hyphenated else ""), letters) if r.lower() in canon), None)
            if run is not None:
                core = canon[run.lower()] + core[len(run):]
            elif re.search(r"[a-z][A-Z]", core):
                pass   # an inner capital is a deliberate spelling (nuScenes, dB, iNaturalist)
            elif core[0].islower() and (first or (seen_colon and title_after_colon)):
                skip = (not first) and (core in _SMALL_WORDS or len(core) == 1 or any(ch.isdigit() for ch in core))
                if not skip:
                    core = core[0].upper() + core[1:]
        out.append(lead + core + trail)
        first = False
        if tok.endswith(":"):
            seen_colon = True
    return "".join(out)


def capitalize_labels(items: Iterable[str], protect: Iterable[str] = DEFAULT_PROTECT) -> list[str]:
    """capitalize_label over a list, for tick labels and legend entries."""
    return [capitalize_label(s, protect) for s in items]


def label_needs_capital(text: str, protect: Iterable[str] = DEFAULT_PROTECT, title_after_colon: bool = True) -> bool:
    first = text.strip("\n").split("\n")[0]
    return bool(first.strip()) and capitalize_label(first, protect, title_after_colon) != first


# ---------------------------------------------------------------------------------------------- model styles
@dataclass(frozen=True)
class SeriesStyle:
    """Fixed color and marker of one model (or one class). Color follows the name, never its rank."""

    name: str
    slot: int
    color_name: str
    color: str
    marker: str

    def kwargs(self, ms: float = 3.6, lw: float = 0.9) -> dict:
        """Keyword arguments for ax.plot and ax.errorbar."""
        edge = INK if self.color_name == "yellow" else WHITE
        return dict(color=self.color, marker=self.marker, markersize=ms, linewidth=lw, markeredgecolor=edge,
                    markeredgewidth=0.4)


def color_marker_registry(names: Sequence[str], path: str | Path | None = None,
                          pinned: Mapping[str, int] | None = None,
                          slots: Sequence[tuple[str, str]] = MODEL_SLOTS) -> dict[str, SeriesStyle]:
    """Stable color and marker per model name.

    Without path the slot follows the order of names (first appearance), so every script must pass the same
    full ordered list, for example one MODELS tuple in a shared module. With path the assignment is stored in a
    JSON file. A name keeps its slot forever and a new name takes the lowest free slot, so a figure that shows
    two of five models still uses the colors of the full roster. pinned maps a name to a slot index.
    """
    table: dict[str, int] = {}
    p = Path(path) if path else None
    if p is not None and p.is_file():
        table = {str(k): int(v) for k, v in json.loads(p.read_text()).get("slots", {}).items()}
    for name, slot in (pinned or {}).items():
        table[name] = slot
    start = dict(table)
    for name in names:
        if name in table:
            continue
        free = next((i for i in range(len(slots)) if i not in table.values()), None)
        if free is None:
            raise ValueError(f"more than {len(slots)} names, no free color and marker slot for {name!r}")
        table[name] = free
    if p is not None and table != start:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"slots": table}, indent=2, sort_keys=True) + "\n")
    out = {}
    for name in names:
        cname, marker = slots[table[name]]
        out[name] = SeriesStyle(name, table[name], cname, OKABE_ITO[cname], marker)
    return out


def class_colors(names: Sequence[str], path: str | Path | None = None) -> dict[str, str]:
    """One fixed Okabe-Ito hex per class name, the same in every figure (same persistence rule as models)."""
    slots = tuple((c, "o") for c in CLASS_COLOR_ORDER)
    return {k: v.color for k, v in color_marker_registry(names, path, slots=slots).items()}


# ---------------------------------------------------------------------------------------------- matplotlib style
def mpl_style(**overrides) -> None:
    """Apply the house rcParams: embedded TrueType (Type 42), DejaVu Sans, 7 pt base, 6 pt ticks, white background,
    hairline grid, flat marks. Call once at the top of every figure script. Keyword overrides replace single keys
    written with underscores, for example mpl_style(font_size=8)."""
    import logging

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("fontTools").setLevel(logging.WARNING)
    rc = {
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
        "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "lines.linewidth": 1.0, "lines.markersize": 4, "figure.dpi": 150, "savefig.dpi": 300,
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    }
    for k, v in overrides.items():
        rc[k.replace("_", ".")] = v
    plt.rcParams.update(rc)


def new_figure(width: str | float = "column", height_in: float = 2.4, nrows: int = 1, ncols: int = 1, **kw):
    """Figure at its print width so type sizes are true at print size. width is column, page or inches.
    Include the result in LaTeX with width only (width=\\linewidth), never with a height."""
    import matplotlib.pyplot as plt

    w = {"column": COLUMN_IN, "page": PAGE_IN}.get(width, width) if isinstance(width, str) else float(width)
    if isinstance(w, str):
        raise ValueError("width must be column, page or a number of inches")
    return plt.subplots(nrows, ncols, figsize=(w, height_in), layout="constrained", **kw)


def panel_letters(axes, dy: float | None = None, size: float = 7) -> None:
    """(a), (b), ... in plain ink below each panel, never on the image.

    By default the letter becomes the last line of the x label, so constrained layout reserves its space and it
    can never crop or overlap. With dy (axes fraction, negative) the letter is a free text at that height, which
    needs hand tuning until mpl_check_layout() reports 0 problems. Call it after the x labels are set."""
    import numpy as np

    for i, ax in enumerate(np.ravel(axes)):
        letter = f"({chr(97 + i)})"
        if dy is None:
            lab = ax.get_xlabel()
            ax.set_xlabel(f"{lab}\n{letter}" if lab else f"\n{letter}", fontsize=size)
        else:
            ax.text(0.5, dy, letter, transform=ax.transAxes, ha="center", va="top", fontsize=size, color=INK)


def legend_below(fig, handles, ncols: int | None = None, pad: float = 0.012, **kw):
    """One shared legend inside the figure canvas, centered under all panels. Constrained layout is told to keep
    that band free, so the legend can neither overlap a panel letter nor leave the canvas. Works on matplotlib
    3.6 and newer. Call it after the panels, the x labels and panel_letters() are set."""
    leg = fig.legend(handles=handles, loc="lower center", ncols=ncols or len(handles), borderaxespad=0.1, **kw)
    fig.canvas.draw()
    band = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height + pad
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(rect=(0, band, 1, 1 - band))
    return leg


def placeholder(ax, label: str = "Placeholder", style: str = "hatched") -> None:
    """Fill an axes with a placeholder that can never be mistaken for data. hatched draws hatched gray with the
    word PLACEHOLDER in large type, tbd draws a red framed FIGURE TBD label. Remove it before submission."""
    from matplotlib.patches import Rectangle

    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if style == "tbd":
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(DRAFT_RED)
        ax.text(0.5, 0.5, f"[FIGURE TBD: {label}]", ha="center", va="center", color=DRAFT_RED, fontsize=8,
                transform=ax.transAxes, fontweight="bold")
        return
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=PLACEHOLDER_FILL, edgecolor=EDGE,
                           hatch="////", linewidth=0.6))
    ax.text(0.5, 0.5, "PLACEHOLDER", ha="center", va="center", color=INK_MUTED, fontsize=14, fontweight="bold",
            transform=ax.transAxes, bbox=dict(facecolor=WHITE, edgecolor="none", pad=3))


def anonymize_regions(img, boxes: Iterable[Sequence[int]], block: int = 12):
    """Pixelate rectangles (x0, y0, x1, y1) of an H x W x C array and return a copy. Every figure script that shows
    a camera panel calls this one function, so faces and license plates are handled the same way everywhere."""
    import numpy as np

    out = np.array(img, copy=True)
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
        for by in range(y0, y1, block):
            for bx in range(x0, x1, block):
                patch = out[by:min(by + block, y1), bx:min(bx + block, x1)]
                patch[...] = patch.reshape(-1, *out.shape[2:]).mean(axis=0).astype(out.dtype)
    return out


# ---------------------------------------------------------------------------------------------- layout check
def _is_oblique(t) -> bool:
    return (t.get_rotation() % 90) > 1e-6


def _tick_texts(ax):
    """Tick label texts that really appear: visible, non empty and inside the view interval."""
    out = []
    for axis in (ax.xaxis, ax.yaxis):
        lo, hi = sorted(axis.get_view_interval())
        eps = 1e-9 * max(1.0, abs(hi - lo))
        for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
            loc = tick.get_loc()
            if not (lo - eps <= loc <= hi + eps):
                continue
            for lab in (tick.label1, tick.label2):
                if lab.get_visible() and lab.get_text().strip():
                    out.append(lab)
        off = axis.get_offset_text()
        if off.get_visible() and off.get_text().strip():
            out.append(off)
    return out


def _collect_texts(fig):
    """(artist, owning axes or None) for every text a reader sees."""
    items = []
    for ax in fig.axes:
        arts = _tick_texts(ax) + [ax.xaxis.label, ax.yaxis.label, ax.title] + list(ax.texts)
        arts += [t for t in (getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)) if t is not None]
        leg = ax.get_legend()
        if leg is not None:
            arts += list(leg.get_texts()) + [leg.get_title()]
        items += [(t, ax) for t in arts]
    for leg in fig.legends:
        items += [(t, None) for t in list(leg.get_texts()) + [leg.get_title()]]
    items += [(t, None) for t in fig.texts]
    return [(t, ax) for t, ax in items if t.get_visible() and t.get_text().strip()]


def _overlap(a, b, tol: float = 0.5) -> bool:
    return a.x1 - b.x0 > tol and b.x1 - a.x0 > tol and a.y1 - b.y0 > tol and b.y1 - a.y0 > tol


def mpl_check_layout(fig, *, min_pt: float = MIN_PT, max_width_in: float | None = None) -> list[str]:
    """Return the layout problems of a matplotlib figure. An empty list means the figure may be saved.

    Reports text overlapping text, text outside the figure canvas (this catches the right-edge crop), text over
    another panel, a legend outside the canvas or over plotted points, type below min_pt and a figure wider than
    max_width_in (LaTeX would shrink it). Bars and images under a legend are checked by eye on the PNG.
    """
    import numpy as np
    from matplotlib.text import Text

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    canvas = fig.bbox
    tol = 0.5
    problems: list[str] = []
    texts = [(t, ax, Text.get_window_extent(t, r)) for t, ax in _collect_texts(fig)]
    for t, _, ext in texts:
        s = t.get_text().replace("\n", " ")
        if t.get_fontsize() < min_pt - 1e-6:
            problems.append(f"type below {min_pt} pt ({t.get_fontsize():.1f} pt): {s!r}")
        edges = [name for name, bad in (("left", ext.x0 < canvas.x0 - tol), ("right", ext.x1 > canvas.x1 + tol),
                                        ("bottom", ext.y0 < canvas.y0 - tol), ("top", ext.y1 > canvas.y1 + tol)) if bad]
        if edges:
            problems.append(f"text outside the canvas, cropped at the {' and '.join(edges)} edge: {s!r}")
    for i, (ta, axa, a) in enumerate(texts):
        for tb, axb, b in texts[i + 1:]:
            if _is_oblique(ta) and _is_oblique(tb):
                continue   # axis aligned boxes of two tilted labels always overlap, judge these by eye
            if _overlap(a, b, tol):
                problems.append(f"text/text overlap: {ta.get_text()!r} and {tb.get_text()!r}")
        for ax in fig.axes:
            if ax is axa:
                continue
            bb = ax.get_window_extent(r)
            if axa is not None and all(abs(u - v) < 1 for u, v in zip(axa.get_window_extent(r).extents, bb.extents)):
                continue   # a twin axes shares the box
            if _overlap(a, bb, 1.0):
                problems.append(f"text over another panel: {ta.get_text()!r}")
    legends = [(ax, ax.get_legend()) for ax in fig.axes if ax.get_legend() is not None]
    legends += [(None, leg) for leg in fig.legends]
    for ax, leg in legends:
        lb = leg.get_window_extent(r)
        if lb.x0 < canvas.x0 - tol or lb.x1 > canvas.x1 + tol or lb.y0 < canvas.y0 - tol or lb.y1 > canvas.y1 + tol:
            problems.append("legend outside the figure canvas")
        if ax is None:
            continue
        axbb = ax.get_window_extent(r)
        for ln in ax.lines:
            if not ln.get_visible() or ln.get_label().startswith("_nolegend_"):
                continue
            xy = np.asarray(ln.get_xydata(), dtype=float)
            xy = xy[np.isfinite(xy).all(axis=1)] if len(xy) else xy
            if not len(xy):
                continue
            px = ln.get_transform().transform(xy)
            if 1 < len(px) <= 500 and str(ln.get_linestyle()).lower() not in ("none", " ", ""):
                px = np.vstack([np.linspace(a, b, 24) for a, b in zip(px[:-1], px[1:])])   # sample the segments
            hit = [(x, y) for x, y in px if lb.x0 < x < lb.x1 and lb.y0 < y < lb.y1
                   and axbb.x0 <= x <= axbb.x1 and axbb.y0 <= y <= axbb.y1]
            if hit:
                problems.append(f"legend hides plotted points of {ln.get_label()!r}")
        for col in ax.collections:
            offs = getattr(col, "get_offsets", lambda: [])()
            if len(offs) == 0 or not col.get_visible():
                continue
            px = col.get_offset_transform().transform(np.asarray(offs, dtype=float))
            if any(lb.x0 < x < lb.x1 and lb.y0 < y < lb.y1 for x, y in px if np.isfinite(x) and np.isfinite(y)):
                problems.append(f"legend hides scatter points of {col.get_label()!r}")
    if max_width_in is not None and fig.get_figwidth() > max_width_in + 1e-6:
        problems.append(f"figure is {fig.get_figwidth():.2f} in wide, wider than the {max_width_in:.2f} in print "
                        "width, so LaTeX shrinks the type below its checked size")
    return problems


def check_capitalization(fig, protect: Iterable[str] = DEFAULT_PROTECT, title_after_colon: bool = True) -> list[str]:
    """Every label, legend entry, tick label and annotation starts with a capital letter. The second line of a
    wrapped label is exempt, panel letters such as (a) and math are skipped, the protect list keeps its spelling."""
    protect = tuple(protect)
    seen, problems = set(), []
    for t, _ in _collect_texts(fig):
        s = t.get_text()
        if s not in seen and label_needs_capital(s, protect, title_after_colon):
            seen.add(s)
            problems.append(f"label does not start with a capital letter: {s.splitlines()[0]!r} "
                            f"(use {capitalize_label(s, protect, title_after_colon).splitlines()[0]!r})")
    return problems


STATUS_WORDS = ("TODO", "FIXME", "TBD", "PLACEHOLDER", "pending", "draft")
_STATUS_RE = re.compile(r"\b(" + "|".join(STATUS_WORDS) + r")\b", re.IGNORECASE)


def status_word_problems(texts: Iterable[str], where: str = "figure") -> list[str]:
    """Texts that carry a status word (TODO, FIXME, TBD, PLACEHOLDER, pending, draft) as a whole word."""
    problems, seen = [], set()
    for s in texts:
        m = _STATUS_RE.search(s)
        if m and s not in seen:
            seen.add(s)
            problems.append(f"status word {m.group(1)!r} drawn in the {where}: {s.splitlines()[0]!r}")
    return problems


def check_status_words(fig) -> list[str]:
    """No status word is drawn inside a figure. A placeholder panel or a TODO title fails until it is removed."""
    return status_word_problems(t.get_text() for t, _ in _collect_texts(fig))


def _line_key(h):
    marker = str(h.get_marker())
    marker = "" if marker.strip().lower() in ("none", "") else marker   # case matters, D and d differ
    style = str(h.get_linestyle())
    return marker, "" if style.strip().lower() in ("none", "") else style


def check_identity(fig) -> list[str]:
    """Two labeled series in one legend must differ in marker or line style, never in color alone."""
    from matplotlib.lines import Line2D

    problems = []
    groups = []
    for ax in fig.axes:
        if ax.get_legend() is None:
            continue
        pairs = []
        for h, lab in zip(*ax.get_legend_handles_labels()):
            line = h if isinstance(h, Line2D) else (h.lines[0] if getattr(h, "lines", None) else None)
            if isinstance(line, Line2D):
                pairs.append((lab, line))
        groups.append(pairs)
    for leg in fig.legends:
        handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
        groups.append([(t.get_text(), h) for t, h in zip(leg.get_texts(), handles) if isinstance(h, Line2D)])
    for pairs in groups:
        first: dict[tuple, str] = {}
        for lab, line in pairs:
            key = _line_key(line)
            if key in first:
                problems.append(f"series {first[key]!r} and {lab!r} differ by color alone (same marker and line style)")
            else:
                first[key] = lab
    return problems


# ---------------------------------------------------------------------------------------------- fonts
def fonts_report(pdf: str | Path) -> dict:
    """Embedded fonts of a PDF. Uses pdffonts when present and scans the raw bytes for Type 3 otherwise.

    Returns method, fonts (a list of dicts with name, type, encoding, emb, sub, uni), type3 (count), unembedded
    (count, None when pdffonts is missing) and error (None, or why the file could not be read). A path that is
    not a file gives method missing with zero counts, and _font_problems() reports the error, so a typo in the
    path never passes the gate."""
    pdf = Path(pdf)
    if not pdf.is_file():
        return {"method": "missing", "fonts": [], "type3": 0, "unembedded": 0, "error": f"{pdf} is not a file"}
    exe = shutil.which("pdffonts")
    if exe is None:
        data = pdf.read_bytes()
        return {"method": "scan", "fonts": [], "type3": len(re.findall(rb"/Subtype\s*/Type3", data)),
                "unembedded": None, "error": None}
    res = subprocess.run([exe, str(pdf)], capture_output=True, text=True, check=False)
    error = None
    if res.returncode != 0:
        error = f"pdffonts failed on {pdf} (exit {res.returncode}): {res.stderr.strip() or 'no message'}"
    lines = res.stdout.splitlines()
    fonts = []
    if len(lines) >= 2:
        spans = [m.span() for m in re.finditer(r"-+", lines[1])]
        keys = ["name", "type", "encoding", "emb", "sub", "uni"]
        for ln in lines[2:]:
            cells = [ln[a:b].strip() for a, b in spans]
            if len(cells) >= len(keys) and cells[0]:
                fonts.append(dict(zip(keys, cells)))
    return {"method": "pdffonts", "fonts": fonts, "type3": sum(f["type"] == "Type 3" for f in fonts),
            "unembedded": sum(f["emb"] == "no" for f in fonts), "error": error}


def _font_problems(rep: dict, name: str = "pdf", require_fonts: bool = False) -> list[str]:
    """Problems of a fonts_report(). With require_fonts a report that lists no font is a problem too, because a
    figure PDF always embeds at least one font. The scan method lists none, so it is exempt from that rule."""
    out = []
    if rep.get("error"):
        out.append(f"{name} could not be checked: {rep['error']}")
    elif require_fonts and rep["method"] != "scan" and not rep["fonts"]:
        out.append(f"{name} lists no font at all, a figure PDF always embeds at least one")
    if rep["type3"]:
        out.append(f"{name} contains {rep['type3']} Type 3 font(s), set pdf.fonttype 42 through mpl_style()")
    if rep["unembedded"]:
        out.append(f"{name} has {rep['unembedded']} font(s) that are not embedded")
    return out


# ---------------------------------------------------------------------------------------------- saving
def save_plot(fig, stem: str, outdir: str | Path, dpi: int = 300, *, png_dpi: int = 160, data=None,
              print_width_in: float | None = None, min_pt: float = MIN_PT, protect: Iterable[str] = DEFAULT_PROTECT,
              check_caps: bool = True, check_ids: bool = True, allow_placeholder: bool = False, close: bool = True,
              verbose: bool = True) -> dict:
    """Check the figure, then write <outdir>/<stem>.pdf and .png (and .csv when data is given).

    Checks run first and the PDF is checked for Type 3 and unembedded fonts. On any problem nothing replaces the
    existing files. A preview <stem>.FAILED.png is written for inspection and FigureCheckError is raised.
    dpi is the resolution of rasterized layers inside the PDF, png_dpi the resolution of the preview.
    data is a list of dict rows or an object with to_csv (a pandas DataFrame) holding the plotted values.
    A status word drawn in the figure (TODO, TBD, PLACEHOLDER, pending, draft) is a problem unless a draft build
    passes allow_placeholder=True. Never pass bbox_inches=tight in a paper figure, because it changes the print width.
    """
    import matplotlib.pyplot as plt

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    pdf, png, csv_path = out / f"{stem}.pdf", out / f"{stem}.png", out / f"{stem}.csv"
    problems = mpl_check_layout(fig, min_pt=min_pt, max_width_in=print_width_in)
    if check_caps:
        problems += check_capitalization(fig, protect)
    if check_ids:
        problems += check_identity(fig)
    if not allow_placeholder:
        problems += check_status_words(fig)
    tmp = out / f".{stem}.tmp.pdf"
    meta = {"Creator": "", "Producer": "", "CreationDate": None}
    fig.savefig(tmp, dpi=dpi, metadata=meta)
    rep = fonts_report(tmp)
    problems += _font_problems(rep, f"{stem}.pdf")
    if verbose:
        print(f"{stem}: {len(problems)} problems, fonts {len(rep['fonts'])}, Type 3 {rep['type3']}")
        for p in problems:
            print("  PROBLEM:", p)
    if problems:
        fig.savefig(out / f"{stem}.FAILED.png", dpi=png_dpi, metadata={"Software": None})
        tmp.unlink(missing_ok=True)
        if close:
            plt.close(fig)
        raise FigureCheckError(problems)
    tmp.replace(pdf)
    fig.savefig(png, dpi=png_dpi, metadata={"Software": None})
    failed = out / f"{stem}.FAILED.png"
    failed.unlink(missing_ok=True)
    written = {"pdf": pdf, "png": png, "csv": None, "fonts": rep}
    if data is not None:
        if hasattr(data, "to_csv"):
            data.to_csv(csv_path, index=False)
        else:
            rows = list(data)
            with csv_path.open("w", newline="") as fh:
                names = list(dict.fromkeys(k for r in rows for k in r))   # union of keys, first seen order
                w = csv.DictWriter(fh, fieldnames=names, restval="")
                w.writeheader()
                w.writerows(rows)
        written["csv"] = csv_path
    if close:
        plt.close(fig)
    if verbose:
        for k in ("pdf", "png", "csv"):
            if written[k]:
                print(f"  wrote {written[k]} ({written[k].stat().st_size / 1024:.0f} kB)")
    return written


# ---------------------------------------------------------------------------------------------- SVG diagrams
def resolve_font(family: str) -> str:
    """Return the font file matplotlib finds for family. Raises when the family is missing, so a diagram never
    silently falls back to another typeface. Diagrams use the body typeface of the paper."""
    from matplotlib import font_manager as fm

    try:
        return fm.findfont(fm.FontProperties(family=family), fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError(f"font {family!r} not found, install it and refresh the font cache (fc-cache -f)") from exc


def ensure_fonts(family: str) -> None:
    """Check that matplotlib (text widths) and fontconfig (cairosvg rendering) both resolve the family."""
    resolve_font(family)
    if shutil.which("fc-match"):
        out = subprocess.run(["fc-match", family], capture_output=True, text=True, check=False).stdout
        if family.split()[0].lower() not in out.lower():
            raise RuntimeError(f"fontconfig does not resolve {family!r} ({out.strip()}), run fc-cache -f")


def text_metrics(s: str, size: float, family: str, weight: str = "normal", style: str = "normal"):
    """(left, top, right, bottom, advance) of the ink box relative to the baseline start, y down, in pt."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath, text_to_path

    prop = FontProperties(family=family, weight=weight, style=style, size=size)
    adv = text_to_path.get_text_width_height_descent(s, prop, False)[0]
    if not s.strip():
        return 0.0, 0.0, adv, 0.0, adv
    ext = TextPath((0, 0), s, size=size, prop=prop).get_extents()
    return ext.x0, -ext.y1, ext.x1, -ext.y0, adv


def text_width(s: str, size: float, family: str, weight: str = "normal", style: str = "normal") -> float:
    return text_metrics(s, size, family, weight, style)[4]


@dataclass
class Box:
    kind: str          # text, image, rect or plot
    x0: float
    y0: float
    x1: float
    y1: float
    name: str = ""
    parent: str | None = None   # name of the rect a text must stay inside
    soft: bool = False          # rect without an edge crossing rule, for example a background panel


@dataclass
class Seg:
    x0: float
    y0: float
    x1: float
    y1: float
    name: str = ""
    group: int = 0


def _inter(a: Box, b: Box, tol: float = 0.3) -> bool:
    return a.x0 < b.x1 - tol and b.x0 < a.x1 - tol and a.y0 < b.y1 - tol and b.y0 < a.y1 - tol


def _inside(a: Box, b: Box, margin: float = 0.8) -> bool:
    return a.x0 >= b.x0 + margin and a.x1 <= b.x1 - margin and a.y0 >= b.y0 + margin and a.y1 <= b.y1 - margin


def _seg_box(s: Seg, b: Box, pad: float = 0.6) -> bool:
    """Does the segment cross the box expanded by pad? Liang-Barsky clipping."""
    x0, y0, x1, y1 = b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad
    dx, dy = s.x1 - s.x0, s.y1 - s.y0
    u0, u1 = 0.0, 1.0
    for p, q in zip((-dx, dx, -dy, dy), (s.x0 - x0, x1 - s.x0, s.y0 - y0, y1 - s.y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                u0 = max(u0, t)
            else:
                u1 = min(u1, t)
    return u0 <= u1


def _seg_seg(a: Seg, b: Seg, tol: float = 0.5) -> bool:
    """Proper crossing of two segments. Shared end points and touching ends are allowed."""
    def orient(ax, ay, bx, by, cx, cy):
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    d1, d2 = orient(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0), orient(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1)
    d3, d4 = orient(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0), orient(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1)
    eps = tol * max(1.0, math.hypot(a.x1 - a.x0, a.y1 - a.y0), math.hypot(b.x1 - b.x0, b.y1 - b.y0))
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps))


def check_boxes(boxes: Sequence[Box], segs: Sequence[Seg], width: float, height: float, margin: float = 2.0) -> list[str]:
    """Overlap rules for a hand laid diagram. Every element stays margin pt inside the canvas, no text over text,
    image or plot, no image over image, text inside its parent box and clear of every other box edge, no arrow
    through text or image, no two arrows of different groups crossing."""
    problems: list[str] = []
    texts = [b for b in boxes if b.kind == "text"]
    images = [b for b in boxes if b.kind in ("image", "plot")]
    rects = [b for b in boxes if b.kind == "rect" and not b.soft]
    canvas = Box("canvas", 0, 0, width, height)
    for b in boxes:
        if not _inside(b, canvas, margin):
            problems.append(f"{b.kind} off canvas or within {margin} pt of its edge: {b.name!r}")
    for s in segs:
        for x, y in ((s.x0, s.y0), (s.x1, s.y1)):
            if not (margin <= x <= width - margin and margin <= y <= height - margin):
                problems.append(f"arrow off canvas: {s.name!r} at ({x:.1f},{y:.1f})")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if _inter(a, b):
                problems.append(f"text/text overlap: {a.name!r} and {b.name!r}")
    for t in texts:
        for im in images:
            if _inter(t, im):
                problems.append(f"text over image or plot: {t.name!r} on {im.name!r}")
    for i, a in enumerate(images):
        for b in images[i + 1:]:
            if _inter(a, b):
                problems.append(f"image/image overlap: {a.name!r} and {b.name!r}")
    for t in texts:
        for r in rects:
            if r.name and t.parent == r.name:
                if not _inside(t, r):
                    problems.append(f"text not inside its box: {t.name!r} in {r.name!r}")
            elif not (_inside(t, r) or not _inter(t, r)):
                problems.append(f"text crosses box edge: {t.name!r} and {r.name!r}")
    for s in segs:
        problems += [f"arrow crosses text: {s.name!r} through {t.name!r}" for t in texts if _seg_box(s, t)]
        problems += [f"arrow crosses image or plot: {s.name!r} through {im.name!r}" for im in images
                     if _seg_box(s, im, pad=-0.2)]
    for i, a in enumerate(segs):
        for b in segs[i + 1:]:
            if a.group != b.group and _seg_seg(a, b):
                problems.append(f"arrows cross: {a.name!r} and {b.name!r}")
    return problems


ISO_COS, ISO_SIN = math.cos(math.radians(30)), math.sin(math.radians(30))


def iso_rhombus(cx: float, cy: float, size: float) -> list[tuple[float, float]]:
    """Corners (top, right, bottom, left) of a square laid flat in isometric projection, top corner at (cx, cy)."""
    a, b = ISO_COS * size, ISO_SIN * size
    return [(cx, cy), (cx + a, cy + b), (cx, cy + size), (cx - a, cy + b)]


def png_bytes(arr) -> bytes:
    """uint8 H x W x 3 (or float in 0 to 1) array to PNG bytes, for thumbnails inside a diagram."""
    import numpy as np
    from PIL import Image

    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def png_size(png: bytes) -> tuple[int, int]:
    """(width, height) in pixels from the IHDR chunk of a PNG byte string."""
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError("not a PNG byte string")
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


def thumbnail_pixels(print_pt: float, dpi: int = 300) -> int:
    """Pixel count that prints print_pt points at dpi, the size a thumbnail inside a diagram must have."""
    return max(1, int(round(print_pt / 72.0 * dpi)))


def downsample(arr, print_pt: float | None = None, dpi: int = 300, *, size: int | None = None):
    """Area average of an H x W x 3 array to the square pixel size that prints print_pt points at dpi, which
    keeps a thumbnail small in the PDF and still at the 300 dpi of the raster rule. The old integer form
    downsample(arr, size=16) is kept as a fallback for a caller that computes the pixel size itself."""
    import numpy as np
    from PIL import Image

    if size is None:
        if print_pt is None:
            raise ValueError("pass the printed size in pt (print_pt) or a pixel size (size=)")
        size = thumbnail_pixels(print_pt, dpi)
    im = Image.fromarray(arr if arr.dtype == np.uint8 else (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(im.resize((int(size), int(size)), getattr(Image, "Resampling", Image).BOX))


class SvgCanvas:
    """A small SVG writer in pt units. Every element is recorded so check_layout() can find overlaps.

    Use the page width of the venue for a full width figure and the column width for a column figure, so one
    SVG unit is one printed point and the type sizes are true at print size."""

    def __init__(self, width: float, height: float, font: str = "DejaVu Sans", min_pt: float = MIN_PT,
                 check_font: bool = True, dpi: int = 300):
        self.w, self.h, self.font, self.min_pt, self.dpi = width, height, font, min_pt, dpi
        self.parts: list[str] = [f'<rect x="0" y="0" width="{width}" height="{height}" fill="{WHITE}"/>']
        self.boxes: list[Box] = []
        self.segs: list[Seg] = []
        self.defs: list[str] = []
        self.problems: list[str] = []   # content problems found while drawing, reported by check_layout()
        self._group = 0
        if check_font:
            ensure_fonts(font)   # a missing family raises here, so cairosvg never substitutes a face

    def text(self, x: float, y: float, s: str, *, size: float = 7, anchor: str = "start", color: str = INK,
             weight: str = "normal", style: str = "normal", parent: str | None = None, name: str = "",
             rotate: float = 0.0) -> Box:
        if size < self.min_pt - 1e-6:
            raise ValueError(f"text {s!r} at {size} pt is below the {self.min_pt} pt minimum")
        l, t, r, b, adv = text_metrics(s, size, self.font, weight, style)
        shift = {"start": 0.0, "middle": -adv / 2, "end": -adv}[anchor]
        esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        attrs = (f'x="{x:.2f}" y="{y:.2f}" font-family="{self.font}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}"')
        attrs += f' font-weight="{weight}"' if weight != "normal" else ""
        attrs += f' font-style="{style}"' if style != "normal" else ""
        if rotate:
            attrs += f' transform="rotate({rotate} {x:.2f} {y:.2f})"'
        self.parts.append(f"<text {attrs}>{esc}</text>")
        self.problems += status_word_problems([s], "diagram")
        if rotate:
            a = math.radians(rotate)
            ca, sa = math.cos(a), math.sin(a)
            pts = [(dx, dy) for dx in (shift + l, shift + r) for dy in (t, b)]
            rx = [x + dx * ca - dy * sa for dx, dy in pts]
            ry = [y + dx * sa + dy * ca for dx, dy in pts]
            box = Box("text", min(rx), min(ry), max(rx), max(ry), name or s, parent)
        else:
            box = Box("text", x + shift + l, y + t, x + shift + r, y + b, name or s, parent)
        self.boxes.append(box)
        return box

    def lines(self, x: float, y: float, rows: Sequence[str], *, size: float = 7, leading: float | None = None, **kw):
        """Several lines starting at baseline y. Wrapped labels are separate rows."""
        leading = leading or size * 1.18
        return [self.text(x, y + i * leading, s, size=size, **kw) for i, s in enumerate(rows)]

    def rect(self, x: float, y: float, w: float, h: float, *, fill: str = "none", stroke: str = INK, sw: float = 0.7,
             rx: float = 0.0, dash: str | None = None, name: str = "", soft: bool = False,
             parent: str | None = None, opacity: float | None = None, style: str | None = None) -> Box:
        """A rectangle. style picks one entry of the marks grammar and sets fill, opacity, dash and stroke width
        from the module constants: kept (solid, KEPT_ALPHA fill of stroke), withheld (WITHHELD_DASH, WITHHELD_ALPHA
        fill of stroke), hatched (gray 45 degree hatch) or async (ASYNC_DASH, no fill)."""
        if style is not None:
            if style == "kept":
                fill, opacity, dash, sw = stroke, KEPT_ALPHA, None, LINE_WIDTHS["outline"]
            elif style == "withheld":
                fill, opacity, dash, sw = stroke, WITHHELD_ALPHA, " ".join(str(v) for v in WITHHELD_DASH), LINE_WIDTHS["outline"]
            elif style == "hatched":
                return self.hatch_rect(x, y, w, h, name=name)
            elif style == "async":
                fill, opacity, dash, sw = "none", None, ASYNC_DASH, LINE_WIDTHS["outline"]
            else:
                raise ValueError(f"unknown rect style {style!r}, use kept, withheld, hatched or async")
        a = f'x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
        a += f' rx="{rx}"' if rx else ""
        a += f' stroke-dasharray="{dash}"' if dash else ""
        a += f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.parts.append(f"<rect {a}/>")
        box = Box("rect", x, y, x + w, y + h, name, parent, soft)
        self.boxes.append(box)
        return box

    def hatch_rect(self, x: float, y: float, w: float, h: float, *, name: str = "") -> Box:
        """Hatched gray, 45 degrees, 5 pt pitch. Means withheld, side table or placeholder content."""
        if not any("hatch45" in d for d in self.defs):
            self.defs.append('<pattern id="hatch45" width="5" height="5" patternUnits="userSpaceOnUse" '
                             f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke="{EDGE}" '
                             'stroke-width="0.8"/></pattern>')
        return self.rect(x, y, w, h, fill="url(#hatch45)", stroke=EDGE, sw=0.6, name=name)

    def circle(self, cx: float, cy: float, r: float, *, fill: str = INK, stroke: str = "none", sw: float = 0.6) -> None:
        self.parts.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="{sw}"/>')

    def path(self, d: str, *, fill: str = "none", stroke: str = INK, sw: float = 0.7, dash: str | None = None,
             opacity: float | None = None) -> None:
        a = f'd="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"'
        a += f' stroke-dasharray="{dash}"' if dash else ""
        a += f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.parts.append(f"<path {a}/>")

    def polygon(self, pts: Sequence[tuple[float, float]], **kw) -> None:
        self.path("M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in pts) + " Z", **kw)

    def arrow(self, x0: float, y0: float, x1: float, y1: float, **kw) -> None:
        self.polyline([(x0, y0), (x1, y1)], **kw)

    def polyline(self, pts: Sequence[tuple[float, float]], *, stroke: str = LINE, sw: float = 1.0,
                 dash: str | None = None, head: bool = True, head_len: float = 3.2, name: str = "") -> None:
        """Thin gray connector (1 pt) with a closed arrowhead at the last point. Dashed means asynchronous."""
        self._group += 1
        self.path("M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in pts), stroke=stroke, sw=sw, dash=dash)
        if head:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            ang = math.atan2(y1 - y0, x1 - x0)
            hw = head_len * 0.42
            bx, by = x1 - head_len * math.cos(ang), y1 - head_len * math.sin(ang)
            self.polygon([(x1, y1), (bx + hw * math.sin(ang), by - hw * math.cos(ang)),
                          (bx - hw * math.sin(ang), by + hw * math.cos(ang))], fill=stroke, stroke=stroke, sw=0.3)
        for (ax, ay), (bx2, by2) in zip(pts[:-1], pts[1:]):
            self.segs.append(Seg(ax, ay, bx2, by2, name, self._group))

    def _check_png(self, png: bytes, w: float, h: float, name: str, stretch: bool) -> None:
        """Never stretch a real view and never print it below self.dpi. A wrong aspect raises at once, because
        the drawing is wrong by construction. Low resolution is a layout problem that finish() refuses."""
        pw, ph = png_size(png)
        if not stretch and abs((w / h) / (pw / ph) - 1) > 0.02:
            raise ValueError(f"image {name!r}: box {w:g} by {h:g} pt stretches a {pw} by {ph} px image, give the box "
                             "the aspect of the image or pass stretch=True on purpose")
        density = min(pw / (w / 72.0), ph / (h / 72.0))
        if density < self.dpi - 1e-6:
            need = thumbnail_pixels(max(w, h), self.dpi)
            self.problems.append(f"image {name!r} prints at {density:.0f} dpi, below {self.dpi} dpi: {pw} by {ph} px "
                                 f"in a {w:g} by {h:g} pt box, downsample to about {need} px instead")

    def image(self, x: float, y: float, w: float, h: float, png: bytes, *, name: str = "",
              stroke: str | None = EDGE, stretch: bool = False) -> Box:
        """A real intermediate view in a box of w by h pt. The box must have the aspect of the image."""
        self._check_png(png, w, h, name, stretch)
        b64 = base64.b64encode(png).decode("ascii")
        self.parts.append(f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" preserveAspectRatio="none" '
                          f'xlink:href="data:image/png;base64,{b64}"/>')
        if stroke:
            self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="none" '
                              f'stroke="{stroke}" stroke-width="0.4"/>')
        box = Box("image", x, y, x + w, y + h, name)
        self.boxes.append(box)
        return box

    def image_iso(self, cx: float, cy: float, size: float, png: bytes, *, stroke: str = EDGE, sw: float = 0.6,
                  name: str = "", register: bool = True) -> Box:
        """A square thumbnail laid flat in isometric projection, top corner at (cx, cy). The box is the bounding
        box of the rhombus. Pass register=False for the layers of a stack and register their union instead.
        The PNG must be square, because the projected square would stretch any other image."""
        a, b = ISO_COS, ISO_SIN
        self._check_png(png, size, size, name, stretch=False)
        b64 = base64.b64encode(png).decode("ascii")
        self.parts.append(f'<image x="0" y="0" width="{size:.2f}" height="{size:.2f}" preserveAspectRatio="none" '
                          f'transform="matrix({a:.5f} {b:.5f} {-a:.5f} {b:.5f} {cx:.2f} {cy:.2f})" '
                          f'xlink:href="data:image/png;base64,{b64}"/>')
        self.polygon(iso_rhombus(cx, cy, size), stroke=stroke, sw=sw)
        box = Box("image", cx - a * size, cy, cx + a * size, cy + size, name)
        if register:
            self.boxes.append(box)
        return box

    def box25d(self, x: float, y: float, w: float, h: float, depth: float, *, color: str, name: str) -> Box:
        """A 2.5D block. The front face is a registered rect so inner text is checked, the top and right faces
        recede by depth at the isometric angle, and the front edge is 1.6 times thicker than the others."""
        self.polygon([(x, y), (x + depth, y - depth), (x + w + depth, y - depth), (x + w, y)], fill=color,
                     stroke=color, sw=0.5, opacity=0.18)
        self.polygon([(x + w, y), (x + w + depth, y - depth), (x + w + depth, y + h - depth), (x + w, y + h)],
                     fill=color, stroke=color, sw=0.5, opacity=0.30)
        self.boxes.append(Box("rect", x, y - depth, x + w + depth, y + h, f"{name} extent", soft=True))
        return self.rect(x, y, w, h, fill=tint(color), stroke=color, sw=0.8, name=name)  # 0.8 = 1.6 x the 0.5 pt edges

    def mark_plot(self, x0: float, y0: float, x1: float, y1: float, name: str = "plot") -> Box:
        """Register the data area of a hand drawn plot so no text may wander into it."""
        box = Box("plot", x0, y0, x1, y1, name)
        self.boxes.append(box)
        return box

    def swatch_legend(self, x: float, y: float, items: Sequence[tuple[str, str]], *, size: float = 6, gap: float = 9,
                      sw: float = 7, extra: Sequence[str] = ()) -> float:
        """Swatch row inside the figure, a filled square and a label per item, then plain text items. Returns end x."""
        cx = x
        for col, label in items:
            self.rect(cx, y - size * 0.72, sw, size * 0.72, fill=col, stroke="none", name=f"swatch {label}", soft=True)
            cx = self.text(cx + sw + 2.5, y, label, size=size).x1 + gap
        for s in extra:
            cx = self.text(cx, y, s, size=size).x1 + gap
        return cx

    def tostring(self) -> str:
        defs = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{self.w}pt" height="{self.h}pt" viewBox="0 0 {self.w} {self.h}">{defs}'
                + "".join(self.parts) + "</svg>")

    def check_layout(self, allow_placeholder: bool = False) -> list[str]:
        """Layout problems plus the content problems recorded while drawing (low resolution images, status words).
        allow_placeholder drops the status word problems for a draft build."""
        extra = [p for p in self.problems if not (allow_placeholder and "status word" in p)]
        return check_boxes(self.boxes, self.segs, self.w, self.h) + extra

    def write(self, stem: str | Path, png_dpi: int = 160) -> list[Path]:
        """Write SVG always, PDF and PNG through cairosvg when it is installed."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        svg = self.tostring().encode("utf-8")
        out = [stem.with_suffix(".svg")]
        out[0].write_bytes(svg)
        try:
            import cairosvg
        except ImportError as exc:
            raise RuntimeError("cairosvg is not installed (pip install cairosvg), only the SVG was written") from exc
        cairosvg.svg2pdf(bytestring=svg, write_to=str(stem.with_suffix(".pdf")))
        cairosvg.svg2png(bytestring=svg, write_to=str(stem.with_suffix(".png")), dpi=png_dpi, scale=png_dpi / 72.0,
                         background_color=WHITE)
        return out + [stem.with_suffix(".pdf"), stem.with_suffix(".png")]


def finish(canvas: SvgCanvas, stem: str | Path, png_dpi: int = 160, verbose: bool = True,
           allow_placeholder: bool = False) -> list[Path]:
    """Check the layout, the font and the status words, write SVG, PDF and PNG, check the fonts of the PDF and
    raise FigureCheckError on any problem. allow_placeholder lets a draft build keep a status word."""
    problems = canvas.check_layout(allow_placeholder=allow_placeholder)
    if verbose:
        print(f"check_layout(): {len(problems)} problems")
    if problems:
        raise FigureCheckError(problems)
    resolve_font(canvas.font)   # checked again right before writing, the font cache may have changed
    files = canvas.write(stem, png_dpi)
    rep = fonts_report(Path(stem).with_suffix(".pdf"))
    problems = _font_problems(rep, Path(stem).name + ".pdf", require_fonts=True)
    if verbose:
        print(f"  fonts {len(rep['fonts'])}, Type 3 {rep['type3']}")
    if problems:
        raise FigureCheckError(problems)
    return files


# ---------------------------------------------------------------------------------------------- selftest
def _selftest() -> int:
    import numpy as np

    n_ok = 0

    def ok(cond: bool, msg: str) -> None:
        nonlocal n_ok
        if not cond:
            raise AssertionError(msg)
        n_ok += 1

    def expect_problem(problems: list[str], needle: str, msg: str) -> None:
        ok(any(needle in p for p in problems), f"{msg}: expected a problem containing {needle!r}, got {problems}")

    mpl_style()
    import matplotlib.pyplot as plt

    # palette and labels
    ok(len(set(OKABE_ITO.values())) == len(OKABE_ITO) == 9, "palette has nine distinct colors")
    ok(all(re.fullmatch(r"#[0-9A-F]{6}", v) for v in OKABE_ITO.values()), "palette values are hex")
    ok(capitalize_label("test mIoU (points)") == "Test mIoU (points)", "plain label")
    ok(capitalize_label("miou") == "mIoU", "protect list keeps mIoU")
    ok(capitalize_label("omission: missed object") == "Omission: Missed Object", "title case after colon")
    ok(capitalize_label("time: 5 s") == "Time: 5 s", "units after a colon stay")
    ok(capitalize_label("retention\nper seed") == "Retention\nper seed", "second line exempt")
    ok(capitalize_label("px per meter") == "px per meter", "protected first token")
    ok(label_needs_capital("clean") and not label_needs_capital("Clean") and not label_needs_capital("(a)"), "needs capital")
    for s in ("dB gain", "nuScenes split", "iNaturalist accuracy", "arXiv count", "eV per atom", "u-blox fix",
              "mAP@50", "mIoU-based", "px/m", "dB gain: mAP@50"):
        ok(capitalize_label(s) == s and not label_needs_capital(s), f"protected or inner capital token unchanged: {s}")
    ok(capitalize_label("paired drop") == "Paired drop", "plain words still capitalized")
    ok(capitalize_label("map@50") == "mAP@50" and capitalize_label("MIOU-based") == "mIoU-based", "canon case restored")

    # marks grammar and generated numbers
    ok(kept_style(OKABE_ITO["blue"])["facecolor"][3] == KEPT_ALPHA and
       withheld_style(OKABE_ITO["blue"])["linestyle"] == (0, WITHHELD_DASH), "kept and withheld styles use the constants")
    ok(LINE_WIDTHS["halo"] > LINE_WIDTHS["trajectory"] and ASYNC_DASH == "4 3", "line widths and dashes")
    with tempfile.TemporaryDirectory() as td:
        mac = Path(td) / "macros.tex"
        mac.write_text("% generated\n\\newcommand{\\NSeeds}{5}\n\\newcommand{\\MeanIoU}{\\dryvalue{61.2}}\n"
                       "\\providecommand{\\NClips}{1\\,232\\xspace}\n")
        m = read_macros(mac)
        ok(m == {"NSeeds": "5", "MeanIoU": "61.2", "NClips": "1\\,232"}, f"read_macros parses and strips dryvalue, got {m}")
        (Path(td) / "summary.json").write_text('{"n_seeds": 5}')
        ok(read_summary(Path(td) / "summary.json")["n_seeds"] == 5, "read_summary loads the JSON")
        # a missing PDF is an error and --fonts exits 1 for it
        rep = fonts_report(Path(td) / "does_not_exist.pdf")
        ok(rep["method"] == "missing" and rep["error"] and rep["fonts"] == [], "missing pdf gives an error report")
        ok(any("could not be checked" in p for p in _font_problems(rep)), "missing pdf is a font problem")
        import contextlib

        with contextlib.redirect_stdout(io.StringIO()):
            code = _main(["--fonts", str(Path(td) / "does_not_exist.pdf")])
        ok(code == 1, "--fonts exits 1 on a missing path")
        ok(any("no font" in p for p in _font_problems({"method": "pdffonts", "fonts": [], "type3": 0, "unembedded": 0,
                                                       "error": None}, require_fonts=True)), "zero fonts is a problem")
    ok(status_word_problems(["Pending result", "Drafting board", "Clean"]) and
       len(status_word_problems(["Pending result", "Drafting board", "Clean"])) == 1, "status words as whole words")

    # registry
    with tempfile.TemporaryDirectory() as td:
        reg_path = Path(td) / "models.json"
        a = color_marker_registry(["model_a", "model_b"], reg_path)
        b = color_marker_registry(["model_c", "model_b"], reg_path)
        ok(a["model_b"] == b["model_b"], "a name keeps its color and marker in later figures")
        ok(b["model_c"].slot == 2 and len({s.slot for s in {**a, **b}.values()}) == 3, "new name takes the next slot")
        ok(len({(s.color, s.marker) for s in color_marker_registry([f"m{i}" for i in range(9)]).values()}) == 9, "nine slots")
        try:
            color_marker_registry([f"m{i}" for i in range(10)])
            ok(False, "ten models should raise")
        except ValueError:
            ok(True, "tenth model raises")
        ok(len(set(class_colors(["road", "car", "tree"]).values())) == 3, "class colors differ")

        # a clean synthetic figure passes every check and writes PDF and PNG
        reg = color_marker_registry(["Model A", "Model B"])
        fig, axes = new_figure("page", 2.5, 1, 2, sharey=True)
        x = np.arange(5)
        rows = []
        for ax, ttl in zip(axes, ("Dataset one", "Dataset two")):
            for name, st in reg.items():
                y = 50 + 6 * x * (1 if name == "Model A" else 0.6) + (3 if ttl.endswith("two") else 0)
                ax.plot(x, y, label=name, **st.kwargs())
                rows += [{"panel": ttl, "model": name, "x": int(a_), "y": float(b_)} for a_, b_ in zip(x, y)]
            ax.set_title(ttl)
            ax.set_xlabel("Error level")
        axes[0].set_ylabel("Test mIoU (points)")
        axes[0].legend(loc="upper left")
        panel_letters(axes)
        written = save_plot(fig, "synthetic", td, data=rows, print_width_in=PAGE_IN, verbose=False)
        ok(written["pdf"].is_file() and written["png"].is_file() and written["csv"].is_file(), "files written")
        ok(written["fonts"]["type3"] == 0 and written["fonts"]["unembedded"] in (0, None), "no Type 3, all embedded")
        ok(shutil.which("pdffonts") is None or len(written["fonts"]["fonts"]) > 0, "pdffonts parsed")

        # a multi panel grid with a shared legend below all panels also passes
        from matplotlib.lines import Line2D

        reg3 = color_marker_registry(["Model A", "Model B", "Model C"])
        fig, axes = new_figure("page", 3.0, 2, 3, sharey="row")
        for ax in axes.ravel():
            for name, st in reg3.items():
                ax.plot(x, 50 + 5 * x * (1 + st.slot), **st.kwargs())
            ax.set_xlabel("Error level")
        axes[0][0].set_ylabel("Test mIoU (points)")
        axes[1][0].set_ylabel("Paired drop (points)")
        panel_letters(axes)
        handles = [Line2D([], [], label=n, **st.kwargs()) for n, st in reg3.items()]
        legend_below(fig, handles)
        ok(mpl_check_layout(fig, max_width_in=PAGE_IN) == [], f"grid with legend_below, got {mpl_check_layout(fig)}")
        ok(check_identity(fig) == [] and check_capitalization(fig) == [], "grid identity and capitalization")
        save_plot(fig, "grid", td, verbose=False)
        ok((Path(td) / "grid.pdf").is_file(), "grid saved")

        # negative tests: each rule must fail loudly
        def fresh(w=3.25, h=2.2):
            f, a = plt.subplots(figsize=(w, h), layout="constrained")
            a.plot([0, 1], [0, 1], label="Series", marker="o")
            return f, a

        f, a = fresh()
        a.set_xlabel("Error level")
        a.annotate("Overlapping text", (0.5, 0.5), xycoords="axes fraction")
        a.annotate("Overlapping text two", (0.51, 0.505), xycoords="axes fraction")
        expect_problem(mpl_check_layout(f), "text/text overlap", "overlap")
        plt.close(f)

        f, a = fresh()
        f.text(0.97, 0.5, "Runs off the right edge", fontsize=7)
        expect_problem(mpl_check_layout(f), "right edge", "right edge crop")
        plt.close(f)

        f, a = fresh()
        a.set_xlabel("Tiny type", fontsize=4)
        expect_problem(mpl_check_layout(f), "type below", "type size")
        plt.close(f)

        f, a = fresh(w=7.5, h=2)
        expect_problem(mpl_check_layout(f, max_width_in=PAGE_IN), "wider than", "print width")
        plt.close(f)

        f, a = fresh()
        a.legend(loc="center")
        expect_problem(mpl_check_layout(f), "legend hides", "legend over data")
        plt.close(f)

        f, a = fresh()
        a.set_xlabel("lowercase label")
        expect_problem(check_capitalization(f), "capital", "capitalization")
        plt.close(f)

        f, a = fresh()
        a.plot([0, 1], [1, 0], label="Other series", marker="o")
        a.legend()
        expect_problem(check_identity(f), "color alone", "identity")
        plt.close(f)

        f, a = fresh()
        a.set_xlabel("Error level")
        try:
            f.text(0.97, 0.5, "Runs off the right edge", fontsize=7)
            save_plot(f, "bad", td, verbose=False)
            ok(False, "save_plot must raise")
        except FigureCheckError as exc:
            ok(any("right edge" in p for p in exc.problems) and (Path(td) / "bad.FAILED.png").is_file()
               and not (Path(td) / "bad.pdf").exists(), "save_plot raises, writes only a FAILED preview")

        # Type 3 detection
        plt.rcParams["pdf.fonttype"] = 3
        f, a = fresh()
        a.set_xlabel("Error level")
        f.savefig(Path(td) / "t3.pdf")
        plt.close(f)
        plt.rcParams["pdf.fonttype"] = 42
        rep = fonts_report(Path(td) / "t3.pdf")
        ok(rep["type3"] >= 1, f"Type 3 PDF must be detected, got {rep}")
        ok(len(_font_problems(rep)) >= 1, "Type 3 yields a problem")

        # placeholder and anonymize
        f, a = plt.subplots(figsize=(2, 1.5), layout="constrained")
        placeholder(a)
        ok(mpl_check_layout(f) == [], "placeholder has no layout problems")
        expect_problem(check_status_words(f), "PLACEHOLDER", "placeholder panel is a status word")
        plt.close(f)

        # status words: a TODO title fails save_plot, a draft build may allow it
        f, a = fresh()
        a.set_xlabel("Error level")
        a.set_title("TODO final numbers")
        try:
            save_plot(f, "todo", td, verbose=False, close=False)
            ok(False, "a TODO title must raise")
        except FigureCheckError as exc:
            ok(any("status word" in p for p in exc.problems), "TODO title is refused")
        save_plot(f, "todo_draft", td, verbose=False, allow_placeholder=True)
        ok((Path(td) / "todo_draft.pdf").is_file(), "allow_placeholder lets a draft build through")

        # the marks grammar draws without a layout problem
        from matplotlib.patches import Rectangle

        f, a = plt.subplots(figsize=(2.4, 1.8), layout="constrained")
        a.add_patch(Rectangle((0.1, 0.1), 0.3, 0.3, **kept_style(OKABE_ITO["blue"])))
        a.add_patch(Rectangle((0.5, 0.5), 0.3, 0.3, **withheld_style(OKABE_ITO["vermilion"])))
        trajectory(a, [0.1, 0.5, 0.9], [0.9, 0.6, 0.8], ROLE_HUES["teal"], start_label=1)
        a.set_xlabel("East (m)")
        ok(mpl_check_layout(f) == [], f"marks grammar demo, got {mpl_check_layout(f)}")
        plt.close(f)
        img = np.random.default_rng(0).integers(0, 255, (48, 48, 3), dtype=np.uint8)
        out = anonymize_regions(img, [(8, 8, 32, 32)], block=8)
        ok((out[:8] == img[:8]).all() and not (out[8:32, 8:32] == img[8:32, 8:32]).all(), "pixelates only the box")

        # SVG canvas: clean layout, then deliberate defects
        c = SvgCanvas(200, 100, min_pt=MIN_PT)
        c.rect(10, 10, 80, 40, stroke=ROLE_HUES["teal"], name="stage")
        c.text(50, 28, "Stage one", size=7, anchor="middle", parent="stage")
        c.arrow(90, 30, 120, 30, name="Data")
        c.rect(120, 10, 70, 40, stroke=ROLE_HUES["wine"], name="stage2")
        c.text(155, 28, "Stage two", size=7, anchor="middle", parent="stage2")
        c.hatch_rect(10, 60, 40, 20, name="withheld")
        c.swatch_legend(60, 90, [(ROLE_HUES["teal"], "First space"), (ROLE_HUES["wine"], "Second space")], size=6)
        ok(c.check_layout() == [], f"clean diagram, got {c.check_layout()}")
        c2 = SvgCanvas(120, 60)
        c2.text(10, 20, "Overlapping words", size=7)
        c2.text(14, 22, "Overlapping words", size=7)
        c2.text(100, 30, "Cropped at the right edge", size=7)
        expect_problem(c2.check_layout(), "text/text overlap", "svg overlap")
        expect_problem(c2.check_layout(), "off canvas", "svg canvas edge")
        try:
            c2.text(5, 50, "Too small", size=4)
            ok(False, "small svg text must raise")
        except ValueError:
            ok(True, "svg minimum size")
        c3 = SvgCanvas(120, 60)
        c3.rect(10, 10, 40, 30, name="box")
        c3.text(40, 25, "Crosses the box edge", size=7)
        expect_problem(c3.check_layout(), "crosses box edge", "svg box edge")
        c4 = SvgCanvas(180, 120)
        view = np.random.default_rng(1).random((256, 256, 3))
        thumb = png_bytes(downsample(view, 30))   # 30 pt at 300 dpi is 125 px
        ok(png_size(thumb) == (125, 125), f"downsample sizes the thumbnail for print, got {png_size(thumb)}")
        ok(downsample(view, size=16).shape == (16, 16, 3), "old integer form still works")
        for i in range(3):
            c4.image_iso(90, 14 + 22 * i, 30, thumb, register=False)
        c4.boxes.append(Box("image", 90 - ISO_COS * 30, 14, 90 + ISO_COS * 30, 14 + 44 + 30, "stack"))
        c4.box25d(130, 40, 40, 50, 6, color=ROLE_HUES["slate"], name="block")
        c4.text(150, 60, "Block", size=6.5, anchor="middle", parent="block")
        c4.rect(10, 10, 30, 20, stroke=ROLE_HUES["teal"], style="kept", name="kept")
        c4.rect(10, 40, 30, 20, stroke=ROLE_HUES["teal"], style="withheld", name="withheld")
        c4.rect(10, 70, 30, 20, stroke=INK_MUTED, style="async", name="async")
        ok(c4.check_layout() == [], f"isometric stack layout, got {c4.check_layout()}")
        svg4 = c4.tostring()
        ok(f'fill-opacity="{KEPT_ALPHA}"' in svg4 and 'stroke-dasharray="2.4 1.2"' in svg4
           and f'stroke-dasharray="{ASYNC_DASH}"' in svg4, "rect styles come from the constants")

        # thumbnails: a stretched box raises, a low resolution one is a layout problem, a font that is missing raises
        c5 = SvgCanvas(120, 80)
        try:
            c5.image(10, 10, 48, 40, thumb, name="stretched")
            ok(False, "a 48 by 40 box must not take a square image")
        except ValueError as exc:
            ok("stretches" in str(exc), "stretched image raises")
        c5.image(10, 10, 48, 40, thumb, name="on purpose", stretch=True)
        c5.image(70, 10, 40, 40, png_bytes(downsample(view, size=16)), name="coarse")
        expect_problem(c5.check_layout(), "below 300 dpi", "low resolution thumbnail")
        c6 = SvgCanvas(120, 60)
        c6.text(10, 20, "TODO replace", size=7)
        expect_problem(c6.check_layout(), "status word", "status word in a diagram")
        ok(c6.check_layout(allow_placeholder=True) == [], "draft build allows the status word")
        try:
            SvgCanvas(100, 40, font="No Such Family Zq")
            ok(False, "a missing font family must raise")
        except RuntimeError:
            ok(True, "missing font raises on construction")
        ok(SvgCanvas(100, 40, font="No Such Family Zq", check_font=False).font.startswith("No Such"), "check_font=False")
        svg_path = Path(td) / "diagram.svg"
        svg_path.write_text(c.tostring())
        ok(svg_path.read_text().startswith("<svg"), "svg text written")
        try:
            import cairosvg  # noqa: F401
            files = finish(c, Path(td) / "diagram", verbose=False)
            ok(all(p.is_file() for p in files), "cairosvg wrote svg, pdf and png")
        except ImportError:
            print("  note: cairosvg not installed, the SVG to PDF step was skipped")
    print(f"paperfig selftest passed ({n_ok} checks)")
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Figure helpers of the nekopaper skill.")
    ap.add_argument("--selftest", action="store_true", help="build synthetic figures and assert that every check works")
    ap.add_argument("--fonts", nargs="+", metavar="PDF", help="font report, exit 1 on Type 3 or unembedded fonts")
    ap.add_argument("--caps", nargs="+", metavar="LABEL", help="print each label capitalized")
    ap.add_argument("--registry", nargs="+", metavar="NAME", help="print the color and marker of each model name")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if args.fonts:
        bad = 0
        for f in args.fonts:
            rep = fonts_report(f)
            probs = _font_problems(rep, f, require_fonts=True)
            print(f"{f}: {len(rep['fonts'])} fonts, Type 3 {rep['type3']}, unembedded {rep['unembedded']}, "
                  f"{'PROBLEM' if probs else 'ok'}")
            for p in probs:
                print("  PROBLEM:", p)
            bad += bool(probs)
        return 1 if bad else 0
    if args.caps:
        for s in args.caps:
            print(capitalize_label(s))
        return 0
    if args.registry:
        for name, st in color_marker_registry(args.registry).items():
            print(f"{name}\t{st.color_name}\t{st.color}\t{st.marker}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(_main())
