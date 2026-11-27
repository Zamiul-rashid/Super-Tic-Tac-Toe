#!/usr/bin/env python3
"""Draw the system overview of the SuperZero paper as a hand laid diagram.

Output: fig_overview.svg, .pdf and .png, label fig:overview, a full width figure.
Inputs: paper/generated/data.json for the tensor shapes of the network (the same rows as the network
table) and sttt/env.py for the example position, a legal position after a seeded random playout.
Run from the repository root:  python3 paper/figs/make_overview_fig.py [--outdir paper/preview]

Hue roles, used for nothing else in the paper:
  plum   features at the scale of the 81 cells
  teal   features at the scale of the nine local boards
  slate  the network as a whole, its outputs, its weights
  ochre  game generation and search
  wine   evaluation
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import paperfig as pf  # noqa: E402
from sttt.env import State  # noqa: E402

FONT = "TeX Gyre Termes"          # the Times face of the IEEEtran body
W, H = 516.0, 232.0               # 516 pt is the IEEEtran text width
PLUM, TEAL, SLATE, OCHRE, WINE = (pf.ROLE_HUES[k] for k in ("plum", "teal", "slate", "ochre", "wine"))
PLIES = 22                        # length of the random playout behind the example position


def example_position():
    """First seed whose playout ends with the mover sent to one open local board that already holds marks."""
    for seed in range(1000):
        rng, s, last = random.Random(seed), State(), None
        for _ in range(PLIES):
            last = rng.choice(s.legal_actions())
            s = s.play(last)
            if s.result is not None:
                break
        if s.result is None and s.forced != -1 and any(s.cells[s.forced * 9:s.forced * 9 + 9]):
            return s, last
    raise RuntimeError("no example position found")


def grid_xy(action):
    b, c = divmod(action, 9)
    return (b // 3) * 3 + c // 3, (b % 3) * 3 + c % 3      # row and column on the 9 by 9 grid


def board(c, x, y, size):
    s, last = example_position()
    u = size / 9
    fr, fc = divmod(s.forced, 3)
    c.rect(x + fc * 3 * u, y + fr * 3 * u, 3 * u, 3 * u, fill=pf.tint(OCHRE, 0.72), stroke="none", soft=True,
           name="forced board")
    for i in range(10):
        heavy = i % 3 == 0
        kw = dict(stroke=pf.INK if heavy else pf.EDGE, sw=0.9 if heavy else 0.3)
        c.path(f"M {x + i * u:.2f} {y:.2f} L {x + i * u:.2f} {y + size:.2f}", **kw)
        c.path(f"M {x:.2f} {y + i * u:.2f} L {x + size:.2f} {y + i * u:.2f}", **kw)
    for a, v in enumerate(s.cells):
        if not v:
            continue
        r, col = grid_xy(a)
        cx, cy, h = x + (col + .5) * u, y + (r + .5) * u, u * 0.27
        if v == 1:
            c.path(f"M {cx - h:.2f} {cy - h:.2f} L {cx + h:.2f} {cy + h:.2f} M {cx - h:.2f} {cy + h:.2f} "
                   f"L {cx + h:.2f} {cy - h:.2f}", stroke=pf.INK, sw=0.8)
        else:
            c.circle(cx, cy, h, fill="none", stroke=PLUM, sw=0.8)
    r, col = grid_xy(last)
    c.rect(x + col * u + 0.5, y + r * u + 0.5, u - 1, u - 1, stroke=pf.OKABE_ITO["vermilion"], sw=1.0, soft=True,
           name="last move")
    c.boxes.append(pf.Box("image", x, y, x + size, y + size, "example position"))


def block(c, name, x, y, w, h, title, lines, hue, dash=None):
    c.rect(x, y, w, h, fill=pf.tint(hue, 0.9), stroke=hue, sw=0.7, rx=2, name=name, dash=dash)
    n = 1 + len(lines)
    top = y + (h - (n - 1) * 8.4) / 2 + 2.3
    c.text(x + w / 2, top, title, size=7, weight="bold", anchor="middle", parent=name)
    for i, s in enumerate(lines, 1):
        c.text(x + w / 2, top + i * 8.4, s, size=6.5, anchor="middle", color=pf.INK_MUTED, parent=name)
    return x, y, w, h


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default=str(HERE))
    outdir = Path(ap.parse_args().outdir)
    net = {r[0]: r[2] for r in json.loads((HERE.parent / "generated" / "data.json").read_text())["net"]}
    c = pf.SvgCanvas(W, H, font=FONT, min_pt=pf.MIN_PT_SCHEMATIC)

    # ------------------------------------------------------------------ (a) the network
    y0, bh = 30, 42
    board(c, 6, y0 - 12, 66)
    spec = [("input", 86, 48, "Input", ["Eight planes", net["Input"]], PLUM),
            ("micro", 146, 70, "Micro encoder", ["Two residual blocks", net["Micro"]], PLUM),
            ("pool", 228, 56, "Pool", ["Conv, stride 3", net["Pool"]], TEAL),
            ("macro", 296, 74, "Macro encoder", ["Three residual blocks", net["Macro"]], TEAL),
            ("unpool", 382, 60, "Unpool", ["Transposed conv", net["Unpool"]], PLUM),
            ("fuse", 454, 56, "Fuse", ["Concatenate, conv", net["Fuse"]], PLUM)]
    geo = {}
    for name, x, w, title, lines, hue in spec:
        geo[name] = block(c, name, x, y0, w, bh, title, lines, hue)
    mid = y0 + bh / 2
    c.arrow(72, mid, 86, mid, name="position to input")
    for a, b in zip(spec[:-1], spec[1:]):
        c.arrow(a[1] + a[2], mid, b[1], mid, name=f"{a[0]} to {b[0]}")
    # Two skip paths into the fuse stage, nested so that they never cross.
    c.polyline([(181, y0), (181, 20), (474, 20), (474, y0)], name="skip from micro")
    c.polyline([(110, y0), (110, 7), (492, 7), (492, y0)], name="skip from input")
    c.text(300, 16.2, "Skip connections", size=6.5, anchor="middle", color=pf.INK_MUTED)
    hy, hh = 86, 20
    block(c, "value", 296, hy, 74, hh, "State value", [], SLATE)
    block(c, "policy", 382, hy, 60, hh, "Policy, 81 logits", [], SLATE)
    block(c, "q", 448, hy, 64, hh, "81 action values", [], SLATE)
    c.arrow(333, y0 + bh, 333, hy, name="macro to value")
    c.polyline([(464, y0 + bh), (464, 79), (412, 79), (412, hy)], name="fuse to policy")
    c.arrow(492, y0 + bh, 492, hy, name="fuse to action values")
    c.swatch_legend(88, 99, [(PLUM, "Cell scale"), (TEAL, "Local board scale"), (SLATE, "Outputs")], size=6.5)
    c.text(W / 2, 118, "(a)", size=7, anchor="middle")

    # ------------------------------------------------------------------ (b) the training loop
    y1, ph = 132, 34
    loop = [("population", 6, 96, "Opponent population", ["Self play, engines, snapshots"], OCHRE),
            ("games", 116, 84, "Game generation", ["Batched PUCT search"], OCHRE),
            ("replay", 214, 72, "Replay buffer", ["Search targets"], SLATE),
            ("optimizer", 300, 62, "Optimizer", ["Three loss terms"], SLATE),
            ("snapshots", 376, 58, "Snapshots", ["Frozen weights"], SLATE),
            ("evaluation", 448, 64, "Evaluation", ["Opening pairs"], WINE)]
    for name, x, w, title, lines, hue in loop:
        block(c, name, x, y1, w, ph, title, lines, hue)
    m1 = y1 + ph / 2
    for a, b in zip(loop[:-1], loop[1:]):
        c.arrow(a[1] + a[2], m1, b[1], m1, name=f"{a[0]} to {b[0]}")
    y2, qh = 178, 22
    block(c, "server", 116, y2, 84, qh, "Inference on one GPU", [], SLATE)
    block(c, "review", 214, y2, 72, qh, "Loss review", [], OCHRE)
    c.arrow(144, y1 + ph, 144, y2, name="leaves to server")
    c.arrow(172, y2, 172, y1 + ph, name="predictions to workers")
    c.arrow(200, y2 + qh / 2, 214, y2 + qh / 2, name="server to review")
    c.arrow(250, y2, 250, y1 + ph, name="review to replay")
    # New weights go back to the inference server, and snapshots become opponents.
    c.polyline([(405, y1 + ph), (405, 208), (54, 208), (54, y1 + ph)], name="snapshots to population")
    c.polyline([(158, 208), (158, y2 + qh)], name="weights to server")
    c.text(330, 216.5, "New weights and earlier snapshots", size=6.5, anchor="middle", color=pf.INK_MUTED)
    c.text(W / 2, 228, "(b)", size=7, anchor="middle")
    pf.finish(c, outdir / "fig_overview")


if __name__ == "__main__":
    main()
