#!/usr/bin/env python3
"""Draw the two measured plots of the SuperZero paper.

Outputs (PDF for LaTeX, PNG preview, CSV of the plotted values):
  fig_training   label fig:training   losses and learning rate of the from-scratch run
  fig_elo        label fig:elo        Elo rating of the pinned snapshots and two reference entrants

Input: paper/generated/data.json, written by paper/analysis/make_generated.py from the archived evidence.
Run from the repository root:  python3 paper/figs/make_plots_fig.py [--outdir paper/preview]
Color roles: blue is SuperZero in every figure, sky blue is the uttt.ai agent, vermilion is the legacy
checkpoint. The slots are stored in paper/figs/models.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperfig as pf  # noqa: E402

pf.COLUMN_IN, pf.PAGE_IN = 3.48, 7.16          # IEEEtran column and text width in inches
MODELS = ("SuperZero", "uttt.ai agent", "Legacy checkpoint")   # one roster for the whole paper
PROTECT = pf.DEFAULT_PROTECT + ("uttt.ai",)
WINDOW = 100                                   # iterations in the trailing mean


def trailing_mean(values, n=WINDOW):
    c = np.cumsum(np.insert(np.asarray(values, float), 0, 0.0))
    out = np.empty(len(values))
    for i in range(len(values)):
        lo = max(0, i + 1 - n)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def training(data, style, outdir):
    rows = data["training"]
    it = np.array([r["iteration"] for r in rows])
    blue = style["SuperZero"].color
    fig, axes = pf.new_figure("column", 3.5, nrows=3, sharex=True)
    series = (("policy_loss", "Policy loss"), ("value_loss", "Squared error"), ("lr", "Learning rate"))
    out = [{"iteration": int(i)} for i in it]
    for ax, (key, label) in zip(axes, series):
        raw = np.array([r[key] for r in rows])
        if key == "lr":
            ax.plot(it, raw, color=blue, lw=1.0)
            ax.set_yscale("log")
        else:
            mean = trailing_mean(raw)
            ax.plot(it, raw, color=blue, lw=0.3, alpha=0.3, rasterized=True)
            ax.plot(it, mean, color=blue, lw=1.0, label="State value" if key == "value_loss" else None)
            for o, m in zip(out, mean):
                o[key + "_mean"] = round(float(m), 5)
        if key == "value_loss":
            q = trailing_mean([r["q_loss"] for r in rows])
            ax.plot(it, q, color=pf.INK_MUTED, lw=1.0, ls=(0, (3, 1.5)), label="Action value")
            ax.legend(loc="upper center", ncols=2, handlelength=2.2)
            for o, m in zip(out, q):
                o["q_loss_mean"] = round(float(m), 5)
        for o, v in zip(out, raw):
            o[key] = float(v)
        ax.axvline(data["resume_iteration"], color=pf.INK_MUTED, lw=0.5, ls=(0, (1, 1.5)))
        ax.set_ylabel(label)
    axes[0].set_ylim(1.2, 1.8)
    axes[1].set_ylim(0, 0.6)
    axes[2].set_xlim(0, 6000)
    axes[2].set_xlabel("Training iteration")
    pf.save_plot(fig, "fig_training", outdir, data=out, print_width_in=pf.COLUMN_IN, protect=PROTECT)


def elo(data, style, outdir):
    fig, ax = pf.new_figure("column", 2.05)
    snaps, refs = data["elo"], data["elo_reference"]
    x = np.arange(len(snaps))
    s = style["SuperZero"]
    ax.errorbar(x, [p["elo"] for p in snaps], yerr=[p["ci95"] for p in snaps], capsize=2, elinewidth=0.5,
                capthick=0.5, label="SuperZero", **s.kwargs())
    names = {"utttai-128": "uttt.ai agent", "ckpt-iter6000": "Legacy checkpoint"}
    rows = [{"entrant": "SuperZero", "iteration": p["iteration"], "elo": p["elo"], "ci95": p["ci95"]} for p in snaps]
    for i, p in enumerate(refs):
        name = names[p["name"]]
        kw = style[name].kwargs()
        kw["linewidth"] = 0
        ax.errorbar([len(snaps) + 0.6 + 1.5 * i], [p["elo"]], yerr=[p["ci95"]], capsize=2, elinewidth=0.5, capthick=0.5,
                    ecolor=style[name].color, label=name, **kw)
        rows.append({"entrant": name, "iteration": "", "elo": p["elo"], "ci95": p["ci95"]})
    ax.set_xticks(list(x) + [len(snaps) + 0.6, len(snaps) + 2.1])
    ax.set_xticklabels([f"{p['iteration']:,}" for p in snaps] + ["Agent of\nuttt.ai", "Legacy\ncheckpoint"])
    ax.set_xlim(-0.5, len(snaps) + 2.8)
    ax.set_ylim(2050, 2600)
    ax.set_ylabel("Elo rating")
    ax.set_xlabel("Snapshot iteration, then two reference entrants")
    ax.grid(axis="x", visible=False)
    pf.save_plot(fig, "fig_elo", outdir, data=rows, print_width_in=pf.COLUMN_IN, protect=PROTECT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default=str(HERE))
    outdir = ap.parse_args().outdir
    data = json.loads((HERE.parent / "generated" / "data.json").read_text())
    pf.mpl_style()
    style = pf.color_marker_registry(MODELS, HERE / "models.json")
    training(data, style, outdir)
    elo(data, style, outdir)


if __name__ == "__main__":
    main()
