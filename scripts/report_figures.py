"""Snapshot existing experiments and render publication figures; never run training.

Use --config to collect an evidence snapshot, or --snapshot to reproduce figures
without the original runs. All run paths belong in the JSON config, not here.
Requires only NumPy and Matplotlib. Run from any working directory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREEN, ORANGE, RED = "#426a9c", "#537d62", "#c18b43", "#ad5959"
NAMES = {
    "cpp-alphabeta-d10": "AlphaBeta d10",
    "cpp-alphabeta-d6": "AlphaBeta d6", "cpp-alphabeta-d4": "AlphaBeta d4",
    "tactical": "Tactical", "threat-block": "Threat-block",
    "openspiel-mcts": "OpenSpiel MCTS (100)", "openspiel-mcts-100": "OpenSpiel MCTS (100)",
    "utttai-128": "uttt.ai (128)",
}


def participant_label(name, candidate, labels=None):
    """Display label for a championship participant; generic across any roster."""
    if labels and name in labels:
        return labels[name]
    if name != candidate:
        return NAMES.get(name, name)
    sims = re.search(r"-s(\d+)$", candidate)
    return f"Our U-Net ({sims.group(1)})" if sims else "Our U-Net"


def _load_games(read, championship_dir):
    rows = list(csv.DictReader(io.StringIO(
        read(str(Path(championship_dir) / "championship_games.csv")))))
    for row in rows:
        for key in ("game_id", "pair_id", "winner", "moves", "opening_plies"):
            row[key] = int(row[key])
    return rows


def collect(config_path):
    config = json.loads(config_path.read_text())
    sources = []

    def read(path):
        p = ROOT / path
        raw = p.read_bytes()
        sources.append({"path": str(path), "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest()})
        return raw.decode("utf-8")

    result = {"schema_version": 1, "captured_at": datetime.now(timezone.utc).isoformat(),
              "code_revision": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "config": config, "sources": sources,
              "population": json.loads(read(config["population"])),
              "training": [], "experiments": []}
    archived = config.get("archived_snapshot")
    if archived:
        # The original archived runs no longer exist; carry their already-captured
        # rows and hashes forward unchanged instead of re-reading them.
        raw = (ROOT / archived).read_bytes()
        base = json.loads(raw)
        for key in ("pretraining", "training", "experiments"):
            result[key] = base[key]
        archived_paths = {config["pretraining"], *config["training"]} | {
            str(Path(e[k]) / f) for e in config["experiments"]
            for k, f in (("championship", "tournament.json"), ("championship", "manifest.json"),
                         ("championship", "championship_games.csv"),
                         ("sweep", "budget_sweep.json"), ("sweep", "manifest.json"))}
        sources.extend(s for s in base["sources"] if s["path"] in archived_paths)
        # Keep pointing at the original collection, not at the previous refresh.
        result["archived_from"] = base.get("archived_from") or {
            "path": archived, "sha256": hashlib.sha256(raw).hexdigest(),
            "captured_at": base["captured_at"], "code_revision": base["code_revision"]}
    else:
        result["pretraining"] = _jsonl(read(config["pretraining"]))
        for path in config["training"]:
            result["training"].append(_training_segment(read, path, config["cutoff_iteration"]))
        for item in config["experiments"]:
            exp = {"label": item["label"]}
            for key, filename in (("championship", "tournament.json"), ("sweep", "budget_sweep.json")):
                exp[key] = json.loads(read(str(Path(item[key]) / filename)))
                exp[key + "_manifest"] = json.loads(read(str(Path(item[key]) / "manifest.json")))
            exp["games"] = _load_games(read, item["championship"])
            result["experiments"].append(exp)
    # Complete training runs (pretraining plus online segments), plotted on their own.
    result["runs"] = []
    for item in config.get("runs", []):
        run = {"label": item["label"], "key": item["key"],
               "pretraining": _jsonl(read(item["pretraining"])),
               "segments": [_training_segment(read, path, extras=True) for path in item["training"]],
               "dataset_summary": json.loads(read(item["dataset_summary"]))
               if "dataset_summary" in item else None,
               "inline_benchmarks": [json.loads(read(b)) for b in item.get("inline_benchmarks", [])]}
        losses = {}
        for path in item.get("logs", []):
            for m in LOSS_LINE.finditer(read(path)):
                losses[int(m[1])] = {"policy_loss": float(m[2]), "value_loss": float(m[3]),
                                     "lr": float(m[4])}
        for seg in run["segments"]:
            for r in seg["rows"]:
                r.update(losses.get(r["iteration"], {}))
        result["runs"].append(run)
    result["sweeps"] = []
    for item in config.get("sweeps", []):
        result["sweeps"].append({"label": item["label"], "key": item["key"],
            "sweep": json.loads(read(str(Path(item["sweep"]) / "budget_sweep.json"))),
            "sweep_manifest": json.loads(read(str(Path(item["sweep"]) / "manifest.json")))})
    # Generic N-championship / N-spot-check evidence, any roster size, kept separate from
    # the archived `experiments` comparison above so archived figures never change.
    for group in ("championships", "spot_checks"):
        result[group] = []
        for item in config.get(group, []):
            exp = {"label": item["label"], "key": item.get("key", item["label"]),
                   "labels": item.get("labels", {}),
                   "championship": json.loads(read(str(Path(item["championship"]) / "tournament.json"))),
                   "championship_manifest": json.loads(
                       read(str(Path(item["championship"]) / "manifest.json"))),
                   "games": _load_games(read, item["championship"])}
            result[group].append(exp)
    for path in ("sttt/unet.py", "sttt/learning.py", "sttt/search.py", "sttt/selfplay.py",
                 "sttt/ai.py", "sttt/bootstrap.py", "sttt/bots.py", "sttt/tournament.py",
                 "sttt/evaluation.py", "scripts/evaluation_suite.py"):
        read(path)
    return result


LOSS_LINE = re.compile(r"^iteration (\d+): loss=\S+ policy=(\S+) value=(\S+) lr=(\S+)", re.M)
TRAINING_FIELDS = ("iteration", "loss", "q_loss", "seconds", "selfplay_seconds",
                   "positions", "games", "simulations", "leaf_batch", "mean_inference_batch",
                   "replay_sampling", "population_config_sha256")


def _jsonl(text):
    return [json.loads(s) for s in text.splitlines() if s.strip()]


def _run_extras(r):
    """Stage times and reanalysis counts kept for complete runs only."""
    stages = (r.get("stage_seconds") or {}).get("stages", {})
    rea = r.get("reanalysis") or {}
    return {"selfplay_stage": stages.get("selfplay"), "reanalysis_stage": stages.get("reanalysis"),
            "optimization_stage": stages.get("optimization"),
            "reanalysis_rows": rea.get("rows_added", 0),
            "suspected_mistakes": rea.get("suspected_mistakes", 0),
            "proven_mistakes": rea.get("proven_mistakes", 0),
            "reanalysis_sample_fraction": (r.get("replay_sample_kind_fractions") or {}).get("reanalysis", 0.0)}


def _training_segment(read, path, cutoff=None, extras=False):
    """Full training rows of one metrics.jsonl, with evaluation overhead kept apart."""
    records = _jsonl(read(path))
    full, overhead, duplicates = {}, {}, 0
    requested, actual = Counter(), Counter()
    for r in records:
        if cutoff is not None and r["iteration"] > cutoff:
            continue
        if "loss" not in r:
            if "evaluation_overhead_seconds" in r:
                overhead[r["iteration"]] = r["evaluation_overhead_seconds"]
            continue
        duplicates += int(r["iteration"] in full)
        full[r["iteration"]] = r
    for r in full.values():
        requested.update(r.get("population_requested_counts", {}))
        actual.update(r.get("population_match_counts", {}))
    return {"source": path, "raw_records": len(records),
            "duplicate_full_records": duplicates, "overhead": overhead,
            "requested": dict(requested), "actual": dict(actual),
            "rows": [{**{k: r.get(k) for k in TRAINING_FIELDS}, **(_run_extras(r) if extras else {})}
                     for _, r in sorted(full.items())]}


def score(row, subject):
    if row["winner"] == 0:
        return .5
    return float(row["player_x" if row["winner"] == 1 else "player_o"] == subject)


def pair_scores(rows, subject):
    pairs = defaultdict(list)
    for r in rows:
        if subject in (r["player_x"], r["player_o"]):
            pairs[r["pair_id"]].append(score(r, subject))
    if not pairs or any(len(v) != 2 for v in pairs.values()):
        raise ValueError("Expected two games per opening pair")
    return np.array([np.mean(v) for _, v in sorted(pairs.items())])


def interval(values):
    rng = np.random.default_rng(4243)
    samples = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return np.quantile(samples, [.025, .975])


def _validate_matrix(label, t, games):
    """Cross-check one championship's matrix/ratings against its raw game rows.

    Generic over roster size, so it covers the archived experiments as well as
    any number of newly added championships or spot checks.
    """
    assert len(games) == t["total_games"], label
    for a in t["participants"]:
        totals = Counter()
        for b in t["participants"]:
            if a == b:
                continue
            rows = [r for r in games if {r["player_x"], r["player_o"]} == {a, b}]
            counts = Counter(score(r, a) for r in rows)
            observed = {"wins": counts[1.], "draws": counts[.5], "losses": counts[0.]}
            assert observed == t["matrix"][a][b], (label, a, b)
            totals.update(observed)
            pair_scores(rows, a)
        for key, value in totals.items():
            assert value == t["ratings"][a][key], (label, a, key)


def validate(data):
    """Cross-check aggregate artifacts against preserved per-game records."""
    for e in data["experiments"]:
        _validate_matrix(e["label"], e["championship"], e["games"])
        for arm in e["sweep"]["budgets"].values():
            p = pair_scores(arm["game_rows"], arm["entrant"])
            assert np.isclose(p.mean(), arm["score_rate"])
            assert np.allclose(interval(p), [arm["ci_low"], arm["ci_high"]])
    for group in ("championships", "spot_checks"):
        for e in data.get(group, []):
            _validate_matrix(e["label"], e["championship"], e["games"])
    for e in data.get("sweeps", []):
        for arm in e["sweep"]["budgets"].values():
            p = pair_scores(arm["game_rows"], arm["entrant"])
            assert np.isclose(p.mean(), arm["score_rate"]), e["label"]
            assert np.allclose(interval(p), [arm["ci_low"], arm["ci_high"]]), e["label"]
    for run in data.get("runs", []):
        its = [r["iteration"] for seg in run["segments"] for r in seg["rows"]]
        assert len(its) == len(set(its)), f"{run['label']}: training segments overlap"
    iterations = [r["iteration"] for p in data["training"] for r in p["rows"]]
    assert len(iterations) == len(set(iterations)), "Training segments overlap"


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=.18, linewidth=.5)


def matrix_figure(t, output, name, title, labels=None):
    """Score matrix heatmap for one championship; generic over roster size."""
    names = t["participants"]
    candidate = names[0]
    matrix = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                r = t["matrix"][a][b]; n = sum(r.values())
                matrix[i, j] = (r["wins"] + .5*r["draws"])/n
    labels = [participant_label(n, candidate, labels) for n in names]
    size = (8.4, 6.7) if len(names) <= 8 else (.62*len(names) + 3.6,)*2
    fig, ax = plt.subplots(figsize=(size[0], size[1]*(.8 if len(names) > 8 else 1)),
                           layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{matrix[i,j]:.1%}", ha="center", va="center",
                        color="white" if matrix[i,j] > .65 else "black",
                        fontsize=10 if len(names) <= 8 else 8)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=labels, title=title)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    fig.colorbar(im, ax=ax, fraction=.04, label="Score rate (win = 1, draw = ½)")
    save(fig, output, name)


def ratings_figure(t, output, name, title, labels=None):
    """Bayesian-Elo ratings with 95% CI for one championship; generic over roster size."""
    candidate = t["participants"][0]
    ranked = sorted(t["participants"], key=lambda n: -t["ratings"][n]["elo"])
    elo = np.array([t["ratings"][n]["elo"] for n in ranked])
    ci = np.array([t["ratings"][n]["elo_ci95"] for n in ranked])
    labels = [participant_label(n, candidate, labels) for n in ranked]
    y = np.arange(len(ranked))
    fig, ax = plt.subplots(figsize=(8.2, max(4.6, .38*len(ranked))), layout="constrained")
    colors = [BLUE if n == candidate else "#8a8a8a" for n in ranked]
    ax.errorbar(elo, y, xerr=ci, fmt="none", ecolor="#999999", capsize=4, zorder=2)
    ax.scatter(elo, y, color=colors, s=55, zorder=3)
    for i, e in enumerate(elo):
        ax.annotate(f"{e:.0f}", (e, y[i]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set(yticks=y, yticklabels=labels, xlabel="Bayesian Elo (pool-relative; anchor = 1500)",
           title=title)
    ax.invert_yaxis()
    clean(ax, axis="x")
    save(fig, output, name)


def new_evaluation_figures(data, output):
    """Matrix + ratings figures for each generically-added new championship."""
    for entry in data.get("championships", []):
        t = entry["championship"]
        key = entry.get("key", entry["label"])
        matrix_figure(t, output, f"championship-matrix-{key}",
                      f"{entry['label']}: row player's score against column player",
                      entry.get("labels"))
        ratings_figure(t, output, f"championship-ratings-{key}",
                       f"{entry['label']}: Bayesian Elo ratings", entry.get("labels"))


def rating_comparison_figure(data, output):
    """One ratings chart merging the candidate of a second championship in.

    Driven by a `rating_comparisons` list in the config. The first key is the
    base pool and supplies every opponent; the second contributes only its
    candidate, which is inserted as an extra row and ranked with the rest. Each
    arm encodes its search budget in the entrant name, so the two candidate
    rows label themselves. Candidates are highlighted; the two candidate
    ratings come from separate fits that share an anchor and an opponent set.
    """
    by_key = {e.get("key", e["label"]): e for e in data.get("championships", [])}
    for spec in data.get("config", {}).get("rating_comparisons", []):
        base, extra = by_key.get(spec["a"]), by_key.get(spec["b"])
        if not (base and extra):
            continue
        bt, et = base["championship"], extra["championship"]
        base_cand, extra_cand = bt["participants"][0], et["participants"][0]
        rows = [(participant_label(n, base_cand), bt["ratings"][n]["elo"],
                 bt["ratings"][n]["elo_ci95"], n == base_cand)
                for n in bt["participants"]]
        rows.append((participant_label(extra_cand, extra_cand),
                     et["ratings"][extra_cand]["elo"],
                     et["ratings"][extra_cand]["elo_ci95"], True))
        rows.sort(key=lambda r: -r[1])
        labels = [r[0] for r in rows]
        elo = np.array([r[1] for r in rows])
        ci = np.array([r[2] for r in rows])
        colors = [BLUE if r[3] else "#8a8a8a" for r in rows]
        y = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
        ax.errorbar(elo, y, xerr=ci, fmt="none", ecolor="#999999", capsize=4, zorder=2)
        ax.scatter(elo, y, color=colors, s=55, zorder=3)
        for i, e in enumerate(elo):
            ax.annotate(f"{e:.0f}", (e, y[i]), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=8)
        ax.set(yticks=y, yticklabels=labels, title=spec["label"],
               xlabel="Bayesian Elo (pool-relative; anchor = 1500)")
        ax.invert_yaxis()
        clean(ax, axis="x")
        save(fig, output, f"ratings-comparison-{spec['key']}")


def results_figures(data, output):
    latest = data["experiments"][-1]
    t = latest["championship"]
    candidate = t["participants"][0]
    opponents = t["participants"][1:]
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    left = np.zeros(len(opponents))
    for key, label, color in (("wins", "Win", GREEN), ("draws", "Draw", ORANGE), ("losses", "Loss", RED)):
        values = np.array([t["matrix"][candidate][o][key] for o in opponents])
        ax.barh(np.arange(len(opponents)), values, left=left, label=label, color=color, height=.65)
        for i, v in enumerate(values):
            if v:
                ax.text(left[i] + v/2, i, str(v), ha="center", va="center", color="white", fontsize=10)
        left += values
    ax.set(yticks=range(len(opponents)), yticklabels=[NAMES.get(o, o) for o in opponents],
           xlabel="Games (20 per opponent)", xlim=(0, 20), xticks=range(0, 21, 5),
           title=f"{latest['label']}: head-to-head outcomes")
    ax.invert_yaxis(); ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.08), frameon=False)
    save(fig, output, "matchup-outcomes")

    matrix_figure(t, output, "championship-matrix",
                  f"{latest['label']}: row player's score against column player")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1.8, 1]})
    for k, e in enumerate(data["experiments"]):
        c = e["championship"]["participants"][0]
        pts, bounds = [], []
        for opp in opponents:
            rows = [r for r in e["games"] if {r["player_x"], r["player_o"]} == {c, opp}]
            p = pair_scores(rows, c); pts.append(p.mean()); bounds.append(interval(p))
        pts = np.array(pts); bounds = np.array(bounds)
        axes[0].errorbar(np.arange(len(opponents)) + (k-.5)*.15, pts*100,
                        yerr=np.maximum(0, np.array([pts-bounds[:,0], bounds[:,1]-pts]))*100,
                        fmt="o", capsize=3, color=[BLUE, RED][k % 2], label=e["label"])
        for budget, arm in e["sweep"]["budgets"].items():
            axes[1].errorbar(k, arm["score_rate"]*100,
                            yerr=[[100*(arm["score_rate"]-arm["ci_low"])],
                                  [100*(arm["ci_high"]-arm["score_rate"])]],
                            fmt="o", color=[BLUE, RED][k % 2], capsize=5)
            axes[1].annotate(f"{arm['score_rate']:.1%}", (k, arm["score_rate"]*100),
                             xytext=(10, 0), textcoords="offset points")
    axes[0].set(xticks=range(len(opponents)), ylim=(-3, 105), ylabel="Score (%)",
                title="(a) Championship matchups")
    axes[0].set_xticklabels([NAMES[o] for o in opponents], rotation=30, ha="right")
    axes[0].legend(frameon=False)
    axes[1].set(xticks=range(len(data["experiments"])),
                xticklabels=[e["label"] for e in data["experiments"]],
                xlim=(-.6, len(data["experiments"])-.3), ylim=(0, 100),
                title="(b) AlphaBeta d10 / 50M nodes", ylabel="Score (%)")
    for ax in axes:
        clean(ax); ax.axhline(50, color="gray", ls="--", lw=.8)
    save(fig, output, "checkpoint-comparison")


def training_figures(data, output):
    rows = [r for p in data["training"] for r in p["rows"]]
    x = np.array([r["iteration"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for ax, key, title in zip(axes.flat, ("loss", "q_loss", "seconds", "mean_inference_batch"),
                             ("(a) Combined training loss", "(b) Auxiliary Q loss",
                              "(c) Seconds per training iteration", "(d) Mean inference batch size")):
        y = np.array([r[key] for r in rows], dtype=float)
        ax.plot(x, y, color=BLUE, alpha=.16, lw=.5)
        window = min(100, len(y))
        smooth = np.convolve(y, np.ones(window)/window, mode="valid")
        ax.plot(x[window-1:], smooth, color=BLUE, lw=1.3, label=f"{window}-iteration trailing mean")
        for p in data["training"][1:]:
            ax.axvline(p["rows"][0]["iteration"], color="gray", lw=.7, ls="--")
        ax.set(title=title, xlabel="Completed iteration"); clean(ax)
    axes[0,0].legend(frameon=False, fontsize=8)
    save(fig, output, "training-dynamics")

    pretraining_figure(data["pretraining"], output, "pretraining-losses")
    population_figure(data["population"]["quotas"], data["training"], output,
                      "population-composition",
                      "Population composition in the included training segments")


def pretraining_figure(pre, output, name):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for ax, field, title in zip(axes, ("policy", "value", "q"),
                               ("(a) Policy cross-entropy", "(b) State-value MSE", "(c) Action-value MSE")):
        for prefix, label, color in (("train", "Training", BLUE), ("val", "Position holdout", RED)):
            ax.plot([r["epoch"] for r in pre], [r[f"{prefix}_{field}"] for r in pre],
                    "o-", markersize=3, color=color, label=label)
        ax.set(title=title, xlabel="Pretraining epoch"); clean(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, output, name)


def population_figure(quotas, segments, output, name, title):
    fig, ax = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    requested, actual = Counter(), Counter()
    for phase in segments:
        requested.update(phase["requested"]); actual.update(phase["actual"])
    keys = list(quotas); pos = np.arange(len(keys))
    ax.bar(pos-.24, [100*quotas[k]/sum(quotas.values()) for k in keys], width=.24,
           label="Configured quota", color="#adc2da")
    ax.bar(pos, [100*requested[k]/sum(requested.values()) for k in keys], width=.24,
           label="Recorded request", color=BLUE)
    ax.bar(pos+.24, [100*actual[k]/sum(actual.values()) for k in keys], width=.24,
           label="Recorded actual family", color=GREEN)
    ax.set(xticks=pos, xticklabels=keys, ylabel="Share of games (%)", title=title)
    ax.legend(frameon=False, ncols=3, fontsize=8); clean(ax)
    save(fig, output, name)


def run_figures(data, output):
    """Pretraining, online dynamics and population mix for each complete run."""
    for run in data.get("runs", []):
        key, rows = run["key"], [r for seg in run["segments"] for r in seg["rows"]]
        x = np.array([r["iteration"] for r in rows])
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
        panels = ((axes[0, 0], (("policy_loss", "Policy cross-entropy", BLUE),),
                   "(a) Policy loss"),
                  (axes[0, 1], (("value_loss", "State-value MSE", RED),
                                ("q_loss", "Action-value MSE", GREEN)), "(b) Value and Q losses"),
                  (axes[1, 0], (("lr", "Learning rate", BLUE),), "(c) Learning rate"),
                  (axes[1, 1], (("seconds", "Seconds per iteration", BLUE),),
                   "(d) Seconds per training iteration"))
        for ax, series, title in panels:
            for field, label, color in series:
                y = np.array([r.get(field, np.nan) for r in rows], dtype=float)
                if field == "lr":
                    ax.plot(x, y, color=color, lw=1.3, label=label)
                    continue
                ax.plot(x, y, color=color, alpha=.16, lw=.5)
                window = min(100, len(y))
                smooth = np.convolve(y, np.ones(window)/window, mode="valid")
                ax.plot(x[window-1:], smooth, color=color, lw=1.3, label=f"{label} (100-it. mean)")
            for seg in run["segments"][1:]:
                ax.axvline(seg["rows"][0]["iteration"], color="gray", lw=.7, ls="--")
            ax.set(title=title, xlabel="Completed iteration"); clean(ax)
        axes[0, 1].legend(frameon=False, fontsize=8)
        axes[1, 1].set_yscale("log")
        save(fig, output, f"training-dynamics-{key}")
        pretraining_figure(run["pretraining"], output, f"pretraining-losses-{key}")
        population_figure(data["population"]["quotas"], run["segments"], output,
                          f"population-composition-{key}", f"Population composition: {run['label']}")


def sweep_figure(data, output):
    """Depth-10 AlphaBeta score by learner search budget, one series per checkpoint."""
    sweeps = data.get("sweeps", [])
    if not sweeps:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    for k, e in enumerate(sweeps):
        budgets = sorted(e["sweep"]["budgets"], key=int)
        pos = np.arange(len(budgets)) + (k - (len(sweeps)-1)/2)*.14
        arms = [e["sweep"]["budgets"][b] for b in budgets]
        pts = np.array([a["score_rate"] for a in arms])*100
        err = np.array([[100*a["score_rate"]-100*a["ci_low"] for a in arms],
                        [100*a["ci_high"]-100*a["score_rate"] for a in arms]])
        color = [BLUE, RED, GREEN, ORANGE][k % 4]
        ax.errorbar(pos, pts, yerr=err, fmt="o", capsize=4, color=color, label=e["label"])
        for xi, yi in zip(pos, pts):
            ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(-8 if k == 0 else 8, -3),
                        textcoords="offset points", fontsize=8, ha="right" if k == 0 else "left")
    ax.set(xticks=range(len(budgets)), xticklabels=[f"{b} sims" for b in budgets],
           ylim=(0, 105), ylabel="Score (%)",
           title="Depth-10 AlphaBeta, 20 games per budget, same openings")
    ax.set_xlim(-.6, len(budgets) - .4)
    ax.axhline(50, color="gray", ls="--", lw=.8); clean(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, output, "d10-sweep-6000")


def progression_figure(data, output):
    """Pool-relative Elo of one run's checkpoints, read from a single championship."""
    spec = data["config"].get("progression")
    if not spec:
        return
    entry = next(e for e in data["championships"] if e["key"] == spec["championship"])
    ratings = entry["championship"]["ratings"]
    points = sorted(spec["points"].items(), key=lambda kv: kv[1])
    x = np.array([it for _, it in points])
    elo = np.array([ratings[n]["elo"] for n, _ in points])
    ci = np.array([ratings[n]["elo_ci95"] for n, _ in points])
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    ax.errorbar(x, elo, yerr=ci, fmt="o-", color=BLUE, capsize=4, label=spec["label"])
    for (name, label), color in zip(spec["references"].items(), [RED, GREEN, ORANGE]):
        ax.axhline(ratings[name]["elo"], color=color, ls="--", lw=1,
                   label=f"{label} ({ratings[name]['elo']:.0f})")
    ax.set(xlabel="Training iteration of the evaluated snapshot",
           ylabel="Bayesian Elo (pool-relative)", title="Checkpoint progression, one shared pool")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, .1)); clean(ax)
    save(fig, output, "elo-progression")


def diagram_canvas(title, height=5):
    fig, ax = plt.subplots(figsize=(12, height))
    ax.set(xlim=(0, 12), ylim=(0, height)); ax.axis("off")
    ax.text(.15, height-.3, title, fontsize=14, weight="bold", va="top")
    return fig, ax


def box(ax, x, y, w, h, label, color="#e8edf4", size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.04,rounding_size=.07",
                              facecolor=color, edgecolor="#555555", lw=.8))
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=size)


def arrow(ax, a, b, label=None, dashed=False, both=False):
    ax.annotate("", xy=b, xytext=a,
                arrowprops={"arrowstyle": "<->" if both else "->", "lw": 1, "color": "#333333",
                            "linestyle": "--" if dashed else "-"})
    if label:
        ax.text((a[0]+b[0])/2, (a[1]+b[1])/2+.1, label, ha="center", fontsize=8)


def diagrams(output):
    fig, ax = diagram_canvas("CPU search workers and the inference owner", 4.7)
    for y, label in [(2.8, "Worker 1"), (1.8, "Worker 2"), (.8, "Worker N")]:
        box(ax, .2, y, 2.4, .6, label+" · native PUCT")
        arrow(ax, (2.65, y+.3), (4.1, 2.1), both=True)
    box(ax, 4.15, 1.65, 2.5, .95, "Inference request queue\nBatch across games", "#e3eadf")
    box(ax, 8, 1.65, 3.5, .95, "One model owner\nCPU or CUDA inference", "#f1e2dc")
    arrow(ax, (6.7, 2.35), (7.95, 2.35), "states")
    arrow(ax, (7.95, 1.9), (6.7, 1.9), dashed=True)
    ax.text(7.3, 1.35, "policy, value", ha="center", fontsize=9)
    ax.text(3.6, .8, "requests / replies", ha="center", fontsize=8)
    ax.text(6, .35, "Generate all games → assemble replay → optimize → save checkpoint → next iteration",
            ha="center", fontsize=10)
    ax.text(6, 3.75, "Workers are spawned; model weights remain fixed during each game-generation phase.",
            ha="center", fontsize=10)
    save(fig, output, "inference-flow")

    fig, ax = diagram_canvas("Paired evaluation protocol", 3.8)
    box(ax, .2, 1.35, 2.1, .8, "Freeze checkpoint\nSHA-256 + settings")
    box(ax, 3, 1.35, 2.1, .8, "Generate opening\nSeed + pair ID", "#e3eadf")
    box(ax, 6, 2, 2.5, .6, "Game 1: A = X, B = O")
    box(ax, 6, .85, 2.5, .6, "Game 2: B = X, A = O")
    box(ax, 9.4, 1.2, 2.25, 1.1, "Mean pair score\nBootstrap over pairs\nW / D / L", "#f1e2dc")
    arrow(ax, (2.35, 1.75), (2.95, 1.75))
    for y in (2.3, 1.15):
        arrow(ax, (5.15, 1.75), (5.95, y)); arrow(ax, (8.55, y), (9.35, 1.75))
    ax.text(6, .25, "Each pair reuses one board position. Swapping sides does not mean rotating the board.",
            ha="center", fontsize=10)
    save(fig, output, "evaluation-flow")


def _matchup_summary(t, games, candidate):
    """Candidate's per-opponent W/D/L/score/CI; generic over roster size."""
    matchups = {}
    for opp in t["participants"]:
        if opp == candidate:
            continue
        rows_ = [r for r in games if {r["player_x"], r["player_o"]} == {candidate, opp}]
        p = pair_scores(rows_, candidate)
        matchups[opp] = {**t["matrix"][candidate][opp], "score": float(p.mean()),
                          "pair_bootstrap_ci95": interval(p).tolist()}
    return matchups


def write_summary(data, dest):
    rows = [r for p in data["training"] for r in p["rows"]]
    summary = {"training_rows": len(rows), "first_iteration": rows[0]["iteration"],
               "last_iteration": rows[-1]["iteration"],
               "recorded_training_games": sum(r["games"] for r in rows),
               "median_iteration_seconds": float(np.median([r["seconds"] for r in rows])),
               "evaluation_overhead_records": sum(len(p["overhead"]) for p in data["training"]),
               "experiments": [], "championships": [], "spot_checks": [], "runs": [],
               "sweeps": []}
    for e in data["experiments"]:
        t = e["championship"]; c = t["participants"][0]
        item = {"label": e["label"], "candidate": c,
                "matchups": _matchup_summary(t, e["games"], c), "depth10": {}}
        for budget, arm in e["sweep"]["budgets"].items():
            counts = Counter(score(r, arm["entrant"]) for r in arm["game_rows"])
            item["depth10"][budget] = {"wins": counts[1.], "draws": counts[.5], "losses": counts[0.],
                                      "score": arm["score_rate"], "ci95": [arm["ci_low"], arm["ci_high"]]}
        summary["experiments"].append(item)
    for group in ("championships", "spot_checks"):
        for e in data.get(group, []):
            t = e["championship"]; c = t["participants"][0]
            summary[group].append({"label": e["label"], "key": e.get("key", e["label"]),
                                    "candidate": c, "matchups": _matchup_summary(t, e["games"], c)})
    for run in data.get("runs", []):
        segs = []
        for seg in run["segments"]:
            r = seg["rows"]
            segs.append({"source": seg["source"], "first_iteration": r[0]["iteration"],
                         "last_iteration": r[-1]["iteration"], "training_rows": len(r),
                         "recorded_training_games": sum(x["games"] for x in r),
                         "median_iteration_seconds": float(np.median([x["seconds"] for x in r])),
                         "training_hours": sum(x["seconds"] for x in r)/3600,
                         "evaluation_overhead_seconds": seg["overhead"]})
            if "reanalysis_rows" in r[0]:
                segs[-1].update({
                    "median_stage_seconds": {k: float(np.median([x[k + "_stage"] for x in r]))
                                             for k in ("selfplay", "reanalysis", "optimization")},
                    "reanalysis_rows": sum(x["reanalysis_rows"] for x in r),
                    "suspected_mistakes": sum(x["suspected_mistakes"] for x in r),
                    "proven_mistakes": sum(x["proven_mistakes"] for x in r)})
        summary["runs"].append({"label": run["label"], "key": run["key"], "segments": segs,
                                "pretraining_final": run["pretraining"][-1],
                                "dataset_summary": run.get("dataset_summary"),
                                "inline_benchmarks": [{k: b.get(k) for k in (
                                    "iteration", "opponent", "opponent_depth", "opponent_nodes",
                                    "simulations", "seed", "leaf_batch", "device", "summary")}
                                    for b in run.get("inline_benchmarks", [])]})
    sweeps = data.get("sweeps", [])
    summary["sweep_differences"] = []
    for other in sweeps[1:]:
        # Same openings in both sweeps make the per-pair difference the right unit.
        diffs = {}
        for budget, arm in other["sweep"]["budgets"].items():
            base = sweeps[0]["sweep"]["budgets"].get(budget)
            if base is None:
                continue
            openings = lambda rows: {r["pair_id"]: r["opening_moves"] for r in rows}
            if openings(arm["game_rows"]) != openings(base["game_rows"]):
                continue
            d = pair_scores(arm["game_rows"], arm["entrant"]) - pair_scores(base["game_rows"], base["entrant"])
            diffs[budget] = {"difference": float(d.mean()), "ci95": interval(d).tolist()}
        summary["sweep_differences"].append({"minuend": other["label"],
                                             "subtrahend": sweeps[0]["label"], "budgets": diffs})
    for e in data.get("sweeps", []):
        arms = {}
        for budget, arm in e["sweep"]["budgets"].items():
            counts = Counter(score(r, arm["entrant"]) for r in arm["game_rows"])
            arms[budget] = {"wins": counts[1.], "draws": counts[.5], "losses": counts[0.],
                            "score": arm["score_rate"], "ci95": [arm["ci_low"], arm["ci_high"]],
                            "seconds_per_game": arm["seconds_per_game"]}
        summary["sweeps"].append({"label": e["label"], "key": e["key"], "budgets": arms,
                                  "comparisons": e["sweep"].get("comparisons", {})})
    dest.write_text(json.dumps(summary, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.config) if args.config else json.loads(args.snapshot.read_text())
    validate(data)
    evidence = args.output / "evidence"; figures = args.output / "figures"
    evidence.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    if args.config:
        (evidence / "snapshot.json").write_text(json.dumps(data, separators=(",", ":"))+"\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.linewidth": .7,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    results_figures(data, figures)
    new_evaluation_figures(data, figures)
    rating_comparison_figure(data, figures)
    training_figures(data, figures)
    run_figures(data, figures)
    sweep_figure(data, figures)
    progression_figure(data, figures)
    diagrams(figures)
    write_summary(data, evidence / "summary.json")
    print(f"Verified game aggregates and paired intervals; wrote figures to {figures}")


if __name__ == "__main__":
    main()
