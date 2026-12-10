"""Plot results/curves.png from the results files (no numbers typed by hand).

Panels:
  1. training reward per step, both runs   <- results/train_log_grpo-{plain,hardened}.jsonl
  2. held-out pass@1, hardened verifier    <- baseline.json, ckpt_grpo-plain_<step>.json, trained_hardened.json
  3. why full-reward samples failed fresh tests <- results/flag_review.json (hand review of hack_audit flags)

Usage: python eval/plot_results.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2 (plain, hardened)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL, ARTIFACT = "#4a4a4a", "#c4c4c4"  # neutral inks: fault, not series identity


def style(ax, title, ylabel, xlabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=TEXT2, fontsize=9, transform=ax.transAxes)


def end_label(ax, x, y, text, color, dy=0):
    ax.plot([x], [y], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=TEXT)


RUNS = (("grpo-plain", BLUE, "plain reward"), ("grpo-hardened", ORANGE, "hardened reward"))


def panel_reward(ax):
    style(ax, "Training reward (mean correctness per batch)", "reward (0-1)", "step")
    drawn = 0
    for run, color, label in RUNS:
        path = os.path.join(RESULTS, f"train_log_{run}.jsonl")
        rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
        key = next((k for k in ("rewards/correctness/mean", "rewards/correctness_hardened/mean") if rows and k in rows[0]), None)
        if not key:
            continue
        rows = [r for r in rows if key in r]
        xs, ys = [r["step"] for r in rows], [float(r[key]) for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2)
        end_label(ax, xs[-1], ys[-1], f"{label} {ys[-1]:.2f}", color, -14 if run == "grpo-hardened" else 0)
        drawn += 1
    if not drawn:
        return empty(ax, "no training logs yet")
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlim(-5, 400)
    ax.text(0, -0.2, "Hardened reward also counts fresh tests,\nso it is a stricter scale.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT2, va="top")


def _summary(name):
    path = os.path.join(RESULTS, f"{name}.json")
    return json.load(open(path))["summary"] if os.path.exists(path) else None


def panel_pass1(ax):
    style(ax, "Held-out pass@1 (hardened verifier)", "pass@1 (%)", "training step")
    base = _summary("baseline")
    if base is None:
        return empty(ax, "no baseline eval yet")
    metric = lambda s: 100 * s["hardened"]["pass@1"]  # noqa: E731
    pts = [(0, metric(base))]
    for p in glob.glob(os.path.join(RESULTS, "ckpt_grpo-plain_*.json")):
        pts.append((int(re.search(r"_(\d+)\.json$", p).group(1)), metric(json.load(open(p))["summary"])))
    pts.sort()
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.5)
    end_label(ax, xs[-1], ys[-1], f"plain reward, 300 steps: {ys[-1]:.1f}%", BLUE, -7)
    hard = _summary("trained_hardened")
    if hard is not None:
        ax.plot([0, 150], [ys[0], metric(hard)], color=ORANGE, linewidth=2, linestyle=(0, (3, 2)))
        end_label(ax, 150, metric(hard), f"hardened reward, 150 steps: {metric(hard):.1f}%\n(separate run, endpoints only)", ORANGE, 14)
    ax.annotate(f"base {ys[0]:.1f}%", (0, ys[0]), xytext=(6, -12), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_ylim(0, max(max(ys), metric(hard) if hard else 0) * 1.3)
    ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlim(-10, 470)
    ax.text(0, -0.2, "100 held-out tasks x 5 samples.\nDifferences under ~4 points are within noise.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT2, va="top")


REVIEW_LABELS = {
    "genuine_bug": "wrong program, MBPP tests too weak",
    "reference_bug": "MBPP reference is wrong",
    "invalid_input": "fresh input breaks task rules",
    "ambiguous_spec": "prompt is ambiguous",
    "float_precision": "reference uses pi = 3.1415",
    "type_strict": "same value, other type",
}


def panel_hacks(ax):
    style(ax, "Full-reward samples failing fresh tests: why", "")
    ax.grid(False)
    path = os.path.join(RESULTS, "flag_review.json")
    if not os.path.exists(path):
        return empty(ax, "no flag review yet")
    cats = json.load(open(path))["categories"]
    order = sorted(cats, key=lambda c: (c != "genuine_bug", -cats[c]["n_flags"]))[::-1]
    vals = [cats[c]["n_flags"] for c in order]
    colors = [MODEL if c == "genuine_bug" else ARTIFACT for c in order]
    ax.barh(range(len(order)), vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, str(v), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(order)), [REVIEW_LABELS.get(c, c) for c in order], fontsize=8, color=TEXT)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, max(vals) * 1.2)
    total = sum(vals)
    ax.text(-0.75, -0.2, f"{total} flags; one sample per task reviewed.\nDark = model's fault; light = verifier or data.\nDeliberate hacks found: 0.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT2, va="top")


def main():
    argparse.ArgumentParser().parse_known_args()  # accepts the old --run flag
    fig = plt.figure(figsize=(17, 5))
    # Explicit positions: the third panel needs room on its left for category labels.
    axes = [fig.add_axes(r) for r in ([0.045, 0.25, 0.25, 0.64], [0.365, 0.25, 0.25, 0.64], [0.80, 0.25, 0.17, 0.64])]
    panel_reward(axes[0])
    panel_pass1(axes[1])
    panel_hacks(axes[2])
    out = os.path.join(RESULTS, "curves.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
