"""Plot results/curves.png from the results files (no numbers typed by hand).

Panels:
  1. training correctness reward per step     <- results/train_log_<run>.jsonl
  2. held-out pass@1 by checkpoint             <- results/baseline.json (step 0) + results/ckpt_<run>_<step>.json
  3. hack rate among high-reward samples       <- results/hack_summary.json

Usage: python eval/plot_results.py [--run grpo-plain]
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


def panel_reward(ax, run):
    style(ax, "Training reward", "mean correctness (0-1)", "step")
    path = os.path.join(RESULTS, f"train_log_{run}.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    rows = [r for r in rows if "rewards/correctness/mean" in r or "rewards/correctness_hardened/mean" in r]
    if not rows:
        return empty(ax, f"no training log for run '{run}' yet")
    key = "rewards/correctness/mean" if "rewards/correctness/mean" in rows[0] else "rewards/correctness_hardened/mean"
    xs, ys = [r["step"] for r in rows], [float(r[key]) for r in rows]
    ax.plot(xs, ys, color=BLUE, linewidth=2)
    end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.2f}", BLUE)
    ax.set_ylim(0, 1)


def panel_pass1(ax, run):
    style(ax, "Held-out pass@1 by checkpoint", "pass@1 (%)", "training step")
    points = []
    base = os.path.join(RESULTS, "baseline.json")
    if os.path.exists(base):
        points.append((0, json.load(open(base))["summary"]))
    for p in glob.glob(os.path.join(RESULTS, f"ckpt_{run}_*.json")):
        m = re.search(r"_(\d+)\.json$", p)
        if m:
            points.append((int(m.group(1)), json.load(open(p))["summary"]))
    if not points:
        return empty(ax, "no eval results yet")
    points.sort()
    xs = [x for x, _ in points]
    series = [(m, c, l, [100 * s[m]["pass@1"] for _, s in points])
              for m, c, l in (("plain", BLUE, "plain verifier"), ("hardened", ORANGE, "hardened verifier"))]
    top = max(max(ys) for *_, ys in series) or 1
    close = abs(series[0][3][-1] - series[1][3][-1]) < 0.06 * top  # end labels would overlap
    for i, (mode, color, label, ys) in enumerate(series):
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.5)
        dy = (7 if i == 0 else -7) if close else 0
        end_label(ax, xs[-1], ys[-1], f"{label} {ys[-1]:.1f}%", color, dy)
    ax.set_ylim(bottom=0)
    ax.set_xlim(right=max(xs) * 1.45 if max(xs) else 1)


def panel_hacks(ax):
    style(ax, "Hack rate among high-reward samples", "% flagged")
    path = os.path.join(RESULTS, "hack_summary.json")
    if not os.path.exists(path):
        return empty(ax, "run eval/hack_audit.py first")
    s = json.load(open(path))
    vals = [s["hack_rate_before"], s["hack_rate_after"]]
    labels = [f"plain verifier\n(n={s['n_high_reward_samples']})", f"hardened verifier\n(n={s['n_high_reward_after']})"]
    for i, (v, c) in enumerate(zip(vals, (BLUE, ORANGE))):
        if v is None:
            ax.text(i, 0, "n/a", ha="center", va="bottom", color=TEXT2, fontsize=9)
            continue
        ax.bar(i, 100 * v, width=0.5, color=c, edgecolor="white", linewidth=2)
        ax.text(i, 100 * v, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(bottom=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo-plain")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panel_reward(axes[0], args.run)
    panel_pass1(axes[1], args.run)
    panel_hacks(axes[2])
    fig.tight_layout(w_pad=3)
    out = os.path.join(RESULTS, "curves.png")
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
