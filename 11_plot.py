"""Milestone 3: draw every person's score for every method.

Run:  uv run python 11_plot.py      (needs results/model_scores.csv, writes results/model_vs_theta.png)
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE

BLUE, GREY = "#257de0", "#9a9a9a"                 # the model, everything it is compared with
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PANELS = {"raw": "Blinks left in", "patch": "Blinks subtracted, method 1 (patch)\nhides them best from theta",
          "ica": "Blinks subtracted, method 2 (ICA)\nhides them best from the model"}
NOTES = {"Theta at Fz": "Openwater's signal", "Big-blink count": "over 150 µV only", "Forehead electrodes": "simple band power",
         "20-40 Hz power": "often muscle", "Scrambled model": "learning destroyed", "Elapsed time": "wins by design: 4-back is always last",
         "Shuffled labels": "nothing to find"}


def average_and_range(auc):
    """Average over people, with a 95% range from redrawing the 18 people."""
    boot = np.random.default_rng(0).choice(auc, (10000, len(auc))).mean(axis=1)
    return auc.mean(), *np.percentile(boot, [2.5, 97.5])


if __name__ == "__main__":
    with open(HERE / "results" / "model_scores.csv") as f:
        scores = {(r[0], r[1]): np.array(r[2:], float) for r in list(csv.reader(f))[1:]}
    names = list(dict.fromkeys(name for _, name in scores))
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.2), sharex=True, sharey=True)
    for ax, (version, title) in zip(axes, PANELS.items()):
        ax.axvline(0.5, color=MUTED, lw=1.2, zorder=1)
        ax.text(0.5, -0.72, "guessing", ha="center", va="center", fontsize=9, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        for y, name in enumerate(names):
            auc = scores[version, name]
            color = BLUE if name == "Universal Brain" else GREY
            spread = np.random.default_rng(1).permutation(np.linspace(-0.2, 0.2, len(auc)))
            ax.scatter(auc, y + spread, s=38, color=color, alpha=0.75, edgecolor="white", lw=0.8, zorder=2)
            mean, low, high = average_and_range(auc)
            ax.plot([low, high], [y, y], color=INK, lw=2, zorder=3)
            ax.plot([mean, mean], [y - 0.3, y + 0.3], color=INK, lw=3, zorder=3)
            ax.text(1.07, y, f"{mean:.2f}", va="center", fontsize=11, color=INK,
                    fontweight="bold" if name == "Universal Brain" else "normal")
        ax.text(1.07, -0.72, "average", va="center", ha="left", fontsize=9, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_ylim(len(names) - 0.5, -1)
    axes[0].set_yticks(range(len(names)), [f"{n}\n{NOTES[n]}" if n in NOTES else n for n in names], fontsize=10, color=INK)
    fig.supxlabel("AUC on a person the method never saw (1.0 = always ranks 4-back above 1-back)", fontsize=10, color=MUTED)
    fig.suptitle("On people it has never seen, the model is close to guessing, and a blink counter beats it",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.text(0.01, 0.925, "One dot per person (18). Black tick = average. Black bar = 95% range, from redrawing people.",
             fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 0.985, 0.93), w_pad=4)
    fig.savefig(HERE / "results" / "model_vs_theta.png", dpi=140)
