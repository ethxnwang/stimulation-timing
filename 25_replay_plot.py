"""Milestone 5, step 7: two pictures.

Run:  uv run python 25_replay_plot.py
results/replay.png        where every simulated pulse landed, for all 18 people and both comparisons
results/replay_eight.png  the share in high-load blocks with 19 and with 8 electrodes, one dot per person
"""
import csv
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, PEOPLE

r, replay = importlib.import_module("22_replay_results"), importlib.import_module("19_replay")
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHOWN = ("Theta rule", "Universal Brain", "Blink counter", "Elapsed time")
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "text.color": INK, "axes.edgecolor": AXIS,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9})
data = replay.load()
with open(HERE / "results" / "replay_pulses.csv") as f:
    pulses = [p for p in csv.DictReader(f) if p["electrodes"] == "full"]


def raster():
    fig, axes = plt.subplots(2, 4, figsize=(13, 10), sharex=True, sharey=True)
    titles = {"A": "A. As built: at most 10 pulses per session", "B": "B. Fair budget (main test): at most 5 pulses per block, cutoffs set on the other 17 people"}
    for row, c in enumerate("AB"):
        for ax, m in zip(axes[row], SHOWN):
            ax.axvspan(2, 4, color="#f0f0f0", lw=0)
            for i, p in enumerate(PEOPLE):
                ax.axhline(i, color=GRID, lw=0.6, zorder=1)
                x = []
                for q in pulses:                              # every block drawn equally wide
                    if (q["comparison"], q["method"], q["person"]) == (c, m, p):
                        start, end, _ = data[p]["bounds"][int(q["level"]) - 1]
                        x.append(int(q["level"]) - 1 + (float(q["seconds"]) - start) / (end - start))
                if x:
                    ax.vlines(x, i - 0.33, i + 0.33, color=BLUE, lw=1.6, zorder=3)
                else:
                    ax.text(0.06, i, "no pulses", va="center", fontsize=7, color=MUTED, zorder=3,
                            bbox={"fc": "white", "ec": "none", "pad": 0.8})
            for edge in (1, 2, 3):
                ax.axvline(edge, color=AXIS, lw=0.8, zorder=2)
            mean, low, high = r.spread(r.column("full", c, m, "share_high"))
            ax.set_title(f"{m}\n", fontsize=11, fontweight="bold", loc="left", color=INK, pad=4)
            ax.text(0, 1.012, f"{mean:.0%} in high-load blocks ({low:.0%} to {high:.0%})", transform=ax.transAxes, fontsize=9, color=MUTED)
            ax.set(xlim=(0, 4), ylim=(17.6, -0.6), xticks=[0.5, 1.5, 2.5, 3.5], yticks=range(18))
            ax.set_xticklabels(["1-back", "2-back", "3-back", "4-back"])
            ax.set_yticklabels([p[4:] for p in PEOPLE], fontsize=7.5)
            ax.tick_params(length=0, labelbottom=True)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[row, 0].set_ylabel("Person")
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.075, hspace=0.36, wspace=0.07)
    for row, c in enumerate("AB"):
        fig.text(0.05, axes[row, 0].get_position().y1 + 0.043, titles[c], fontsize=12, color=INK)
    fig.text(0.05, 0.965, "Where every simulated pulse landed", fontsize=16, fontweight="bold")
    fig.text(0.05, 0.942, "One line per pulse, one row per person, time runs left to right. Shaded = high-load blocks. "
             "Percentages: average of 18 people (95% range); firing blindly in B gives 50%.", color=MUTED)
    fig.text(0.05, 0.022, "Recorded data and simulation only. High-load blocks always come last, so a plain clock wins B: this picture cannot show that a method detects effort.\n"
             "People with no pulses count as 50%.", color=MUTED)
    fig.savefig(HERE / "results" / "replay.png", dpi=150, facecolor="white")


def eight():
    fig, ax = plt.subplots(figsize=(9, 5.2))
    rng = np.random.default_rng(1)
    for i, m in enumerate(SHOWN):
        for e, colour, shift in (("full", BLUE, -0.19), ("eight", ORANGE, 0.19)):
            x = r.column(e, "B", m, "share_high") * 100
            mean, low, high = r.spread(x)
            y = i + shift
            ax.scatter(x, y + rng.uniform(-0.09, 0.09, 18), s=26, color=colour, alpha=0.4, lw=0, zorder=2)
            ax.plot([low, high], [y, y], color=INK, lw=2, zorder=3)
            ax.scatter([mean], [y], s=80, color=colour, edgecolor="white", lw=1.6, zorder=4)
            ax.text(104, y, f"{mean:.0f}%", va="center", fontsize=10)
    ax.axvline(50, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(50, -0.56, "firing blindly", ha="center", fontsize=8.5, color=MUTED, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.set(xlim=(-3, 113), ylim=(3.6, -0.7), yticks=range(4), xticks=range(0, 101, 25), xlabel="Share of a person's pulses in 3-back and 4-back (%)")
    ax.set_yticklabels(["Theta rule\n(only uses Fz: identical)", "Universal Brain", "Blink counter\n(moves from forehead to Fz)", "Elapsed time\n(no EEG: identical)"], color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    for k, (label, colour) in enumerate((("19 electrodes", BLUE), ("8 electrodes", ORANGE))):
        fig.text(0.235 + 0.16 * k, 0.845, "●", color=colour, fontsize=12, va="center")
        fig.text(0.255 + 0.16 * k, 0.845, label, fontsize=10, va="center")
    fig.text(0.56, 0.845, "small dot = one person, big dot = average, line = 95% range", fontsize=8.5, color=MUTED, va="center")
    fig.text(0.02, 0.945, "Using 8 electrodes makes no clear difference", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.9, "Comparison B (fair budget). Stand-ins for the missing positions: O1 for PO7, O2 for PO8, average of Pz, O1 and O2 for POz.", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.235, right=0.98, top=0.81, bottom=0.11)
    fig.savefig(HERE / "results" / "replay_eight.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    raster()
    eight()
