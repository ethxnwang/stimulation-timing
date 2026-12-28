"""Milestone 4: draw every person's trap score for every method, next to the check that doubts it.

Run:  uv run python 17_trap_plot.py      (writes results/trap.png)
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

t = importlib.import_module("14_trap_results")
d = importlib.import_module("16_trap_doubts")
BLUE, GREY = "#257de0", "#9a9a9a"                       # methods under test, checks on the code
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
READING = {                                             # rule fixed in advance, then what the later doubts add
    "Big-blink count": ("Passes, weakly", "some difficulty, some time"),
    "Forehead electrodes": ("Passes, but can't tell why", "rates EASY practice nearly as high"),
    "Blink count": ("Can't tell", "difficulty alone doesn't explain 0.66"),
    "20-40 Hz power": ("Can't tell", "people differ widely"),
    "Theta at Fz": ("Can't tell", ""),
    "Universal Brain": ("Passes by a hair: can't tell", "fails with ICA cleaning"),
    "Scrambled model": ("Check: near 0.5, as it should be", ""),
    "Shuffled labels": ("Check: near 0.5, as it should be", ""),
    "Elapsed time": ("Check: a pure clock scores 0", ""),
}


def average_rows(name, first, second):
    return np.mean([t.higher(r, first, second) for r in d.rows("raw", name)], axis=0)


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 8), sharey=True, gridspec_kw={"right": 0.76, "left": 0.13, "top": 0.8, "bottom": 0.09, "wspace": 0.16})
    panels = [(d.P(4), "THE TRAP\nPractice 4-back (hard, early) vs main 1-back (easy, later)", "main 1-back rated\nharder: fits time", "practice 4-back rated\nharder: fits difficulty"),
              (d.P(1), "DOUBT CHECK, added after seeing the trap\nPractice 1-back (easy, earliest) vs main 1-back (easy, later)", "main 1-back\nrated harder", "practice 1-back rated\nharder: NOT difficulty")]
    for ax, (first, title, left, right) in zip(axes, panels):
        ax.axvline(0.5, color=MUTED, lw=1.2, zorder=1)
        for x, words, side in ((0.47, left, "right"), (0.53, right, "left")):
            ax.text(x, -0.78, words, ha=side, va="center", fontsize=9, color=MUTED, linespacing=1.3)
        for y, name in enumerate(t.ORDER):
            auc = average_rows(name, first, t.block("main", 1))
            spread = np.random.default_rng(1).permutation(np.linspace(-0.22, 0.22, len(auc)))
            ax.scatter(auc, y + spread, s=42, color=BLUE if name in d.REAL else GREY, alpha=0.75, edgecolor="white", lw=0.8, zorder=2, clip_on=False)
            mean, low, high = t.average_and_range(auc)
            ax.plot([low, high], [y, y], color=INK, lw=2, zorder=3)
            ax.plot([mean, mean], [y - 0.3, y + 0.3], color=INK, lw=3, zorder=3)
            ax.text(1.04, y, f"{mean:.2f}", va="center", fontsize=11, color=INK, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10, linespacing=1.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_ylim(len(t.ORDER) - 0.5, -1.15)
    axes[0].set_yticks(range(len(t.ORDER)), t.ORDER, fontsize=11, color=INK)
    for y, name in enumerate(t.ORDER):
        verdict, why = READING[name]
        axes[1].text(1.17, y - (0.14 if why else 0), verdict, va="center", fontsize=10.5, color=INK, fontweight="bold" if name in d.REAL else "normal")
        axes[1].text(1.17, y + 0.2, why, va="center", fontsize=9.5, color=MUTED)
    fig.text(0.13, 0.955, "Three methods pass the trap, but none is a clean difficulty meter", fontsize=16, color=INK)
    fig.text(0.13, 0.918, "One dot per person (18), scored by a classifier that never saw them. Black tick = average, black bar = 95% range from redrawing people. Blinks left in.",
             fontsize=10, color=MUTED)
    fig.text(0.13, 0.025, "Score: how often the practice window is rated more \"4-back\" than the main 1-back window (0.5 = coin flip)", fontsize=10, color=MUTED)
    fig.savefig(t.HERE / "results" / "trap.png", dpi=140)
