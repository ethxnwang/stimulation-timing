"""Milestone 2: does theta rise with n-back level, and is it only blinks?

Run:  uv run python 05_compare.py      (writes two pictures into results/)
Each block is summed up by its MEDIAN theta, so one huge glitch can't decide the answer.
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, wilcoxon

from common import HERE, PEOPLE

theta = importlib.import_module("04_theta")      # a file name starting with a digit needs this
ORANGE, BLUE = "#f47230", "#257de0"              # with blinks, blink-free
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAIN = [("main", n) for n in (1, 2, 3, 4)]
CHECKS = [
    ("Harder, later, more blinks:\nmain 4-back vs main 1-back", ("main", 4), ("main", 1)),
    ("Harder but EARLIER, similar blinks:\npractice 4-back vs main 1-back", ("practice", 4), ("main", 1)),
    ("Same level, later, more blinks:\nmain 4-back vs practice 4-back", ("main", 4), ("practice", 4)),
]


def column(rows, name, block):
    """One number per person, in the order of PEOPLE, for a block such as ("main", 4)."""
    found = {r["person"]: r[name] for r in rows if (r["run"], r["level"]) == block}
    return np.array([found[p] for p in PEOPLE])


def change(rows, name, a, b):
    """Percent change in theta going from block b to block a. The baseline cancels out here."""
    return (column(rows, name, a) / column(rows, name, b) - 1) * 100


def report(label, percent):
    logs = np.log1p(percent / 100)
    boot = np.median(np.random.default_rng(0).choice(logs, (5000, len(logs))), axis=1)
    low, high = np.expm1(np.percentile(boot, [2.5, 97.5])) * 100
    print(f"  {label:34s} middle person {np.median(percent):+6.1f}%  (95% interval for the middle: {low:+.0f}% to {high:+.0f}%)"
          f"  up in {(percent > 0).sum():2d}/{len(percent)}  p={wilcoxon(logs).pvalue:.3f}")


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_levels(rows):
    fig, axes = plt.subplots(3, 6, figsize=(13, 7.6), sharex=True, sharey=True)
    for i, (ax, person) in enumerate(zip(axes.flat, PEOPLE)):
        for name, color, label in (("z", ORANGE, "all data"), ("z_blinkfree", BLUE, "blinks cut out")):
            y = [column(rows, name, b)[i] for b in MAIN]
            ax.axhline(column(rows, name.replace("z", "z_rest"), ("main", 1))[i], color=color, lw=1.2, ls=":", alpha=0.8)
            ax.plot([1, 2, 3, 4], y, color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=label)
        tidy(ax)
        ax.set_title(person, loc="left", fontsize=10, color=INK)
        ax.set_xticks([1, 2, 3, 4])
    fig.supxlabel("n-back level in the main run (4 = hardest, and always last)", color=MUTED, fontsize=10)
    fig.supylabel("typical theta z at Fz (dotted line = typical moment at rest)", color=MUTED, fontsize=10)
    fig.suptitle("Theta climbs with level in a few people, but much less once blinks are cut out",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 0.955), fontsize=10)
    fig.tight_layout(rect=(0.005, 0, 1, 0.96))
    fig.savefig(HERE / "results" / "theta_by_level.png", dpi=140)


def plot_blink_check(rows):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    jitter = np.linspace(-0.11, 0.11, len(PEOPLE))
    for x, (_, a, b) in enumerate(CHECKS):
        pair = [change(rows, name, a, b) for name in ("theta", "theta_blinkfree")]
        ax.plot([x - 0.18 + jitter, x + 0.18 + jitter], pair, color=AXIS, lw=0.8, zorder=1)      # same person
        for shift, name, color, label in ((-0.18, "theta", ORANGE, "all data"), (0.18, "theta_blinkfree", BLUE, "blinks cut out")):
            y = change(rows, name, a, b)
            ax.scatter(x + shift + jitter, y, s=42, color=color, edgecolor="white", lw=1, label=label if x == 0 else None, zorder=3)
            ax.plot([x + shift - 0.15, x + shift + 0.15], [np.median(y)] * 2, color=INK, lw=2, zorder=4)
            ax.text(x + shift, -88, f"up in {(y > 0).sum()}\nof {len(y)}", ha="center", va="center", fontsize=9, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    tidy(ax)
    ax.set_xticks(range(3), [c[0] for c in CHECKS], color=INK)
    ax.set_ylim(-100, None)
    ax.set_ylabel("change in theta power (%)", color=MUTED)
    ax.set_title("Big theta rises shrink once blinks are cut out (one dot per person, black line = middle person)", loc="left", color=INK, fontsize=13, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "blink_check.png", dpi=140)


if __name__ == "__main__":
    rows = theta.everyone()
    for name, title in (("theta", "ALL DATA"), ("theta_blinkfree", "BLINKS CUT OUT")):
        print(title)
        for label, a, b in CHECKS:
            report(label.split("\n")[1], change(rows, name, a, b))
        for level in (2, 3):
            report(f"main {level}-back vs main 1-back", change(rows, name, ("main", level), ("main", 1)))
        report("main 1-back vs practice 1-back", change(rows, name, ("main", 1), ("practice", 1)))
        slope = np.log([column(rows, name, b) for b in MAIN]).T @ [-1.5, -0.5, 0.5, 1.5]
        print(f"  theta trends upward over main 1-2-3-4 in {(slope > 0).sum()}/{len(slope)}  p={wilcoxon(slope).pvalue:.3f}")
        more_blinks = column(rows, "blinks_per_min", ("main", 4)) - column(rows, "blinks_per_min", ("main", 1))
        r = spearmanr(more_blinks, change(rows, name, ("main", 4), ("main", 1)))
        print(f"  people whose blinks rose more also had theta rise more: correlation {r.statistic:.2f}  p={r.pvalue:.3f}")
    both = [np.log1p(change(rows, name, ("main", 4), ("main", 1)) / 100) for name in ("theta", "theta_blinkfree")]
    print(f"cutting blinks shrinks each person's 4-back vs 1-back change: p={wilcoxon(both[0] - both[1]).pvalue:.3f}")
    for name in ("fire_%", "fire_%_blinkfree"):
        print(f"{name:17s} middle person, main 1-2-3-4:", *(f"{np.median(column(rows, name, b)):.1f}" for b in MAIN),
              f" 4 vs 1 p={wilcoxon(column(rows, name, MAIN[3]) - column(rows, name, MAIN[0])).pvalue:.3f}")
    (HERE / "results").mkdir(exist_ok=True)
    plot_levels(rows)
    plot_blink_check(rows)
