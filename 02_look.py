"""Milestone 1: look at one person's EEG, and at when each n-back level happened.

Run:  uv run python 02_look.py      (writes two pictures into results/)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, find_blocks, frozen_samples, load_eeg, load_events

LEVEL_COLORS = {1: "#cde2fb", 2: "#9ec5f4", 3: "#5598e7", 4: "#256abf"}      # darker = harder
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#1f3f66"
SHOW = {"FP1": "FP1 (forehead)", "Fz": "Fz (front)", "Cz": "Cz (top)", "Pz": "Pz (back-top)", "O1": "O1 (back)"}


def plot_session(clean, blocks):
    fz = clean.get_data(["Fz"])[0] * 1e6
    fig, ax = plt.subplots(figsize=(12, 3.8))
    for start, end, level, practice in blocks:
        ax.axvspan(start / 60, end / 60, color=LEVEL_COLORS[level], alpha=0.75, lw=0)
        ax.text((start + end) / 120, 218, str(level) if practice else f"{level}-back", ha="center", color=INK, fontsize=10)
    for practice, name in ((True, "PRACTICE"), (False, "MAIN RUN")):
        b = [x for x in blocks if x[3] == practice]
        ax.text((b[0][0] + b[-1][1]) / 120, 250, name, ha="center", color=MUTED, fontsize=9)
    ax.plot(clean.times / 60, fz, lw=0.25, color=LINE)
    ax.set(xlim=(0, clean.times[-1] / 60), ylim=(-205, 205), xlabel="minutes", ylabel="Fz voltage (µV)")
    ax.set_title("One person's whole session: difficulty only ever goes up", loc="left", pad=42, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "session.png", dpi=140)


def plot_ten_seconds(raw, clean, start, level):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    # gap = µV between rows. The raw side needs far more room, so each side gets its own scale bar.
    for ax, rec, gap, title in ((axes[0], raw, 700, "Raw, as recorded"), (axes[1], clean, 200, "Same 10 s, keeping only 1–40 Hz")):
        x = rec.get_data(list(SHOW), tmin=start, tmax=start + 10) * 1e6
        for row, v in enumerate(x):
            ax.plot(np.arange(v.size) / 250, v - np.median(v) - row * gap, lw=0.7, color=LINE)
        ax.set_title(title, loc="left", color=INK)
        ax.set(xlabel=f"seconds (from {start:.0f} s into the session, main {level}-back)", xlim=(0, 10))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([-i * gap for i in range(len(SHOW))], list(SHOW.values()) if rec is raw else [""] * len(SHOW))
        ax.plot([10.15, 10.15], [-gap, -gap + gap / 2], color=INK, lw=2, clip_on=False)
        ax.text(10.25, -gap * 0.75, f"{gap // 2} µV", va="center", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "ten_seconds.png", dpi=140)


if __name__ == "__main__":
    raw = load_eeg()
    blocks = find_blocks(load_events())
    # This filter uses past AND future samples. Fine for looking, not for milestone 5.
    clean = raw.copy().filter(1, 40)

    print(f"{len(raw.ch_names)} electrodes, {raw.info['sfreq']:.0f} samples/s, {raw.times[-1] / 60:.1f} minutes")
    print(f"typical size after filtering: {np.median(clean.get_data().std(axis=1)) * 1e6:.0f} µV")
    print(f"frozen (dropped data): {frozen_samples(raw).mean():.1%} of the recording")
    for start, end, level, practice in blocks:
        print(f"  {'practice' if practice else 'main':8s} {level}-back  {start:6.1f} -> {end:6.1f} s  ({end - start:.0f} s)")

    (HERE / "results").mkdir(exist_ok=True)
    plot_session(clean, blocks)
    main_1back = next(b for b in blocks if b[2] == 1 and not b[3])
    plot_ten_seconds(raw, clean, main_1back[0] + 30, 1)
