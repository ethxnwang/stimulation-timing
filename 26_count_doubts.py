"""Milestone 5, extra: does the main result depend on how pulses are counted? Added AFTER seeing it, so it decides nothing.

Run:  uv run python 26_count_doubts.py      (a few seconds, writes results/replay_count_doubts.txt)
"""
import importlib

import numpy as np

from common import HERE

r = importlib.import_module("22_replay_results")

if __name__ == "__main__":
    lines = ["Comparison B, 19 electrodes. Average (95% range), p from flipping people's signs"]
    show = lambda x, unit: "{:.2f} ({:.2f} to {:.2f})".format(*r.spread(x)) + f" {unit}, p={r.sign_flip(x):.3f}"
    get = lambda m: np.stack([r.column("full", "B", m, f"pulses_{n}") for n in (1, 2, 3, 4)])
    for m in r.METHODS:
        level, share = get(m), r.column("full", "B", m, "share_high")
        some, enough = level.sum(0) > 0, level.sum(0) >= 5
        lines.append(f"\n{m}")
        lines.append(f"  extra pulses in 3-/4-back than in 1-/2-back, per person: {show(level[2:].sum(0) - level[:2].sum(0), 'pulses')}")
        lines.append(f"  share above 50%, only people with pulses ({some.sum()}):      {show(share[some] - 0.5, '')}")
        lines.append(f"  share above 50%, only people with 5+ pulses ({enough.sum()}):   {show(share[enough] - 0.5, '')}")
        lines.append(f"  extra pulses in 4-back than in 1-back:                   {show(level[3] - level[0], 'pulses')}")
    gap = lambda a, b: (get(a)[2:].sum(0) - get(a)[:2].sum(0)) - (get(b)[2:].sum(0) - get(b)[:2].sum(0))
    lines.append(f"\nUniversal Brain minus theta rule, in extra high-load pulses: {show(gap('Universal Brain', 'Theta rule'), 'pulses')}")
    print("\n".join(lines))
    (HERE / "results" / "replay_count_doubts.txt").write_text("\n".join(lines) + "\n")
