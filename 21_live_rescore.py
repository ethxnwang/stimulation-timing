"""Milestone 5, step 4: milestone 3's score again, but with the live (past-only) preparation.

Run:  uv run python 21_live_rescore.py      (writes results/live_rescore.txt)
Same windows, same people, same classifier as 09_score.py. Only the preparation differs.
"""
import csv
import importlib
import sys

import numpy as np

from common import HERE, PEOPLE

sys.path.insert(0, str(HERE.parent / ".claude/skills/check-leakage/scripts"))
from leakage import check_people, check_test_data_unseen

m3, replay = importlib.import_module("09_score"), importlib.import_module("19_replay")

if __name__ == "__main__":
    data = replay.load()
    every = lambda key: np.concatenate([data[p][key] for p in PEOPLE])
    new = {"Universal Brain, 19 electrodes": every("model_full_train"), "Universal Brain, 8 electrodes": every("model_eight_train"),
           "Theta, 8 s": every("theta8_train")[:, None],
           "Blink counter (150 uV, fading)": np.concatenate([data[p]["blink_full_train"][1] for p in PEOPLE])[:, None]}
    old = {r["method"]: np.array([float(r[p]) for p in PEOPLE]) for r in csv.DictReader(open(HERE / "results" / "model_scores.csv")) if r["blinks"] == "raw"}
    pair = dict(zip(new, ("Universal Brain", "Universal Brain", "Theta at Fz", "Big-blink count")))
    lines = [f"{'':32s} live prep (95% range)     milestone 3   change (95% range)"]
    for name, auc in zip(new, m3.score_all([(x, m3.hard) for x in new.values()])):
        a, b = m3.average_and_range(auc), m3.average_and_range(auc - old[pair[name]])
        lines.append(f"{name:32s} {a[0]:.2f} ({a[1]:.2f} to {a[2]:.2f})     {old[pair[name]].mean():.2f}          {b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f})")
    print("\n".join(lines))
    (HERE / "results" / "live_rescore.txt").write_text("\n".join(lines) + "\n")
    check_people(PEOPLE[1:], PEOPLE[:1])
    check_test_data_unseen(lambda x, y: m3.held_out_scores((x, y)), new["Universal Brain, 19 electrodes"], m3.hard, m3.person, tries=1)
