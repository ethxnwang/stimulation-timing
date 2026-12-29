"""Milestone 5, extra: is the 8-electrode score special? Added AFTER seeing it (0.65), so it decides nothing.

Run:  uv run python 24_eight_doubts.py      (about 2 minutes, writes results/replay_eight_doubts.txt)
The same 8-second windows and scoring as 21_live_rescore.py, with 10 random sets of 8 of the 19 electrodes.
Also: do the model's scores simply follow the number of blinks?
"""
import importlib
import os
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from scipy.stats import spearmanr
from universal_brain import load_encoder

import live
from common import HERE, PEOPLE

features, replay, m3 = (importlib.import_module(n) for n in ("18_live_features", "19_replay", "09_score"))


def inputs(person):
    x, names, begin, _ = features.read(person)
    ends = np.load(features.FOLDER / f"{person}.npz")["train_ends"]
    return features.windows(live.scale_by_rest(live.model_signal(x), begin), ends), names


if __name__ == "__main__":
    data = replay.load()
    with ProcessPoolExecutor(5) as pool:
        got = list(pool.map(inputs, PEOPLE))
    names, x = got[0][1], np.concatenate([g[0] for g in got])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net, rng = load_encoder("tiny", device="eeg", progress=False).eval().to(device), np.random.default_rng(0)
    place, sets = features.positions(names), [np.sort(rng.choice(19, 8, replace=False)) for _ in range(10)]
    tables = [features.embed(net, x[:, s], place[:, s]) for s in sets]
    eight = np.concatenate([data[p]["model_eight_train"] for p in PEOPLE])
    full = np.concatenate([data[p]["model_full_train"] for p in PEOPLE])
    m3.WORKERS = 6
    with ProcessPoolExecutor(6) as pool:
        scores = list(pool.map(m3.held_out_scores, [(t, m3.hard) for t in [eight, full, *tables]]))
    blinks = np.concatenate([data[p]["blink_full_train"][1] for p in PEOPLE])
    follow = lambda s: np.mean([spearmanr(s[m3.person == p], blinks[m3.person == p])[0] for p in PEOPLE])
    auc = [m3.per_person_auc(m3.hard, s, m3.person).mean() for s in scores]
    lines = ["set                                          score   follows blinks (0 = not at all, 1 = perfectly)"]
    lines += [f"{n:44s} {a:.2f}    {follow(s):+.2f}" for n, a, s in zip(
        ["Core-8 stand-ins", "all 19", *(" ".join(names[i] for i in s) for s in sets)], auc, scores)]
    lines.append(f"10 random sets: {min(auc[2:]):.2f} to {max(auc[2:]):.2f}, average {np.mean(auc[2:]):.2f}; {sum(a >= auc[0] for a in auc[2:])} of 10 score at least as high")
    print("\n".join(lines))
    (HERE / "results" / "replay_eight_doubts.txt").write_text("\n".join(lines) + "\n")
