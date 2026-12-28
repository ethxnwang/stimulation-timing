"""Milestone 3: did we treat the model unfairly, and does anything beat the blink count?

Run:  uv run python 10_stress_test.py [fair|blinks]      (no word = both, a few minutes)
These checks were chosen AFTER seeing the main result. Read them as checks, not as new results.
"""
import importlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from common import HERE, PEOPLE

s = importlib.import_module("09_score")
person, hard = s.person, s.hard


def load(version):
    return dict(np.load(HERE / "features" / f"{version}.npz"))


def minus_rest(f):
    """Each person measured from their own rest before the task, like Openwater's z-score."""
    return f["model"] - np.repeat(f["rest"].mean(1), [(person == p).sum() for p in PEOPLE], axis=0)


def own_scale(x):
    """Each person rescaled by their own windows. Generous: a live system can't know these yet."""
    x = x.reshape(len(x), -1).copy()
    for p in PEOPLE:
        x[person == p] = (x[person == p] - x[person == p].mean(0)) / x[person == p].std(0)
    return x


def same_person(x):
    """Train and test inside one person, on different stretches of about 40 s. Shows whether
    the levels can be told apart at all. The clock helps here, so it is not proof of effort."""
    out = []
    for p in PEOPLE:
        xp, yp = x[person == p], hard[person == p]
        stretch = np.concatenate([np.arange(21) // 5, 10 + np.arange(21) // 5])
        score = np.zeros(len(yp))
        for a, b in StratifiedGroupKFold(4).split(xp, yp, stretch):
            score[b] = s.classifier(1e-2).fit(xp[a], yp[a]).decision_function(xp[b])
        out.append(roc_auc_score(yp, score))
    return np.array(out)


def show(label, auc):
    mean, low, high = s.average_and_range(auc)
    print(f"  {label:52s} {mean:.2f} ({low:.2f} to {high:.2f})   {(auc > 0.5).sum():2d} of {len(auc)} people above 0.5")


def equal_blinks_auc(score, blinks):
    """AUC using only pairs of windows with the SAME number of blinks, so counting can't help."""
    out = []
    for p in PEOPLE:
        one, four = (person == p) & (hard == 0), (person == p) & (hard == 1)
        same = blinks[four][:, None] == blinks[one][None]
        gap = score[four][:, None] - score[one][None]
        out.append(((gap > 0) + 0.5 * (gap == 0))[same].mean() if same.sum() >= 20 else np.nan)
    return np.array(out)


def fair():
    f = {v: load(v) for v in ("raw", "patch", "ica")}
    flat = lambda x: x.reshape(len(x), -1)
    tests = {}
    for v, title in (("raw", "blinks in"), ("patch", "patch"), ("ica", "ICA")):
        tests |= {f"{title}: model, as in the main result": f[v]["model"], f"{title}: measured from own rest": minus_rest(f[v]),
                  f"{title}: rescaled within each person": own_scale(f[v]["model"]), f"{title}: fed upside-down EEG": f[v]["flipped"],
                  f"{title}: electrodes kept apart": flat(f[v]["by_electrode"]),
                  f"{title}: electrodes apart + rescaled": own_scale(f[v]["by_electrode"]),
                  f"{title}: 5 rhythms x 19 electrodes (no model)": flat(f[v]["bands"]),
                  f"{title}: 5 rhythms x 19, rescaled (no model)": own_scale(f[v]["bands"])}
    print("UNSEEN PERSON                                          average (95% range)")
    for label, auc in zip(tests, s.score_all([(x, hard) for x in tests.values()])):
        show(label, auc)
    print("LEVELS SWAPPED for a random half of the people, 20 times: slow drift is kept, any shared effect is destroyed")
    swapped = []
    for seed in range(20):
        swap = np.isin(person, np.random.default_rng(seed).permutation(PEOPLE)[:9])
        swapped.append(np.where(swap, 1 - hard, hard))
    for v in ("raw", "ica"):
        for name, x in (("model", f[v]["model"]), ("model, rescaled", own_scale(f[v]["model"])),
                        ("5 rhythms x 19, rescaled", own_scale(f[v]["bands"]))):
            means = [a.mean() for a in s.score_all([(x, y) for y in swapped])]
            print(f"  {v}: {name:46s} average {np.mean(means):.2f}, highest {max(means):.2f}")
    print("SAME PERSON, different stretches of time")
    for v in ("raw", "patch", "ica"):
        show(f"{v}: model", same_person(f[v]["model"]))
        show(f"{v}: scrambled model", np.mean([same_person(x) for x in f[v]["scramble"].swapaxes(0, 1)], axis=0))


def blinks():
    count = s.column("blinks")[:, 0]
    busy = np.zeros(len(count), int)                 # more blinks than usual for this person AND this level?
    for p in PEOPLE:
        for level in (0, 1):
            here = (person == p) & (hard == level)
            busy[here] = count[here] > np.median(count[here])
    names, jobs = [], []
    for v in ("raw", "patch", "ica"):
        f, m = load(v), s.methods(v)
        for name, x in (("model", f["model"]), ("model, rescaled", own_scale(f["model"])),
                        ("5 rhythms x 19, rescaled", own_scale(f["bands"])),
                        ("forehead electrodes", m["Forehead electrodes"][0]), ("theta", m["Theta at Fz"][0])):
            names.append((v, name))
            jobs += [(x, hard), (x, busy)]
    with s.ProcessPoolExecutor(s.WORKERS) as pool:
        scores = list(pool.map(s.held_out_scores, jobs))
    print("Can we still tell which windows have many blinks, comparing within one level? (0.5 = blink traces are gone)")
    for i, (v, name) in enumerate(names):
        auc = [np.mean([roc_auc_score(busy[k], scores[2 * i + 1][k]) for level in (0, 1)
                        if len(set(busy[k := (person == p) & (hard == level)])) == 2] or [np.nan]) for p in PEOPLE]
        show(f"{v}: {name}", np.array(auc)[np.isfinite(auc)])
    print("1-back vs 4-back, using only pairs of windows with the same number of blinks")
    for i, (v, name) in enumerate(names):
        auc = equal_blinks_auc(scores[2 * i], count)
        show(f"{v}: {name}", auc[np.isfinite(auc)])


if __name__ == "__main__":
    for part in sys.argv[1:] or ("fair", "blinks"):
        {"fair": fair, "blinks": blinks}[part]()
