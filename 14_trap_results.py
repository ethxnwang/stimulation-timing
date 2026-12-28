"""Milestone 4, step 3: does each method follow difficulty, or the clock?

Run:  uv run python 14_trap_results.py      (seconds; writes results/trap_scores.csv)
The main test and the rule for reading it were fixed first, in results/trap_predictions.md.
"""
import csv

import numpy as np
from sklearn.metrics import roc_auc_score

from common import HERE, PEOPLE

with open(HERE / "features" / "trap_windows.csv") as f:
    windows = list(csv.DictReader(f))
person, run = (np.array([w[k] for w in windows]) for k in ("person", "run"))
level, place = (np.array([int(w[k]) for w in windows]) for k in ("level", "place"))
ORDER = ["Big-blink count", "Forehead electrodes", "Blink count", "20-40 Hz power", "Theta at Fz", "Universal Brain",
         "Scrambled model", "Shuffled labels", "Elapsed time"]


def higher(score, first, second):
    """Per person: how often does a window from `first` outscore one from `second`? Ties count half."""
    out = []
    for p in PEOPLE:
        a, b = score[(person == p) & first], score[(person == p) & second]
        out.append(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))
    return np.array(out)


def block(which, n):
    return (run == which) & (level == n)


TESTS = {
    "milestone 3": lambda s: higher(s, block("main", 4), block("main", 1)),
    "trap": lambda s: higher(s, block("practice", 4), block("main", 1)),              # THE MAIN TEST
    "same level": lambda s: higher(s, block("main", 4), block("practice", 4)),
    "within block": lambda s: np.mean([higher(s, block("main", n) & (place > 10), block("main", n) & (place < 10))
                                       for n in (1, 2, 3, 4)], axis=0),
}


def average_and_range(x):
    boot = np.random.default_rng(0).choice(x, (10000, len(x))).mean(axis=1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def verdict(trap, before):
    _, low, high = average_and_range(trap)
    if low > 0.5:
        return "FOLLOWS DIFFICULTY"
    if high < 0.5:
        return "FOLLOWS TIME"
    return "CAN'T TELL" + (", but difficulty alone doesn't explain milestone 3" if average_and_range(trap - before)[2] < 0 else "")


def results():
    """(blink handling, method, test) -> one score per person, averaged over any repeats."""
    f = np.load(HERE / "features" / "trap_scores.npz")
    out = {}
    for v in ("raw", "patch", "ica"):
        for m in ORDER:
            rows = f["scores"][np.isin(f["versions"], (v, "all")) & (f["methods"] == m)]
            for name, test in TESTS.items():
                out[v, m, name] = np.mean([test(r) for r in rows], axis=0)
    return out


if __name__ == "__main__":
    r = results()
    with open(HERE / "results" / "model_scores.csv") as f:
        old = {(a[0], a[1]): np.array(a[2:], float) for a in list(csv.reader(f))[1:]}
    for (v, m), a in old.items():
        if m == "Shuffled labels":       # milestone 3 marked these against the shuffled answers, here it is the real ones
            continue
        assert np.abs(r[v, m, "milestone 3"] - a).max() < 0.02, f"{v} {m}: does not reproduce milestone 3"
    assert (r["raw", "Elapsed time", "trap"] == 0).all() and (r["raw", "Elapsed time", "same level"] == 1).all()
    print("checks passed: milestone 3 scores reproduced; elapsed time scores 0.00 in the trap for all 18 people")
    with open(HERE / "results" / "trap_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["blinks", "method", "test", *PEOPLE])
        w.writerows([*k, *v.round(4)] for k, v in r.items())
    show = lambda x: "{:.2f} ({:.2f}-{:.2f})".format(*average_and_range(x))
    for v in ("raw", "patch", "ica"):
        print(f"\n{v}\n{'':20s} {'milestone 3':17s} {'TRAP':17s} {'people>0.5':10s} {'trap minus m3':22s} {'main4>prac4':17s} {'late>early half':17s}")
        for m in ORDER:
            t = {n: r[v, m, n] for n in TESTS}
            d = average_and_range(t["trap"] - t["milestone 3"])
            print(f"{m:20s} {show(t['milestone 3'])} {show(t['trap'])}  {(t['trap'] > 0.5).sum():2d}      "
                  f" {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) {show(t['same level'])} {show(t['within block'])}  {verdict(t['trap'], t['milestone 3'])}")
