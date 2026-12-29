"""Milestone 5, step 2: replay all 18 people and record every simulated pulse.

Run:  uv run python 19_replay.py      (1-2 minutes; writes results/replay_pulses.csv and replay_people.csv)
The design was fixed beforehand in results/replay_predictions.md. For each person, everything that has to be
learned (classifier, cutoff, blink size at Fz) comes from the other 17 people. Pulses are numbers in a table.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import importlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupKFold

import live
from common import HERE, PEOPLE

m3 = importlib.import_module("09_score")
SETS = {"full": "19 electrodes", "eight": "8 electrodes"}
METHODS = ("Theta rule", "Theta, 8 s", "Universal Brain", "Blink counter", "Elapsed time", "Random")
LEARNED = ("Universal Brain", "Blink counter", "Elapsed time")
PER_SESSION, PER_BLOCK, TARGET = 10, 5, 10.0
REPEATS = 200


def load():
    return {p: dict(np.load(HERE / "features" / "live" / f"{p}.npz")) for p in PEOPLE}


def allowed(d):
    """Every condition that doesn't depend on the method: rest finished, task running, no artifact, no freeze."""
    return np.isfinite(d["z"]) & (d["block"] > 0) & d["accepted"] & (d["z"] < live.CEILING) & ~d["frozen"]


def per_tick(values, d):
    """Values known at the whole seconds in d["ask"], each kept until the next one arrives."""
    second = np.arange(len(d["z"])) // live.TICK - int(d["ask"][0])
    out = np.full(len(d["z"]), np.nan)
    ok = (second >= 0) & (second < len(values))
    out[ok] = values[second[ok]]
    return out


def blink_size(data, electrodes, train):
    """Which row of the blink table to use. At Fz: the size that finds as many blinks as the forehead does."""
    if electrodes == "full":
        return 1                                              # 150 uV at the forehead
    ratio = np.median([data[q]["blink_eight_total"] / data[q]["blink_full_total"][1] for q in train], 0)
    return int(np.abs(ratio - 1).argmin())


def columns(d, method, electrodes, size):
    """One method's inputs: (at the training windows, at every second of the main run)."""
    if method == "Universal Brain":
        return d[f"model_{electrodes}_train"], d[f"model_{electrodes}"]
    if method == "Blink counter":
        return d[f"blink_{electrodes}_train"][size][:, None], d[f"blink_{electrodes}"][size][:, None]
    return d["train_ends"][:, None], d["ask"][:, None].astype(float)


def fit(x, y, who):
    """Milestone 3's classifier, with its strictness chosen inside these people only."""
    if x.shape[1] == 1:
        return 1
    trial = np.zeros(len(m3.STRICTNESS))
    for a, b in GroupKFold(4).split(x, y, who):
        trial += [m3.per_person_auc(y[b], m3.classifier(c).fit(x[a], y[a]).decision_function(x[b]), who[b]).mean() for c in m3.STRICTNESS]
    return m3.STRICTNESS[int(trial.argmax())]


def numbers(data, method, electrodes, test):
    """(the tested person's number per tick, the same for each training person).

    For a learned method, each training person is scored by a classifier that didn't train on them. Otherwise
    their numbers would look too good, and the cutoff set on them would be wrong for a new person.
    """
    train = [p for p in PEOPLE if p != test]
    if method == "Theta rule":
        return data[test]["z"], [data[q]["z"] for q in train]
    if method == "Theta, 8 s":
        return per_tick(data[test]["theta8"], data[test]), [per_tick(data[q]["theta8"], data[q]) for q in train]
    judge, x, _ = learn(data, method, electrodes, test)
    score = lambda people, p: per_tick(judge(people).decision_function(x[p][1]), data[p])
    return score(train, test), [score([r for r in train if r != q], q) for q in train]


def learn(data, method, electrodes, test):
    """(a function that trains a classifier on some people, everyone's inputs, the blink size chosen)."""
    train = [p for p in PEOPLE if p != test]
    size = blink_size(data, electrodes, train)
    x = {p: columns(data[p], method, electrodes, size) for p in PEOPLE}
    y = {p: m3.hard[m3.person == p] for p in PEOPLE}
    stack = lambda people: (np.concatenate([x[q][0] for q in people]), np.concatenate([y[q] for q in people]))
    who = np.concatenate([[q] * len(y[q]) for q in train])
    assert test not in who and len(set(who)) == len(PEOPLE) - 1, "the tested person leaked into training"
    strictness = fit(*stack(train), who)
    return lambda people: m3.classifier(strictness).fit(*stack(people)), x, size


def fair_cutoff(series, data, train):
    """The cutoff at which these 17 people average closest to 10 pulses, at most 5 per block."""
    gates = [allowed(data[q]) for q in train]
    pool = np.concatenate([s[g] for s, g in zip(series, gates)])
    options = np.unique(np.nanquantile(pool, np.linspace(0, 0.999, 80)))
    options = np.append(options - 1e-9, options[-1] + 1e-9)            # just below each value, so that a tie still fires
    mean = [np.mean([len(live.pulses(s, c, g, data[q]["block"], per_block=PER_BLOCK)) for s, g, q in zip(series, gates, train)]) for c in options]
    return options[int(np.abs(np.array(mean) - TARGET).argmin())]


def replay(job):
    """Every pulse for one person, one method, one set of electrodes: [(comparison, repeat, tick)], and the cutoffs."""
    electrodes, method, test = job
    data = load()
    train, d = [p for p in PEOPLE if p != test], data[test]
    if method == "Random":
        draw = lambda p, seed: per_tick(np.random.default_rng([seed, PEOPLE.index(p)]).random(len(data[p]["ask"])), data[p])
        mine = [draw(test, s) for s in range(REPEATS)]
        fair = np.mean([fair_cutoff([draw(q, 1000 + s) for q in train], data, train) for s in range(5)])
        natural = 0.5
    else:
        own, others = numbers(data, method, electrodes, test)
        mine, fair = [own], fair_cutoff(others, data, train)
        natural = live.TRIGGER if method.startswith("Theta") else 0.0       # log-odds of 0 means a probability of 0.5
    gate, found = allowed(d), []
    for repeat, own in enumerate(mine):
        found += [("A", repeat, t) for t in live.pulses(own, natural, gate, d["block"], per_session=PER_SESSION)]
        found += [("B", repeat, t) for t in live.pulses(own, fair, gate, d["block"], per_block=PER_BLOCK)]
    ready = {c: float((mine[0] > cut)[gate].mean()) for c, cut in (("A", natural), ("B", fair))}
    return found, {"A": natural, "B": float(fair)}, ready


def near_blink(d, seconds):
    """Was there a blink from 1 s before to 0.05 s after? Uses the look-ahead detector, only to describe."""
    gap = np.asarray(seconds)[:, None] - d["blinks_after"][None]
    return ((gap >= -0.05) & (gap <= 1.0)).any(1)


if __name__ == "__main__":
    data = load()
    # Theta only reads Fz, and time and chance read nothing, so 8 electrodes can't change those four.
    jobs = [(e, m, p) for e in SETS for m in METHODS for p in PEOPLE if e == "full" or m in ("Universal Brain", "Blink counter")]
    with ProcessPoolExecutor(8) as pool:
        done = dict(zip(jobs, pool.map(replay, jobs)))
    rows, people = [], []
    for e in SETS:
        for m in METHODS:
            for p in PEOPLE:
                found, cutoffs, ready = done.get((e, m, p)) or done["full", m, p]
                d, repeats = data[p], REPEATS if m == "Random" else 1
                gate = allowed(d)
                for c in "AB":
                    mine = [(r, t) for k, r, t in found if k == c]
                    ticks = np.array([t for _, t in mine], int)
                    level, near = d["block"][ticks], near_blink(d, ticks / live.TICK) if len(ticks) else np.zeros(0, bool)
                    share = [np.mean(level[[r == k for r, _ in mine]] >= 3) if any(r == k for r, _ in mine) else 0.5 for k in range(repeats)]
                    people.append({"electrodes": e, "comparison": c, "method": m, "person": p, "cutoff": round(cutoffs[c], 4),
                                   **{f"pulses_{n}": round((level == n).sum() / repeats, 3) for n in (1, 2, 3, 4)},
                                   "share_high": round(float(np.mean(share)), 4), "ready_share": round(ready[c], 4),
                                   "near_blink": round(float(near.mean()), 4) if len(near) else "",
                                   "near_blink_by_chance": round(float(near_blink(d, np.flatnonzero(gate) / live.TICK).mean()), 4)})
                    if m != "Random":
                        rows += [{"electrodes": e, "comparison": c, "method": m, "person": p, "level": int(n), "seconds": round(t / live.TICK, 2),
                                  "near_blink": int(b)} for t, n, b in zip(ticks, level, near)]
    for name, table in (("replay_pulses", rows), ("replay_people", people)):
        with open(HERE / "results" / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, table[0])
            w.writeheader()
            w.writerows(table)
    print(len(rows), "pulses saved")
