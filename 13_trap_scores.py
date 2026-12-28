"""Milestone 4, step 2: score every window of every person with classifiers that never saw that person.

Run:  uv run python 13_trap_scores.py      (writes features/trap_scores.npz)
Training is exactly milestone 3's: main 1-back vs main 4-back, in the other 17 people. What is new is
that the left-out person's practice windows, and their main 2- and 3-back windows, get a score too.
No classifier ever trains on a practice window.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"          # one thread per worker, or the workers fight over the processor

import csv
import importlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupKFold

from common import HERE, PEOPLE

m3 = importlib.import_module("09_score")
with open(HERE / "features" / "trap_windows.csv") as f:
    windows = list(csv.DictReader(f))
person, run = (np.array([w[k] for w in windows]) for k in ("person", "run"))
level, place = (np.array([int(w[k]) for w in windows]) for k in ("level", "place"))
main14 = (run == "main") & np.isin(level, (1, 4))       # the only windows used for training
SAME_EVERYWHERE = {"Blink count": "blinks", "Big-blink count": "blinks_150", "Elapsed time": "start"}


def fit_and_score(job):
    """Scores for all of one person's windows, from a classifier trained on the other 17 people."""
    x, y, p = job                                 # y covers the main 1/4-back windows only, in order
    train = person[main14] != p
    xt, yt, wt = x[main14][train], y[train], person[main14][train]
    assert p not in wt and len(set(wt)) == len(PEOPLE) - 1, "the tested person leaked into training"
    best = 1
    if x.shape[1] > 1:                            # choose strictness inside the 17, as in milestone 3
        trial = np.zeros(len(m3.STRICTNESS))
        for a, b in GroupKFold(4).split(xt, yt, wt):
            assert not set(wt[a]) & set(wt[b])
            trial += [m3.per_person_auc(yt[b], m3.classifier(c).fit(xt[a], yt[a]).decision_function(xt[b]), wt[b]).mean()
                      for c in m3.STRICTNESS]
        best = m3.STRICTNESS[int(trial.argmax())]
    return m3.classifier(best).fit(xt, yt).decision_function(x[person == p])


def tables():
    """(blink handling, method, input table, labels). Blink counts and the clock don't depend on cleaning."""
    column = lambda k: np.array([float(w[k]) for w in windows])[:, None]
    out = [("all", name, column(k), m3.hard) for name, k in SAME_EVERYWHERE.items()]
    for version in ("raw", "patch", "ica"):
        f = np.load(HERE / "features" / f"trap_{version}.npz")
        forehead = [list(f["electrodes"]).index(e) for e in ("Fp1", "Fp2")]
        out += [(version, "Universal Brain", f["model"], m3.hard), (version, "Theta at Fz", np.log(f["theta"])[:, None], m3.hard),
                (version, "Forehead electrodes", f["bands"][:, forehead].reshape(len(person), -1), m3.hard),
                (version, "20-40 Hz power", f["fast"], m3.hard)]
        out += [(version, "Scrambled model", x, m3.hard) for x in f["scramble"].swapaxes(0, 1)]
        out += [(version, "Shuffled labels", f["model"], m3.shuffled_labels(s)) for s in range(m3.LABEL_SHUFFLES)]
    return out


if __name__ == "__main__":
    assert (person[main14] == m3.person).all() and ((level[main14] == 4) == m3.hard).all(), "row order differs from milestone 3"
    todo = tables()
    jobs = [(x, y, p) for _, _, x, y in todo for p in PEOPLE]
    with ProcessPoolExecutor(m3.WORKERS) as pool:
        parts = list(pool.map(fit_and_score, jobs, chunksize=2))
    n = len(PEOPLE)
    scores = np.stack([np.concatenate(parts[i * n:(i + 1) * n]) for i in range(len(todo))])
    assert np.isfinite(scores).all() and scores.shape[1] == len(person)
    np.savez(HERE / "features" / "trap_scores.npz", scores=scores, versions=[t[0] for t in todo], methods=[t[1] for t in todo])
    print("saved", scores.shape)
