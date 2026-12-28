"""Milestone 3, step 3: can each method tell 4-back from 1-back in a person it has never seen?

Run:  uv run python 09_score.py      (1-2 minutes, writes results/model_scores.csv)
Leave one person out: train on 17 people, test on the 18th, and repeat for all 18.
AUC, one per person: pick one 1-back and one 4-back window at random. How often does the
4-back window get the higher score? 0.5 = guessing, 1.0 = always.
"""
import csv
import importlib
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import HERE, PEOPLE

warnings.filterwarnings("ignore")
STRICTNESS = (1e-4, 1e-3, 1e-2, 1e-1, 1)      # small = keep the weights small, which helps against overfitting
LABEL_SHUFFLES = 10
TITLES = {"raw": "BLINKS LEFT IN", "patch": "BLINKS SUBTRACTED (patch: hides them best from theta)",
          "ica": "BLINKS SUBTRACTED (ICA: hides them best from the model)"}      # see 10_stress_test.py
WORKERS = int(os.environ.get("WORKERS", 8))
windows = importlib.import_module("08_embed").load_windows()
person = np.array([w["person"] for w in windows])
hard = np.array([w["level"] == "4" for w in windows]).astype(int)


def column(name):
    return np.array([float(w[name]) for w in windows])[:, None]


def classifier(c):
    # The scaler sits inside the pipeline, so it only ever sees the training people.
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def per_person_auc(y, score, who):
    return np.array([roc_auc_score(y[who == p], score[who == p]) for p in np.unique(who)])


def held_out_scores(job):
    """A score for every window, always from a classifier that never saw that window's person."""
    x, y = job
    score = np.full(len(y), np.nan)
    for p in PEOPLE:
        train, test = person != p, person == p
        assert not set(person[train]) & set(person[test]), "the same person is in both groups"
        if x.shape[1] == 1:
            best = 1                          # with one input, strictness can't change the ranking
        else:                                 # choose strictness using the 17 training people only
            xt, yt, wt = x[train], y[train], person[train]
            trial = np.zeros(len(STRICTNESS))
            for a, b in GroupKFold(4).split(xt, yt, wt):
                assert not set(wt[a]) & set(wt[b])
                trial += [per_person_auc(yt[b], classifier(c).fit(xt[a], yt[a]).decision_function(xt[b]), wt[b]).mean()
                          for c in STRICTNESS]
            best = STRICTNESS[int(trial.argmax())]
        score[test] = classifier(best).fit(x[train], y[train]).decision_function(x[test])
    assert np.isfinite(score).all()
    return score


def shuffled_labels(seed):
    """Swap labels around within each person, so there is truly nothing to find."""
    rng, y = np.random.default_rng(seed), hard.copy()
    for p in PEOPLE:
        y[person == p] = rng.permutation(y[person == p])
    return y


def score_all(jobs):
    """AUC per person for many (inputs, labels) pairs at once."""
    with ProcessPoolExecutor(WORKERS) as pool:
        return [per_person_auc(y, s, person) for (_, y), s in zip(jobs, pool.map(held_out_scores, jobs))]


def average_and_range(auc):
    """Average over people, with a 95% range from redrawing the 18 PEOPLE (not the windows)."""
    boot = np.random.default_rng(0).choice(auc, (10000, len(auc))).mean(axis=1)
    return auc.mean(), *np.percentile(boot, [2.5, 97.5])


def methods(version):
    """name -> list of input tables. Where there are several (shuffles), their AUCs are averaged."""
    f = np.load(HERE / "features" / f"{version}.npz")
    forehead = [list(f["electrodes"]).index(e) for e in ("Fp1", "Fp2")]
    return {
        "Universal Brain": [f["model"]],
        "Theta at Fz": [np.log(f["theta"])[:, None]],
        "Blink count": [column("blinks")],
        "Big-blink count": [column("blinks_150")],
        "Forehead electrodes": [f["bands"][:, forehead].reshape(len(hard), -1)],
        "20-40 Hz power": [f["fast"]],
        "Scrambled model": list(f["scramble"].swapaxes(0, 1)),
        "Elapsed time": [column("start")],
    }


if __name__ == "__main__":
    jobs, names = [], []
    for version in TITLES:
        tables = methods(version)
        for name, xs in tables.items():
            jobs += [(x, hard) for x in xs]
            names += [(version, name)] * len(xs)
        jobs += [(tables["Universal Brain"][0], shuffled_labels(s)) for s in range(LABEL_SHUFFLES)]
        names += [(version, "Shuffled labels")] * LABEL_SHUFFLES
    scores = score_all(jobs)
    table = {n: np.mean([s for s, m in zip(scores, names) if m == n], axis=0) for n in dict.fromkeys(names)}

    with open(HERE / "results" / "model_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["blinks", "method", *PEOPLE])
        w.writerows([v, n, *a.round(4)] for (v, n), a in table.items())
    for version, title in TITLES.items():
        print(f"\n{title}\n{'':21s} average (95% range)    people above 0.5   model minus this (95% range)     p")
        model = table[version, "Universal Brain"]
        for (v, name), auc in table.items():
            if v == version:
                mean, low, high = average_and_range(auc)
                line = f"{name:21s} {mean:.2f} ({low:.2f} to {high:.2f})     {(auc > 0.5).sum():2d} of 18"
                if name != "Universal Brain":
                    d, dl, dh = average_and_range(model - auc)
                    line += f"          {d:+.2f} ({dl:+.2f} to {dh:+.2f})       {wilcoxon(model - auc).pvalue:.3f}"
                print(line)
