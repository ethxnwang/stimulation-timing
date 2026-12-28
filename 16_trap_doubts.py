"""Milestone 4, step 5: attack the methods that passed the trap.

Run:  uv run python 16_trap_doubts.py      (seconds)
Every check here was chosen AFTER seeing the trap result. Read them as doubts, not as new findings.
"""
import importlib

import numpy as np
from scipy.stats import wilcoxon

t = importlib.import_module("14_trap_results")
P, M = (lambda n: t.block("practice", n)), (lambda n: t.block("main", n))
blinks = np.array([int(w["blinks"]) for w in t.windows])
f = np.load(t.HERE / "features" / "trap_scores.npz")
REAL = t.ORDER[:6]


def rows(v, m):
    return f["scores"][np.isin(f["versions"], (v, "all")) & (f["methods"] == m)]


def equal_blinks(score, first, second, at_least=10):
    """Like higher(), but only for pairs of windows with the same blink count, so counting can't help."""
    out = []
    for p in t.PEOPLE:
        a, b = (t.person == p) & first, (t.person == p) & second
        same = blinks[a][:, None] == blinks[b][None]
        gap = score[a][:, None] - score[b][None]
        out.append(((gap > 0) + 0.5 * (gap == 0))[same].mean() if same.sum() >= at_least else np.nan)
    return np.array(out)[np.isfinite(out)]


def flip_p(x, n=20000):
    """How often would 18 coin-flip people average this far from 0.5?"""
    gap = x - 0.5
    luck = (np.random.default_rng(0).choice([-1, 1], (n, len(gap))) * gap).mean(axis=1)
    return ((np.abs(luck) >= abs(gap.mean()) - 1e-12).sum() + 1) / (n + 1)


show = lambda x: "{:.2f} ({:.2f}-{:.2f})".format(*t.average_and_range(x))
if __name__ == "__main__":
    for v in ("raw", "patch", "ica"):
        print(f"\n{v}\n{'':20s} {'trap p':7s} {'prac1>main1':17s} {'trap minus that':23s} {'prac4>prac1':17s} {'trap, equal blinks':17s}")
        for m in REAL:
            s = rows(v, m)[0]
            trap, easy = t.higher(s, P(4), M(1)), t.higher(s, P(1), M(1))
            d = t.average_and_range(trap - easy)
            e = equal_blinks(s, P(4), M(1))
            print(f"{m:20s} {flip_p(trap):.3f}   {show(easy)}  {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f})  {show(t.higher(s, P(4), P(1)))}  {show(e)} n={len(e)}")
    print("\nTypical score of each block, in each person's own spreads (blinks in, average of 18 people)")
    print(f"{'':20s}" + "".join(f"  prac{n}" for n in range(1, 5)) + "".join(f"  main{n}" for n in range(1, 5)))
    for m in REAL:
        s = rows("raw", m)[0].copy()
        for p in t.PEOPLE:
            here = t.person == p
            s[here] = (s[here] - s[here & (t.run == "main")].mean()) / s[here & (t.run == "main")].std()
        print(f"{m:20s}" + "".join(f"  {np.mean([s[(t.person == p) & b(n)].mean() for p in t.PEOPLE]):+.2f}" for b in (P, M) for n in range(1, 5)))
