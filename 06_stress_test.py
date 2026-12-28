"""Milestone 2: could our "theta does not rise" answer be a mistake?

Run:  uv run python 06_stress_test.py      (about 10 s)
Test 1 changes how small a dip counts as a blink. A trustworthy answer should not move much.
Test 2 plants a fake theta rise in the EEG during main 4-back. If we can't find a planted
rise, then finding nothing in the real data would mean nothing.
Test 3 is tougher: real rises differ between people. We invent 18 new people many times,
using the spread we really measured, and count how often a rise would be noticed.
"""
import importlib

import numpy as np
from scipy.stats import wilcoxon

compare = importlib.import_module("05_compare")


def chance_of_noticing(measured, rise, uneven, repeats=2000):
    """uneven = how much the rise differs between people (0 = the same in everyone)."""
    rng = np.random.default_rng(0)
    noise = np.log1p(measured / 100)
    noise = noise - noise.mean()
    new = rng.choice(noise, (repeats, len(noise))) + np.log1p(rise) + rng.normal(0, uneven, (repeats, len(noise)))
    return (wilcoxon(new, axis=1).pvalue < 0.05).mean()


if __name__ == "__main__":
    print("main 4-back vs main 1-back, blinks cut out")
    tests = {"the real data": (100, 1.0), "blink cutoff 70 uV, not 100": (70, 1.0), "blink cutoff 150 uV, not 100": (150, 1.0),
             "blink cutoff 200 uV, not 100": (200, 1.0), "planted 10% rise": (100, 1.1), "planted 20% rise": (100, 1.2)}
    changes = [compare.change(rows, "theta_blinkfree", ("main", 4), ("main", 1))
               for rows in compare.theta.everyone(*tests.values())]
    for label, percent in zip(tests, changes):
        compare.report(label, percent)
    measured = changes[0]
    print("chance of noticing an average rise, if it is...   the same in everyone / uneven / very uneven")
    for rise in (0.1, 0.2, 0.3):
        print(f"  {rise:.0%} rise:", " / ".join(f"{chance_of_noticing(measured, rise, u):.0%}" for u in (0, 0.15, 0.2)))
