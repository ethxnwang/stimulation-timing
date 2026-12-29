"""Milestone 5, step 5: summarise the replay. People are the unit, never pulses.

Run:  uv run python 22_replay_results.py      (a few seconds, writes results/replay_results.txt)
"""
import csv

import numpy as np

from common import HERE, PEOPLE

METHODS = ("Theta rule", "Theta, 8 s", "Universal Brain", "Blink counter", "Elapsed time", "Random")
with open(HERE / "results" / "replay_people.csv") as f:
    rows = list(csv.DictReader(f))


def column(electrodes, comparison, method, key):
    """One number per person, in the order of PEOPLE."""
    found = {r["person"]: r[key] for r in rows if (r["electrodes"], r["comparison"], r["method"]) == (electrodes, comparison, method)}
    return np.array([float(found[p]) if found[p] != "" else np.nan for p in PEOPLE])


def spread(x):
    boot = np.random.default_rng(0).choice(x, (10000, len(x))).mean(1)
    return x.mean(), *np.percentile(boot, [2.5, 97.5])


def sign_flip(x):
    """How often would an average this far from 0 appear if each person's sign were a coin flip?"""
    flips = np.random.default_rng(0).choice([-1, 1], (20000, len(x))) @ x / len(x)
    return (np.sum(np.abs(flips) >= abs(x.mean()) - 1e-12) + 1) / 20001


if __name__ == "__main__":
    out = []
    say = lambda s="": out.append(s)
    for c, title in (("A", "A. AS BUILT: at most 10 pulses per session"), ("B", "B. FAIR BUDGET: at most 5 pulses per block, cutoff set on the other 17 people (main test)")):
        for e, name in (("full", "19 electrodes"), ("eight", "8 electrodes")):
            say(f"\n{title} | {name}")
            say(f"{'':16s} pulses per person by level        share in 3-/4-back      p vs 50%   share in  no      never   always   near a blink")
            say(f"{'':16s}   1     2     3     4   total    average (95% range)               4-back    pulses  ready   ready    (by chance)")
            for m in METHODS:
                get = lambda k: column(e, c, m, k)
                level = np.stack([get(f"pulses_{n}") for n in (1, 2, 3, 4)])
                a, b, d = spread(get("share_high"))
                four = np.where(level.sum(0) > 0, level[3] / np.maximum(level.sum(0), 1e-9), 0.25).mean()
                ready = get("ready_share")
                say(f"{m:16s} " + " ".join(f"{v:5.1f}" for v in level.mean(1)) + f"  {level.sum(0).mean():5.1f}    {a:4.0%} ({b:.0%} to {d:.0%})".ljust(38)
                    + f"{sign_flip(get('share_high') - 0.5):.4f}     {four:4.0%}      {(level.sum(0) == 0).sum():2d}      {(ready < 0.01).sum():2d}      {(ready > 0.99).sum():2d}"
                    + f"       {np.nanmean(get('near_blink')):.0%} ({np.nanmean(get('near_blink_by_chance')):.0%})")
    say("\nDIFFERENCES IN SHARE, comparison B, per person (95% range), p")
    pairs = [(("full", "Universal Brain"), ("full", m)) for m in ("Theta rule", "Theta, 8 s", "Blink counter", "Random")]
    pairs += [(("full", "Blink counter"), ("full", "Theta rule")), (("eight", "Universal Brain"), ("full", "Theta rule")),
              (("eight", "Universal Brain"), ("eight", "Blink counter")), (("eight", "Universal Brain"), ("full", "Universal Brain")),
              (("eight", "Blink counter"), ("full", "Blink counter"))]
    for (e1, m1), (e2, m2) in pairs:
        gap = column(e1, "B", m1, "share_high") - column(e2, "B", m2, "share_high")
        a, b, d = spread(gap)
        say(f"{m1} ({e1}) minus {m2} ({e2}): {a:+.0%} ({b:+.0%} to {d:+.0%}), p={sign_flip(gap):.3f}, better in {(gap > 0).sum()}, worse in {(gap < 0).sum()}")
    say("\nSHARE IN 3-/4-BACK, comparison B, every person")
    say("person   " + "  ".join(f"{m[:14]:>14s}" for m in METHODS) + "   Universal B. (8)    Blinks (8)")
    for i, p in enumerate(PEOPLE):
        say(f"{p}  " + "  ".join(f"{column('full', 'B', m, 'share_high')[i]:14.0%}" for m in METHODS)
            + f"  {column('eight', 'B', 'Universal Brain', 'share_high')[i]:16.0%}  {column('eight', 'B', 'Blink counter', 'share_high')[i]:12.0%}")
    text = "\n".join(out).strip()
    print(text)
    (HERE / "results" / "replay_results.txt").write_text(text + "\n")
