"""Milestone 4, step 4: how big would an effect have to be for the trap to notice it?

Run:  uv run python 15_trap_power.py      (under a minute)
Part 1 keeps the real person-to-person scatter of each method's trap scores and moves the average.
Part 2 plants fake 4-7 Hz waves in the EEG itself, in both 4-back blocks: a true "difficulty" signal.
Part 3 adds steady drift to theta instead: a true "clock" signal.
"""
import importlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from blinks import plant
from common import PEOPLE, fill_frozen, find_blocks, load_eeg, load_events

t = importlib.import_module("14_trap_results")
SHARES, DRIFTS = (0, 0.3, 0.6, 1.0, 2.0), (0, 0.02, 0.05, 0.1)
SECONDS, RATE = 8, 25


def planted_theta(person):
    """Theta at Fz for every window of one person, once per planted amount."""
    theta_power = importlib.import_module("04_theta").theta_power
    raw = load_eeg(person)
    fill_frozen(raw)
    spans = [b[:2] for b in find_blocks(load_events(person)) if b[2] == 4]      # practice and main 4-back
    starts = [float(w["start"]) for w in t.windows if w["person"] == person]
    out = []
    for share in SHARES:
        x = raw
        for i, (start, end) in enumerate(spans if share else []):
            x = plant(x, start, end, share, seed=i)
        theta = theta_power(x.get_data(["Fz"])[0] * 1e6)
        out.append([np.log(np.median(theta[round(s * RATE):round((s + SECONDS) * RATE)])) for s in starts])
    return np.array(out)


def chance_of_noticing(auc, sims=2000, seed=0):
    """Redraw 18 people many times. Returns how far each 95% range sits from the true average."""
    rng, gap = np.random.default_rng(seed), auc - auc.mean()
    low, high = [], []
    for _ in range(sims):
        sample = rng.choice(gap, len(gap))
        a, b = np.percentile(rng.choice(sample, (1000, len(gap))).mean(axis=1), [2.5, 97.5])
        low.append(a)
        high.append(b)
    low, high = np.array(low), np.array(high)
    above = lambda true: (true + low > 0.5).mean()
    below = lambda true: (true + high < 0.5).mean()
    grid = np.arange(0.5, 1.001, 0.005)
    return above, below, next(g for g in grid if above(g) >= 0.8), next(1 - g for g in grid if below(1 - g) >= 0.8)


if __name__ == "__main__":
    r = t.results()
    predicted_clock = {"Big-blink count": 0.44, "Forehead electrodes": 0.44, "Blink count": 0.46, "20-40 Hz power": 0.47,
                       "Theta at Fz": 0.48, "Universal Brain": 0.49}        # from results/trap_predictions.md
    print("PART 1 (blinks in). Score needed for an 80% chance of a verdict, and the chance if each explanation is true")
    print(f"{'':20s} difficulty needs  time needs   noticed if as good as milestone 3   noticed if a steady clock")
    for m, clock in predicted_clock.items():
        above, below, up, down = chance_of_noticing(r["raw", m, "trap"])
        before = r["raw", m, "milestone 3"].mean()
        print(f"{m:20s}     {up:.2f}           {down:.2f}            {before:.2f}: {above(before):4.0%}                    {clock:.2f}: {below(clock):4.0%}")

    with ProcessPoolExecutor(6) as pool:
        theta = np.concatenate(list(pool.map(planted_theta, PEOPLE)), axis=1)
    assert np.allclose(theta[0], np.log(np.load(t.HERE / "features" / "trap_raw.npz")["theta"])), "unplanted theta differs"
    show = lambda s: "{:.2f} ({:.2f}-{:.2f})".format(*t.average_and_range(s))
    line = lambda label, s: print(f"  {label:38s} milestone 3 {show(t.TESTS['milestone 3'](s))}   trap {show(t.TESTS['trap'](s))}"
                                  f"   {t.verdict(t.TESTS['trap'](s), t.TESTS['milestone 3'](s))}")
    print("PART 2: fake theta planted in both 4-back blocks")
    for share, s in zip(SHARES, theta):
        line(f"+{share:.0%} theta power at Fz", s)
    print("PART 3: theta made to drift up steadily all session")
    minutes = np.array([float(w["start"]) for w in t.windows]) / 60
    for d in DRIFTS:
        line(f"+{np.expm1(d):.0%} per minute", theta[0] + d * minutes)
