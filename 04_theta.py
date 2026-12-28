"""Milestone 2: Openwater's theta z-score, replayed offline at Fz for all 18 people.

Follows main_pipeline.py: keep 1-30 Hz, keep 4-7 Hz, square, average the last 0.2 s, keep every
10th value, then z = (theta - baseline average) / baseline spread. The filters use past samples
only, like the real system. Deliberate differences:
  - each person gets their OWN baseline (their code uses average 2.32 and spread 6.60 for everyone)
  - the baseline is this dataset's 60 s of rest before practice (they ask for 100 s)
  - their 58-62 Hz mains filter is skipped: the 4-7 Hz filter already removes mains hum
  - frozen samples are patched using the sample after the freeze, which a live system can't see
  - baseline glitches are removed in one go, not with their rolling 500-value buffer
  - "fire_%" is the share of time z is between 1.5 and 10. It is NOT a count of pulses: their
    15 s cooldown, 10-pulse limit and rolling glitch filter come in milestone 5
Run:  uv run python 04_theta.py      (writes results/theta_by_block.csv)
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from common import HERE, PEOPLE, fill_frozen, find_blinks, find_blocks, load_eeg, load_events

FS, STEP = 250, 10
TRIGGER, CEILING = 1.5, 10.0
BASELINE_SECONDS = 60
BLINK_EFFECT = 1.0            # seconds that Fz theta stays raised after a blink (measured: back to normal by 1.0)
LONG_FREEZE = 12              # samples; longer freezes can't be patched well, so theta just after them is dropped
FREEZE_EFFECT = 1.0           # seconds, the same as for a blink (0.6 was tried first and left some error behind)


def theta_power(fz_uv):
    """Theta power (µV²) at every 10th sample, computed from past samples only."""
    x = fz_uv - fz_uv[:FS].mean()
    for band in ([1, 30], [4, 7]):
        x = sosfilt(butter(4, band, "bandpass", fs=FS, output="sos"), x)
    total = np.concatenate([[0], np.cumsum(x ** 2)])
    average = np.full(len(x), np.nan)
    average[49:] = (total[50:] - total[:-50]) / 50
    return average[::STEP]


def within(t, starts, ends):
    """True for each time in t that falls inside any start-end stretch."""
    hit = np.zeros(len(t), bool)
    for a, b in zip(starts, ends):
        hit[np.searchsorted(t, a):np.searchsorted(t, b, "right")] = True
    return hit


def analyse(person, blink_uv=100, planted=1.0):
    """One row per block. blink_uv is low on purpose, so that half-blinks are cut out too.

    planted=1.2 makes theta 20% stronger in the EEG itself during main 4-back, before any
    filtering. 06_stress_test.py uses this fake rise to test whether we would notice a real one.
    """
    raw, events = load_eeg(person), load_events(person)
    frozen = fill_frozen(raw)
    fz = raw.get_data(["Fz"])[0] * 1e6
    if planted != 1:
        start, end = next((int(b[0] * FS), int(b[1] * FS)) for b in find_blocks(events) if b[2:] == (4, False))
        rhythm = sosfiltfilt(butter(4, [4, 7], "bandpass", fs=FS, output="sos"), fz - fz.mean())
        fz[start:end] += (planted ** 0.5 - 1) * rhythm[start:end]      # power is voltage squared, hence the root
    theta = theta_power(fz)
    t = np.arange(len(theta)) * STEP / FS

    edges = np.flatnonzero(np.diff(np.concatenate([[0], frozen.astype(int), [0]])))
    first, last = edges[::2], edges[1::2]
    long = last - first > LONG_FREEZE
    usable = ~within(t, first[long] / FS, last[long] / FS + FREEZE_EFFECT)
    blinks = find_blinks(raw, blink_uv)
    blink_free = usable & ~within(t, blinks - 0.05, blinks + BLINK_EFFECT)

    # Baseline: the rest period, minus glitches more than 10 MADs out (Openwater's artifact rule).
    begin = next(float(e["onset"]) for e in events if e["trial_type"] == "started_tutorial_n_back")
    rest = (t >= begin) & (t < begin + BASELINE_SECONDS)

    def baseline(keep):
        b = theta[rest & keep]
        mid = np.median(b)
        b = b[np.abs(b - mid) <= 10 * np.median(np.abs(b - mid))]
        return b.mean(), b.std(), (mid - b.mean()) / b.std(), len(b) * STEP / FS

    rows = []
    # Blink-free task data must be compared with blink-free rest. Blinks at rest raise the
    # baseline, so mixing the two would make blink-free theta look lower than it is.
    mean, spread, rest_z, seconds = baseline(usable)
    clean_mean, clean_spread, clean_rest_z, clean_seconds = baseline(blink_free)
    z, clean_z = (theta - mean) / spread, (theta - clean_mean) / clean_spread
    for start, end, level, practice in find_blocks(events):
        block = (t >= start) & (t < end)
        all_, clean = block & usable, block & blink_free
        rows.append({
            "person": person, "run": "practice" if practice else "main", "level": level,
            "baseline_mean": mean, "baseline_spread": spread, "baseline_s": seconds, "baseline_s_blinkfree": clean_seconds,
            "z_rest": rest_z, "z_rest_blinkfree": clean_rest_z,       # a typical (median) moment at rest
            "theta": np.median(theta[all_]), "theta_blinkfree": np.median(theta[clean]),
            "z": np.median(z[all_]), "z_blinkfree": np.median(clean_z[clean]),
            "z_mean": z[all_].mean(), "z_mean_blinkfree": clean_z[clean].mean(),
            "fire_%": ((z > TRIGGER) & (z < CEILING))[all_].mean() * 100,
            "fire_%_blinkfree": ((clean_z > TRIGGER) & (clean_z < CEILING))[clean].mean() * 100,
            "usable_s": all_.sum() * STEP / FS, "blinkfree_s": clean.sum() * STEP / FS,
            "blinks_per_min": ((blinks >= start) & (blinks < end)).sum() / (end - start) * 60,
        })
    return rows


def everyone(*settings):
    """All 144 rows for each (blink_uv, planted) pair. One pool for all of them, as starting it is slow."""
    settings = settings or [(100, 1.0)]
    jobs = [(person, *pair) for pair in settings for person in PEOPLE]
    with ProcessPoolExecutor(6) as pool:
        done = list(pool.map(analyse, *zip(*jobs)))
    n = len(PEOPLE)
    results = [[row for rows in done[i * n:(i + 1) * n] for row in rows] for i in range(len(settings))]
    return results[0] if len(settings) == 1 else results


if __name__ == "__main__":
    rows = everyone()
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "theta_by_block.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{len(rows)} blocks from {len(PEOPLE)} people -> results/theta_by_block.csv")
