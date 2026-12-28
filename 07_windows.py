"""Milestone 3, step 1: cut main 1-back and main 4-back into 8-second windows.

Run:  uv run python 07_windows.py      (about 10 s, writes features/windows.csv)
Windows never overlap and never cross a block edge. Each row is one window: who, which level,
when, how many blinks, how much of it is frozen, and how strong theta was at Fz.
"""
import csv
import importlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import HERE, PEOPLE, fill_frozen, find_blinks, find_blocks, load_eeg, load_events

theta_power = importlib.import_module("04_theta").theta_power      # the same theta as milestone 2
FS, STEP, SECONDS = 250, 10, 8
LEVELS = (1, 4)
BLINK_UV = 100                 # milestone 2's cutoff. blinks_150 is a stricter count, kept as a check
BLINK_EDGE = (0.3, 1.0)        # a blink this long before/after a window still leaks into it (seconds)


def cut(blocks):
    """(level, start) for every whole 8 s window in the main 1-back and 4-back blocks."""
    return [(level, start + i * SECONDS) for start, end, level, practice in blocks
            if not practice and level in LEVELS for i in range(int((end - start) // SECONDS))]


def describe(person):
    raw, events = load_eeg(person), load_events(person)
    frozen = fill_frozen(raw)
    theta = theta_power(raw.get_data(["Fz"])[0] * 1e6)
    blinks, big_blinks = find_blinks(raw, BLINK_UV), find_blinks(raw, 150)
    rows = []
    for level, start in cut(find_blocks(events)):
        end = start + SECONDS
        a, b = round(start * FS), round(end * FS)
        rows.append({
            "person": person, "level": level, "start": round(start, 3),
            "blinks": int(((blinks >= start) & (blinks < end)).sum()),
            "blinks_150": int(((big_blinks >= start) & (big_blinks < end)).sum()),
            "blink_free": int(not ((blinks > start - BLINK_EDGE[1]) & (blinks < end + BLINK_EDGE[0])).any()),
            "frozen_share": round(frozen[a:b].mean(), 4),
            "theta_fz": round(float(np.median(theta[a // STEP:b // STEP])), 3),
        })
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = [row for person in pool.map(describe, PEOPLE) for row in person]
    (HERE / "features").mkdir(exist_ok=True)
    with open(HERE / "features" / "windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

    # Check the promises made at the top of this file.
    for person in PEOPLE:
        starts = np.sort([r["start"] for r in rows if r["person"] == person])
        assert (np.diff(starts) >= SECONDS - 0.01).all(), f"{person}: windows overlap"
        assert sum(r["person"] == person and r["level"] == 1 for r in rows) == len(starts) / 2, "uneven levels"
    print(f"{len(rows)} windows from {len(PEOPLE)} people")
    print("person   windows  blinks per window (1-back, 4-back)  blink-free windows (1, 4)  frozen")
    for person in PEOPLE:
        one, four = ([r for r in rows if r["person"] == person and r["level"] == n] for n in LEVELS)
        mean = lambda rs, k: np.mean([r[k] for r in rs])
        print(f"{person}  {len(one)}+{len(four)}    {mean(one, 'blinks'):.1f}  {mean(four, 'blinks'):.1f}"
              f"                              {sum(r['blink_free'] for r in one):2d}  {sum(r['blink_free'] for r in four):2d}"
              f"                     {mean(one + four, 'frozen_share'):.1%}")
    free = [r for r in rows if r["blink_free"]]
    print("blink-free windows:", len(free), "of", len(rows), "| at most", max(r["frozen_share"] for r in rows), "frozen in one window")
