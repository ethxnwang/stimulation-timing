"""Milestone 2: look for sub-001's data problems in every person.

Run:  uv run python 03_check_everyone.py      (prints a table, writes results/data_check.csv)
"""
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import HERE, PEOPLE, fill_frozen, find_blinks, find_blocks, load_eeg, load_events

STANDARD_19 = set("FP1 FP2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2".split())


def check(person):
    raw = load_eeg(person)                       # stops with an error if the scale is NOT a million times off
    blocks = find_blocks(load_events(person))
    frozen = fill_frozen(raw)
    blinks = find_blinks(raw, 150)
    # A dead electrode is flat; a loose one is far noisier than the others.
    noise = np.median(np.abs(raw.copy().filter(1, 40).get_data()), axis=1) * 1.4826e6
    row = {
        "person": person,
        "missing_electrodes": " ".join(sorted(STANDARD_19 - set(raw.ch_names))) or "none",
        "flat_or_noisy": " ".join(n for n, v in zip(raw.ch_names, noise) if not 1 / 3 < v / np.median(noise) < 3) or "none",
        "Fz_typical_uV": round(noise[raw.ch_names.index("Fz")]),
        "frozen_%": round(frozen.mean() * 100, 1),
        "order_ok": [b[2:] for b in blocks] == [(n, p) for p in (True, False) for n in (1, 2, 3, 4)]
                    and all(a[1] < b[0] for a, b in zip(blocks, blocks[1:])),
        "practice_s": "/".join(f"{b[1] - b[0]:.0f}" for b in blocks[:4]),
        "main_s": "/".join(f"{b[1] - b[0]:.0f}" for b in blocks[4:]),
    }
    for start, end, level, practice in blocks:
        n = ((blinks >= start) & (blinks < end)).sum()
        row[f"blinks_{'prac' if practice else 'main'}{level}"] = round(n / (end - start) * 60)
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(check, PEOPLE))
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "data_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print("   ".join(rows[0]))
    for r in rows:
        print("   ".join(str(v) for v in r.values()))
    b = np.array([[r[f"blinks_{k}{n}"] for k in ("prac", "main") for n in (1, 2, 3, 4)] for r in rows])
    print("middle person, blinks/min, practice 1-4 then main 1-4:", np.median(b, axis=0))
    print("people blinking more in main 4-back than main 1-back:", (b[:, 7] > b[:, 4]).sum(), "of", len(b))
