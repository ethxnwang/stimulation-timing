"""Milestone 4, step 1: cut EVERY block into 8 s windows, practice included, and turn them into numbers.

Run:  uv run python 12_trap_windows.py
Writes features/trap_windows.csv and features/trap_{raw,patch,ica}.npz. Milestone 3's files are only read.
Main 1-back and 4-back are done again on purpose: they must match milestone 3, or the practice
windows were not measured the same way and the comparison would mean nothing.
"""
import csv
import importlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from common import HERE, PEOPLE, find_blocks, load_events

m3_windows = importlib.import_module("07_windows")
m3_embed = importlib.import_module("08_embed")
SECONDS, REST = m3_windows.SECONDS, m3_embed.REST_WINDOWS


def cut_all(blocks):
    """(level, start) for every whole 8 s window in all 8 blocks. Milestone 3's cut() kept only two."""
    return [(level, start + i * SECONDS) for start, end, level, practice in blocks
            for i in range(int((end - start) // SECONDS))]


def describe(person):
    """Milestone 3's description of each window, plus which run and how far into its block it is."""
    m3_windows.cut = cut_all                      # same measuring code, more windows
    rows, blocks = m3_windows.describe(person), find_blocks(load_events(person))
    for r in rows:
        start, _, level, practice = next(b for b in blocks if b[0] - 0.01 <= r["start"] < b[1])
        assert level == r["level"]
        r["run"], r["place"] = "practice" if practice else "main", round((r["start"] - start) / SECONDS)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = [r for person in pool.map(describe, PEOPLE) for r in person]
    with open(HERE / "features" / "trap_windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

    # Same windows as milestone 3?
    again = np.array([r["run"] == "main" and r["level"] in (1, 4) for r in rows])
    old = m3_embed.load_windows()
    for new, before in zip([r for r in rows if r["run"] == "main" and r["level"] in (1, 4)], old, strict=True):
        assert all(str(new[k]) == before[k] for k in before), f"window differs from milestone 3: {new} {before}"
    print(f"{len(rows)} windows, {sum(r['run'] == 'practice' for r in rows)} of them practice. Main 1/4-back rows match milestone 3.")

    starts = {p: [r["start"] for r in rows if r["person"] == p] for p in PEOPLE}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fresh = lambda: m3_embed.load_encoder("tiny", device="eeg", progress=False).eval()
    model = fresh().to(device)
    broken = [m3_embed.scramble(fresh(), seed).to(device) for seed in range(m3_embed.SHUFFLES)]

    @torch.no_grad()
    def embed(net, inputs):
        tokens = net(**inputs).float().cpu()
        return tokens.reshape(len(tokens), 19, -1, tokens.shape[-1]).mean(2).numpy().mean(1)

    with ProcessPoolExecutor(6) as pool:
        ready = pool.map(m3_embed.prepare, [(p, v, starts[p]) for v in m3_embed.CLEANERS for p in PEOPLE])
        for version in m3_embed.CLEANERS:
            out = {k: [] for k in ("model", "scramble", "bands", "fast", "theta")}
            for person in PEOPLE:
                inputs, theta, names = next(ready)
                task = {k: v[REST:] for k, v in inputs.items()}
                x = task["x"].numpy().astype(float)
                out["model"].append(embed(model, task))
                out["scramble"].append(np.stack([embed(b, task) for b in broken], 1))
                out["bands"].append(m3_embed.strength(x, m3_embed.BANDS.values()))
                out["fast"].append(m3_embed.strength(x, [(20, 40)])[..., 0])
                out["theta"].append(theta)
            out = {k: np.concatenate(v) for k, v in out.items()}
            before = np.load(HERE / "features" / f"{version}.npz")
            gaps = {}
            for k, v in out.items():
                assert np.isfinite(v).all(), f"{version} {k}: missing values"
                gaps[k] = float(np.abs(v[again] - before[k]).max() / before[k].std())
            print(version, "biggest difference from milestone 3, in spreads:", {k: f"{g:.1e}" for k, g in gaps.items()})
            np.savez(HERE / "features" / f"trap_{version}.npz", electrodes=names, **out)
