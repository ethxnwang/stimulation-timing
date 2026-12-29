"""Milestone 5, step 1: walk through every recording as if live, and save what each method would know.

Run:  uv run python 18_live_features.py      (about 2 minutes, writes features/live/<person>.npz)
Everything comes from live.py, so only past samples are used. Two sets of electrodes:
  full  : all 19
  eight : the BCI Core-8 positions, as closely as this dataset allows (see results/replay_predictions.md)
"""
import csv
import importlib
import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ["LOKY_MAX_CPU_COUNT"] = os.environ["OMP_NUM_THREADS"] = "1"

import mne
import numpy as np
import torch
from universal_brain import load_encoder

import live
from common import HERE, PEOPLE, find_blinks, find_blocks, load_eeg, load_events

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)
FOLDER = HERE / "features" / "live"
SIZES = (30, 40, 50, 60, 70, 80, 90, 100, 120, 150)      # uV, tried for the blink counter at Fz (8 electrodes)
EIGHT = ("Fz", "C3", "Cz", "C4", "Pz", "O1", "POz", "O2")   # O1 stands in for PO7 and O2 for PO8
BLEND = ("Pz", "O1", "O2")                                  # their average stands in for POz


def rest_begin(events):
    return next(float(e["onset"]) for e in events if e["trial_type"] == "started_tutorial_n_back")


def read(person):
    """(EEG in uV, electrode names, start of rest, main blocks as (start, end, level))."""
    raw, events = load_eeg(person), load_events(person)
    blocks = [b[:3] for b in find_blocks(events) if not b[3]]
    return raw.get_data() * 1e6, [c.replace("FP", "Fp") for c in raw.ch_names], rest_begin(events), blocks


def pick(x, names, electrodes):
    row = lambda c: x[names.index(c)] if c in names else np.mean([x[names.index(b)] for b in BLEND], 0)
    return np.stack([row(c) for c in electrodes])


def positions(names):
    """Where each electrode sits, in the coordinates the model expects (checked against Meta's own processor)."""
    from universal_brain import load_processor
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(len(names), 250 * 40)) * 1e-5, mne.create_info(list(names), 250, "eeg"))
    raw.set_montage("colin27_1020")                         # stops if any electrode has no position
    place = load_processor("tiny", device="eeg")(raw, starts=[0.0], duration=8.0)["channel_positions"]
    assert place.shape[1] == len(names) and (place.abs().sum(-1) > 0).all(), "an electrode has no position"
    return place


def windows(signal, ends):
    """The last 8 s before each moment in `ends` (s): (moments, electrodes, samples)."""
    stop = np.round(np.asarray(ends) * live.OUT).astype(int)
    return np.stack([signal[:, b - live.WINDOW * live.OUT:b] for b in stop]).astype(np.float32)


def prepare(person):
    x, names, begin, blocks = read(person)
    fz, forehead = x[names.index("Fz")], x[[names.index("Fp1"), names.index("Fp2")]].mean(0)
    z, accepted = live.theta_z(live.theta_power(fz), begin)
    tick = np.arange(len(z)) / live.TICK
    block = np.zeros(len(z), int)                           # 1-4 inside a main block, 0 outside
    for start, end, level in blocks:
        block[(tick >= start) & (tick < end)] = level
    seconds = np.arange(int(tick[-1]) + 1)
    # The moments at which a decision needs a fresh score: every whole second of the main run.
    ask = seconds[(seconds >= blocks[0][0] - 1) & (seconds <= blocks[-1][1])]
    with open(HERE / "features" / "windows.csv") as f:       # milestone 3's windows, for training and the rerun
        train_ends = np.array([float(w["start"]) + live.WINDOW for w in csv.DictReader(f) if w["person"] == person])
    blinks = {"full": [live.blink_times(forehead, s) for s in (100, 150)], "eight": [live.blink_times(fz, s) for s in SIZES]}
    past = np.stack([z[max(0, i - live.WINDOW * live.TICK + 1):i + 1] for i in ask * live.TICK])
    past_train = [z[int(e * live.TICK) - live.WINDOW * live.TICK + 1:int(e * live.TICK) + 1] for e in train_ends]
    out = {
        "z": z, "accepted": accepted, "frozen": live.recently_frozen(live.frozen_now(x)), "block": block, "begin": begin,
        "ask": ask, "train_ends": train_ends, "theta8": np.median(past, 1), "theta8_train": np.median(past_train, 1),
        "bounds": np.array(blocks),
        "blinks_after": find_blinks(load_eeg(person), 100),          # looks ahead; used ONLY to describe pulses afterwards
        **{f"blink_{k}": np.stack([live.fading_count(t, ask) for t in v]) for k, v in blinks.items()},
        **{f"blink_{k}_train": np.stack([live.fading_count(t, train_ends) for t in v]) for k, v in blinks.items()},
        **{f"blink_{k}_total": [((t >= blocks[0][0]) & (t < blocks[-1][1])).sum() for t in v] for k, v in blinks.items()},
    }
    inputs = {k: windows(live.scale_by_rest(live.model_signal(pick(x, names, e)), begin), np.concatenate([train_ends, ask]))
              for k, e in {"full": names, "eight": EIGHT}.items()}
    return out, inputs, names


@torch.no_grad()
def embed(net, x, place, size=64):
    """192 numbers per window: the model's output averaged over electrodes and time, as in milestone 3."""
    device = next(net.parameters()).device
    return np.concatenate([net(x=torch.from_numpy(x[i:i + size]).to(device), channel_positions=place.expand(len(x[i:i + size]), -1, -1).to(device))
                           .float().mean(1).cpu().numpy() for i in range(0, len(x), size)])


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, place = load_encoder("tiny", device="eeg", progress=False).eval().to(device), {}
    with ProcessPoolExecutor(5) as pool:
        for person, (out, inputs, names) in zip(PEOPLE, pool.map(prepare, PEOPLE)):
            place = place or {"full": positions(names), "eight": positions(EIGHT)}
            for k, x in inputs.items():
                assert np.isfinite(x).all(), f"{person}: missing values in the model's input"
                numbers, n = embed(model, x, place[k]), len(out["train_ends"])
                out[f"model_{k}_train"], out[f"model_{k}"] = numbers[:n], numbers[n:]
            assert all(np.isfinite(v).all() for k, v in out.items() if k != "z")
            np.savez(FOLDER / f"{person}.npz", **out)
            print(person, "moments:", len(out["ask"]), "| blinks over 150 uV:", out["blink_full_total"][1],
                  f"| gate blocked by artifacts: {1 - (out['accepted'] & (out['z'] < 10) & ~out['frozen'])[out['block'] > 0].mean():.0%}", flush=True)
