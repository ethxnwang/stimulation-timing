"""Milestone 3, step 2: turn every window into numbers, for each method.

Run:  uv run python 08_embed.py      (about 2 minutes, writes features/{raw,patch,ica}.npz)
raw = blinks left in; patch and ica = blinks subtracted in two ways (see blinks.py).
Every array has one row per window, in the same order as features/windows.csv:
  model    : frozen Universal Brain (tiny), 192 numbers, averaged over electrodes and time
  by_electrode : the same, but averaged over time only: 19 electrodes x 192 numbers
  scramble : the same model with its learned weights shuffled, five different shuffles
  flipped  : the model fed upside-down EEG, because this dataset's sign is probably reversed
  bands    : strength of 5 brain rhythms at each of the 19 electrodes (order: ELECTRODES)
  fast     : 20-40 Hz strength at each electrode, often muscle
  theta    : milestone 2's theta at Fz
rest       : the model on 7 windows of each person's rest before the task, a personal baseline
"""
import csv
import importlib
import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

os.environ["LOKY_MAX_CPU_COUNT"] = "1"      # we already run 6 people at once; don't let each start 10 helpers

import numpy as np
import torch
from universal_brain import load_encoder, load_processor

from blinks import BLINK_UV, ica, patch
from common import HERE, PEOPLE, fill_frozen, find_blinks, load_eeg, load_events

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)
theta_power = importlib.import_module("04_theta").theta_power
CLEANERS = {"raw": lambda raw, times: raw, "patch": patch, "ica": ica}
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
SECONDS, REST_WINDOWS, SHUFFLES = 8, 7, 5


def load_windows():
    with open(HERE / "features" / "windows.csv") as f:
        return list(csv.DictReader(f))


def strength(x, bands, rate=200):
    """log power per electrode and rhythm: (windows, electrodes, rhythms)."""
    x = (x - x.mean(-1, keepdims=True)) * np.hanning(x.shape[-1])
    power, hz = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(x.shape[-1], 1 / rate)
    return np.stack([np.log(power[..., (hz >= lo) & (hz < hi)].mean(-1) + 1e-12) for lo, hi in bands], -1)


def prepare(job):
    """The model's inputs for one person and one way of handling blinks."""
    person, version, starts = job
    raw = load_eeg(person)
    fill_frozen(raw)
    raw = CLEANERS[version](raw, find_blinks(raw, BLINK_UV))
    theta = theta_power(raw.get_data(["Fz"])[0] * 1e6)
    raw.rename_channels({"FP1": "Fp1", "FP2": "Fp2"})      # the spelling the model's map of the head expects
    raw.set_montage("colin27_1020")                        # stops with an error if any electrode has no position
    rest = next(float(e["onset"]) for e in load_events(person) if e["trial_type"] == "started_tutorial_n_back")
    inputs = load_processor("tiny", device="eeg")(
        raw, starts=[rest + i * SECONDS for i in range(REST_WINDOWS)] + starts, duration=SECONDS)
    places = inputs["channel_positions"]
    assert places.shape[1] == 19 and (places.abs().sum(-1) > 0).all(), f"{person}: an electrode has no position"
    return inputs, [np.median(theta[round(s * 25):round((s + SECONDS) * 25)]) for s in starts], raw.ch_names


def scramble(encoder, seed):
    """Shuffle the values inside every weight table: same sizes, learning destroyed."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in encoder.parameters():
            p.copy_(p.flatten()[torch.randperm(p.numel(), generator=rng)].view_as(p))
    return encoder


if __name__ == "__main__":
    windows = load_windows()
    starts = {p: [float(w["start"]) for w in windows if w["person"] == p] for p in PEOPLE}
    assert [w["person"] for w in windows] == [p for p in PEOPLE for _ in starts[p]], "rows are not grouped by person"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fresh = lambda: load_encoder("tiny", device="eeg", progress=False).eval()
    model, broken = fresh().to(device), [scramble(fresh(), seed).to(device) for seed in range(SHUFFLES)]

    @torch.no_grad()
    def embed(net, inputs):
        """(windows, 19 electrodes, 192). The model gives one token per electrode per half second."""
        tokens = net(**inputs).float().cpu()
        return tokens.reshape(len(tokens), 19, -1, tokens.shape[-1]).mean(2).numpy()

    jobs = [(p, v, starts[p]) for v in CLEANERS for p in PEOPLE]
    with ProcessPoolExecutor(6) as pool:
        ready = pool.map(prepare, jobs)
        for version in CLEANERS:
            out = {k: [] for k in ("model", "by_electrode", "rest", "flipped", "scramble", "bands", "fast", "theta")}
            for person in PEOPLE:
                inputs, theta, names = next(ready)
                everything = embed(model, inputs)
                out["rest"].append(everything[:REST_WINDOWS].mean(1))
                out["model"].append(everything[REST_WINDOWS:].mean(1))
                out["by_electrode"].append(everything[REST_WINDOWS:])
                task = {k: v[REST_WINDOWS:] for k, v in inputs.items()}
                out["flipped"].append(embed(model, {**task, "x": -task["x"]}).mean(1))
                out["scramble"].append(np.stack([embed(b, task).mean(1) for b in broken], 1))
                x = task["x"].numpy().astype(float)
                out["bands"].append(strength(x, BANDS.values()))
                out["fast"].append(strength(x, [(20, 40)])[..., 0])
                out["theta"].append(theta)
            out = {k: np.stack(v) if k == "rest" else np.concatenate(v) for k, v in out.items()}
            bad = {k: int((~np.isfinite(v)).sum()) for k, v in out.items()}
            assert not any(bad.values()), f"{version}: missing values {bad}"
            np.savez(HERE / "features" / f"{version}.npz", electrodes=names, **out)
            print(version, {k: v.shape for k, v in out.items()}, "| missing values: 0")
