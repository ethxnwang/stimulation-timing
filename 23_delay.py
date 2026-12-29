"""Milestone 5, step 6: how late is each method?

Run:  uv run python 23_delay.py      (under a minute, writes results/replay_delay.txt)
Delay has four parts: how much past the method averages over, how long its filters hold the signal back,
how long until its next update, and how long the computer needs. Run it with nothing else busy.
"""
import importlib
import logging
import os
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import numpy as np
import torch
from scipy.signal import butter, sosfilt
from universal_brain import load_encoder

import live
from common import HERE, find_blinks, load_eeg

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)
features = importlib.import_module("18_live_features")
FS = 250


def timed(f, times):
    f()
    took = []
    for _ in range(times):
        start = time.perf_counter()
        f()
        took.append((time.perf_counter() - start) * 1000)
    return f"{np.median(took):6.2f} ms (slowest 5%: over {np.percentile(took, 95):.2f} ms)"


def theta_lag():
    """Switch on a 5.5 Hz wave, starting at 20 different points in its cycle. When has theta power risen half way?"""
    t, half = np.arange(FS * 20) / FS, []
    for phase in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        power = live.theta_power(np.where(t >= 10, np.sin(2 * np.pi * 5.5 * t + phase), 0) * 10)
        half.append(np.flatnonzero(power > power[-250:].mean() / 2)[0] * 10 / FS - 10)
    return np.mean(half)


def model_lag():
    """How far model_signal shifts a 10 Hz wave (ms)."""
    t = np.arange(FS * 40) / FS
    y = live.model_signal(np.sin(2 * np.pi * 10 * t)[None])[0][200 * 30:]
    u = np.arange(200 * 40)[200 * 30:] / 200
    shift = np.arange(0, 0.05, 0.001)
    return 1000 * shift[np.argmax([np.corrcoef(y, np.sin(2 * np.pi * 10 * (u - s)))[0, 1] for s in shift])]


if __name__ == "__main__":
    torch.set_num_threads(4)
    x, names, begin, _ = features.read("sub-001")
    forehead = x[[names.index("Fp1"), names.index("Fp2")]].mean(0)
    raw = load_eeg("sub-001")
    bottom, seen = find_blinks(raw, 150), live.blink_times(forehead, 150)
    gap = seen[:, None] - bottom[None]
    blink_lag = np.median(gap[(gap > -0.1) & (gap < 0.6)])

    # Computing time for ONE update, on the processor, as a live system would do it: filters carry their state along.
    bands = [butter(4, b, "bandpass", fs=FS, output="sos") for b in ([1, 30], [4, 7])]
    state = [np.zeros((len(b), 2)) for b in bands]
    recent, piece = np.random.default_rng(0).random(500), x[names.index("Fz"), :10]

    def theta_update():
        v = piece
        for i, b in enumerate(bands):
            v, state[i] = sosfilt(b, v, zi=state[i])
        now, mid = (v ** 2).mean(), np.median(recent)
        return abs(now - mid) > 10 * np.median(np.abs(recent - mid))

    net = load_encoder("tiny", device="eeg", progress=False).eval()
    out = {}
    for label, electrodes in (("19 electrodes", names), ("8 electrodes", features.EIGHT)):
        part, place = features.pick(x[:, :FS * 100], names, electrodes), features.positions(electrodes)
        window = features.windows(live.scale_by_rest(live.model_signal(part), begin), [90])
        out[label] = timed(lambda: (live.model_signal(part[:, :FS]), features.embed(net, window, place)), 100)
    second = forehead[:FS]
    lines = [
        "Theta rule",
        "  averages over        0.2 s",
        f"  filters + averaging  {theta_lag():.2f} s until a sudden theta wave has pushed the number half way up (measured with a made-up wave)",
        "  next update          at most 0.04 s",
        f"  computing            {timed(theta_update, 2000)}",
        "Universal Brain",
        "  averages over        8 s: a change needs about 4 s to fill half the window, 8 s to fill all of it",
        f"  filters              {model_lag() / 1000:.3f} s (measured with a made-up 10 Hz wave)",
        "  next update          at most 1 s, 0.5 s on average",
        *(f"  computing, {k:13s} {v}" for k, v in out.items()),
        "Blink counter",
        "  averages over        8 s, but newer blinks count more",
        f"  confirming a blink   {blink_lag:.2f} s after the bottom of the dip (sub-001)",
        "  next update          at most 1 s, 0.5 s on average",
        f"  computing            {timed(lambda: live.blink_times(second, 150), 500)}",
        "Same for every method: from decision to pulse, Openwater measured about 0.17 s (Python) or 0.42 s (through 3D Slicer).",
    ]
    print("\n".join(lines))
    (HERE / "results" / "replay_delay.txt").write_text("\n".join(lines) + "\n")
