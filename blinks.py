"""Two ways to subtract blinks from the EEG, and a test of each.

Run:  uv run python blinks.py      (tests both on all 18 people; under a minute)
No 8-second window is free of blinks, so we can't just keep the clean ones.
  patch : copy the forehead signal around each blink, and subtract a scaled copy from every electrode
  ica   : split the EEG into 18 hidden sources (ICA), and delete the one or two that look like blinks
A good method passes both tests: blinks mostly vanish, and a fake theta rise we plant survives.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from common import PEOPLE, fill_frozen, find_blinks, find_blocks, load_eeg, load_events

warnings.filterwarnings("ignore")
FS, BLINK_UV = 250, 100


def near_blinks(times, n, before=0.3, after=0.6, fade=0.1):
    """1 around each blink, 0 elsewhere, with soft edges so that no sudden jumps are created."""
    gate = np.zeros(n)
    for t in times:
        gate[max(0, round((t - before) * FS)):round((t + after) * FS)] = 1
    ramp = np.hanning(round(fade * FS) * 2 + 1)
    return np.convolve(gate, ramp / ramp.sum(), "same")


def patch(raw, times):
    out = raw.copy()
    slow = out.copy().filter(0.5, 15).get_data()
    fp = [out.ch_names.index(c) for c in ("FP1", "FP2")]
    blink = slow[fp].mean(axis=0) * near_blinks(times, raw.n_times)
    here = blink != 0
    size = slow[:, here] @ blink[here] / (blink[here] @ blink[here])      # how strongly blinks reach each electrode
    out._data -= np.outer(size, blink)
    return out


def ica(raw, times):
    fit_on = raw.copy().filter(1, 40)
    model = mne.preprocessing.ICA(18, method="fastica", random_state=0, max_iter=500).fit(fit_on, decim=4)
    sources = sosfiltfilt(butter(4, [1, 10], "bandpass", fs=FS, output="sos"), model.get_sources(fit_on).get_data())
    forehead = fit_on.copy().filter(None, 10).get_data(["FP1", "FP2"]).mean(axis=0)
    here = near_blinks(times, raw.n_times) > 0.5
    match = np.array([abs(np.corrcoef(s[here], forehead[here])[0, 1]) for s in sources])
    model.exclude = [int(i) for i in np.argsort(-match)[:2] if match[i] > 0.5] or [int(match.argmax())]
    return model.apply(raw.copy())


METHODS = {"patch": patch, "ica": ica}


def plant(raw, start, end, share, seed=0):
    """Add fake 4-7 Hz waves, strongest at Fz and fading with distance, during one block.

    share=0.3 makes the added waves 30% as powerful as this block's own (typical) theta at Fz.
    """
    spots = mne.channels.make_standard_montage("colin27_1020").get_positions()["ch_pos"]
    spot = lambda c: spots[c.replace("FP", "Fp")]
    away = np.array([np.linalg.norm(spot(c) - spot("Fz")) for c in raw.ch_names])
    sos = butter(4, [4, 7], "bandpass", fs=FS, output="sos")
    wave = sosfiltfilt(sos, np.random.default_rng(seed).normal(size=raw.n_times))
    fz = sosfiltfilt(sos, raw.get_data(["Fz"])[0])
    a, b = round(start * FS), round(end * FS)
    typical = np.median(np.abs(fz[a:b])) / 0.6745                          # a spread that blinks barely affect
    wave *= typical * share ** 0.5 / wave[a:b].std()
    out = raw.copy()
    out._data[:, a:b] += np.outer(np.exp(-(away / 0.05) ** 2 / 2), wave[a:b])
    return out


def bump(raw, times, channel):
    """Size (uV) of the average blink at one electrode."""
    x = raw.copy().pick([channel]).filter(1, 10).get_data()[0] * 1e6
    cuts = [x[round(t * FS) - 75:round(t * FS) + 125] for t in times if 1 < t < raw.times[-1] - 1]
    return np.ptp(np.mean(cuts, axis=0))


def test(person):
    raw = load_eeg(person)
    fill_frozen(raw)
    times = find_blinks(raw, BLINK_UV)
    start, end = next(b[:2] for b in find_blocks(load_events(person)) if b[2:] == (4, False))
    planted = plant(raw, start, end, 0.3)
    sos = butter(4, [4, 7], "bandpass", fs=FS, output="sos")
    fz = lambda r: sosfiltfilt(sos, r.get_data(["Fz"])[0])[round(start * FS):round(end * FS)]
    added = fz(planted) - fz(raw)                     # the planted wave itself, as it arrives at Fz
    out = {}
    for name, clean in METHODS.items():
        a, b = clean(raw, times), clean(planted, find_blinks(planted, BLINK_UV))
        out[name] = [bump(a, times, "FP1") / bump(raw, times, "FP1"), bump(a, times, "Fz") / bump(raw, times, "Fz"),
                     ((fz(b) - fz(a)) @ added / (added @ added)) ** 2, len(find_blinks(a, BLINK_UV)) / len(times)]
    return out                                        # squared above, because power is voltage squared


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(test, PEOPLE))
    print("person: FP1 bump, Fz bump, planted theta, blinks still found (% left)")
    for person, x in zip(PEOPLE, results):
        print(person, *(f"{name} " + " ".join(f"{v:4.0%}" for v in x[name]) + "  " for name in METHODS))
    for name in METHODS:
        r = np.array([x[name] for x in results]) * 100
        print(f"\n{name}: % left after cleaning (middle person, then lowest and highest)")
        for label, col in zip(("blink bump at FP1", "blink bump at Fz", "planted theta at Fz", "blinks still detected"), r.T):
            print(f"  {label:22s} {np.median(col):5.0f}%   ({col.min():.0f}% to {col.max():.0f}%)")
