"""Loading code shared by every script, so all of them fix the data the same way."""
import csv
from pathlib import Path

import mne
import numpy as np
from scipy.signal import find_peaks

mne.set_log_level("ERROR")
HERE = Path(__file__).parent
PEOPLE = sorted(p.name[:7] for p in (HERE / "data").glob("*_eeg.eeg"))


def load_eeg(person="sub-001"):
    """The 19 scalp electrodes, in true volts."""
    raw = mne.io.read_raw_brainvision(HERE / "data" / f"{person}_task-nback_eeg.vhdr", preload=True)
    raw.pick("eeg").drop_channels([c for c in raw.ch_names if c.startswith("D")], on_missing="ignore")
    # The dataset's converter passed microvolts to MNE, which expects volts, so the
    # file is a million times too big. The guard stops us "fixing" a corrected file.
    typical = np.median(np.abs(np.diff(raw.get_data(), axis=1)))
    assert typical > 0.1, f"{person}: voltages already look sensible: remove the 1e-6 fix"
    raw.apply_function(lambda v: v * 1e-6)
    return raw


def load_events(person="sub-001"):
    with open(HERE / "data" / f"{person}_task-nback_events.tsv") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def find_blocks(events):
    """One (start, end, level, is_practice) per block, in seconds."""
    trials = {}
    for e in events:
        # In sub-006 to sub-012 a stray "3-back" marker fires after the session has finished. It is
        # labelled neither practice nor main; counting it would stretch 3-back over all of 4-back.
        if e["trial_type"].endswith("-back") and e["istutorial"] in ("true", "false"):
            trials.setdefault((e["istutorial"] == "true", int(e["nback_level"])), []).append(float(e["onset"]))
    # A marker is sent when the letter DISAPPEARS (it reports the key press), and each
    # letter shows for 1 s. So a block really starts 1 s before its first marker.
    return sorted((t[0] - 1.0, t[-1], level, practice) for (practice, level), t in trials.items())


def frozen_samples(raw):
    """True where every electrode repeats its last value: the amplifier dropped data."""
    same = (np.diff(raw.get_data(), axis=1) == 0).all(axis=0)
    return np.concatenate([[False], same])


def fill_frozen(raw):
    """Replace frozen samples with a straight line between their neighbours.

    Left alone, each freeze ends in a sudden jump, and a filter turns a jump into a burst of
    fake brainwaves. Freezes come in lumps of 6 samples (24 ms): most last 24-72 ms. A line is a
    fair guess for the short ones. Returns the frozen mask, because longer freezes still have
    to be thrown away later. (It uses the sample AFTER each freeze, so a live system can't do this.)
    """
    frozen, i = frozen_samples(raw), np.arange(raw.n_times)
    for channel in raw._data:
        channel[frozen] = np.interp(i[frozen], i[~frozen], channel[~frozen])
    return frozen


def find_blinks(raw, size_uv):
    """Times (s) of downward dips at the forehead at least size_uv deep and blink-shaped.

    Blinks point DOWN in all 18 people. Textbooks show them pointing up, so this dataset's
    sign is probably flipped. That can't affect theta power, because squaring removes the sign.
    """
    forehead = raw.copy().pick(["FP1", "FP2"]).filter(1, 10).get_data().mean(axis=0) * 1e6
    peaks, _ = find_peaks(-forehead, prominence=size_uv, width=(12, 125), distance=60)   # 48-500 ms wide
    return peaks / raw.info["sfreq"]
