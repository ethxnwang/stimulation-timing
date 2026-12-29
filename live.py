"""Milestone 5: every step a live system needs, using only samples that have already arrived.

Nothing here may look ahead, not even by one sample. 19_live_checks.py tests that by changing the future.
The order is: raw EEG -> theta / blinks / model input -> a number per method -> gate -> pulse.
"""
import importlib

import numpy as np
from scipy.signal import butter, firwin, iirnotch, lfilter, sosfilt, sosfilt_zi, tf2sos

theta_power = importlib.import_module("04_theta").theta_power        # already past-only, so reused as it is
FS, OUT, TICK = 250, 200, 25          # samples per second: recording, model input, gate decisions
WINDOW, REST = 8, 60                  # seconds
TRIGGER, CEILING, COOLDOWN = 1.5, 10.0, 15.0           # Openwater's triggers/conditions.py
MAD_LIMIT, BUFFER, WARM_UP = 10, 500, 200              # Openwater's rolling artifact filter
FIRST_CUTOFF = 25 * 6.60 + 2.32       # their "ignore above 25" while warming up, turned back into uV^2


def frozen_now(x):
    """True where every electrode repeats its last value: the amplifier dropped data. x: (electrodes, samples).

    Milestone 2 repaired these gaps with a line to the sample AFTER the gap, which a live system hasn't seen
    yet. Here the repeated value is simply left in. I tried fading out the jump that ends each gap, but theta
    then matched milestone 2's version slightly worse (0.93-1.00) than with no repair (0.95-1.00).
    """
    return np.concatenate([[False], (np.diff(x, axis=1) == 0).all(0)])


def blink_times(v, size):
    """Times (s) at which a blink of at least `size` uV is CONFIRMED: once the dip has climbed back up.

    find_blinks measures a dip against both of its sides at the bottom, which needs the future. Waiting
    for the climb costs roughly 0.1 s, but then everything needed has already happened. A one-way filter also
    squeezes blinks narrower, so the limits are looser than find_blinks's (0.5 Hz, not 1; 24 ms, not 48).
    """
    v = sosfilt(butter(2, [0.5, 10], "bandpass", fs=FS, output="sos"), v - v[0])
    found, high, low, where, falling, last = [], v[0], v[0], 0, False, -FS
    for i, now in enumerate(v.tolist()):
        if not falling:
            high = max(high, now)
            if high - now >= size:
                falling, low, where = True, now, i
        elif now < low:
            low, where = now, i
        elif now - low >= size:
            falling, high = False, now
            past = v[max(0, i - 200):i + 1] < low + size / 2          # how long was it in the lower half?
            wide = 0
            for side in (past[where - i - 1:], past[:where - i - 1][::-1]):
                wide += len(side) if side.all() else int(np.argmin(side))
            if 6 <= wide <= 125 and i - last >= 60:                   # 24-500 ms wide, 0.24 s apart
                found.append(i / FS)
                last = i
    return np.array(found)


def fading_count(times, seconds):
    """Blinks in the last 8 s at each moment. A blink counts 1 when it happens and fades to 0."""
    age = seconds[:, None] - times[None]
    return np.where((age > 0) & (age < WINDOW), 1 - age / WINDOW, 0).sum(1)


def model_signal(x):
    """Meta's preprocessing rebuilt one-way: remove 50 and 60 Hz hum, keep 0.1-75 Hz, 250 -> 200 samples/s.

    The drift filter is gentle (order 1): a steeper one bends slow waves out of shape. Above 1 Hz this matches
    Meta's two-way version at 0.94-0.99 (correlation), and 0.85-0.92 with slow drift included.
    """
    stages = [tf2sos(*iirnotch(hz, 30, FS)) for hz in (50, 60)]
    stages += [butter(1, 0.1, "highpass", fs=FS, output="sos"), butter(4, 75, "lowpass", fs=FS, output="sos")]
    sos = np.vstack(stages)
    start = sosfilt_zi(sos)[:, None] * x[:, :1]                       # begin as if the first value had always been there
    y, _ = sosfilt(sos, x, axis=1, zi=start)
    busy = np.zeros((len(x), y.shape[1] * 4))                         # 1000 per second, then keep every 5th
    busy[:, ::4] = y * 4
    return lfilter(firwin(41, 95, fs=1000), 1, busy, axis=1)[:, ::5]


def scale_by_rest(y, begin):
    """Centre and size each electrode by its own 60 s of rest. Meta uses the whole recording instead."""
    rest = y[:, round(begin * OUT):round((begin + REST) * OUT)]
    low, mid, high = np.percentile(rest, [25, 50, 75], axis=1)[..., None]
    return np.clip((y - mid) / (high - low), -20, 20)


def theta_z(theta, begin):
    """Openwater's z-score on the person's own rest, plus their rolling artifact filter. One value per tick.

    Returns (z, accepted). z is missing until the 60 s of rest is over, so the gate stays shut.
    """
    accepted, kept = np.zeros(len(theta), bool), []
    for i, now in enumerate(np.nan_to_num(theta, nan=np.inf)):
        if len(kept) <= WARM_UP:
            accepted[i] = now < FIRST_CUTOFF
        else:
            recent = np.array(kept[-BUFFER:])
            mid = np.median(recent)
            accepted[i] = abs(now - mid) <= MAD_LIMIT * (np.median(np.abs(recent - mid)) + 1e-6)
        if accepted[i]:
            kept.append(now)
    a, b = int(np.ceil(begin * TICK)), int(np.ceil((begin + REST) * TICK))
    rest = theta[a:b][accepted[a:b]]
    z = np.full(len(theta), np.nan)
    z[b:] = (theta[b:] - rest.mean()) / rest.std()
    return z, accepted


def recently_frozen(frozen):
    """True while the signal is frozen, and for 1 s after any freeze longer than 48 ms. One value per tick."""
    n = np.arange(len(frozen))
    run = n - np.maximum.accumulate(np.where(~frozen, n, -1))         # how long has it been frozen by now?
    last = np.maximum.accumulate(np.where(run > 12, n, -10 * FS))
    return ((run > 0) | (n - last <= FS))[::FS // TICK]


def hold(values, ticks):
    """Values known at whole seconds 0, 1, 2..., each kept until the next one arrives."""
    return values[np.arange(ticks) // TICK]


def pulses(number, cutoff, allowed, block, per_block=None, per_session=None):
    """The gate. Returns the ticks at which a pulse starts.

    allowed: rest finished, task running, no artifact. block: which block each tick is in.
    """
    ready = np.flatnonzero(allowed & (number > cutoff))               # a missing number is never above the cutoff
    fired, used, i = [], {}, 0
    while i < len(ready):
        tick = ready[i]
        b = block[tick]
        if per_session is not None and len(fired) >= per_session:
            break
        if per_block is not None and used.get(b, 0) >= per_block:
            i = np.searchsorted(ready, np.searchsorted(block, b, "right"))     # wait for the next block
            continue
        fired.append(tick)
        used[b] = used.get(b, 0) + 1
        i = np.searchsorted(ready, tick + round(COOLDOWN * TICK))
    return np.array(fired, int)
