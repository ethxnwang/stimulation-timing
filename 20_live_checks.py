"""Milestone 5, step 3: prove that nothing in the replay sees the future.

Run:  uv run python 20_live_checks.py steps      (each step alone, and three old steps that SHOULD fail)
      uv run python 20_live_checks.py sub-001    (the whole chain for one person: electrodes in, pulses out)
Each check replaces everything after some moment with a fake future. If anything earlier moves, it's a FAIL.
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
from universal_brain import load_encoder

import live
from common import HERE, fill_frozen, find_blinks, load_eeg

sys.path.insert(0, str(HERE.parent / ".claude/skills/check-leakage/scripts"))
from leakage import FAIL, PASS, check_past_only

features, replay = importlib.import_module("18_live_features"), importlib.import_module("19_replay")


def steps(person="sub-012"):                                  # one of the people with the most frozen samples
    x, names, begin, blocks = features.read(person)
    fz, forehead, raw = names.index("Fz"), [names.index("Fp1"), names.index("Fp2")], load_eeg(person)
    x, raw = x[:, :250 * 400], raw.crop(0, 400, include_tmax=False)
    frozen = np.flatnonzero(live.frozen_now(x)[250 * 150:]) / 250 + 150
    gaps = frozen[np.linspace(0, len(frozen) - 1, 6).astype(int)]
    dips = live.blink_times(x[forehead].mean(0), 150)
    dips = dips[dips > 150][:6] - 0.05                         # in the middle of the climb, just before a blink is confirmed
    theta = live.theta_power(x[fz])
    odd = np.flatnonzero(~live.theta_z(theta, begin)[1])
    odd = odd[odd > 150 * 25][::200][:4] / 25                  # moments the artifact filter acted on
    seconds = np.arange(400)

    def rebuilt(v):
        other = raw.copy()
        other._data = v * 1e-6
        return other

    def old_fill(v):
        r = rebuilt(v)
        fill_frozen(r)
        return r.get_data()

    def old_model(v):
        from universal_brain import load_processor
        r = rebuilt(v).rename_channels({"FP1": "Fp1", "FP2": "Fp2"}).set_montage("colin27_1020")
        return load_processor("tiny", device="eeg")(r, starts=[0.0], duration=400.0)["x"][0].numpy()

    # A z-score or scaling needs the 60 s of rest first; before that there is nothing to test, so hide it.
    after_rest = lambda y, rate: np.where(np.arange(y.shape[-1]) >= (begin + 60) * rate, y, np.nan)
    run = [
        (PASS, "freeze detector", lambda v: live.recently_frozen(live.frozen_now(v)), x, 25, gaps),
        (PASS, "theta power", lambda v: live.theta_power(v[fz]), x, 25, gaps),
        (PASS, "theta z-score and artifact filter", lambda v: np.stack(live.theta_z(live.theta_power(v[fz]), begin)), x, 25, [*gaps, *odd]),
        (PASS, "blink counter, forehead", lambda v: live.fading_count(live.blink_times(v[forehead].mean(0), 150), seconds), x, 1, dips),
        (PASS, "blink counter, Fz", lambda v: live.fading_count(live.blink_times(v[fz], 60), seconds), x, 1, dips),
        (PASS, "model input, 19 electrodes", lambda v: after_rest(live.scale_by_rest(live.model_signal(v), begin), 200), x, 200, gaps),
        (PASS, "model input, 8 electrodes", lambda v: after_rest(live.scale_by_rest(live.model_signal(features.pick(v, names, features.EIGHT)), begin), 200), x, 200, gaps),
        (FAIL, "OLD fill_frozen", old_fill, x, 250, gaps),
        (FAIL, "OLD find_blinks", lambda v: live.fading_count(find_blinks(rebuilt(v), 150), seconds), x, 1, dips),
        (FAIL, "OLD model input (Meta's)", old_model, x, 200, []),
    ]
    wrong = sum(check_past_only(f, s, 250, name, out_rate=rate, moments=m, cuts=2 if "Meta" in name else 8) != want for want, name, f, s, rate, m in run)
    print(f"\n{len(run) - wrong} of {len(run)} came out as they should (the three OLD steps should fail)")
    return wrong


def chain(person):
    """Rebuild everything for one person from raw EEG each time, exactly as 18 and 19 do."""
    x, names, begin, _ = features.read(person)
    data = replay.load()
    d, train = data[person], [p for p in data if p != person]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = load_encoder("tiny", device="eeg", progress=False).eval().to(device)
    place = {"full": features.positions(names), "eight": features.positions(features.EIGHT)}
    jobs = [("full", "Theta rule"), ("full", "Theta, 8 s"), ("full", "Universal Brain"), ("full", "Blink counter"),
            ("eight", "Universal Brain"), ("eight", "Blink counter")]
    saved = {j: replay.replay((*j, person)) for j in jobs}
    trained = {}
    for e, m in jobs[2:]:
        judge, _, size = replay.learn(data, m, e, person)
        trained[e, m] = judge(train), size
    seen = {}

    def everything(v):
        """Every pulse train, one row per (method, comparison). Kept, because each row is checked in turn."""
        key = hash(v.tobytes())
        if key in seen:
            return seen[key]
        z, accepted = live.theta_z(live.theta_power(v[names.index("Fz")]), begin)
        now = {**d, "z": z, "accepted": accepted, "frozen": live.recently_frozen(live.frozen_now(v))}
        gate, rows = replay.allowed(now), []
        for e, m in jobs:
            if m == "Theta rule":
                number = z
            elif m == "Theta, 8 s":
                number = replay.per_tick(np.array([np.median(z[i - 199:i + 1]) for i in d["ask"] * 25]), d)
            else:
                judge, size = trained[e, m]
                if m == "Blink counter":
                    spot = v[[names.index("Fp1"), names.index("Fp2")]].mean(0) if e == "full" else v[names.index("Fz")]
                    f = live.fading_count(live.blink_times(spot, 150 if e == "full" else features.SIZES[size]), d["ask"])[:, None]
                else:
                    part = v if e == "full" else features.pick(v, names, features.EIGHT)
                    f = features.embed(net, features.windows(live.scale_by_rest(live.model_signal(part), begin), d["ask"]), place[e])
                number = replay.per_tick(judge.decision_function(f), d)
            for c, limit in (("A", {"per_session": 10}), ("B", {"per_block": 5})):
                row = np.zeros(len(z))
                row[live.pulses(number, saved[e, m][1][c], gate, d["block"], **limit)] = 1
                rows.append(row)
        seen[key] = np.stack(rows)
        return seen[key]

    before, wrong, i = everything(x), 0, 0
    wanted = [(e, m, c) for e, m in jobs for c in "AB"]
    # Aim just after real pulses: a random moment would rarely land where a pulse decision is being made.
    ticks = [np.flatnonzero(r)[len(np.flatnonzero(r)) // 2] for r in before if r.any()]
    moments = sorted({t / 25 + 0.02 for t in ticks})[::2]
    for e, m, c in wanted:
        match = set(np.flatnonzero(before[i])) == {t for k, _, t in saved[e, m][0] if k == c}
        verdict = check_past_only(lambda v: everything(v)[i:i + 1], x, 250, f"{person} {replay.SETS[e]}, {m}, comparison {c}", out_rate=25, moments=moments, cuts=3)
        print(f"       same pulses as the saved replay: {'yes' if match else 'NO'} ({int(before[i].sum())} pulses)")
        wrong += verdict != PASS or not match
        i += 1
    print(f"\n{len(wanted) - wrong} of {len(wanted)} pulse trains passed for {person}")
    return wrong


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "steps"
    raise SystemExit(steps() if what == "steps" else chain(what))
