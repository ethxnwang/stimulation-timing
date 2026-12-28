# When should a brain stimulator fire?

**Question:** some experimental systems read EEG during a memory task and send a pulse when the brain seems to be working hard. Which signal is best at spotting "working hard": a simple brainwave rule, or a large pretrained brain model?

**Answer so far:** neither is proven. On people it had never seen, Meta's Universal Brain model was close to guessing, and simply counting eye blinks beat it. Part of what these signals pick up may be how late it is in the session, or whether it is practice, rather than how hard the task is.

**Status:** milestones 1 to 4 of 5 are done. Everything runs on public recordings. No device, and nobody was stimulated.

![Scores for each method on unseen people](results/model_vs_theta.png)

## Results

18 people did a memory task (n-back) at four levels. Each score answers: given one window of EEG from each block, how often is the first block rated harder? **0.5 is guessing, 1.0 is always.** Every person was scored by a classifier trained only on the other 17.

| Signal | Hard vs easy | The trap: hard but *early* vs easy but later | Verdict |
|---|---|---|---|
| Big-blink count | **0.72** (0.63–0.80) | 0.58 (0.51–0.66) | Weak pass: some difficulty, some time |
| Forehead electrodes | 0.71 (0.64–0.78) | **0.70** (0.60–0.79) | Passes, but rates *easy* practice almost as high (0.67) |
| Blink count | 0.66 (0.59–0.74) | 0.53 (0.46–0.60) | Can't tell |
| 20–40 Hz power (often muscle) | 0.61 (0.47–0.74) | 0.56 (0.42–0.69) | Can't tell |
| Theta at Fz (the simple rule) | 0.59 (0.51–0.67) | 0.55 (0.45–0.65) | Can't tell |
| Universal Brain (tiny, frozen) | 0.54 (0.46–0.61) | 0.60 (0.50–0.68) | Passes by a hair, but not after one kind of blink cleaning |
| Elapsed time (a pure clock) | 1.00 | 0.00 | Check: works as designed |

Blinks left in. Brackets are 95% ranges across people.

## What I found, step by step

1. **The data needed fixing first.** Voltages are stored a million times too large, up to 9.5% of a recording is frozen, and some people have a stray marker that swallows the hardest block.
2. **Theta doesn't clearly rise with difficulty.** With blinks cut out, the middle person changed by −2% from the easiest to the hardest level (95% range −9% to +9%). Blinks became more common in 16 of 18 people, and they inflate theta.
3. **The model didn't beat simple baselines.** Cleaning can also backfire: one way of removing blinks made it *easier* for the model to tell which windows had many blinks (0.72 to 0.84).
4. **Difficulty or the clock?** Everyone did the levels in the same order, so the hardest was always last and a clock scores 1.00. Practice breaks that pattern: its hard block came *before* the main run's easy block. I wrote down predictions and a decision rule [before scoring it](results/trap_predictions.md).

![Trap scores next to the check that doubts them](results/trap.png)

## What this does not show

- **That the model can't do this.** I tested the smallest version, frozen, with 18 people. Rescaling each person by their own whole recording lifts it to 0.69, but that uses the future, and plain band power reaches 0.75 the same way.
- **That a "can't tell" signal is not a clock.** The two trap blocks are only about 2 minutes apart. I planted fake signals to test the trap: it catches a real difficulty effect well, but would usually miss a steady clock.
- **That one narrow pass is real.** I tested six signals, so a result just past the line could be luck.
- **That stimulating at these moments helps anyone.** Recordings can't react to a pulse.

## Next

- **Milestone 5:** replay each recording as if live, using past samples only, and give every method the same safety rules and pulse budget. Elapsed time will be one of the methods.
- **Then:** repeat it on [ds007554](https://openneuro.org/datasets/ds007554), where the task order is random. That is the real fix for the clock problem.

## Run it

You need [uv](https://docs.astral.sh/uv/). The first script downloads 442 MB.

```bash
uv run python 01_download.py
```

Then run the numbered scripts in order, in the same way. `08_embed.py` also downloads the model.

| Scripts | Milestone |
|---|---|
| `01`–`02` | Download the data and look at one person |
| `03`–`06` | Check everyone, then replay the theta rule |
| `07`–`11` | Universal Brain against theta, blinks and other baselines |
| `12`–`17` | The trap: difficulty or the clock? |
| `common.py`, `blinks.py` | Shared loading, data fixes and blink removal |

## Credits and licences

- **My code:** [MIT](LICENSE).
- **Data:** [ds007169](https://openneuro.org/datasets/ds007169) by Matthew Barras and Liam Booth, CC0.
- **Model:** [Universal Brain](https://github.com/facebookresearch/universal-brain) by Meta. The code is MIT, but the weights are for **non-commercial use only** (CC BY-NC 4.0).
- **Theta rule:** my own offline version of the one in Openwater's [closed-loop EEG system](https://github.com/OpenwaterHealth/openlifu-closed-loop-eeg) (Apache 2.0). The differences are listed at the top of `04_theta.py`.

For research only. This is not a medical device or medical advice.
