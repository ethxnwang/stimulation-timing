# Milestone 4: predictions, written BEFORE any practice window was scored (2026-12-27)

AUC here = pick one window from each of two blocks at random. How often does the block named first get the
higher "this looks like 4-back" score? 0.5 = coin flip.

## Timetable (average of 18 people, middle of block to middle of block)
practice 4-back --2.2 min--> main 1-back --8.9 min--> main 4-back

## What each explanation predicts
"Clock" assumes steady drift. In the trap the drift has 2.2 minutes to act, about a quarter of 8.9, so its
dip below 0.5 is small. "Difficulty" assumes the trap score is as good as the milestone 3 score.

| Method (blinks in) | Milestone 3 | Trap: difficulty | Trap: clock | Practice 4 vs main 4: difficulty | ...clock | Late vs early half of a block: difficulty | ...clock |
|---|---|---|---|---|---|---|---|
| Big-blink count | 0.72 | 0.72 | 0.44 | 0.50 | 0.77 | 0.50 | 0.54 |
| Forehead electrodes | 0.71 | 0.71 | 0.44 | 0.50 | 0.76 | 0.50 | 0.54 |
| Blink count | 0.66 | 0.66 | 0.46 | 0.50 | 0.70 | 0.50 | 0.53 |
| 20-40 Hz power | 0.61 | 0.61 | 0.47 | 0.50 | 0.64 | 0.50 | 0.52 |
| Theta at Fz | 0.59 | 0.59 | 0.48 | 0.50 | 0.61 | 0.50 | 0.52 |
| Universal Brain | 0.54 | 0.54 | 0.49 | 0.50 | 0.55 | 0.50 | 0.51 |
| Elapsed time | 1.00 | - | 0.00 | - | 1.00 | - | 1.00 |

(For practice 4 vs main 4, the score is how often MAIN 4-back is rated higher.)

## Main test and decision rule
Main test: the trap with blinks left in. Train on main 1- vs 4-back in 17 people, score the 18th.
95% ranges come from redrawing the 18 people.
- FOLLOWS DIFFICULTY: the whole range is above 0.5.
- FOLLOWS TIME: the whole range is below 0.5.
- CAN'T TELL: the range includes 0.5. If the trap score is also clearly below the same people's milestone 3
  score (range of the difference below 0), add: "difficulty alone does not explain the milestone 3 score".
Supporting, not deciding: patch and ICA versions, practice 4 vs main 4, halves of the four main blocks
(first 10 windows vs last 10 of 21, middle one dropped).
Elapsed time must score 0.00 in the trap. If it does not, the code is wrong.
Six real methods are tested, so one lone result just past the line could be luck.

## Known weak spots
- A steady clock predicts only 0.44 to 0.49, so this test may be too small to PROVE a method is a clock.
- Practice was new, short, and gave a right/wrong sound after each letter. Those could also move the score.
- Drift may not be steady.

## My prediction (also before any result)
Big blinks: more in main 1-back than in practice 4-back, so they follow TIME (score below 0.5).
