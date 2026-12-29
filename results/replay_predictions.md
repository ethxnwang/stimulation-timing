# Milestone 5: design and predictions, written BEFORE any replay was run (2026-12-27)

A "pulse" here is a line in a table. Everything is recorded data and simulation.

## Words
- High-load block: main 3-back and main 4-back. Low-load: main 1-back and 2-back. Each half is about 340 s, so
  a method that fires blindly and evenly puts about 50% of its pulses in high-load blocks.
- Main score: per person, the share of that person's pulses that land in high-load blocks.
  A person with no pulses counts as 50% (no information), and is reported.
- Certainty: 95% range from redrawing the 18 PEOPLE, plus a sign-flip p-value. Never from pulses.

## Methods (each gives a number that is compared with a cutoff)
| Method | Number | Updated |
|---|---|---|
| Theta rule | Openwater's: Fz theta, last 0.2 s, against the person's own rest (z) | every 0.04 s |
| Theta, 8 s | median of that z over the last 8 s (same window length as the model) | every 1 s |
| Universal Brain | tiny, frozen, last 8 s -> classifier trained on the other 17 people (main 1- vs 4-back) | every 1 s |
| Blink counter | blinks over 150 uV in the last 8 s, each fading from 1 to 0 as it ages | every 1 s |
| Elapsed time | seconds since the recording began | every 1 s |
| Random | a random number, 200 repeats averaged | every 1 s |

## The gate, the same for every method
1. The person's own 60 s of rest is finished (Openwater asks for 100 s; this dataset has about 60).
2. A main n-back block is running. (Practice is not stimulated.)
3. The method's number is above its cutoff.
4. Artifact check on Fz theta: z below 10, and within 10 MADs of the last 500 accepted values (their rolling filter).
   Also no firing during a frozen signal, or for 1 s after a freeze longer than 48 ms (milestone 2's rule).
5. At least 15 s since the last pulse started.
6. Pulse budget, see below.

## Two comparisons, both planned
**A. As built.** At most 10 pulses per session. Theta fires above z = 1.5. The classifier methods (Universal Brain,
blinks, elapsed time) fire when they think 4-back is more likely than 1-back (probability above 0.5). Theta 8 s uses
z = 1.5 too. Random fires when its number is above 0.5.
Why it's needed: it is what the real system would do. Why it's not enough: a method that is ready all the time spends
all 10 pulses in 1-back, simply because 1-back comes first. The score then measures the cap, not the method.

**B. Fair budget. This is the main test.** At most 5 pulses per BLOCK, no session cap. Each method's cutoff is chosen on
the other 17 people so that they average 10 pulses per session. A perfect method would fire 5 + 5, all high-load.
A blind one would score 50%. (Up to 20 pulses are possible in one person: this is a measuring tool, not a safety rule.)
For the classifier methods, the 17 people's own scores come from classifiers that did not train on them either.

## What counts as a win (comparison B)
- Universal Brain beats theta if the 95% range of (Universal Brain minus theta rule), per person, is all above 0.
- A method beats blind firing if its range is all above 50%.
- To be useful, Universal Brain must also beat the blink counter.
- Even a win would NOT show that it detects effort: high-load blocks always come last, so elapsed time should win.

## Also reported
Pulses per level, pulses in 4-back alone, people always on / always off, share of pulses within 1 s after a blink
(against the share of allowed time that is that close to a blink), and the delay.

## 8 electrodes
Openwater's code reads a g.tec BCI Core-8. g.tec's software lists its positions as Fz, C3, Cz, C4, Pz, PO7, POz, PO8.
This dataset lacks PO7, POz and PO8. Used instead: O1 for PO7 and O2 for PO8 (each 30 mm away, kept at their true
positions), and the average of Pz, O1 and O2, placed at POz. That average adds no new information: really 7 electrodes.
There is no forehead electrode, so the blink counter must watch Fz. Its size cutoff is set on the 17 training
people, so that it finds as many blinks as the forehead version does.

## Predictions for B (share in high-load blocks)
| Method | Claude | Me |
|---|---|---|
| Elapsed time | about 100% | |
| Blink counter | about 60-65% | best of the three |
| Theta rule | about 52-55% | |
| Universal Brain | about 50-53%, no clear win over theta | about 60% |
| Random | 50% | |

Claude's prediction for A: theta, blinks and random spend nearly everything in 1-back, so 0-10% high-load.
8 electrodes: theta exactly the same (it only uses Fz), blinks worse, Universal Brain still near 50%.

## My prediction (before any result)
1. In comparison A (10 pulses per session), most theta pulses land in 4-back.
2. In comparison B, Universal Brain scores about 60%.
3. In comparison B, the blink counter does best out of theta, Universal Brain and blinks.
