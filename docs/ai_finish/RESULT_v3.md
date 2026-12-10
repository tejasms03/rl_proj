# AI finishing fix v3: result (2026-12-09). PASSES every pre-registered mark (PREREGISTERED_v3.md).

Engine runs/local/engine_finish3 (lib 3bd7e6bc, commit 25709fa). Mean +- SE; paired differences.

A. Inert, switch off: AI-only and policy-player identical.
B. Drill, 192 paired attempts each:
| Keeper | Off | On | On - off | Mark |
|---|---|---|---|---|
| Open goal | 0.78 +- 0.03 | 0.96 +- 0.01 | +0.18 +- 0.03 (6.5 SE) | PASS 1 |
| On his line | 0.23 +- 0.03 | 0.23 +- 0.03 | 0.00 (every attempt identical) | PASS 2 |
C. Matches, 40 paired seeds 18601..18640, none failed:
| Per match | Off | On | On - off |
|---|---|---|---|
| Barca goals (PASS 3, ceiling +1.0) | 1.07 +- 0.18 | 1.07 +- 0.18 | +0.00 +- 0.04 |
| Opponent goals | 0.72 +- 0.12 | 0.75 +- 0.12 | +0.03 +- 0.02 |
| Barca shots | 6.08 +- 0.37 | 6.22 +- 0.40 | +0.15 +- 0.11 |
| Open-goal shots | 0.88 +- 0.15 | 0.95 +- 0.16 | +0.07 +- 0.06 |
| Open-goal chance fell to a pass | 0.03 +- 0.02 | 0.00 | -0.03 +- 0.02 |
D. Penalties: code check holds (aim uniform in +-3.0 m, posts 3.66). No penalty occurred in the 80 matches.

Reading: the fix removes a rare failure (an open-goal chance falling to a pass about once in 33 matches)
and puts penalties on target; it does not change Barca's scoring in AI-vs-AI play. Opponent in C is the
built-in AI, not human defending habits.
