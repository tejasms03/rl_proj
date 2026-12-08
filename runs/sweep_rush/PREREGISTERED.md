# Sweep + 1v1 rush: pre-registration (2026-12-08, before any match)

Rule: manager/sweep.py, sweeping rule (unchanged) plus a 1v1 rush: when their player has the ball
in our half within 25 m of our goal line and none of our outfield players is closer to our goal,
the keeper sprints at where the carrier will be 0.3 s ahead, handing back to keeper v3 within
1.5 m. Otherwise keeper v3 plays.

Arms: rush on (this run, 7 styles x seeds 8001-8032 = 224 matches) vs keeper v3 alone (the off
arm already played in runs/sweep, same seeds and setup: both teams game AI at 0.95, our style
fixed, opponent style from the seed).

Q1 (does it help?): goals against, rush on minus off, paired. Helps = lower by > 2 SE for at least
one style; safety = no style higher by > 2 SE.
Q2 (does it change the answer from compact?): with rush on, each style's GD minus compact's GD
(rush on), paired. PASS = some style beats compact by > 2 SE; then a sealed re-check on
8101-8132 before use. Otherwise FAIL.
