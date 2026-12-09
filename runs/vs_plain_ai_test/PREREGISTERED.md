# Gegen / gegen2 vs GRF's own AI at hard: pre-registration (2026-12-09, written before any counted match)

Question (Tejas, 2026-12-09): is our team better than the plain game AI that ships with GRF, at hard?
Earlier evidence (runs/gegenpress_test, seeds 10761-10800, n=40): gegen minus plain, net xG 🟢; goal difference
+0.45 ± 0.28 (lean only). Gegen2 was never played against the plain AI.

Script: manager/vs_plain_ai_test.py. Engine: ops/local/engine_habit8 (registry styles gegen / gegen2 as on
attack-run). Both sides the engine's own AI at 0.95 v 0.95 (set on both sides, asserted every match),
`11_vs_11_stochastic`, engine keepers, full matches. Theirs: plain AI (no habit, no style).
Ours: plain, gegen, gegen2, every arm on every seed. Counted seeds 16201-16400 (n = 200 per arm, 600 matches).
Smoke: seed 16200 (not counted). Paired by seed; mean ± SE over matches. Points: win 3, draw 1, loss 0.

## Pass marks (per arm: gegen, gegen2; each arm minus plain, paired by seed)
- P1 (MAIN): points per match higher by > 2 SE -> "beats the hard AI on results".
- P2: net xG (xG for minus xG against) higher by > 2 SE -> "out-creates the hard AI".
P1 + P2: better on results and chances. P2 only: better chances, results not shown at n = 200.
Neither: not shown better.

## Control
Plain v plain (same AI, same difficulty both sides): goal difference must be within 2 SE of 0.
If not, left/right is not even in this setup and both verdicts are unsafe (report, do not count).

No other arms, seeds or measures are counted. Anything else in summary.md is reported, not judged.
