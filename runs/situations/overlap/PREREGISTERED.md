# Overlapping full-back, situation check: pre-registration (2026-12-08, before any counted replay)

**Why.** Real playstyles need full-backs that overlap. New engine lever
`set_overlap(side, full_back, winger)` (branch `duty-overlap`, commit 3199905): when that winger
has held the ball 0.5 s in the opponent's half, the full-back sprints past him on the outside,
onside until the ball is played forward; back to his normal duty when we lose it. Inert check on
Aniketh's Mac: `INERT: identical` against the attack-run reference (2 seeds × 1,500 steps).

**Setup.** `manager/situation_overlap.py` on `manager/situation_replay.py`: all-AI 11 v 11
(`11_vs_11_stochastic`, both difficulties 0.95), our shape `STYLES["compact"]`; engine
`ops/local/engine_overlap` (pinned copy of the commit-3199905 build). Slots read from
`left_team_roles` on seed 7300: 1 RM, 3 LB, 6 RB, 10 LM.
- Trigger: our winger (LM 10 or RM 1) receives the ball in open play in their half (we own it, he
  was not the last owner, ball x > 0). At least 50 steps between moments, up to 12 per match.
- Arms, from the same snapshot: none vs overlap (`set_overlap` LB 3 with LM 10 and RB 6 with
  RM 1). Each moment measures the full-back paired with the winger who received.
- Measures over 10 s, stopping at the first restart: `fb_gain_3s_m` (that full-back's largest
  forward gain within 3 s, metres), `fb_ahead_5s` (ahead of the ball within 5 s), pass to him,
  our crosses, shots and xG within 10 s, their xG, ball lost, free kicks.
- Seeds 7301-7340 (40 matches). Per match: mean over its moments of (overlap − none); then mean ±
  SE over matches.

**Pass mark (agreed with Tejas 2026-12-08).**
- Primary: `fb_gain_3s_m`, overlap − none, **higher by more than 2.5 SE** → PASS.
- Secondary (reported, no pass mark): `fb_ahead_5s`. The brief's original primary ("ahead of the
  ball within 3 s") was moved here after the smoke check: at the trigger the full-back stood
  about 19 m behind the ball and the winger kept it about 2.5 s, so even a working run rarely gets
  ahead within 3 s.
- Reported per arm, no pass mark: free kicks (duties near the ball can foul), passes to the
  full-back, crosses, xG, xG against, ball lost.
- The tool's printed PASS/FAIL header uses its own rule (any primary moves by 2.5 SE in either
  direction); the verdict is judged against this file.

**Decision.** PASS → whole-match check (shots against not higher by more than 2 SE; seeds
7401-7528, own pre-registration). FAIL → trace one moment, fix, re-test as v2 on new seeds.
