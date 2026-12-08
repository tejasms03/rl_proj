# Stall-breaker check v2: pre-registration (2026-12-08, before any match with v2)

v1 (runs/stall) FAILED: it ended the 4 known freezes, but 3 of 64 fresh matches froze with it on
(4306, 4349, 4357; 0 with it off). Debug replay of 4349: the defender marking our standing
striker was 6.4 m straight goal-side; v1 let him "hunt", but the hunt only moves a defender when
his target is off to the side (NeedDefendingMovement), never straight forward, so he stood still.

v2: once the carrier has had the ball > 3 s and moves < 1.8 m/s (over 2 s), his marker, if within
his chase distance, goes to win the ball as the team-pressure player does (ball magnet, haste,
sprint toward the carrier). Breaker off: upstream code path unchanged.

Setup: `manager/stall_check_v2.py` (the frozen v1 script with new seeds); compact all match, keeper
v3, AI 0.95 v 0.95 (opponent style from the seed), no orders, every match to full time. A freeze =
the ball's path over 300 consecutive open-play steps is under 3 m.
  A. Seeds 4104, 4106, 4209, 4223 (froze with no orders), 4306, 4349, 4357 (froze with v1 on),
     breaker on.
  B. Fresh seeds 4401-4464, breaker off and on, paired.

Pass mark: no freeze in A, and no freeze in B with the breaker on. Goal difference, goals, xG and
shots against (on - off, mean ± SE over the 64 pairs) reported with no pass mark.

Control (done first): breaker off is inert (positions identical to the unpatched engine, every
player AI, seeds 1 and 2, 1500 steps, 0.95 both sides).
