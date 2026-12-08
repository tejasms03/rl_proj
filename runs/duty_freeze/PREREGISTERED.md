# Freeze re-check with pressing and stepping out on: pre-registration (2026-12-08 03:10, before any match)

Why: the press and stepping-out duties (both PASS on situation replay) change who challenges the
carrier, and freezes came from defenders who never challenge. Before they go into styles, check
they do not bring freezes back (stall breaker stays OFF, as decided after v2).

Setup: `manager/duty_freeze_check.py` (as manager/stall_check.py), engine shim `engine_slide`
(the build that passed stepping out). Compact all match, keeper v3, AI 0.95 v 0.95, opponent style
from the seed, full time, no other orders. Duties on = set_press(3, 50 m, 10 m) + set_step_out(12 m)
on slots 4 and 5, reapplied after every tactics change.
  A. Seeds that froze before: 4104, 4106, 4209, 4223, 4306, 4349, 4357, 4447, duties on.
  B. Fresh seeds 5201-5264, duties off and on, paired.
A freeze: the ball's path over 300 consecutive open-play steps is under 3 m (manager.ai_env).

Pass mark: freezes with duties on in B no more than with duties off in B, and at most 1 of the 8
in A. Reported with no pass mark: goal difference, goals, xG and shots against, on - off (mean ± SE
over the 64 pairs).

Decision: PASS -> duties are safe to use in styles. FAIL -> replay each frozen seed, find which
player stands still and why, fix in the engine, re-check on new seeds.
