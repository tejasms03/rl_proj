# Sweeper keeper (job 3): status, stopped 2026-12-08 14:05 (no counted run)

**Verdict: 🔴 lever built and inert, the rule fires, but the engine keeper does not act on it.**
No pre-registration was frozen and no counted seeds (8101-8140, 8201-8328) were used: a counted
test of a lever that does not move the keeper would only be a known FAIL. All numbers below are
from spare trial seeds (8190-8197) and are not a result.

## Built (branch `duty-sweeper`)
- `set_sweeper(side, on, margin_s=0.3)` and `get_sweeper_sweeps(side)` (engine, `ai.cpp`,
  `football_env_core.py`, `football_env.py`). Rule (`TeamAIController::SweeperTick`, every tick):
  ball loose and below 2 m; its predicted path (engine `Ball::Predict`, 2.5 s) enters the space
  behind our deepest outfield player within 35 m of our goal line, at a point our keeper reaches in
  time (0.3 s start-up, 8 m/s) and `margin_s` before their nearest player → `ApplyKeeperRush()`,
  target = that point; committed until someone touches the ball, play stops or 2.5 s.
- Keeper movement: `goalie_default.cpp` aims at the sweep target at sprint;
  `elizacontroller.cpp` forces `manualMovement` while sweeping.
- **Inert**: `INERT: identical` against Aniketh's attack-run reference after every change.
- `manager/situation_sweeper.py`: trigger = their pass into the space behind our line that the
  keeper can win (the rule's race check); measures over 5 s: keeper first, their shot / xG / goal,
  keeper's distance out, free kicks; diagnostic: engine sweep counter, loose low-ball steps.

## What the trials showed (8 matches, 19 sweep chances, sweeper − none)
| engine version | keeper first | keeper out (m) | rule fired in 5 s |
|---|---|---|---|
| rush flag only (engine `ApplyKeeperRush`) | +0.00 | +0.26 ± 0.26 (2 seeds) | – |
| + target = interception point | +0.00 | +0.53 ± 0.28 | +0.37 ± 0.13 |
| + forced manual movement | +0.00 | +0.59 ± 0.25 | +0.37 ± 0.13 |
| + committed sweep (until touched / 2.5 s) | +0.00 | +1.05 ± 0.44 | +0.37 ± 0.13 |

Whole all-AI matches with the sweeper on (seeds 8190, 8191): 2 and 0 sweeps; the keeper never left
the box. The Python rule on ppo (`manager/sweep.py`, keeper v3) swept 0.84 ± 0.16 times per match.

## Diagnosis
1. The engine's own rush (`ApplyKeeperRush`) is only read in `goalie_default.cpp` when the ball is
   NOT bound for goal; a through ball toward our goal is usually "bound for goal", so the rush did
   nothing. Fixed by aiming at the interception point directly.
2. When the keeper is the player nearest the loose ball, `ElizaController` gives him no movement
   until he is within 1 s of it (`manualMovement` false). Forced on while sweeping.
3. Still almost no movement: something later in the keeper's command queue (most likely the
   deflect / pick-up animations queued by `_KeeperDeflectCommand` before the movement command)
   takes priority. Not investigated further.

## Next step (if picked up)
Trace one sweep chance tick by tick with `get_last_commands("left")` for slot 0 to see which
command the keeper executes while `SweeperTarget` holds; skip the deflect commands while sweeping
if they are the cause. Then freeze the situation pass mark (brief_sweeper.md section 4) on seeds
8101-8140 and the whole-match check on 8201-8328.
