# Outfield rewards: what is implemented

*Owner: O2 (Rodrigo). Status on 2026-12-02. Code: `outfield/env/rewards.py`, connected to `OutfieldEnv.step` in `outfield/env/env.py`. Branch: `rodrigo-rewards` (local, not pushed). Reasons for every choice: [`docs/DECISIONS.md`](DECISIONS.md).*

Every step the wrapper returns one array per reward term (`float32[11]`, one value per player slot). The reward a player trains on is the sum of all terms.

## The terms

| Term | Who gets it | Weight | Pays when | From |
|---|---|---|---|---|
| `score` | team | ±1 | A goal for (+1) or against (−1) | Plan §2.3 |
| `result` | team | +1 / 0 / −1 | The final whistle of an `11_vs_11` match: win, draw, loss | Plan §2.3 |
| `progression` | team | 0.002 per m | The ball moves toward their goal while we keep it; moving it back subtracts | Plan §2.3 |
| `opp_progression` | team | 0.002 per m | The mirror: subtracts when they move the ball toward our goal while they keep it, adds when they go back | New (2026-12-02) |
| `shot` | team | 0.3 × xG | A shot of ours leaves the shooter's foot; xG is the chance quality from his position | Plan §2.3, weight raised from 0.05 |
| `own_third_loss` | team | −0.03 | We lose the ball to them with the ball in our third (x < −18 m) | Plan §2.3 |
| `duty` | own | 0.002 per step | That player's active duty check is met (`info["duty_ok"] == 1`) | Plan §2.3 |
| `pass` | team | 0.002 per pass | A different one of our players has the ball than the last one of ours who had it | New (2026-12-02) |

"Team" means every present player gets the same value. "Own" means each player gets his own value. "Plan" is `docs/training_plan.md`.

## How each one is worked out

- **Open play only.** `progression`, `opp_progression` and `own_third_loss` pay only while the game mode is normal on both steps and no goal was scored on that step. Restarts and goals move the ball by themselves.
- **Who has the ball.** "We keep it" and "they keep it" use the wrapper's possession memory (a loose ball stays the last owner's for up to 1 s), so a dribble or a pass in flight still counts as ours.
- **xG proxy.** The angle the goal mouth covers from the shooter's position, divided by 90° and squared: 6 m out gives 0.49, 11 m gives 0.17, 20 m gives 0.05, 30 m gives 0.02. It is an invented starting formula, not fitted to data.
- **Shot.** Taken from the wrapper's kick log: a kick with a shot button (`shot`, `curl_shot`, `chip`) at the event `left_foot`. A press that never reaches the ball is not paid.
- **Pass.** The module remembers which of ours had the ball last. It pays when another one of ours has it. The same player's next touch does not pay, and winning the ball back from them does not pay.
- **Duty.** `duty_ok` is 1 (met), 0 (not met) or NaN (the duty doesn't apply now). Only 1 pays. The value is multiplied by `duty_scale` (1 by default), which is the knob for fading the bonus to zero.

## How to use it

```python
from outfield.env import OutfieldEnv
from outfield.env.rewards import Rewards, total

env = OutfieldEnv("11_vs_11_easy_stochastic", seed=1)          # default weights
obs = env.reset()
obs, rewards, terminated, truncated, info = env.step(actions)
rewards["progression"]      # float32[11], one term
total(rewards)              # float32[11], what each player trains on

# Other weights, or a faded duty bonus:
env = OutfieldEnv("11_vs_11_easy_stochastic", rewards=Rewards({"shot": 0.5}, duty_scale=0.5))
```

To change a weight, edit `WEIGHTS` at the top of `rewards.py`. To add a term, add its weight there and its rule in `Rewards.__call__`.

To see the terms on video:
- `PYTHONPATH=. python rewards_video.py --seeds 1 2 3`: the scripted 3v3 attack, with the team terms on screen.
- `PYTHONPATH=. python rewards_match_video.py --seconds 40`: a game through the wrapper, with team terms and each player's duty on screen.

## What has been checked

| Check | Result |
|---|---|
| Each term on made-up game states (no engine) | Pays when it should and not otherwise: advance and retreat for both teams, goals, a restart, a loss in and out of our third, a pass against the same player's touches |
| 3 recorded scripted 3v3 attacks (`rewards_video.py`, seeds 1 to 3) | Totals 0.020 (lost early), 1.153 (goal), 0.176 (long attack, no goal). Shot is 10% to 25% of progression; 3 passes add about 4% |
| Wrapper tests with the rewards connected (`pytest tests/test_env_*.py`) | 34 passed, 3 failed: the same 3 that failed before the change on this Linux build |

## Not checked yet

- `duty` and `opp_progression` in a real game: both were 0 in the 3v3 attacks (no instructions there, and the scene ends when they win the ball). The match video is the first check.
- How much each term adds up to over a full match. The figures used to pick the weights (progression 2 to 3 per match, 100 to 300 passes) are estimates, not measurements.
- Training with these rewards. Nothing has been trained on them.

## Known gaps

- **Shots by the game's AI.** While the game's AI plays the ball for us (`ai_on_ball`), its shots are not in the wrapper's kick log, so `shot` stays 0 in that phase.
- **Ball-winning duties.** The plan scores press, contain and double team on winning the ball. Only the position check (`duty_ok`) is paid so far.
- **Fading the duty bonus.** `duty_scale` exists, but the schedule that takes it from 1 to 0 by the end of stage 2 is not written.
- **Set-play duty** (plan §2.3, 0.05): not implemented.
- **Team sign-off.** The terms and weights are O2's proposal; the team has not agreed them yet.

## Ideas not implemented

Winning the ball back (more in their half), a yellow-card penalty, entering their box with the ball, a shot conceded, putting the ball out of play.
