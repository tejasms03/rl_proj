# Drill 1 (finishing): what was run and where it stands

*Owner: O2 (Rodrigo). Status on 2026-12-04. Branch: `rodrigo-drills`, based on `mappo-of` (61b4f42).*

Drill 1 is one outfield player against their keeper (scene `fin_1v0`). The best checkpoint scores on 82% of attacks against the game's keeper at difficulty 1.0, from starts 11 to 54 m from goal. It still has two known weaknesses, listed at the end.

**Checkpoint to use:** `checkpoints/drill1_finish_close_s11/` (`checkpoint.pt` to resume or warm-start, `actor.pt` for the actor alone). Trained locally as `runs/finish_close/20261204_150126_s11`.

## The drill

| | |
|---|---|
| Scene | `fin_1v0` (`outfield/env/finishing.py`): our keeper + 1 outfield player, their keeper alone |
| Start | Ball at a random spot, player about 1 m behind it. `fin_x` sets the depth (0 halfway, 1 their goal line), `fin_y` the width |
| Ends | Goal, ball out of play, their keeper has the ball (terminated), or 20 s (truncated) |
| Their keeper | The game's AI, `fin_difficulty` 0.05 at first, 1.0 in the last stages |

## Rewards of the final checkpoint (preset `finish_close`)

| Term | Value | Pays when |
|---|---|---|
| `goal` | +1 | Goal |
| `on_target` | up to +0.2 | First shot on target of the attack, scaled by distance: 0 from 27.2 m or further, rising linearly to the goal |
| `out` | -0.05 | The attack ends with the ball out of play (not the corner a save gives) |
| `advance` | at most +0.2 | The ball gets closer to their goal than before in this attack |
| `lost` | -0.3 | Their keeper ends up with the ball (a save of a shot on target is not charged) |
| `chase` | potential-based | Our player closes on a loose ball |
| `loose` | weight 0.3 | Grows while nobody has the ball |
| `far_goal` | -0.7 | A goal whose shot left the foot beyond 27.2 m, so it nets +0.3. A training rule, not for matches |

All fixed for the whole run (no fade).

## What was tried, in order

Goal rate is the greedy evaluation of 100 episodes unless noted.

| Step | Change | Goal rate | What it showed |
|---|---|---|---|
| Original `finish_1v0` (2 seeds, 1.6M steps, cluster) | goal +1, on_target +0.1 from anywhere, out -0.05; starts 11-54 m | 14% and 21% | Shot as soon as it had the ball (attacks of ~3 s); the keeper took 68-83%. A weak shot that reaches the keeper paid on_target |
| Reward changes only (cluster, 1.6M steps each) | on_target by distance + advance; plus a time cost; plus lost/chase | 16%, 15%, 7% | None beat the original. With the time cost it went back to shooting at once |
| on_target weight x4 | up to +0.4 | 13% at 400k steps | No change in behaviour |
| **Start close** (cluster, 2 seeds) | `fin_x=[0.6,0.85]`, 8-22 m | 43% and 46% at 400k steps | The first thing that worked: it has to experience close finishing before it can prefer it |
| Stage 2 (local) | `fin_x=[0.3,0.85]`, from the close-start checkpoint | 62% | |
| Stage 3 | `fin_x=[0.0,0.8]`, the original range | 79% | Against 14-21% without the distance stages |
| Stage 4 | + `lost` -0.3, `loose` x0.3 | 82% | Keeper ends up with the ball: 10% -> 6% (300 episodes, sampled actions) |
| Stage 5 | their keeper at difficulty 1.0 | 88% | Before this stage the same policy scored 44% (close) and 70% (far) against that keeper; after it 64% and 93% |
| **Stage 6, `finish_close`** | + `far_goal` | **82%** | The checkpoint to use. By start distance: 76% (11-22 m), 81% (22-38 m), 94% (44-54 m) |
| Stage 7 | far starts only, far goal worth 0 | discarded | Long shots from halfway did not change (83% of goals) and close finishing fell from 76% to 36%: it forgot what it no longer practised |

## Known weaknesses

- **Long shots from halfway.** From starts 44-54 m, about 82% of attacks are goals from shots taken 30 m or more from goal, even with `far_goal`. The game's keeper lets them in at any difficulty (93% at difficulty 1.0 before the rule). This is a finding about the engine and the keeper as much as about this policy.
- **Close finishing.** From 11-22 m, 16% of attacks end with the shot wide and 7% with the keeper taking the ball.
- **It never passes** (0 attempts): there is nobody to pass to in this drill.
- **One chain of single-seed runs.** Each stage starts from the previous checkpoint; no stage was repeated with a second seed. 100-episode evaluations carry roughly +-4 points.
- **Drill 2 (2 v 1 passing) does not work yet.** The first run from this checkpoint ended at 7% goals; the cause is being checked (the network had never seen a team-mate or a defender, and the defender was at difficulty 1.0).

## How to reproduce the last stages

```bash
# stage 5 -> stage 6, each from the previous stage's checkpoint
python -m mappo.run --preset finish_v3 --seed 10 --set 'env.config.fin_x=[0.0,0.8]' env.config.fin_difficulty=1.0 \
  'reward.keys=["goal","on_target","out","advance","lost","chase","loose"]' reward.weights.lost=1.0 reward.weights.loose=0.3 \
  run.updates=500 run.init_from=<stage 4 checkpoint>
python -m mappo.run --preset finish_close --seed 11 --set run.updates=500 run.init_from=<stage 5 checkpoint>

# evaluate by start distance
python -m mappo.evaluate --checkpoint checkpoints/drill1_finish_close_s11/checkpoint.pt --greedy --episodes 100 \
  --set 'env.config.fin_x=[0.6,0.8]'
```

Setting `OMP_NUM_THREADS=2` made collection about 40% faster on the cluster nodes (24 vCPUs, 20 games).
