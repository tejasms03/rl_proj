# ppo/: the team's PPO

*Reference PPO written by Claude for the team (2026-11-29), so the keeper, outfield and manager groups can train now. M1 writes his own later in `rl/` while learning; this one is the yardstick to check it against.*

## What PPO expects from a network

```python
logits, power, value = policy(actor_obs, critic_obs)
```

| | Shape | What |
|---|---|---|
| `actor_obs` | float32 `[B, 960]` | one row per player: the env's `obs["actor"]` |
| `critic_obs` | float32 `[B, 2016]` or `None` | the env's `obs["state"]` (the whole match), only if the critic uses it |
| `logits` | `{"move": [B,17], "speed": [B,3], "ball": [B,8], "defend": [B,5]}` | **raw scores**, no softmax |
| `power` | float32 `[B, 2]` or `None` | Beta(a, b) numbers, **both > 1** (`softplus(x) + 1`) |
| `value` | float32 `[B]` | the critic's guess |

- **PPO applies the masks**, not the network: blocked scores are set to −1e8 before the softmax (exactly probability 0, and no NaN in the entropy, which −inf would give). The masks come straight from `obs["masks"]`.
- **Kick power only counts when the ball action is a kick** (`ball != 0`), in both the log-probability and the entropy.
- **Tuple networks** (Bernard's KeeperNet: `(move, speed, ball, defend, power), value = net(x)`) plug in with `TupleNet(net)`.
- `MLPActorCritic(960, critic_dim=2016)` is a ready network: separate actor and critic, and the critic reads the whole match plus the player's own row (one guess per player, MAPPO style).

## Pieces

| File | What |
|---|---|
| `distributions.py` | `ActionDist`: masked pick-one heads + Beta kick power; `sample`, `mode`, `log_prob`, `entropy` |
| `policy.py` | The network contract, `MLPActorCritic`, `TupleNet`, `act` (numpy in/out) and `evaluate` (torch, with gradients) |
| `buffer.py` | `RolloutBuffer`: one round of play; GAE with uneven time gaps (`gamma ** dt`), time-limit cut-offs bootstrapped from the critic |
| `ppo.py` | `PPO`, `PPOConfig`: clipped policy loss, value loss (optionally clipped), entropy, minibatches, gradient clipping, KL early stop, lr annealing |
| `vec.py` | `SubprocVecEnv` (one game per process), `SyncVecEnv`, `RewardHook` / `make_outfield` (reward terms that need raw game data run inside the game's process) |
| `runner.py` | `Runner` + `Group`: several brains in one match (e.g. keeper on slot 0, outfield on 1-10), frozen or training |
| `train.py` | `Trainer`: the loop, `log.jsonl` (+ W&B if installed), checkpoints, resume |
| `rewards.py` | `CheckpointHook`: "move the ball toward goal" (GRF's checkpoints idea): 10 rings, +0.1 each the first time we have the ball inside, the rest paid on a goal |
| `keeper.py` | `KeeperRewardHook`: Bernard's `keeper_reward` + his metrics, inside each game |
| `envs.py` | Small test tasks: CartPole, `ToyKick` (button + power, some blocked), `ToyUneven` (uneven decision gaps) |

**Left out of the loss:** steps where `info["overridden"]` is True (the game's AI had the ball, the keeper was the AI's, a kick was winding up) count for the critic but not the policy. Absent slots count for nothing.

## Checks (all run 2026-11-29 on M1's Mac)

```bash
PYTHONPATH=. python -m pytest tests/test_ppo_core.py tests/test_ppo_rewards.py   # 14 hand-checked tests
PYTHONPATH=. python -m ppo.examples.sanity all                       # CartPole, ToyKick, ToyUneven
PYTHONPATH=. python -m ppo.examples.football_smoke                   # one striker, empty goal
PYTHONPATH=. python -m ppo.examples.football_smoke --scenario academy_3_vs_1_with_keeper \
    --slots 1 2 3 --state-critic --steps 300000 [--checkpoints]     # three attackers, one brain
```

| Check | Pass mark | Result |
|---|---|---|
| Blocked option never sampled (10,000 draws); power in (0, 1); power ignored when not kicking | exact | pass |
| GAE vs hand-worked numbers: even gaps, uneven gaps, terminated, truncated | exact | pass |
| Overridden steps leave the actor's weights unchanged | exact | pass |
| CartPole (500k steps, CleanRL's settings) | average return ≥ 475 | 482.7 |
| ToyKick (right button and power; buttons 5-7 blocked) | reward ≥ 0.85, no blocked button | 0.972, 0 |
| ToyUneven (best option depends on `gamma ** dt`) | ≥ 90% quick option | 100%; with the gaps hidden: 0% (control) |
| Empty-goal striker (50k steps) | goals per 1,000 steps ×3 | 8.5 → 104.6 |
| Three attackers, one brain, whole-match critic (300k steps, magnet off) | goals per 1,000 steps ×3 | **not passed** (cause: the magnet, below; passes with `ball_magnet`): 0.0 → 0.1. Episodes rarely end in a goal, so with +1 per goal only there is almost nothing to learn from in 300k steps |
| Same, plus the ball-toward-goal reward (`--checkpoints`, 300k steps) | goals per 1,000 steps ×3 | **not passed**: 0.0 → 0.0. (The reward total 0.27 → 0.85 is mostly free: the ball starts about 8 rings in.) The trained team runs at goal and is tackled within 1.5 s, never shooting. |

**Why the 3-attacker drill fails (checked 2026-11-30): the magnet.** With `use_magnet: false` (our setting) almost nobody can score in this drill, so there is nothing to learn from. Goals in 100 episodes, varied seeds:

| Who attacks | Magnet off (ours) | Magnet on |
|---|---|---|
| The game's own AI (`ai_on_ball`) | 0 | 8 |
| Random allowed buttons | 1 | 7 |

Turning the other six switches off one at a time changes nothing (0/40 each); turning the magnet on alone gives 5/40, the same as all changes off (6/40). The magnet does not touch players the game's AI plays (all 3 attackers on the AI: 32/100 with it on or off), so the problem is players **our code moves** not receiving the ball.

**Fix: engine switch `ball_magnet`** (off by default; 2026-11-30): with the magnet off, it stays on for the one player the ball belongs to or is coming to, unless the opponent has it. AI on the ball: 0 → 8 goals per 100, the same as the full magnet.

Rerun with `--config '{"ball_magnet": true}'`, 300k steps, goal share per tenth of training:

| Setup | Goals per episode, start → best → end | Verdict |
|---|---|---|
| B: our brain does everything, plus `--checkpoints` | 1% → 23% → 11% | **learns** (but unstable: dipped to 4% before recovering; the script's ×3 mark on goals per 1,000 steps says FAIL because the end includes the dip) |
| A: `--ai-on-ball`, our brain only moves the players without the ball, goal reward only | 8% → 16% → 3% | does not learn: goal-only reward is too thin for off-ball movement |

**Passed (2026-11-30): setup B, longer, with a shrinking learning rate** (`--steps 2000000 --envs 8 --lr 2.5e-4 --anneal`, stopped at 517,120 steps once the answer was clear): goals per episode **4% in the first 100 updates → 90% in the last 100**, rising steadily with no collapse (5%, 16%, 62%, 78%, 81%, 86%, 87%, 89% per eighth). So the PPO does teach three players sharing one brain to combine and score. About 150 steps/s with 8 games on an 8-core Mac.

CartPole needs entropy 0.01 and value clipping (CleanRL's settings); with neither it got 307-438.

## Training the keeper

```bash
PYTHONPATH=. python -m ppo.examples.train_keeper --steps 2000000 --envs 8 --run-dir runs/keeper_v1
```

- `runs/keeper_v1/log.jsonl`: one line per update: `keeper/episode_return`, `keeper/reward_keeper`, `keeper/goals_against_count`, `keeper/b4_ok`, `keeper/passes_completed_count`, `keeper/passes_lost_count`, losses, KL, explained variance. `--wandb-project NAME` also sends them to W&B (needs `pip install wandb` and a login).
- `runs/keeper_v1/checkpoints/keeper_latest.pt`: KeeperNet's weights only, `KeeperNet().load_state_dict(torch.load(path))`. Numbered `.pt` files resume a run: `--resume path`.
- **The outfield is the game's AI by default** (`--outfield ai`: `OutfieldEnv(ai_slots=range(1, 11))`, added 2026-12-01). `--outfield random` presses random allowed buttons; `--outfield-checkpoint` plays a frozen outfield brain. Note: against `11_vs_11_easy_stochastic` behind the AI outfield the keeper faces few shots (even a random keeper concedes ~0.2 a match), so use a harder opponent or the drills.

## Not done yet

- Outfield training script with the instruction sampler and the reward terms (the rewards are still "to be decided" in `docs/env_wrapper.md`).
- The manager's environment (M2): PPO already handles its uneven decision gaps (`info["dt"]`).
- GPU: everything runs on CPU; the networks are small and the game is the slow part.
