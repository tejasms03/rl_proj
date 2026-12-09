# Outfield + MAPPO codebase: a short map

For anyone (person or coding agent) new to `outfield/` and `mappo/`. It says what each part does and why it exists. Details live in the files named here. Written 2026-12-03, branch `mappo-of`.

## The project in one paragraph

We train our team's players in Google Research Football (GRF), using a patched engine (`upstream/`, built with `build.sh`). The **outfield players** (everyone except the keeper) share one neural network, trained with **MAPPO**: one actor, run separately for each player, and one centralized critic that sees the whole game. The **keeper** is trained separately on the `goalkeeper` branch. `outfield/` turns the raw game into something a network can train on (observations, actions, rewards, drills). `mappo/` is the trainer. Training uses small drills (currently 3 attackers v 2 defenders) on the way to full 11 v 11.

```
GRF engine (upstream/)
   │ raw obs per player
   ▼
outfield/env  ── OutfieldEnv: obs (869 numbers per player), masks, actions → engine commands, reward terms
   │            VecEnv: N games in N processes
   ▼
mappo/        ── runner: rollouts → GAE → PPO update → eval / checkpoints → runs/<preset>/<date>_s<seed>/
```

## `outfield/`: the environment side

| File | What | Why |
|---|---|---|
| `config.py` | Engine switches shared by every game we run: action set `v4`, 0.1 s steps, realistic physics, kick power on, **magnet off**, `keeper_auto_save` on | Scripts, training and evaluation all play the same game. The magnet is off so players go exactly where the network sends them. |
| `env/env.py` | `OutfieldEnv`: `reset` / `step` around one GRF game. Our team is always the left team. Slot 0 (keeper) goes to the game's AI unless `keeper="agent"`. Returns obs, a dict of reward terms, `info` (kicks, raw state, ball stats) | The single interface every trainer uses (outfield, keeper, manager) |
| `env/vec.py` | `VecEnv`: many games, one process each; each worker single-threaded; `scenario` may be a list (one scene per worker), with `assign_scenes` spreading a `{scene: weight}` mix over the workers | The engine is CPU-only and allows one engine setting per process |
| `env/observation.py` | The 869 numbers each player sees (self, ball, 10 teammates, 11 opponents, context) plus the critic's global state | Implements `docs/observation_spec.md` exactly. Metres, team frame (+x toward their goal). |
| `env/instructions.py` | A 91-number "instruction" block per player (role, duties, targets) | Lets the manager agent give orders later. The layout is provisional. |
| `env/actions.py` | `Adapter`: 5 action heads per player → one engine command. Heads: move 17, speed 3, ball 8 (none, 4 pass types, shot, curl shot, chip), defend 5, plus a kick power in [0, 1]. Also handles: kick wind-up, sticky buttons, scripted first touch (`fetch_first_touch`), the no-dribble drill, and kick events (`pressed` / `left_foot` / `missed` / `expired`) | GRF's raw action set is awkward: sticky toggles, kicks that need several steps, possession flicker. Steps where the policy's choice didn't reach the engine are marked (`executed`, `overridden`) and left out of the loss. |
| `env/possession.py` | Who "has" the ball, with a short memory | Raw engine ownership flickers to nobody between dribble touches |
| `env/rewards.py` | Every reward term as its own key (`goal`, `advance`, `chase`, `pass`, `pass_fail`, `loose`, `hold`, `checkpoint`, `duty`, …), with constants at the top | The env reports every term separately; the trainer chooses which to use and how to weight them. This makes it easy to add or remove terms. |
| `env/duties.py` | Per-player checks of whether he is doing his job (in position, marking, …) | For the `duty` reward and the manager later |
| `env/scenarios.py`, `env/smallsided.py` | Our own scenes. `ss_{n}v{m}_{attack\|match}` are small-sided drills. Attack mode: one attack per episode, ending on a goal, a lost ball, the ball going out or 30 s. Options: `ss_difficulty`, `ss_start_x` (start depth), `ss_support` (one receiver close and open) | Full 11 v 11 is too hard to learn from scratch, so drills come first |
| `env/bench.py` | Steps-per-second benchmark | Sizes how much training is affordable |
| `scripted/` | Hand-written plays (`play.py`, `run.py`, `scene.py`, `overlay.py`) and **engine checks** (`pass_power_check.py`, `pass_strike_check.py`) | Shows what the wrapper must handle, and tests questions about the engine (e.g. "do passes fail because of power?") without training |
| `checkpoint_log.md` | **History of every training run:** reward, changes, results, conclusions, next options | Read it before changing rewards or drills. Many reasonable-looking ideas have already failed. |

## `mappo/`: the trainer

| File | What | Why |
|---|---|---|
| `run.py` | Entry point: `python -m mappo.run --preset <name> --seed 1 --set section.key=value` | One command per run. `--resume` continues a run; `run.init_from` warm-starts from a checkpoint. |
| `config.py` | Every setting as dataclasses (`EnvCfg`, `ModelCfg`, `PPOCfg`, `RewardCfg`, `RunCfg`), plus `--set` parsing | Each run saves its full config, so it can be reproduced |
| `presets.py` | Named starting points: `3v2_attack` (runs 1–2), `3v2_pass`, `3v2_nodribble`, `3v2_support` (run 5), `3v2_pass_power` (run 6), the curriculum stages `D1a_shoot`, `D1b_shoot`, `D2_pass`, `D3a_defend`, `D3b_defend`, `D4a_match` (each with a gate, printed as a GATE PASS / FAIL line at every evaluation), `3v3_attack`, `4v4_match`, `11v11`, `mock`. Docstrings explain why each exists. | New experiments are new presets, so old runs stay reproducible |
| `model.py` | **Actor:** encodes the player's own row, then pools over teammates and over opponents (the same weights for every teammate, and for every opponent) → heads. **Critic:** reads the global state, one value per player. Options: frame stacking, `power_per_kick`, re-initialising parts after a warm start | Shared weights make one network work for any number of players |
| `distributions.py` | The joint action distribution: 4 masked categorical heads plus a Beta kick power | Masks forbid impossible actions (e.g. kicking without the ball) |
| `buffer.py` | Rollout storage and GAE | Handles terminated vs. truncated games correctly (bootstraps the value at truncation) |
| `valuenorm.py` | Running normaliser for value targets | Standard MAPPO trick that keeps critic targets on a stable scale |
| `ppo.py` | The update: clipped policy loss, clipped value loss, entropy, optional ball-head entropy bonus | Only rows where the policy actually acted count toward the loss |
| `rewards_mix.py` | Combines the env's reward terms: `goal + beta(t) * Σ weight × shaping`. `beta` fades shaping to 0 over training. | Shaping helps early learning; the fade stops it from becoming the goal |
| `runner.py` | The loop: rollouts in VecEnv, GAE, PPO, logging (`metrics.jsonl`, TensorBoard), evaluation every N updates, checkpoints | Everything about a run in one place |
| `evaluate.py` | Fixed-seed evaluation: goals, outcomes, passes, share of time the ball is loose, …, with both greedy and sampled actions | Held-out seeds make updates and runs comparable |
| `watch.py` | Watch a checkpoint play in a game window | For looking at behaviour only. Rendered games differ from headless ones, so never compare numbers. |
| `ablate.py` | Runs a grid of settings and builds a results table | For ablation studies |
| `mock_env.py` | A tiny fake env with no engine | Checks the PPO code in seconds |

**Output of a run:** `runs/<preset>/<date>_s<seed>/`, containing `config.json`, `metrics.jsonl` (one row per update, with an `eval` block every 50 updates), `checkpoint.pt` (full state, for resuming or warm starts), `actor.pt` and TensorBoard events. `runs/` is not in git.

## Other places

- `tests/`: pytest. The ones that matter here are `test_env_rewards.py`, `test_env_actions.py`, `test_smallsided.py`, `test_env_wrapper.py`, `test_mappo_core.py`. Some start the real engine.
- `docs/`: `mappo_plan.md` (trainer design and curriculum), `env_wrapper.md` (reward and metric reference), `observation_spec.md`, `CONTEXT.md` (engine quirks and decisions), `roles/` (outfield, goalkeeper, manager).
- `grf_tools/`: engine measurement and debugging tools, and the duty lab. `upstream/`: the patched GRF engine.

## Lessons so far (details in `checkpoint_log.md`)

- **Runs 1–2** (goal + advance + chase): about 20% goals, all from dribbling. **Never passes.**
- **Run 3:** a mis-normalised entropy bonus made every kick random, and goals collapsed. **Run 4** (no dribbling): GRF knocks the ball about 5 m on every touch and a stopped player doesn't trap it, so "standing on the ball" isn't possible. The policy learned to kick the ball out of play.
- **Run 5** (`loose` penalty, close receiver, small `pass_fail`): **31–36% goals**, but still 0 passes. The ball head had become effectively fixed on "don't kick".
- **Run 6** (separate kick power per kick type, ball head re-initialised to uniform): passes now get kicked at a sensible power, but none complete. Pressing kicks at random broke the play off the ball, and goals went to 0.
- **General rules:**
  - Any ending that costs nothing becomes the policy whenever staying in play costs something (time-outs, kicking the ball out).
  - The magnet is ruled out.
  - `ss_difficulty` barely changes how defenders behave.

## Common tasks

- **New reward term:**
  1. Add it in `env/rewards.py` (put the key in `KEYS`).
  2. Add a test in `tests/test_env_rewards.py`.
  3. Enable it in a new preset (`reward.keys`, optionally `reward.weights`).
  4. Add a row to `docs/env_wrapper.md`.
- **New drill option:** add it in `env/smallsided.py`, read with `_option(builder, "ss_<name>", default)`. Set it through `env.config` in a preset, and test it in `tests/test_smallsided.py`.
- **Several scenes in one run:** `env.scenario_mix = {scene: weight}` (each worker keeps one scene; `env.scene_config` for per-scene options; `reward.by_scene` for a scene's own reward set). Training rows and evaluations then carry a `scenes` block with the same numbers per scene; evaluation episodes are split by the mix's weights, with at least one evaluation game per scene. `python -m mappo.evaluate --checkpoint ... --scene <name>` evaluates one scene alone.
- **Threads:** env workers always run with one thread; the learner uses `run.torch_threads` (0 = min(8, cores // 6), at least 1). Both are printed at the start and logged in the first metrics row.
- **New run:**
  1. Add a preset.
  2. Run the tests.
  3. Do a smoke run (`--set run.updates=2 run.eval_every=0`).
  4. Add a pending entry to `checkpoint_log.md`.
  5. Give the user the command. It always starts with `conda activate grf`.
