# mappo: training the outfield network

Our own MAPPO trainer (Yu et al. 2022), built on the env wrapper (`outfield/env/`). The plan, and why each choice was made, is in [docs/mappo_plan.md](../docs/mappo_plan.md). The plan calls this package `outfield/train/`; it lives here in `mappo/`.

## Run it

From the repo root, in the `grf` env:

```bash
python -m mappo.run --preset mock                          # PPO core check, no engine: learns in ~1 min
python -m mappo.run --preset 3v3_attack --set run.updates=1 # M0: one real update end to end
python -m mappo.run --preset finish_1v0 --seed 1            # finishing: 1 outfield player v their keeper, random start; goal +1, on_target +0.1, out -0.05
python -m mappo.run --preset finish_near --seed 1           # finish_1v0 + on_target scaled by shot distance (0 beyond 27.2 m) + advance x0.2
python -m mappo.run --preset pass_2v1 --seed 1 --set run.init_from=runs/finish_1v0/<run>/checkpoint.pt  # drill 2: 2 v 1 + keeper; adds pass_first, lost, advance x0.3
python -m mappo.run --preset B_4v4 --seed 1 --set run.init_from=checkpoints/drill1_finish_close_s11/checkpoint.pt  # stage B: 4 v 4 attack 45 s (+30% academy pass scenes); goal, pass_done x0.35 (first 2), pass_bonus x0.1 at a goal, no_shot -0.3 (no shot inside 27 m), far_goal
python -m mappo.run --preset Midfielder_Policy --seed 1  # 4 v 4 from the middle third, 45 s, play on after a lost ball or the ball out; +1 ours on the ball in their final third, -1 theirs in ours, possession +-0.001/step, chase; B_4v4 terms otherwise. Starts from checkpoints/Midfielder_Policy (the B_4v4 overnight run)
python -m mappo.run --preset 3v2_attack --seed 1            # attacking init: 3 v 2, goal + advance + chase, entropy 0.01
python -m mappo.run --preset 3v2_pass --seed 1 --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt  # + pass and loose rewards
python -m mappo.run --preset 3v2_nodribble --seed 1 --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt  # same, carrier can't dribble (doesn't work: see checkpoint log run 4)
python -m mappo.run --preset 3v2_support --seed 1 --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt  # 3v2_pass + close open receiver + pass_fail -0.1
python -m mappo.run --preset 3v2_pass_power --seed 1 --set run.init_from=runs/3v2_support/20261203_104758_s1/checkpoint.pt  # 3v2_support + power per kick type + re-opened ball head (100-update probe)
python -m mappo.run --preset 3v3_attack --set run.init_from=runs/3v2_attack/<run>/checkpoint.pt  # warm start
python -m mappo.run --preset 3v3_attack --seed 1            # M3: first real learning
python -m mappo.run --preset 4v4_match --set env.n_envs=32 env.sampler=True reward.stage=C
python -m mappo.run --resume runs/3v3_attack/<run>/checkpoint.pt
python -m mappo.run --preset 11v11 --print-config           # see every setting
python -m mappo.evaluate --preset 3v3_attack --baseline random
python -m mappo.evaluate --checkpoint runs/3v3_attack/<run>/checkpoint.pt --greedy
python -m mappo.ablate --preset 3v3_attack --seeds 1 2 --grid ppo.value_norm=True,False model.critic_input=ep,as,fp
```

Any setting can be changed with `--set section.key=value` (sections: `env`, `model`, `ppo`, `reward`, `run`; nested: `reward.weights.duty=0`, `env.config.ss_duration=600`).

Each run writes `runs/<preset>/<date>_s<seed>/`: `config.json`, `metrics.jsonl` (one row per update), TensorBoard events, `checkpoint.pt` (everything needed to resume) and `actor.pt` (the actor alone, for the manager phase and G's joint matches).

## Files

| File | What it does | Plan |
|---|---|---|
| `config.py`, `presets.py` | every setting as dataclasses, `--set` overrides; the mock, 3v3_attack, 4v4_match and 11v11 presets | §4, §7 |
| `model.py` | actor: shared teammate and opponent encoders with masked pooling, MLP trunk, 5 heads. Critic: global state + agent features (`ep`/`as`/`fp`), death masking | §5.1, §5.3 |
| `distributions.py` | masked categorical heads + Beta kick power (one shared, or one per kick type with `model.power_per_kick`); per-head log-probabilities, executed weights, kick indicator | §5.2 |
| `valuenorm.py` | running mean/std of value targets | §1 row 1 |
| `buffer.py` | rollout storage `[T, E, 11, ...]`, GAE with the truncation bootstrap | §5.4 |
| `ppo.py` | the update: clipped actor loss, clipped Huber value loss, entropy, grad clipping, loss masks | §5.5 |
| `rewards_mix.py` | reward stages A/B/C, weights, the shaping fade (keyed to env steps) | §2 |
| `runner.py` | rollout loop over `VecEnv`, frame stacking, logging, checkpoints, actor export | §5.4, §5.7 |
| `evaluate.py` | fixed held-out seeds, stochastic and greedy; random and game-AI baselines | §5.6 |
| `mock_env.py` | a fast stand-in for `VecEnv` with a learnable task, for tests | §8 M1 |
| `ablate.py` | runs a grid of settings and writes a results table | §8 M6 |

Wrapper additions (allowed by the plan's ground rules, documented in `docs/env_wrapper.md`): `outfield/env/rewards.py` (reward keys), `outfield/env/smallsided.py` (`ss_{n}v{m}_{attack|match|defend}` scenes), `info["executed"]` in `outfield/env/actions.py`, and `scenarios.is_full_match` for `ss_*_match`.

## Things to know

- **Loss masks.** Padded slots are out of everything. Overridden steps are out of the actor loss but kept in the critic and the returns. Sent-off players get a death-masked critic input (zeros plus slot one-hot). Slot 0, the keeper, is trained only with `env.keeper=agent ppo.train_keeper=True`.
- **Deferred choices.** With `ppo.use_executed=True` (default), each head's log-probability is weighted by `info["executed"]`, so a sprint that waited for a kick's button gets no credit or blame. The update logs the executed share per head.
- **Health checks** logged every update: `first_ratio_dev` and `first_kl` (≈ 0, else the rollout and update disagree), `clip_frac`, `explained_variance`, entropy per head, `overridden_share`, steps/s. With `run.debug=True` the runner also asserts that every sampled choice is legal and every output is finite.
- **One engine per process.** The trainer process never creates a game; training and evaluation games run in `VecEnv` workers. Evaluation seeds (`run.eval_seed` + k) never overlap training seeds (`env.seed × 1000 + k`).
- **torch on macOS.** See the note in `environment.yml` about the duplicate OpenMP library.
- **Measured on the Mac:** the mock preset reaches 26.8 of an attainable ~27.6 in 150 updates (70 s). One `ss_3v3_attack` update with 4 games × 100 steps takes about 6 s (collection at ~900 steps/s).

## Tests

`pytest tests/test_mappo_core.py tests/test_env_rewards.py tests/test_smallsided.py`: GAE against a naive loop, ValueNorm, legal sampling, joint log-probability, order invariance, compact = padded, loss masks, the reward fade, the first-update ratio, auto-reset alignment, frame-stack clearing, bit-identical resume on the mock, each reward term, every small-sided name, and a 2-update run on real games.
