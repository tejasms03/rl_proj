# MAPPO for the outfield network: implementation plan

*Written 2026-11-29 from Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (NeurIPS 2022, arXiv:2103.01955v4) and the repo at `env-wrapper@bdf367b`. Owner: O1.*

> **Implemented (2026-11-29) in [`mappo/`](../mappo/README.md)**, not `outfield/train/` as written below; file names inside the package are as listed in §4. Wrapper additions: `outfield/env/rewards.py`, `outfield/env/smallsided.py`, `info["executed"]`, `scenarios.is_full_match` for `ss_*_match` (all in `docs/env_wrapper.md`). Branch: `mappo-of`.

## 0. What to build, in one paragraph

A self-contained PyTorch MAPPO trainer in `outfield/train/` for the shared outfield network. It trains on the existing `OutfieldEnv` / `VecEnv` wrapper. It must run unchanged on **small-sided games (2v2 to 5v5)** and on **11v11**, so cheap 3v3/4v4 runs can validate the code, rewards and hyperparameters before long 11v11 runs. Rewards are **staged**: every term is a separate key with its own weight and on/off flag. The policy uses **shared per-player encoders** (one small network reused for every teammate row and every opponent row) and is feed-forward (MLP). No recurrent network.

### Decisions already made (2026-11-29)

| Question | Decision |
|---|---|
| Who writes PPO | Our own MAPPO in `outfield/train/`. No dependency on M1; M1 can reuse it later. |
| Reward for first runs | Staged: goals + GRF-style checkpoint reward first (what the paper used on GRF), then the training plan's terms one at a time, each behind a flag. |
| Small test games | A generator for N-v-N (2 to 5 outfield players a side, plus keepers) with two modes: `attack` (one attack per episode, like today's `outfield_3v3`) and `match` (both teams attack and defend, kickoffs, time limit). |
| Network | Shared player encoders + masked pooling, MLP trunk. **No GRU** (decided 2026-11-29: the observation already carries velocities and a memory block; a GRU adds the most bug-prone trainer code). Optional frame stacking is the only memory test. |

### Ground rules

- **Do not touch the engine** (`upstream/third_party/`) or the action set. Engine `v1.0` + `v1.1`/`v1.2` switches are frozen (`PLAN.md`, `docs/CONTEXT.md` §3).
- **Do not change existing wrapper shapes** (`docs/env_wrapper.md`). Allowed wrapper changes: new reward keys in the `rewards` dict, new scene registrations, extending `scenarios.is_full_match` so small `match` scenes treat their time limit as a real end, and a new `info["executed"]` key (section 12, bug A1). Update `docs/env_wrapper.md` for every such change.
- Branch: `mappo`, created from `env-wrapper` (the wrapper isn't on `master` yet).
- Read first: `docs/env_wrapper.md`, `docs/training_plan.md` §2, `docs/CONTEXT.md` §7 (engine traps), `outfield/env/observation.py` (`ACTOR_LAYOUT`, `MATE_BLOCKS`, `OPP_BLOCKS`, `state_layout`), `outfield/env/actions.py` (masks, `overridden`).
- One engine per process (`CONTEXT.md` §7.7): never create two envs in the trainer process; all games run in `VecEnv` workers.

---

## 1. Recommendations from the paper, and how we apply them

| # | Paper recommendation | Evidence in the paper | How we apply it |
|---|---|---|---|
| 1 | **Value normalisation**: standardise value targets with running mean/std; denormalise the critic output when computing GAE | §5.1, Fig. 2, Fig. 15: never hurts, often helps a lot (MPE Spread, hard SMAC maps) | `ValueNorm` module (running mean and variance, debiased EMA, β = 0.99999 as in the reference code). On by default; flag for the ablation. |
| 2 | **Critic input: global state plus agent-specific features**, without needless dimensions ("AS"/"FP" states) | §5.2, Fig. 3/4/16: concatenated local observations (CL) is worst; environment state alone (EP) weak on hard maps; agent-specific (AS) and pruned (FP) best | `critic_input` flag: `ep` = `obs["state"]` + slot one-hot; `as` = state + own 960 row; **`fp` (default)** = state + slot one-hot + own self, ball, context and instruction blocks (own teammate/opponent rows dropped: already in the state). |
| 3 | **Few epochs, few mini-batches**: ≤ 10 epochs on hard tasks, 15 on easy; avoid splitting into many mini-batches | §5.3, Fig. 5/6/17. GRF settings used 15 epochs, 2 mini-batches (Table 19) | Small-sided presets: 15 epochs, 2 mini-batches. 11v11 preset: 10 epochs (5 if unstable), 1–2 mini-batches. |
| 4 | **Clip ε ≤ 0.2**; smaller = more stable, slower | §5.4, Fig. 7/18 | Default 0.2; 0.1 for 11v11. Same ε clips the value loss. |
| 5 | **Large batch** (envs × rollout length × agents); find the critical size, then tune for sample efficiency | §5.5, Fig. 8 (GRF 3v1 and counterattack included) | Batch is reported in agent-steps per update. Presets target ≥ 10k agent-steps for small games, ≥ 50k for 11v11; raise envs before rollout length. |
| 6 | **Parameter sharing** for homogeneous agents | §3.3, Table 4: sharing beats separate networks by a clear margin | One actor and one critic shared by all outfield players. Role, slot and instructions are inputs. |
| 7 | **Agent ID in the critic input** | Fig. 23: helps on maps with distinct roles | Slot one-hot in `ep`/`fp` critic inputs. The actor already gets slot ÷ 10 and role in the instruction block (I1). |
| 8 | **Death masking**: for inactive agents, give the critic a zero vector plus the agent ID; keep their rewards in the return | App. C.3, Fig. 10/19–22: beats both using the live state and dropping the samples | Sent-off players (`active` = 0): critic input = zeros + slot one-hot; excluded from the actor loss; still bootstrapped. Padded slots (`present` False) are excluded from everything. |
| 9 | **GAE** (λ = 0.95, γ = 0.99), **advantage normalisation**, **value clipping**, **Huber value loss** (δ = 10) | §3.3, Table 7 | All on by default, each a flag. |
| 10 | **Separate actor and critic networks**, orthogonal init, **last actor layer gain 0.01**, Adam ε = 1e-5, grad-norm clip 10, no weight decay, **feature normalisation** of inputs | Table 7, Table 13/19, App. A | As listed. Feature normalisation = LayerNorm on each input block. |
| 11 | **Learning rate 5e-4** on GRF; entropy coef. 0.01 | Table 19 (GRF), Table 13 | Both optimisers lr 5e-4, linear decay optional. Entropy 0.01 per head (power head included only when it applies). |
| 12 | Recurrent policy with data chunks of length 10 on GRF; MLP with stacked frames on several SMAC maps | Algorithm 1, Tables 17 and 19 | **Not adopted.** MLP only. `model.stack_frames` (default 1) concatenates the last k actor rows as a cheap memory ablation. |
| 13 | **Team reward on GRF = sum of per-agent dense rewards** (scoring + checkpoints) | App. B (GRF), §4.4 | Same idea, one change: team terms are given **as is** to every agent, not summed over agents, so the reward scale doesn't change between 3v3 and 11v11 (see §2). |
| 14 | Evaluate on many rollouts, report over seeds | §4.4: 100 rollouts, last 10 evaluations, 6 seeds | Evaluation every N updates on fixed held-out seeds; 2–3 training seeds per configuration. |

**Where we differ from the paper, on purpose:**
- **Mixed action space.** The paper is discrete-only. We have 4 categorical heads + a Beta kick-power head. Log-probabilities and entropies are summed over the heads that apply.
- **Two kinds of excluded steps.** Besides inactive agents, our wrapper reports `overridden` (keeper left to the AI, AI on the ball, kick wind-up). These steps are excluded from the actor loss but kept in the critic and the returns (the agent is alive and the reward is real).
- **Variable team size.** The paper fixes the agent count per map. We always carry 11 rows and mask absent ones, so one network serves 2v2 to 11v11.

---

## 2. Reward structure

### 2.1 Principles (from the paper and the course lectures)

1. **Shared team reward** for outcome terms. Everyone gets the same goal/result signal (paper App. B; `training_plan.md` §2.3).
2. **Dense shaping to fight sparsity**, faded out so the final policy is judged on results only (`training_plan.md` §2.3; CONTEXT §5).
3. **No scaling by team size.** A goal is +1 for every agent in 3v3 and in 11v11. The paper sums per-agent rewards; with value normalisation the scale matters less, but keeping it fixed makes small-game hyperparameters transfer to 11v11.
4. **Every term a separate key**, logged separately. The trainer owns weights and schedules (`env_wrapper.md` §6).
5. **NaN-safe duty reading**: `duty_ok == 1.0`, never `if duty_ok:` (`env_wrapper.md` §6.1).

### 2.2 Terms

Terms are computed in a new `outfield/env/rewards.py` from the previous and current raw view, the possession memory and `info`. They are returned as new keys of `rewards` (each `float32[11]`, zero for absent slots). `score` stays for backward compatibility.

| Key | Scope | Definition | Default weight | Stage | Fades? |
|---|---|---|---|---|---|
| `goal` | team | +1 goal for, −1 goal against | 1.0 | A | never |
| `result` | team | at the final whistle of a `match`/11v11 episode: +1 win, 0 draw, −1 loss | 1.0 | B | never |
| `checkpoint` | team | GRF checkpoint reward: while one of our players has the ball (raw owner), each of 10 distance bands to their goal (distance in pitch units from 0.99 down to 0.19, as in upstream `CheckpointRewardWrapper`) pays +0.1 the first time it's reached in the episode. A goal pays all uncollected checkpoints | 1.0 | A (`attack` mode) | yes |
| `progression` | team | 0.002 per metre the ball moves toward their goal while we keep possession (possession memory). Reset baseline on every possession change | 1.0 | B | yes |
| `shot_quality` | team | per shot of ours (`info["kicks"]`, shot buttons, event `left_foot`): 0.05 × xG proxy (logistic in distance and angle to goal; constants at the top of the file) | 1.0 | B | yes |
| `turnover` | team | −0.03 when possession passes to them with the ball in our third (x < −18.3 m) | 1.0 | B | yes |
| `duty` | own | +0.002 per step when `duty_ok[i] == 1.0` | 1.0 | C | yes, to 0 by the end of stage 2 |

Stages: **A** = goals + checkpoints (3v3 `attack` validation). **B** = A + result, progression, shot quality, turnovers (`match` mode and 11v11; checkpoints off in `match` mode, where once-per-episode bands run out early). **C** = B + duty bonus (once random duties are on).

The combined reward is

$$r_{i,t} = \sum_{k \in \text{outcome}} w_k\, r^{k}_{i,t} \;+\; \beta(t) \sum_{k \in \text{shaping}} w_k\, r^{k}_{i,t}, \qquad \beta(t) = \max\!\left(0,\, 1 - \frac{t - t_0}{T_{\text{fade}}}\right)$$

| Symbol | Read it as |
|---|---|
| $r_{i,t}$ | reward agent $i$ learns from at step $t$ |
| $r^{k}_{i,t}$, $w_k$ | value of term $k$ for agent $i$ (team terms are the same for everyone), and its weight |
| outcome / shaping | `goal`, `result` / everything else |
| $\beta(t)$ | shaping multiplier: 1 until step $t_0$, then linear to 0 over $T_{\text{fade}}$ env steps |

Read aloud: "each agent's reward is the match outcome plus a fading bonus for useful play and for doing its job."

**Known risk to keep visible:** `duty` (and `checkpoint`) are not potential-based, so they can change the optimal policy while active (Ng et al., 1999). The fade handles that in the limit. Optional ablation: a potential form $F = \gamma\Phi(s') - \Phi(s)$ with $\Phi$ = minus the distance to `info["duty_target"]`, flag `rewards.duty_potential`.

**Experiments this enables** (CONTEXT §10): H3 = stage C with the duty weight 0 vs default; B0 = stage B with random duties off (`sampler=None`).

---

## 3. Small-sided scene generator

New file `outfield/env/smallsided.py`, registering scenes like `outfield_3v3` does (module in `sys.modules`), imported by `outfield/env/scenarios.py`.

**Name pattern:** `ss_{n}v{m}_{mode}`, e.g. `ss_3v3_attack`, `ss_4v4_match`, `ss_2v3_attack` (outnumbered drills). n, m ∈ 2..5 outfield players; both teams also get a keeper (slot 0). Register every combination of n, m and mode at import, so names are valid for `VecEnv` workers.

| Setting | `attack` | `match` |
|---|---|---|
| Start | ball at our deepest midfielder, as `outfield_3v3` | kickoff at the centre; which team kicks off alternates with the episode number. **Our team always stays the left team** (the wrapper assumes it) |
| Ends | goal, ball out of play, possession lost, or 30 s | time limit only (default 120 s = 1200 steps); play restarts after goals and outs |
| `terminated` / `truncated` | goal / out / lost ball = terminated; 30 s = truncated | time limit = **terminated** (a real final whistle); extend `is_full_match` to match `ss_*_match` |
| Offside | off | off for n ≤ 3, on for n ≥ 4 (flag) |
| Opponent | the game's AI, `right_team_difficulty` from the name suffix or a config override (default 0.05; curriculum up to 0.95) | same |
| Formations | fixed templates per n (e.g. n = 4: CB, CM, LM, RM), mirrored for the opponent; small random jitter of starting spots seeded by the episode | same |

**Tests** (`tests/test_smallsided.py`): `scenarios.counts()` returns (n+1, m+1) for every registered name; `obs["present"]` has n+1 True rows; termination/truncation flags per mode; same seed replays exactly.

---

## 4. Package layout

```
outfield/train/
  config.py        dataclasses: EnvCfg, ModelCfg, PPOCfg, RewardCfg, RunCfg; presets; --set overrides
  presets.py       3v3_attack, 4v4_match, 11v11 (section 7)
  model.py         Actor (shared player encoders, heads), Critic
  distributions.py masked categorical heads + Beta power head; joint log-prob and entropy
  valuenorm.py     running mean/var normaliser (paper §5.1)
  buffer.py        rollout storage [T, E, 11, ...], GAE with truncation bootstrap
  ppo.py           the update: clipped actor loss, clipped Huber value loss, entropy, grad clip
  rewards_mix.py   combine reward keys with weights, stages and the fade schedule
  runner.py        rollout loop over VecEnv, logging, checkpoints, evaluation calls
  evaluate.py      fixed-seed evaluation, baselines, metrics
  mock_env.py      tiny env with the OutfieldEnv interface and a learnable task (for fast tests)
  run.py           CLI: python -m outfield.train.run --preset 3v3_attack --seed 1 [--set k=v ...]
outfield/env/rewards.py     reward terms (section 2)
outfield/env/smallsided.py  scene generator (section 3)
```

Dependencies: add `torch` and `tensorboard` to `environment.yml` (pip section). Device: `auto` = CUDA if available, else CPU. MPS behind a flag only; benchmark it first, since small networks are often no faster on MPS.

---

## 5. Component specifications

### 5.1 Actor (`model.py`)

The input is one 960-row per player. Slice it with `observation.ACTOR_LAYOUT` and the instruction size from `instructions.SIZE`; never hard-code offsets.

```
self (58) + ball (13) + context (20) + instructions (91) --LayerNorm--> MLP 182->128
teammates 10 x 47 --LayerNorm--> phi_mate: MLP 47->64->64  (same weights for every row)
opponents 11 x 28 --LayerNorm--> phi_opp:  MLP 28->64->64
   masked pooling per set: concat(mean, max) over rows whose "active" column is 1
concat [128, 128, 128] -> MLP 384->256->256 (ReLU) -> heads
heads: move 17, speed 3, ball 8, defend 5 (logits); power: 2 -> softplus + 1 -> Beta(a, b)
```

- **Row mask:** use the `active` column inside each teammate/opponent row (absent slots are all zeros, so `active` = 0). Pool only over active rows; an empty set pools to zeros.
- **Order invariance:** the pooled output must not change when teammate rows are permuted (unit test).
- **Pooling flag:** `model.pool = "meanmax" | "attention"` (attention: one head, query = own embedding). v1 default `meanmax`.
- **Init:** orthogonal, gain √2 for hidden layers, **0.01 for the final actor head layers**, 1.0 for the critic output.
- Hidden sizes are config values; the paper's 64-wide layers are too small for 960 inputs, so start at 256 and treat it as tunable.

### 5.2 Action distribution (`distributions.py`)

- Categorical heads: logits masked with `obs["masks"][head]` (illegal → −1e9) before sampling, so a sampled choice is always legal.
- Power: Beta(α, β) with α, β = 1 + softplus(·). Clamp samples to [1e-4, 1 − 1e-4] before `log_prob`.
- Joint log-probability and entropy for agent $i$:

$$\log\pi_\theta(u_i\mid o_i) = \sum_{h\in\{\text{move},\text{speed},\text{ball},\text{def}\}} \log\pi_{\theta,h}(u_{i,h}\mid o_i) \;+\; k_i\,\log \mathrm{Beta}(p_i;\alpha_\theta,\beta_\theta)$$

| Symbol | Read it as |
|---|---|
| $u_{i,h}$ | the choice of head $h$ |
| $k_i$ | 1 if the ball head chose a kick (values 1–7), else 0: power only counts when a kick is pressed |
| masked heads | a head with only one legal choice has log-probability 0 and entropy 0 automatically |

Read aloud: "the probability of the whole action is the product of the heads that mattered."

### 5.3 Critic (`model.py`)

- Input per agent by `critic_input` (section 1, row 2): `fp` default.
- The 22 × 45 player rows inside `obs["state"]` go through one shared encoder with masked pooling per team (the `present` field of each row is the mask), like the actor.
- Death mask (paper C.3): if agent $i$ is present but not on the pitch, the critic input is zeros plus the slot one-hot.
- Output: one normalised value per agent.

### 5.4 Rollout and GAE (`buffer.py`, `runner.py`)

- Store per step `[E, 11]`: actor rows, critic inputs, masks, actions, joint log-prob, value (normalised), reward per key, `present`, `overridden`, `active`, done flags.
- **Loss masks:**

| Mask | Actor loss | Critic loss | Returns / GAE |
|---|---|---|---|
| `present` = False (padded slot) | excluded | excluded | not computed |
| `overridden` = True | excluded | included | included |
| `active` = 0 (sent off) | excluded | included (death-masked input) | included |

- **GAE** on denormalised values:

$$\delta_t = r_t + \gamma (1-d_t)\, V(s_{t+1}) - V(s_t), \qquad \hat A_t = \delta_t + \gamma\lambda (1-d_t)\, \hat A_{t+1}$$

  where $d_t$ = 1 only for `terminated`. For `truncated`, bootstrap from the value of `infos[k]["final_obs"]` (VecEnv resets automatically and returns the next game's first observation).
- Value targets $\hat R_t = \hat A_t + V(s_t)$, normalised with `ValueNorm` (update the running stats with the batch first, then normalise).
- Advantages normalised over the actor-loss mask only.

### 5.5 Update (`ppo.py`)

$$L^{\text{actor}}(\theta) = -\,\frac{1}{|M|}\sum_{(t,i)\in M}\min\!\big(\rho_{t,i}\hat A_{t,i},\; \mathrm{clip}(\rho_{t,i},1-\epsilon,1+\epsilon)\,\hat A_{t,i}\big) \;-\; c_H\,\frac{1}{|M|}\sum_{(t,i)\in M} \mathcal H_{t,i}$$

$$L^{\text{critic}}(\phi) = \frac{1}{|M_V|}\sum_{(t,i)\in M_V}\max\!\Big(\ell_\delta\big(V_\phi - \bar R\big),\; \ell_\delta\big(\mathrm{clip}(V_\phi, V_{\text{old}}-\epsilon, V_{\text{old}}+\epsilon) - \bar R\big)\Big)$$

| Symbol | Read it as |
|---|---|
| $M$, $M_V$ | agent-steps in the actor and critic loss masks (table above) |
| $\rho_{t,i}$ | $\exp(\log\pi_\theta - \log\pi_{\theta_{\text{old}}})$, with the joint log-probability of section 5.2 |
| $\mathcal H_{t,i}$ | summed entropy of the heads that applied |
| $\ell_\delta$ | Huber loss with δ = 10; $\bar R$ = normalised return target |

Read aloud: "push up actions that beat the critic, but never move the policy or the critic more than ε per update."

- Separate Adam optimisers (lr 5e-4, ε 1e-5), grad-norm clip 10 each, K epochs × B mini-batches over the flattened `[T·E·11]` agent-steps (masked rows dropped before batching).
- Log per update: actor and critic loss, entropy per head, approximate KL, clip fraction, explained variance, grad norms, value-norm mean/std.
- Frame stacking (`model.stack_frames = k > 1`, off by default): the actor sees its last k rows concatenated per block; the stack is cleared at every episode start (including VecEnv auto-resets).

### 5.6 Evaluation (`evaluate.py`)

- Every `eval_every` updates: K episodes (default 50 for small games, 20 for 11v11) on a **fixed held-out seed list**, separate from training seeds. Report both stochastic and greedy (argmax per head, power = Beta mean) results.
- Metrics: goal rate / win rate / goal difference; `info["outcome"]` distribution; mean return per reward key; `duty_ok` and `duty_strict` NaN-mean per duty code (`duty_active`); share of `overridden` steps.
- Baselines, same seeds: random legal policy; for `ss_3v3_attack`, the game's AI playing our side (the method used in `outfield/scripted/run.py --mode ai`); the scripted 3v3 play where it applies.
- Never compare rendered with headless runs (CONTEXT §7.5). Video is a separate `--record` command on given seeds.

### 5.7 Logging and checkpoints

- TensorBoard + a `metrics.jsonl` per run in `runs/<preset>/<date>_<seed>/`, with the full resolved config saved.
- Checkpoint every 15–30 min and at the end: actor, critic, both optimisers, `ValueNorm` stats, RNG states, step counters, config. `--resume <path>` continues bit-for-bit where possible.
- Export an actor-only file for the manager phase (players frozen) and for G's joint matches.

---

## 6. Flexibility requirements (3v3 → 11v11 without code changes)

1. Nothing in `outfield/train/` hard-codes the number of agents. Every count comes from `obs["present"]` and `scenarios.counts()`.
2. All arrays carry 11 rows; absent rows are masked out of losses and pooling. An optional `compact` mode drops absent rows before the network to save compute in small games, with identical results (unit test).
3. Reward terms don't scale with team size (section 2.1, point 3).
4. A checkpoint trained on 3v3 loads and runs on 4v4 and on 11v11 (unit test), so small-game training can warm-start larger games.
5. Scene, opponent difficulty, `ai_on_ball`, `keeper`, sampler on/off, reward stage and every PPO hyperparameter are config values with `--set` overrides.

---

## 7. Presets (starting points)

| Setting | `3v3_attack` | `4v4_match` | `11v11` |
|---|---|---|---|
| Scene | `ss_3v3_attack` | `ss_4v4_match` | `11_vs_11_easy_stochastic` |
| Agents | 3 | 4 | 10 |
| Envs (Mac / Xeon) | 8 / 32 | 8 / 32 | 8 / 32–60 |
| Rollout length T | 200 | 400 | 400 |
| Agent-steps per update (Xeon) | ~19k | ~51k | ~130–240k |
| γ / λ | 0.99 / 0.95 | 0.99 / 0.95 | 0.995 / 0.95 |
| Epochs / mini-batches | 15 / 2 | 10 / 2 | 10 / 2 |
| Clip ε | 0.2 | 0.2 | 0.1 |
| lr (actor, critic) | 5e-4 | 5e-4 | 5e-4, linear decay |
| Entropy coef. | 0.01 | 0.01 | 0.01 |
| Reward stage | A | B (+ C with duties) | B/C |
| `ai_on_ball` | **False** (the policy must learn to pass and shoot) | False | True early, then False (CONTEXT §8) |
| Instruction sampler | off | off, then on | on |
| Opponent difficulty | 0.05 | 0.05 → 0.95 | easy → hard scenarios |

γ = 0.99 at 0.1 s per step gives an effective horizon of about 100 steps (10 s), roughly one attack. 0.995 doubles it for full matches.

---

## 8. Milestones and exit tests

| # | Milestone | Exit test |
|---|---|---|
| M0 | Branch `mappo` from `env-wrapper`; add torch/tensorboard; `config.py`, `presets.py`, CLI skeleton | `python -m outfield.train.run --preset 3v3_attack --set run.updates=1` runs end to end on CPU |
| M1 | PPO core on `mock_env.py`: distributions, model, buffer/GAE, ValueNorm, update | mock task solved (near-optimal return) in under 2 minutes on a laptop CPU; all unit tests in section 9 pass |
| M2 | `smallsided.py` + `rewards.py` (stage A and B terms) + wrapper doc update | `tests/test_smallsided.py`, `tests/test_env_rewards.py` pass; existing `tests/test_env_*.py` still pass |
| M3 | First real learning: `3v3_attack`, stage A, `ai_on_ball=False`, 3 seeds | goal rate clearly rising, well above the random policy, and approaching or beating the game's AI on the same seeds; report steps/s and wall time |
| M4 | `4v4_match`, stage B; then the sampler on and stage C (duty bonus with fade) | positive goal difference vs difficulty 0.05; duty `ok` rate rising per duty code; H3 switch works |
| M5 | 11v11 smoke: 1M steps, throughput and memory on Mac and on the target machine | no errors over full matches; steps/s logged; checkpoint from 3v3 loads into 11v11 |
| M6 | Ablation harness: one command runs a grid over value norm on/off, `critic_input` ep/as/fp, epochs, clip, mini-batches, frame stacking 1 vs 4 | grid results table generated from `metrics.jsonl` |

Run M3–M4 decisions (rewards, hyperparameters) on small games first; move to 11v11 only after M4 passes.

---

## 9. Tests (pytest, `tests/test_train_*.py`)

| Test | Checks |
|---|---|
| GAE | matches a naive Python loop; termination vs truncation bootstrap; masked agents |
| ValueNorm | running mean/var against numpy on random batches; normalise/denormalise round trip |
| Distributions | masked logits never sample an illegal choice; joint log-prob = sum of heads; power counted only with a kick; Beta clamp keeps log-prob finite |
| Model | output shapes for 2v2 to 11v11; permuting teammate rows doesn't change outputs; absent rows don't change outputs; `compact` mode equals padded mode |
| Losses | actor loss ignores `overridden` and absent rows; critic includes `overridden`; death-masked critic input = zeros + slot |
| Rewards | each term on hand-built views; duty term NaN-safe; goal reward identical for 3v3 and 11v11 agents; fade schedule values |
| Small-sided | counts, present rows, termination flags, same-seed replay |
| First-update ratio | on the first mini-batch of the first epoch, every ratio is 1 and approximate KL < 1e-6 (rollout and update compute the log-probability the same way) |
| Auto-reset alignment | mock env with known returns: rewards, `done` and the truncation bootstrap from `final_obs` line up with the right game |
| Per-episode state | reward bands, progression baseline and frame stack are cleared by every reset, including VecEnv auto-resets |
| Smoke (marked slow) | 2 updates on `ss_3v3_attack` with 2 workers; checkpoint save → resume gives identical next update on the mock env |

---

## 10. Out of scope for this plan

Self-play and the opponent pool, our team on the right side (mirroring), the manager, behaviour cloning from the duty lab, and the keeper network (G uses the same wrapper with `keeper="agent"`; the trainer must not assume slot 0 is ours to train unless configured).

## 11. Risks

- **Throughput:** about 310 steps/s per 11v11 game on the Mac (`docs/env_wrapper.md` §7). Small games are faster; long 11v11 runs need the many-core machine. Measure there before planning hours.
- **`ai_on_ball=True` hides on-ball learning:** goals in those runs are partly the AI's (CONTEXT §8). Report it, and use `ai_on_ball=False` for every on-ball claim.
- **Checkpoint reward farming** in `match` mode (bands reset per episode only); that's why stage B uses `progression` instead.
- **Reward shaping changes the optimum while active;** keep the fade and the H3 comparison.

---

## 12. Bug sources to guard against

Each row is something that trains without crashing but learns the wrong thing or nothing. "Guard" says how to catch it; most guards are cheap assertions or a logged number.

### A. Actions and log-probabilities

| # | Bug | Symptom | Guard |
|---|---|---|---|
| A1 | **Stored action ≠ executed action.** In `outfield/env/actions.py` a kick or sliding takes the step's one button, and only one held-button change (sprint, close control, pressure, ...) goes per step; the rest waits. None of this sets `overridden`. The speed and defend choices that didn't happen still get credit or blame | speed and defend heads learn slowly or erratically | Add `info["executed"]`: `{head: bool[11]}`, False where that head's choice didn't reach the engine. Multiply each head's log-probability (and entropy) by it in the loss. Until then, log the share of deferred choices |
| A2 | **Log-probability computed differently at rollout and update** (different masks, power clamped in one place only, kick indicator taken from a different action) | ratios ≠ 1 before any update; noisy or exploding updates | Store the masks and the clamped power with each step; derive the kick indicator from the stored ball action. Test: first mini-batch ratio = 1 (section 9) |
| A3 | **Illegal choice silently sent as 0.** `_policy` replaces any choice its mask forbids with 0, so a masking bug in the trainer is invisible to the env | the policy "presses pass" but nothing happens | In debug mode, assert every sampled choice is legal under the stored mask |
| A4 | **Mask from the wrong step.** `obs["masks"]` returned by step *t* are for the action chosen *after* it | occasional illegal-action fallbacks; ball actions near the ball never learned | Store masks together with the observation the action was chosen from |
| A5 | **Power entropy on a different scale.** A Beta's entropy is ≤ 0 and not comparable with categorical entropies; the summed bonus can be dominated by one head | power collapses to 0 or 1, or never sharpens | Log entropy per head; separate coefficient for the power head |

### B. Episode boundaries

| # | Bug | Symptom | Guard |
|---|---|---|---|
| B1 | **VecEnv auto-reset misalignment.** After `done`, the returned observation is the *next* game's first; the reward and `done` belong to the finished game | value estimates leak across games; critic never fits | Bootstrap truncated episodes from `infos[k]["final_obs"]`; test with the mock env (section 9) |
| B2 | **terminated vs truncated wrong for a scene.** Attack mode: goal, out, lost ball = terminated, 30 s = truncated. Match mode: the time limit is a real end (extend `is_full_match`) | values biased up or down near episode ends | Test per mode in `tests/test_smallsided.py` |
| B3 | **Per-episode state not reset** in reward terms (checkpoint bands, progression baseline) or the frame stack, especially on auto-resets inside workers | checkpoint reward stops after the first game; strange early-episode values | Reset everything in `OutfieldEnv.reset()`; test (section 9) |
| B4 | **Reward shifted by one step** | credit goes to the wrong action | The reward returned by `step(actions_t)` belongs to `actions_t`; never shift it |

### C. Values and advantages

| # | Bug | Symptom | Guard |
|---|---|---|---|
| C1 | **ValueNorm order or space mixed up.** Targets must update the running stats first, then be normalised; GAE uses *denormalised* values; value clipping compares values in the *same* normalisation | value loss jumps whenever the stats move; explained variance stuck near 0 | Store denormalised values at rollout and re-normalise them with the current stats at update time |
| C2 | **Advantage normalised over padded or overridden rows** | advantages shrink as more rows are masked (small games, `ai_on_ball`) | Compute mean and std over the actor-loss mask only |

### D. Masks and padding

| # | Bug | Symptom | Guard |
|---|---|---|---|
| D1 | **The three masks mixed up**: `present` (excluded everywhere), `overridden` (actor out, critic in), `active` = 0 (actor out, critic death-masked) | critic trained on padded zeros or actor on the AI's moves | Unit test on a hand-built batch with all three cases |
| D2 | **Pooling over an empty set** (all rows inactive, e.g. after send-offs): a masked max over nothing gives −inf or NaN | NaN loss, sometimes hours in | Masked max fills with 0 when the set is empty; assert finite network outputs |
| D3 | **`ai_on_ball=True` starves the ball head**: the carrier is almost always overridden, so ball actions are almost never trained | win rate drops sharply when `ai_on_ball` is switched off | Log the number of trained samples per head; plan the hand-back with that number in mind |

### E. Rewards

| # | Bug | Symptom | Guard |
|---|---|---|---|
| E1 | **NaN from `duty_ok`** (NaN = the duty doesn't apply; `if duty_ok[i]:` treats it as met) | NaN rewards, or duty bonus paid when no duty applies | Read with `== 1.0`; assert every reward term is finite every step |
| E2 | **Team terms paid to absent slots or scaled by team size** | small and large games learn at different reward scales | Unit test: same goal reward per agent in 3v3 and 11v11; zero for absent slots |
| E3 | **Shot quality credited at the wrong step.** `left_foot` can arrive several steps after the press, or never (`expired`); an episode can end in between | shots under-credited, or credited to the wrong step | Pay the term on the `left_foot` event; count lost events in the log |
| E4 | **Two definitions of "who has the ball"**: raw owner vs the 1 s possession memory | a dribble's touches trigger progression resets or turnover penalties | State per term which one it uses (checkpoint: raw owner; progression and turnover: possession memory) and test a dribble |
| E5 | **Fade schedule keyed to the wrong counter** (updates or agent-steps instead of env steps) | shaping fades at different points in 3v3 and 11v11 | Key every schedule to env steps; log β(t) |

### F. Processes, seeds, evaluation

| # | Bug | Symptom | Guard |
|---|---|---|---|
| F1 | **A second engine in the trainer process** (e.g. evaluation created in the main process) | silent wrong tick rate, or the wrapper's RuntimeError | Evaluation runs in its own `VecEnv` workers |
| F2 | **Seed collisions**: several workers on the same seed play identical games | effective batch much smaller than it looks | Distinct seed per worker; `reset()` without a seed for the next game; evaluation seeds disjoint from training seeds |
| F3 | **Rendered vs headless numbers compared** | "regressions" that are just rendering (CONTEXT §7.5) | Numbers from headless runs only; video is a separate command |

### G. Numerics, devices, checkpoints

| # | Bug | Symptom | Guard |
|---|---|---|---|
| G1 | float64 arrays or wrong dtypes going into torch | slow updates, dtype errors | Convert once in the runner: float32 values, bool masks |
| G2 | **MPS gaps**: some distribution ops (Beta sampling) may be unsupported or fall back to CPU on Apple GPUs | errors or silent slowness on the Mac | Default device CPU/CUDA; MPS only after a benchmark |
| G3 | **Incomplete checkpoint** (no ValueNorm stats, optimiser state, schedule counters or RNG) | a resumed run behaves differently from the original | Resume test on the mock env (section 9) |
| G4 | **Unlogged changes in difficulty or sampler** | learning curves jump for no visible reason | Log the opponent level, sampler state and reward stage with every metric row |

### Training health checks (log every update, alert on violation)

| Check | Healthy range |
|---|---|
| Approximate KL, first mini-batch | ≈ 0 (else bug A2) |
| Clip fraction | roughly 0.05–0.3 |
| Explained variance of the critic | rising; above 0.5 once learning |
| Entropy per head | falls gradually; no head near 0 in the first 10% of training |
| Share of `overridden` / deferred choices | stable; known per preset |
| Rewards and network outputs | always finite |
| Steps per second | stable; a drop means a worker problem |
