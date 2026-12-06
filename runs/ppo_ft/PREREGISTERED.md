# Pre-registration: PPO fine-tune of the DAgger copy in 11 v 11

Written 2026-12-06, before any fine-tune training or evaluation. Code: commit `8630ba8` (branch
`DAgger`); warm-up gate amendment in the next commit, also before any actor training. Anything changed after looking at a fine-tune's play is reported as such and judged
again on fresh seeds.

## Question

Does PPO, started from the DAgger copy (run 7, `runs/dagger/11v11_thr_s0/checkpoint.pt`) with the
zero-sum reward, play better full matches than run 7 against the game's AI at equal strength?

## What is trained

- Preset `11v11_ft`: `11_vs_11_stochastic`, our side and theirs at difficulty 0.95, set pieces
  handed to the game's AI, mask rules `shot_zone`, `slide_near`, `touchline`, 8 games.
- Reward (zero-sum, our part minus theirs): `goal` ±1, `holding` ±0.0001 per step,
  `pass_goal` ±0.05 per completed pass in a possession that ends in a goal, `grouping` −0.001
  (teammate within 3 m), `out_of_bounds` −0.001, `chase_zs` (potential 0.005 × (their nearest
  outfield player's distance to a loose ball − ours), γ 0.995). No fade.
- PPO: rollout 400, epochs 5, minibatches 4, clip 0.1, γ 0.995, λ 0.95, lr actor 1e-4 /
  critic 5e-4 constant, entropy 0.003, ball-head entropy 0.02 where a kick is allowed.
- Start: run 7's actor; fresh critic and value norm; critic alone at first (warm-up gate below);
  `kl_ref` 0.1 (KL to run 7's actor).
- Warm-up gate (amended 2026-12-06, before any actor training): the actor stays frozen for at
  least 100 updates, then until the mean explained variance of the last 10 updates is ≥ 0.25,
  and at most until update 150 (`ppo.critic_warmup=100 ppo.critic_warmup_ev=0.25
  ppo.critic_warmup_max=150`). The release update R is printed ("actor released at update R")
  and reported. Reason: a 60-update critic-only smoke run (`runs/11v11_ft/smoke_chase`) levelled
  off at explained variance ≈ 0.22 (updates 41–60), below the earlier 0.3 criterion, and was
  still creeping up.

## Runs

- **Run A:** 3,000 updates (~10 M env steps, ~7.5 h at the measured 8.8 s per update),
  seed 1, checkpoint every 100 updates.
- **Stop rule:** if after 300 actor updates (update R + 300) `kl_ref_value` keeps rising and the
  training goal difference per match hasn't improved on its first 50 actor updates, stop and
  restart from run 7 with `kl_ref` 0.3 (same warm-up gate). Reported either way.
- **Run B (conditional):** if run A's chosen checkpoint has a better selection GD than run 7
  (point estimate), continue from it (actor, critic, value norm; no warm-up) for up to 3,000
  more updates with `kl_ref` 0.05; else restart from run 7 with `kl_ref` 0.3.

## Choosing a checkpoint (selection set)

- Every 300th update's checkpoint of a run (u300, u600, ...), greedy, 16 matches on
  `SEEDS["ft"]` + 48 … 63 (960048–960063; 960000–960047 were used for the rule and pre-training
  checks), paired with run 7 on the same seeds, `python -m mappo.compare_ft`.
- Chosen: the highest mean goal difference; ties → the earlier checkpoint.
- Across runs A and B, the one chosen checkpoint with the highest selection GD goes to the final.

## Final test (judged once)

32 matches, greedy, `SEEDS["ft_final"]` (970000–970031), never used before, paired by seed:
chosen fine-tune vs run 7 vs the run 2 actor (`runs/3v2_attack/20261201_215850_s1`), same
scene and mask rules (`compare_ft`).

| Mark | Test | Pass if |
|---|---|---|
| **Primary** | fine-tune − run 7 goal difference per match, paired | mean > 2 SE |
| Secondary 1 | goals against per match vs run 7 | lower (point estimate) |
| Secondary 2 | share of their open-play steps with one of ours within 5 m of their carrier | higher |
| Secondary 3 | share of their possessions we win back | higher |
| Guard | goals for per match | not below run 7's |
| Guard | steps per match one of ours has the ball (raw owner) | reported (run 7: 17, AI team: 801) |
| Guard | `kl_ref_value` at the chosen checkpoint | reported |

The project's claim for this step is the primary mark only. Secondary marks describe how play
changed. If the primary mark fails, run 7 stays the hand-off and the result is reported as is.

## Baselines already measured (run 7, 16 matches, greedy, 0.95 / 0.95, same rules)

Goal difference −4.00 ± 0.44 (0 goals for, 4.00 against); sampled −4.75 ± 0.62; the game's AI as
our team −0.25 ± 0.41 (`runs/ppo_ft/pretrain_checks_20261206`). Easier opponents (0.3, 0.6)
did not produce goals for, so training stays at 0.95.
