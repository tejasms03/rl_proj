# Residual test: "let the AI play, learn when to overrule it" (plan, 2026-12-07, not started)

**Status: proposal, waiting for the go.** Pass marks below are proposals and the project owner's call.

## Why

The oracle test (`runs/oracle_test/summary.md`, ppo b816f95) supports Rolando's reading. The AI's
move can't be copied from our inputs: the near-carrier score was 0.479 → 0.484, a gain of +0.005 ± 0.003.

The AI's decision does exist, though: the engine computes it every step. So instead of copying it,
we **run it**. Each player gets one extra choice per step: "let the AI play me" or "I play". Our
network starts out as the AI team and only has to learn *when* overruling the AI helps, and *what to do* then.

## What one step looks like

- New head **`defer`** (2 options), one per player per step: 0 = I play (the usual move/speed/ball/defend heads), 1 = hand this player to the AI for this step.
- `defer = 1`: the player goes through the existing `_hand_to_ai` (`outfield/env/actions.py`). It releases held buttons first, one per step, then sends `builtin_ai`.
- **Start:** the `defer` bias is set so P(defer) ≈ 0.99, so the first policy is almost exactly the AI team.
- **Loss:** the `defer` head always counts. The other four heads count only on steps where `defer = 0` and nothing else overrode the player. Today's `overridden` flag drops the whole step, which would also drop the defer decision, so this needs a per-head mask (my `ppo/` code, not theirs).
- **Reward:** goals plus the GRF paper's checkpoint reward (`ppo/rewards.py` `CheckpointHook`). In the paper, IMPALA on hard scored +3.15 with checkpoints vs −0.47 on scoring alone.
- **Critic:** whole-match state (`MLPActorCritic(960, critic_dim=2016)`), MAPPO style.
- Opponent: AI at 0.95. Our side is also at 0.95 (CLAUDE.md standard).

## Files (all mine; Rolando's `outfield/` and `mappo/` are untouched)

- `grf_tools/residual/env.py`: a wrapper around `OutfieldEnv`. Each step it adds the players with `defer = 1` to `adapter.ai_slots` for that step only, then restores the set.
- `ppo/distributions.py`, `ppo/runner.py`: a per-head loss mask (the `defer` head counts whenever the player is free to choose).
- `grf_tools/residual/train.py`, `grf_tools/residual/eval.py`
- Outputs: `runs/residual/` (not committed); a summary plus DECISIONS rows (committed).

## Phases (each one can stop the plan)

**1. Blocker: the hand-off is clean.**
- Forced `defer = 1` for all players must give the same play as `ai_slots=range(1,11)`: positions equal over 600 steps, seeds 1 and 2. This is the same check as the shadow patch.
- Forced overrules (one player, 10 steps, then hand back, repeated): no stuck buttons, and the AI takes the player back within 3 steps.
- Fail → stop and report.

**2. Baseline:** all-AI left vs AI right, 0.95 both, 64 paired seeds. Goal difference mean ± SE over matches. Left/right side bias shows up here.

**3. Train:** PPO with the `defer` head. Eval every 2M env steps on the same 64 paired seeds.

**4. Controls at the best checkpoint:**
- (a) **random overrule**: the same overrule rate per player, but random times and random actions. It must lose to the trained policy, otherwise the gain isn't from choosing.
- (b) **never overrule**: must equal the phase 2 baseline (a check of the wrapper).

## Pass marks (proposals, frozen in `runs/residual/PREREGISTERED.md` before phase 2)

- 🟢 **PASS:** trained GD − baseline GD > 2 SE, paired over 64 matches, at any eval ≤ 20M env steps; **and** it beats control (a) by > 2 SE.
- 🔴 **FAIL:** no eval passes by 20M steps. Clear negative: overruling the AI doesn't pay at our compute.
- **Early stop:** at 4M steps, if the gain is ≤ 0 **and** the overrule rate has fallen below 0.2%, the network has learned "never overrule". Stop and report it as a FAIL.

## Compute and time (6 cores, nice -n 19)

- Measured today: one game, no network, 166 steps/s (all AI) to 180 steps/s (all ours) on one core.
- Estimate (not measured): with network inference and PPO updates, about 600 env steps/s on 6 games, which is about 2M env steps per hour.
- Phase 1: minutes (estimate). Phase 2: 64 matches × 3000 steps ≈ 4 min (estimate from the measured speed).
- Phase 3: up to 20M steps ≈ 10 hours (estimate), with an early-stop check at about 2 hours. Each eval is about 4 min.
- Building phases 1 and 2: about 1–2 hours of my work before anything trains (estimate).

## What could eat the time (seen before)

- **Hand-off lag.** Held sprint/dribble take a release step each before the AI gets control. Quick back-and-forth flips could leave a player half-controlled. Phase 1 checks this.
- **Rolando's tried entry (2026-12-06):** handing the 2 players nearest their carrier to the AI didn't lower goals against ("the AI defends as a whole team"). Here it's the reverse: the whole team is the AI and our network takes players out of it. Taking one out may break the team shape in the same way. That's what the random-overrule control measures.
- **Credit assignment.** One team reward is spread over 10 players' defer choices. The PPO reference beat nothing on 11v11 hard in the GRF paper at 50M steps (−0.75 ± 0.13), and we have far less than that.
- **zsh word-splitting** in launch commands broke a run before. Launch from a bash script.

## Deliberately not in it

- **Starting the overrule heads from Rolando's run-7 actor.** The checkpoint isn't on this machine. If he shares it, it slots in as the start for move/speed/ball/defend (a TANGENT until phase 3 shows a learning signal).
- **A manager on top.** V3 tactics stay out until this shows the overrule helps.
- **The keeper.** It stays the game's AI.
- **Frame stacking.** It's ON PATH per the paper (Table 4), but it's a separate change. Add it only after a first result, so the two effects aren't mixed.
