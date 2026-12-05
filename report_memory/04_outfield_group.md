# 04: Outfield group: work and status

Focus: the shared network for the 10 outfield players, and the environment wrapper that every subteam trains on.

## Done this week

### 1. Environment wrapper v1 (2026-11-24, extended 2026-11-26 and 2026-11-29)

The shared interface between the game and all networks (full spec in 02_system_overview.md). Delivered:

- 960-number observation per player + 2,016-number critic state; padding so drills with fewer players use the same shapes (one network serves 2v2 to 11v11).
- Five-head actions → one game command per player; analog movement measured within about 2° of target in all 16 directions; one button per step with a fixed priority; held-button handling.
- Action masks, including a reduced keeper set agreed with the goalkeeper group.
- Kick wind-up guard (a kick takes ~3 steps; handing the player to the game's AI during it silently cancelled the kick).
- "AI plays the ball" hand-off and the `overridden` flag for the loss.
- 1 s possession memory.
- Instruction block (provisional layout) + an instruction sampler (random v1 duties every 30-60 s; 20% preset tactics).
- `VecEnv`: one game per process (an engine trap: two games in one process silently share settings).
- Exact replay: `reset(seed=s)` replays game s.
- Speed benchmark (see 03).
- Interface document so other subteams can build against fixed shapes.

### 2. Duty checks (2026-11-26)

Every step, for every player: "is he doing his job right now?" → met / not met / doesn't apply (NaN). Implemented for D1, D2, D4, D5, D7, A1, A2, A3, A4, T2 and the keeper duties (D1 hold zone between the posts, D8 sweep, A1, A2), plus a plug-in hook for the keeper group's own shot-positioning check. 334 lines of tests. These checks are the basis for the duty reward and for measuring H1.

### 3. Scripted 3v3 test bench

A 3v3 scene (three outfield players + keeper a side, one attack per episode) with a hand-written "triangle" attack (carry, pass when closed down, shoot in range) run against the game's AI on the same seeds, plus video overlays that print every player's command on screen. Episode outcomes: goal / keeper save / lost / out / timeout.

### 4. MAPPO trainer (2026-11-29), about 3,000 lines with tests

Implemented from Yu et al. 2022 ("The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"), with a written plan mapping each paper recommendation to a design choice:

| Paper recommendation | Our choice |
|---|---|
| Value normalisation | On by default (running mean/std) |
| Critic input: global state + agent-specific features | "FP" input: state + slot one-hot + own self/ball/context/instruction blocks |
| Few epochs, few mini-batches | 15 epochs / 2 mini-batches small games; 10 epochs for 11v11 |
| Clip ε ≤ 0.2 | 0.2 (0.1 for 11v11) |
| Large batches | ≥ 10k agent-steps per update (small), ≥ 50k (11v11) |
| Parameter sharing | one actor + one critic for all outfield players |
| Agent ID to critic | slot one-hot |
| Death masking | sent-off players: zeros + slot ID to critic |
| GAE λ=0.95, γ=0.99, Huber value loss, value clipping | all on |
| Recurrent policy (paper used one on GRF) | **Not adopted**: MLP + optional frame stacking (observation already has velocities and a memory block) |

Deliberate differences from the paper: mixed action space (4 categorical heads + continuous power); two kinds of excluded steps (inactive vs overridden); variable team size via masking.

Network: shared encoders for teammate rows and opponent rows with masked pooling (order-invariant), MLP trunk, 5 heads.

Also added:
- **Small-sided game generator** `ss_{n}v{m}_{attack|match}` (2-5 outfield players a side): cheap games to validate code and hyperparameters before 11v11.
- **Staged rewards** (A: goals + checkpoints; B: + result, progression, shot quality, turnovers; C: + duty bonus) with a fading shaping weight.
- Evaluation on held-out seeds against random and game-AI baselines; an ablation grid runner; a fast mock environment.

**Measured:** the mock task reaches 26.8 of an attainable ~27.6 in 150 updates (70 s); one 3v3 update (4 games × 100 steps) takes ~6 s. Tests: GAE vs a naive loop, legal sampling, order invariance, loss masks, reward fade, bit-identical resume, a 2-update run on real games.

## Not done yet

- Real learning runs of MAPPO on 3v3 / 4v4 / 11v11 (no learning curves yet).
- Freezing the instruction block layout (needs manager + keeper agreement); duty combination rules.
- Outcome-based scoring for ball-winning duties; checks for non-v1 duties.
- Our team on the right side (mirroring) and non-AI opponents (scripted team, self-play).
