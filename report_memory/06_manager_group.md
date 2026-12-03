# 06: Manager group: work and status

Focus: the coach AI and its tactic/duty definitions; also, this week, the shared PPO training core, engine fixes, evaluation tools, and support for keeper training.

## Manager design (the plan; not trained yet)

- **Decides** every ~10 s of game time and at restarts (decisions of uneven length → semi-MDP, discount γ^Δt).
- **Sees:** score, clock, opponent tendencies (pass length, long-ball share, their line height, ...), and how the current plan is working (shots, expected goals, possession, turnovers).
- **Acts**, in three versions:
  - v1: pick one of six tactics (high press, low block, possession, counter, wing play, false nine).
  - v2: edit individual players' duties and nudge the team dials.
  - v3: swap player archetypes (substitutions) and pick set-piece routines.
- **Reward:** goal difference after each decision + a small expected-goals term + the result − a small cost per change (to stop constant switching).
- Trained with the players frozen. Can start on a **rule-based team** (duty-lab scripts off the ball + the game's AI on the ball) before player training is finished; that team is also a baseline and an opponent with switchable styles.
- Status: design and reward-shaping notes written; **manager environment and rule-based team not implemented yet**.

## Done this week

### 1. Shared PPO core (2026-11-29)

A reference PPO used by the keeper training and available to all subteams:
- Masked multi-head categorical actions + Beta kick power (power only counts when a kick is chosen); blocked choices get −1e8 scores (exactly zero probability, no NaN).
- GAE with **uneven time gaps** (γ^Δt), time-limit cut-offs bootstrapped from the critic (needed by the manager).
- Clipped policy and value loss, entropy, gradient clipping, KL early stop, learning-rate annealing.
- One game per process; reward terms that need raw game data run inside the game's process.
- Several "brains" in one match (e.g. keeper on slot 0, outfield on slots 1-10), each frozen or training.

Verification (all passed):

| Check | Pass mark | Result |
|---|---|---|
| Blocked options never sampled (10,000 draws) | exact | pass |
| GAE vs hand-worked numbers (even/uneven gaps, terminal, truncated) | exact | pass |
| Overridden steps leave the policy unchanged | exact | pass |
| CartPole, 500k steps | return ≥ 475 | 482.7 |
| ToyKick (right button + power, some blocked) | reward ≥ 0.85 | 0.972, never blocked |
| ToyUneven (best choice depends on γ^Δt) | ≥ 90% | 100% (0% when the gaps are hidden: control) |
| Empty-goal striker, 50k steps | goals ×3 | 8.5 → 104.6 per 1,000 steps |

### 2. The "three attackers" experiment and the ball-magnet fix (2026-11-29/30)

Task: GRF's `academy_3_vs_1_with_keeper`: three attackers controlled by one shared network vs a defender and keeper.

| Attempt | Result |
|---|---|
| Goal reward only, 300k steps, magnet off | failed: 0.0 → 0.1 goals per 1,000 steps |
| + "ball toward goal" checkpoint reward | failed: 0.0 → 0.0; the team ran at goal and was tackled within 1.5 s, never shooting |

**Diagnosis:** with the game's "magnet" off (which we had turned off so the network's movement is exact), players moved by our code almost never received passes. Goals per 100 episodes:

| Who attacks | Magnet off | Magnet on |
|---|---|---|
| Game's AI on the ball | 0 | 8 |
| Random buttons | 1 | 7 |

Turning the other six engine changes off one at a time changed nothing; the magnet alone explained it.

**Fix:** new engine switch `ball_magnet`: the magnet stays on only for the player the ball belongs to or is travelling to. Restores 0 → 8 goals per 100 for the AI.

**Result after the fix:** 2M-step budget, 8 games, lr 2.5e-4 with annealing: goal share per episode **4% (first 100 updates) → 90% (last 100)**, rising steadily over ~517k steps (5%, 16%, 62%, 78%, 81%, 86%, 87%, 89% per eighth). Our PPO can teach three players sharing one brain to combine and score. Caveat: seeds were not varied at the time (a reset bug, fixed 2026-12-01), so part of this may be memorisation; rerun pending.

Variant with the game's AI on the ball and our network only moving off-ball players, goal reward only: 8% → 16% → 3%, does not learn (goal-only reward is too sparse for off-ball movement). Supports using shaping rewards (and H3).

### 3. Engine and tooling

- `skill_stats` engine switch and its measurements; match statistics tool (see 03).
- Keeper training tooling: save % / claims tracking, evaluation script, fresh seed per game (reset bug fix), opt-in extra reward terms, and exploratory trial runs on the keeper (05; not keeper versions).

## Not done yet

- Manager environment, rule-based team, style-switching opponents.
- Manager v1 training; H2 evaluation.
- Cloud machine setup and a steps-per-second measurement there.
