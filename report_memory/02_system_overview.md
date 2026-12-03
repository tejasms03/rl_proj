# 02: System overview (for Methodology)

## Architecture

```
Manager AI ──instructions (every ~10 s and at restarts)──► Outfield network (shared by 10 players) ─┐
                                                     └──► Goalkeeper network (separate)           ─┴─► patched GRF game (11v11) ──rewards──► all learners
```

- **Outfield network:** one network with shared weights controls all 10 outfield players (parameter sharing). Each player's input includes his own instruction block, so the same network plays different duties.
- **Goalkeeper network:** a separate, smaller network for slot 0.
- **Manager network:** trained last, with the players frozen.
- **Training order:** keeper with the game's AI as outfield → outfield network → keeper + outfield together in full matches → manager on top.

## The environment wrapper (shared by all subteams)

Sits between the game and every network: raw game data in, 960 numbers per player out; five action choices per player in, one game command per player out.

### Observation (per player, 960 numbers)

| Block | Size | Contents |
|---|---|---|
| Self | 58 | position, velocity, stamina, attributes, held buttons, ... |
| Ball | 13 | position, velocity, spin, owner |
| Teammates | 10 × 47 | each teammate's state, relative to me |
| Opponents | 11 × 28 | each opponent's state, relative to me |
| Context | 20 | score, clock, game mode, ... |
| **Instruction block** | 91 | role (14), duties (21), targets (29), team dials (6), set play (15, zero in v1), memory written by the wrapper (6) |

- Base = 869, + 91 instruction = **960**.
- **Critic state** (training only): 2,016 numbers describing the whole match (25 global + 22 players × 45 + 11 × 91 instruction blocks). Used by a centralised critic (MAPPO style: the critic sees everything, the actor only its own view).
- A **1 s possession memory**: the game reports "nobody has the ball" between a dribbler's touches; without memory every ball-related duty flickers on and off.

### Actions (per player, five heads)

| Head | Choices |
|---|---|
| move | 17: stand still or one of 16 directions (22.5° apart) |
| speed | 3: walk, sprint, close control |
| ball | 8: none, short pass, high pass, long pass, shot, curl shot, chip, through ball |
| defend | 5: none, pressure, team pressure, sliding tackle, keeper rush |
| power | continuous 0-1 kick power (Beta distribution), used only when a kick is chosen |

- **Action masks** block impossible choices (e.g. kicks only near the ball, defensive actions only when they have the ball). The keeper has a reduced set (no shots/chips/through balls, no defensive buttons).
- **`overridden` steps** (the game's AI was controlling the player, or a kick was winding up) are left out of the policy loss but kept for the critic.
- Decision rate: **one step = 0.1 s** of game time (the game's default).

### Shortcut: "the game's AI plays the ball"

Early in training, the player who has the ball is handed to the game's own AI; our network learns everything off the ball (positioning, duties) first, then takes the ball back. Cheap and recommended (ranked #1 of five shortcuts, 2026-11-18). Results while it is on are partly the game AI's and must be reported that way.

## Duties (instructions)

21 duties defined; v1 uses a subset (✓).

| Defending | Attacking | Transition |
|---|---|---|
| D1 Hold zone ✓, D2 Press ✓, D3 Contain, D4 Cover ✓, D5 Mark ✓, D6 Screen lane, D7 Hold line ✓, D8 Keeper sweep | A1 Hold shape ✓, A2 Support ✓, A3 Width ✓, A4 Run in behind ✓, A5 Drop to receive, A6 Arrive in the box, A7 Rest defence | T1 Counter-press, T2 Recover ✓, T3 Break |

Plus six **team dials** (0-1): line height, press trigger, width, tempo, risk, compactness.

- Every duty has a **duty check**: a function that says, every step, whether the player is doing his job (in position, or closing in at ≥ 1 m/s). Used for rewards (shaping) and for H1 evaluation.
- During training an **instruction sampler** re-draws duties every 30-60 s of game time (80% random v1 duties, 20% one of six preset tactics: high press, low block, possession, counter, wing play, false nine).

## Learning algorithm

- **PPO** (Proximal Policy Optimization) with masked multi-head categorical actions + a Beta distribution for kick power, GAE advantages.
- **MAPPO** for the outfield: shared actor, centralised critic, value normalisation, death masking (following Yu et al. 2022).
- **Manager:** PPO over decisions of uneven length (semi-MDP; the discount is applied as γ^Δt where Δt is the time between decisions).

### Rewards (planned outfield design; every term a separate, logged key)

| Term | Type | Definition |
|---|---|---|
| goal | outcome, never fades | +1 goal for, −1 against |
| result | outcome | +1 win / 0 draw / −1 loss at full time |
| checkpoint | shaping | GRF's "ball toward goal" bands: +0.1 per band the first time reached in possession |
| progression | shaping | 0.002 per metre the ball advances while we keep it |
| shot_quality | shaping | 0.05 × expected-goals proxy per shot |
| turnover | shaping | −0.03 for losing the ball in our own third |
| duty | shaping | +0.002 per step while the duty check is true |

Shaping terms are multiplied by a factor that **fades linearly to zero**, so the final team is judged on results only. Known risk: non-potential-based shaping can change the optimal policy while active (Ng et al. 1999); the fade handles that in the limit, and a potential-based variant is an ablation.

## Training stages (plan)

| Stage | What | Done when |
|---|---|---|
| 0 | Small drills, one duty at a time | each duty check true ≥ 70% of drill time |
| 1a | 11v11 vs the game's AI, easy → hard; no instructions first, then random duties | beats the hard AI over 100 games |
| 1b | + self-play against past versions | beats hard AI; duties met ≥ 70% |
| 2 | Random mid-match tactic switches | switching visibly changes play, ≤ 10% win-rate loss |
| 3 | Manager v1 (players frozen) | beats every fixed tactic; reacts to an opponent style switch within 60 s |
| 3b | Manager v2/v3 (edit individual duties, swap player archetypes, set pieces) | beats manager v1 |

## Compute

- About 300 hours of free university cloud GPU time available (platform details still to confirm).
- The game runs on the **CPU only**; speed depends mostly on CPU cores (one game per core). Networks are small; everything so far ran on laptops (CPU).
