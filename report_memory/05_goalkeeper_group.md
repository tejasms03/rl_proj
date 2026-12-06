# 05: Goalkeeper: work and results

Focus: a separate keeper network: what he can do in the game, drills, reward, training, evaluation.

**The keeper of record is the keeper group's v3** (`models/keeper_v3.pt`). The trial runs further down were exploratory experiments by the manager group on the shared PPO core, started from v3. They are **not keeper versions**, have not been reviewed by the keeper group, and must not be reported as the team's keeper. An earlier draft of this file called them "v5-v9" and one of them the "best keeper": that labelling was wrong and is withdrawn.

## Findings about the game (2026-11-23/24)

- A keeper controlled by our network **could not save at all**: the game's dive/catch logic only ran for its own AI keeper → fixed by the `keeper_auto_save` engine switch (20/20 conceded → 0/20).
- The `keeper_rush` button does nothing for our keeper (it tells the *AI* keeper to come out) → masked off.
- Positioning tests with auto-save on.

## Network (KeeperNet)

960 inputs → 256 → 256 (ReLU) → five heads (move 17, speed 3, ball 8, defend 5, kick power as Beta parameters) + a critic. ~1.3 MB of weights.

## Reward (`keeper_reward`), per step

| Event | Reward |
|---|---|
| Standing between the posts (not while sweeping) | +0.001 |
| Opponent scores | −1 |
| Duty check true | +0.005 |
| In position when a shot starts | +0.8 |
| Wins the ball (opponent or nobody had it last) — added 2026-12-01 | +0.5 |
| His pass lands with an opponent | −0.8 |
| His pass reaches a teammate | +0.6 |

Plus a **shot-positioning check ("B4")**: within 1 m of the line from the ball to the goal centre, and not more than 0.5 m behind the goal line, when a shot comes. A shot is "incoming" when the ball would cross the goal line within 15 steps (1.5 s) inside the goal mouth.

## Drills built (keeper defends, game's AI attacks)

`drill_keeper_shots`, `drill_keeper_through` (through balls), `drill_keeper_cross` (crosses), plus `save`, `shot`, `intercept` test scenes; full 11v11 for the real test.

## Training results, keeper v1 → v3 (keeper group's own evaluation, goals conceded per attack)

| Version | Trained on | Goals conceded | Reference |
|---|---|---|---|
| Untrained | — | 42% (shots drill) | |
| v1 | shots drill, 2M steps | 17% | |
| v2 | same, reward fix (no credit for standing inside the net) | 11%; on 100 seeds **19% vs the game's own keeper 19%** (matches it) | |
| v3 | from v2, on shots + through balls + crosses | shots 16% / through 7% / crosses 13% | game's keeper 19% / 2% / 6% |

So by v3 the learned keeper matches the game's keeper on shots but concedes more from through balls and crosses.

### v4 and v4b: a reward for winning the ball (keeper group, 2026-12-01)

| Version | Change from v3 | Outcome |
|---|---|---|
| v4 | + 0.5 reward for winning the ball; magnet off | The reward almost never fired: he won the ball in ~0.2% of attacks. A check showed why: with the magnet off a network-controlled keeper never controls a loose ball (0 of 30 through balls, vs 30/30 for the game's keeper). |
| v4b | same, with `ball_magnet` on | Won the ball in ~5% of attacks, but the rate didn't rise during training. Goals conceded per attack no better than v3 (same seeds, magnet on for both): shots 24% vs 22%, through balls 7% vs 6%, crosses 12% vs 11%. |

**Why v3 stays the keeper of record:** the ball-win reward didn't change his behaviour, so v3 is the better-tested keeper. The same conclusion as manager-group Trials D and E below (approach reward, no effect): rewarding ball wins or approaches has not taught claiming so far.

**Note:** these keeper-group evaluations (v1-v3) ran before the 2026-12-01 seed fix, when every `reset()` without a seed replayed the identical game. Per-seed results could therefore only be 0% or 100%; the percentages are averages over seeds, not over varied games within a seed.

## Trial experiments by the manager group (2026-12-01 → 12-02; exploratory, not keeper versions)

Purpose: try the shared PPO core on a real task and test a new measurement. All trials start from the keeper group's v3; the keeper group's reward (`keeper_reward`) was not changed, and extra reward terms were separate opt-in switches.

New measurement: **save %** = saves ÷ (saves + goals) on shots on target, plus **claims** (the keeper takes the ball when the opponent or nobody had it last). Fixed seeds 100/200/300: 20 episodes × 3 seeds per drill, 3 matches × 3 seeds for 11v11 (only 9 matches, so 11v11 numbers are noisy). Baselines: 07_results_tables.md, table K1.

| Trial | What was tried | Outcome |
|---|---|---|
| A | v3 + ball magnet on, mixed drills (shots / through / cross / 11v11) | shots save 46%; 11v11 0.78 goals against per match (v3: 0.89). In 11v11 he stood ~0.9 m behind the line and ~2.7 m off-centre |
| B | A + a reward for being on the shot angle when a shot starts (+0.5) | on-angle at shot start 3/16 → 8/15 (game's keeper 7/7); cross save 55%; shots save 53% |
| C | B continued with more crosses in the mix | at update 260: cross save 73%, 0.10 goals per cross (equal to the game's keeper); shots 47%; 11v11 0.78. Worse by update 400 (11v11 1.11) |
| D, E | C + a reward for closing in on the opponent's loose ball in our third (weights 0.1 and 0.5) | no effect on balls won |
| F | Behaviour cloning of a "run to where the cross lands" rule | failed: claims 0.00 per cross; shots save fell 47% → 15% (the rule also fired on shots) |

**What the trials suggest (for the keeper group to confirm or reject):**
- The drills can be matched to the game's keeper while full matches still concede 0.78 vs 0.22 goals per match.
- The clearest difference left is **claiming the ball** (crosses / loose balls): 0.02 vs 0.27 per cross in the drill, 0.00 vs 0.11 per match in 11v11.
- In the through-ball drill, **claims don't depend on the keeper** (every keeper, even random, claims 0.62-0.65 per attack). Goals conceded there do depend on him (keeper group's evaluation: untrained 49% vs 2% for the game's keeper).

## Final check: v3 vs trial C, 100 matches (keeper group, 2026-12-06)

The 9-match gap (v3 0.89 vs trial C 0.78 goals per match) was within noise, so we ran both on the same 100 11v11 matches (seeds 1001–1100, both teams at difficulty 0.95, greedy, paired by seed). v3 conceded 0.75 per match, trial C 0.68: difference −0.07 ± 0.13, within 2 SE. Save % was 44% for both (difference +0.001, 95% interval −0.11 to +0.12). Neither passed the pass mark set beforehand, so **v3 stays the keeper of record**. Full table: 07_results_tables.md, K3.

## Not done yet

- Crosses claimed (learning it); distribution quality; sweeping (D8) learned rather than scripted.
- A separate reward for parries/punches (`--save-bonus`) is implemented but not yet tested.
- Randomising the two keeper archetypes per match.
- Joint training with the outfield network.
