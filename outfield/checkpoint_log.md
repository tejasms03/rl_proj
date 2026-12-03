# Checkpoint log

Results of completed MAPPO training runs for the outfield players. Newest at the bottom.

Both runs use the `ss_3v2_attack` drill: three of our outfield players attack two outfield defenders and a keeper.
- The opponents are the game's built-in AI at difficulty 0.05.
- Our keeper is the built-in AI.
- An episode ends on a goal, the ball going out of play, losing possession, or after 300 steps (30 s).
- The opponents can't score, so every episode is a single attack.

Each run is 2000 updates of 8 envs × 200 steps, about 3.2 M env steps and around 2 h on the laptop. Each evaluation is 200 episodes, played with sampled actions and with greedy actions. At about 20% goals, a 200-episode evaluation has a standard error of roughly ±3 points, so differences smaller than that are noise.

**How to read the metrics**
- **Touched:** share of episodes in which one of our players had the ball.
- **Loose:** share of steps with nobody on the ball in open play.
- **Heading:** cosine between our nearest outfield player's running direction and the direction to the loose ball. +1 means running straight at it, −1 straight away.

---

## Reward used

The trainer combines the reward terms from `outfield/env/rewards.py` (mixing in `mappo/rewards_mix.py`). All weights are 1.0.

```
r = goal + beta(t) * (advance + chase)        beta fades 1 -> 0 over 50 M steps (was still >= 0.94 here)
```

| Term | What it pays | Size |
|---|---|---|
| `goal` | +1 per goal scored | 1.0 |
| `advance` | Ball progress towards the opponent goal, paid only while one of ours actually has the ball. With `p = 1 − (distance from ball to goal centre) / 54.4 m`, the value is `p²`. The reward per metre rises linearly as the ball nears the goal, and only rises above the episode's best so far are paid. A goal pays whatever is left, so advance plus goal never exceeds the goal value. | ≤ 1.0 per episode |
| `chase` *(run 2 only)* | Potential-based shaping: `Φ = −0.005 × (distance in m from our nearest outfield player to the ball)`, active only when the ball is loose in open play. Pays `0.99·Φ′ − Φ`, so it rewards closing in on a loose ball and can't be farmed by circling. | ≈ 0.005 per metre closed |

Other terms are computed and logged but are not part of the training reward in these runs: `checkpoint`, `progression`, `attack_fail`, `shot_quality`, `turnover` and `duty`. We moved away from them because they caused the reward traps found in earlier runs:
- **Checkpoint plateau:** the policy collected the first checkpoint band and stopped.
- **Punting out:** it kicked the ball out to collect progression.
- **Stalling:** the `attack_fail` penalty made it run out the clock to avoid failing.

---

## Run 1: `runs/3v2_attack/20261130_224105_s1`

**Setup**
- Trained from scratch with rewards `goal + advance`.
- Entropy 0.03.
- `fetch_first_touch = 1.0`: in every episode, our player nearest the ball is walked to it by script until we first touch it.
- Start depth `ss_start_x ∈ [0.0, 0.7]`: the attack starts anywhere from the halfway line to well inside the opponent half.

**Why**
- In the previous attempt (run 20261130_221757) the policy almost never touched the ball. The ball starts about 1.1 m from our player, the engine only gives possession on contact, and a random policy walks away. In 23 of 30 random episodes our team never had the ball.
- The fetch and the deeper starts were added so the advance and goal rewards could be reached at all.

**Results**

| | Random policy | Untrained | Run 1, sampling | Run 1, greedy |
|---|---|---|---|---|
| Goal rate (separate evaluation after training) | 1.7% | 0.7% | 13% | 15% |
| Goal rate (in-training evaluation at update 2000) | — | — | 10% | 14% |
| Lost ball | | | 64% | 74% |
| Out of play | | | 22% | 2% |
| Time-out | | | 4% | 10% |
| Ball loose after the first touch | | | 85–92% | 85–92% |
| Heading to a loose ball | | | | −0.71 |

**Training curve**
- The training goal rate reached about 11% by update 200 and stayed at 12.5–13.5% from update 400 to the end.
- Training stayed stable: KL started at about 0.009 and fell to 0. Clipping started at 0.10 and fell to 0.
- Explained variance was 0.4–0.6.
- Move entropy stayed at 2.72–2.81, against a maximum of 2.83, so the move choice stayed close to uniform. Entropy 0.03 was too strong for this head.

**What we saw in the video**
- One player touched the ball and pushed it forwards, then nobody on our team followed it.
- The greedy policy picks "run east" 65% of the time whatever the situation: a fixed habit, not a learned response.
- After the first touch the ball was loose most of the time, and our nearest player usually ran *away* from it (heading −0.71).
- The opponents also seemed to ignore the loose ball. Changing their difficulty (0.05 / 0.5 / 0.95) made no measurable difference to how they go for it, with heading about +0.45 at every setting.

**Conclusions**
- About 8–9× better than random, but the ~13% goal rate mostly comes from "touch it and run east" combined with forgiving defenders.
- Nothing in the reward paid for going back to a loose ball, so nobody did.
- The scripted first touch was always on, so the policy never had to learn to reach the ball itself.
- Entropy 0.03 kept the move choice near random, so the greedy policy fell back on one fixed direction.

---

## Run 2: `runs/3v2_attack/20261201_215850_s1`

**Changes from run 1**

| Change | Run 1 | Run 2 | Reason |
|---|---|---|---|
| Rewards | `goal, advance` | `goal, advance, chase` | Pay players for going after a loose ball |
| Entropy | 0.03 | 0.01 | Let the move choice actually learn |
| `fetch_first_touch` | 1.0 | 0.5 | The policy has to reach the ball itself in half the episodes |
| Initial weights | from scratch | warm start from run 1 (`run.init_from`; actor, critic and value norm only, fresh optimiser) | Keep what run 1 learned |
| Evaluation | goals and outcomes | adds touched / loose / heading | Track the behaviour seen in the video |

A 100-update probe (`runs/3v2_attack/probe_chase`) with the fetch fully off showed:
- **Chase worked:** greedy heading reached +0.46 at update 50.
- **The sampled policy reached the ball in only 26% of episodes.** This is why the full run kept the fetch at 0.5 rather than turning it off.

**Results** (in-training evaluation at update 2000)

| | Run 1, greedy | Run 2, sampling | Run 2, greedy |
|---|---|---|---|
| Goal rate | 14–15% | **18.5%** | **20.5%** |
| Lost ball | 74% | 69.5% | 73% |
| Out of play | 2% | 8% | 6% |
| Time-out | 10% | 4% | 0.5% |
| Touched (fetch off in about half the episodes) | assisted every time | 100% | 100% |
| Ball loose | 85–92% | 55% | 45% |
| Heading to a loose ball | −0.71 | +0.19 | +0.26 |
| Average return of `advance` | 0.12 | 0.27 | 0.28 |

**Training curve** (averages per 100 updates)

| Updates | Goal rate | Lost ball | Time-out | Episode length (steps) |
|---|---|---|---|---|
| 1–100 | 8% | 41% | 19% | 106 |
| 101–200 | 11% | 70% | 7% | 65 |
| 201–700 | 13–14% | 75–79% | 3–5% | about 50 |
| 701–1200 | 15% → 19% | 75% → 69% | about 4% | about 53 |
| 1201–2000 | 19–21% | 65–68% | 3–5% | 53–60 |

**Training health**
- **Stable:** KL 0.002–0.006 and clipping ≤ 0.07 for most of the run.
- **No updates at the end:** KL and clipping were about 0 over the last ~100 updates because the learning-rate decay reached zero.
- **Value estimate:** explained variance rose from 0.21 to 0.60.
- **Move entropy:** fell from 2.82 to about 2.2, so the move choice is now learning.
- **Speed entropy collapsed:** from 1.08 to about 0.2, so the policy almost always picks the same speed. Speed only applies in about 23% of steps.
- **Defend entropy at 0:** expected, since it only applies without the ball.

**Conclusions**
- The chase reward fixed the behaviour seen in the video. Our players now reach the ball themselves in every episode, the ball is loose about half as often, and the nearest player moves towards a loose ball instead of away.
- The goal rate rose from 14–15% to about 20%, a real gain beyond evaluation noise. Time-outs almost disappeared, and no reward exploit (stalling or punting out) appeared.
- The goal rate stopped improving from about update 1200. The run ends at about 20% goals.
- **The main failure is still losing the ball:** about 70% of episodes end with a defender winning it. Three attackers against two easy defenders should do better than 20%. This points to dribbling into defenders instead of using the spare attacker, and nothing in the reward pays for a completed pass.
- The heading of +0.2 to +0.3 is positive but weak, and the probe reached +0.46. Chase is a small term (about 0.005 per metre) next to advance.
- Part of the final plateau is the learning-rate decay reaching zero, not convergence.

**Checkpoint to use next:** `runs/3v2_attack/20261201_215850_s1/checkpoint.pt`

**Follow-up check (2026-12-02): run 2 never passes.** 50 games with sampled actions and 50 with greedy ones, on the evaluation seeds:

| | Sampling | Greedy |
|---|---|---|
| Games with a completed pass | 0 / 50 | 0 / 50 |
| Games with a pass attempted | 0 / 50 | 0 / 50 |
| Goals | 14 / 50 | 14 / 50 |

- **Where a kick was possible** (322 steps in 10 games), the policy chose "none" 97.1% of the time and a shot 2.1%. All pass buttons together came to about 0.6%.
- The action masks allow passes, so the policy learned not to use them. That follows from the reward: `advance` only pays while one of ours has the ball, a pass in flight earns nothing, and an interception ends the episode.
- So the ~20% goal rate is one player dribbling and shooting.

---

## Run 3: `3v2_pass` (results pending)

> **Status: not run yet.** The rewards and settings below are implemented and tested, and a 4-update smoke run works. Results will be added here when the run finishes.

Command:
```bash
caffeinate -ims python -m mappo.run --preset 3v2_pass --seed 1 \
    --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt
```

**Reward**
```
r = goal + beta(t) * (advance + chase + pass + loose)
```

| Term | Status | What it pays |
|---|---|---|
| `goal` | unchanged | +1 per goal |
| `advance` | unchanged | Ball progress toward goal, at most 1.0 per episode, while one of ours has the ball |
| `chase` | unchanged | Potential-based pull toward a loose ball |
| `pass` | **new** | **+0.3** when a pass (short, high, long or through ball) reaches a different teammate, paid for the first **2** per episode only. **−0.3** if it's intercepted, goes out, or is still in the air when the episode ends. 0 if the passer takes it back or we score. Settled when the pass lands. |
| `loose` | **new** | **−0.03 × min(t / 4 s, 1)** per step the ball is loose in open play, t = how long it has been loose. Resets when anyone has the ball or play stops. Starts after our first touch. **Paused while one of our passes is in the air**, for at most 2 s. **At most −1 per episode.** |

Why these settings:
- **Pass cap:** without it, two players passing back and forth could earn more than a goal. With it, passes earn at most +0.6.
- **Equal pass win and loss (±0.3):** passing breaks even at 50% success. The policy hardly ever passes yet, so a larger loss would keep it from trying.
- **Pause while a pass is in the air:** otherwise the loose penalty would also charge passes, working against the pass reward. The 2 s limit stops a "pass" knocked into space and chased by the passer from dodging the penalty, which is the kick-ahead problem from run 1.
- **−1 per episode limit on `loose`:** in 40 games with the run-2 policy, one game timed out with the ball sitting loose for 28 s and nobody going for it. Without the limit that game alone cost −7.9, more than seven goals.
- **No −1 for losing the ball:** opponents can't score in these drills, so losing the ball already costs the rest of the attack. A big loss penalty brings back the stalling trap that `attack_fail` (−0.1) caused in run 214518.

**Changes from run 2**

| Change | Run 2 | Run 3 | Why |
|---|---|---|---|
| Rewards | `goal, advance, chase` | + `pass`, `loose` | The policy never passes; the ball is loose about half the time |
| Ball-button exploration | none (one 0.01 entropy weight for all choices) | `ppo.entropy_ball = 0.05`, only where a kick is allowed | Most steps allow only "none", so the shared bonus barely reached the ball buttons |
| Initial weights | run 1 | run 2 (actor, critic, value norm) | Keep the dribbling, shooting and chasing |
| Evaluation | goals, outcomes, touch / loose / chase | + passes per episode, `pass_share` | Track passing during training |

Unchanged: entropy 0.01 for the other choices, fetch 0.5, start depth [0, 0.7], difficulty 0.05, gamma 0.99, a fresh learning-rate decay, 2000 updates.

**Smoke run** (4 updates, warm start; 20 evaluation episodes)
- KL 0.002–0.013, clipping ≤ 0.10, explained variance 0.53–0.69.
- 0.05 pass attempts per episode, none completed yet. Ball-button entropy where a kick is allowed went from 0.05 to 0.08.
- The uncapped loose penalty averaged −1.1 to −1.2 per episode in 2 of the 4 updates, which led to the −1 limit.

**What to watch**
- Pass probability where a kick is allowed should pass about 5% within 200 updates, and `entropy_ball_kickable` should keep rising. If it stays near 0, raise `entropy_ball`.
- `pass_share` and completed passes per episode should rise without the goal rate dropping below run 2's ~20%.
- The shot rate shouldn't collapse, since the exploration bonus also covers the shot buttons.
- Time-outs should stay low. A rise would mean the negative terms are causing stalling.
- Watch for passing back and forth after the 2 paid passes. The loose penalty is paused in flight, so that would show up as long episodes.

**Results:** *pending.*

---

## Possible improvements

*(Item 2, rewarding passing, is being tested in run 3.)*

1. **Continue from run 2 with a fresh learning-rate schedule** (`--set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt`). This is the cheapest way to tell whether the ~20% plateau is real or caused by the learning-rate decay. A constant or slower-decaying learning rate would avoid the dead last stretch.
2. **Reward passing.** Put `progression` back in, which pays ball progress only after a completed pass and was fixed against punting. Alternatively, add a small bonus for a completed pass. Currently nothing rewards the third attacker for drawing a defender, which fits the ~70% lost-ball rate.
3. **Watch greedy episodes from run 2 before changing rewards.** Check whether the ball is lost to tackles while dribbling, to intercepted passes, or to loose balls the defenders reach first. The fix depends on which.
4. **Speed choice.** Look at which speed the policy has settled on. If it is always sprint or always walk, raise the entropy bonus for that head alone or check its mask. A fixed sprint would make dribbles easy to tackle.
5. **Turn the scripted first touch off gradually** (0.5 → 0.25 → 0) now that the policy reaches the ball on its own. This also makes evaluations unassisted.
6. **Check that `ss_difficulty` actually reaches the game engine.** Difficulty 0.05 / 0.5 / 0.95 made no measurable difference to how the opponents go for the ball. If the setting isn't applied, the opponent strength we report is wrong, and making the drill harder later won't work.
7. **Curriculum after the 3v2 plateau.** Move to `ss_3v3_attack`, then match-like scenes, warm-starting each time. Keep `attack_fail` off or very small to avoid the stalling trap.
8. **Evaluation.** Run evaluations with 500+ episodes, or several seeds, when comparing runs. At 200 episodes the ±3-point noise is as large as many of the changes we're trying to measure.
