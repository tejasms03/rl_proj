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

## Run 3: `runs/3v2_pass/20261202_222231_s1` (collapsed, stopped at update 1249)

**Setup:** run 2 plus the `pass` and `loose` rewards and a ball-button exploration bonus (`ppo.entropy_ball = 0.05`). Warm-started from run 2.

**Reward**
```
r = goal + beta(t) * (advance + chase + pass + loose)
```

| Term | Status | What it pays |
|---|---|---|
| `goal`, `advance`, `chase` | unchanged | As run 2 |
| `pass` | **new** | **+0.3** when a pass (short, high, long or through ball) reaches a different teammate, first **2** per episode only. **−0.3** if it's intercepted, goes out, or is still in the air when the episode ends. 0 if the passer takes it back or we score. Settled when the pass lands. |
| `loose` | **new** | **−0.03 × min(t / 4 s, 1)** per step the ball is loose in open play. Resets when anyone has the ball or play stops. Starts after our first touch. **Paused while one of our passes is in the air**, for at most 2 s. **At most −1 per episode.** |

Why these settings:
- **Pass cap:** without it, two players passing back and forth could earn more than a goal. With it, passes earn at most +0.6.
- **Pause while a pass is in the air:** otherwise `loose` would also charge passes. The 2 s limit stops a "pass" knocked into space and chased by the passer from dodging the penalty.
- **−1 per episode limit on `loose`:** in 40 games with the run-2 policy, one game timed out with the ball sitting loose for 28 s. Without the limit that game alone cost −7.9.
- **No −1 for losing the ball:** opponents can't score in these drills, so losing the ball already costs the rest of the attack. A big loss penalty brings back the stalling trap `attack_fail` caused in run 214518.

**Results: the ball buttons became random and goals collapsed.**

| | Run 2 | Run 3, updates 1–100 | Run 3, updates 1100–1249 |
|---|---|---|---|
| Goal rate (training) | 21% | 2% | 0.3–0.5% |
| Ball loose (evaluation) | 45–55% | 83–86% | 81–85% |
| Time-outs | 3% | 19% | 21–23% |
| Completed passes per episode | 0 | 0.01 | 0.01 |
| Ball-button entropy where a kick is allowed | ~0.05 | 1.92 | 2.07 (= ln 8, fully random) |

**Cause: a scaling mistake in the bonus.**
- It was averaged only over steps where a kick is allowed (~21% of them), while the policy term is averaged over all steps. So 0.05 acted like ~0.24, about 24× the shared 0.01.
- It made all 8 ball buttons equally likely, so players kicked the ball away 7 times in 8.
- Fixed afterwards: the bonus is now averaged like the policy term.

---

## Probes after run 3 (100 updates each, warm-started from run 2)

| Probe | Change | Result |
|---|---|---|
| `runs/3v2_pass/probe_ballfix` | Fixed bonus at `entropy_ball` 0.02, fading over 500 updates | No effect: ball-button entropy stayed at 0.053, 0 completed passes, goals ~17–21%. **Its learning rate decayed anyway:** `--set ppo.lr_decay=false` was read as the text "false", which counts as true. Fixed in `mappo/config.py`. |
| `runs/3v2_pass/probe_passexplore` | Bonus off; short pass mixed into 5% of on-ball steps (`ppo.pass_explore`); failed passes not penalised (`pass_fail` split out as its own key) | Forced passes ~9 in 10 failed, many out of play: they went wherever the player was running. The policy's own passing didn't change (0 in evaluation). Goals fell to ~13% in training. |
| `runs/3v2_nodribble/probe_nodribble` | New drill switch `env.no_dribble`: the player on the ball stands still unless he kicks, and his move choice aims the kick. No forced passes. | **Stalled:** ~65% time-outs, 0 goals. The carrier stood on the ball, and the defenders at difficulty 0.05 mostly left him alone, so holding cost nothing. |

Findings along the way:
- **Run 2's policy has pushed short passes far down for the player on the ball.** Even a +16 nudge to the short-pass output only reached 2% there, while making players near a loose ball pass 24% of the time. So nudging the starting weights won't work.
- **`ss_difficulty` does reach the scene builder.** The opponents just behave similarly across levels. Even at 0.5, the stalling policy still timed out in 3 of 6 games.

---

## Run 4: `runs/3v2_nodribble/20261203_002259_s1` (finished: kicks the ball out)

> **Status: finished** 2026-12-03 02:32, all 2000 updates (2 h 10 min). Read results from the run's `metrics.jsonl`: the console log `runs/3v2_nodribble_overnight.log` was overwritten by duplicate launches, which have been stopped and deleted.

Command:
```bash
conda activate grf
nohup caffeinate -ims python -m mappo.run --preset 3v2_nodribble --seed 1 \
    --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt > runs/3v2_nodribble_overnight.log 2>&1 &
```

**Reward**
```
r = goal + beta(t) * (advance + chase + pass + loose + hold)
```

| Term | Status | What it pays |
|---|---|---|
| `goal`, `advance`, `chase` | unchanged | As run 2 |
| `pass` | as run 3, no failure penalty | +0.3 per completed pass, first 2 per episode. `pass_fail` (−0.3) is logged but **not** in the reward: while passing is being learned most tries fail, and punishing them teaches "never pass" again. |
| `loose` | as run 3 | Up to −0.03 per step while nobody has the ball, paused while our pass is in the air, at most −1 per episode |
| `hold` | **new** | **−0.03 × min((t − 1.5 s) / 2 s, 1)** per step once one of ours has held the ball for t > 1.5 s without kicking. **At most −1 per episode.** Resets on a kick, another player having the ball, or the ball getting more than 0.9 m from him. |

**Changes from run 2**

| Change | Run 2 | Run 4 | Why |
|---|---|---|---|
| Dribbling | allowed | **off** (`env.no_dribble`): the player on the ball stands still unless he kicks; his move choice aims the kick and isn't trained on standing steps | Make passing the way to move the ball forward; keep run 2's dribbling for when the switch is turned off |
| Rewards | `goal, advance, chase` | + `pass`, `loose`, `hold` | Pay for passes; charge for a loose ball and for standing on it |
| Difficulty | 0.05 | **0.5** | Defenders that press more |
| Exploration | entropy 0.01 | unchanged (0.01; no ball-button bonus, no forced passes) | Both extra mechanisms failed in the probes |
| Initial weights | run 1 | run 2 | Keep chasing and shooting |

Unchanged: fetch 0.5, start depth [0, 0.7], gamma 0.99, a fresh learning-rate decay, 2000 updates.

**Checks before launch**
- No dribbling, real engine: the carrier slows over ~4 steps and then stands still; teammates move freely; a pass still goes out in the chosen direction.
- `hold`, real engine: the stalling policy from `probe_nodribble` paid the full −1 in each timed-out game; games where the ball was lost quickly paid nothing.
- 80 tests pass.
- First 28 updates: returns −0.4 to −0.8 (the warm-started policy still stalls and pays `hold`), no goals yet, KL 0.005–0.010.

**What to watch**
- Time-outs fall well below the probe's ~65%.
- `hold` per episode moves from about −1 toward 0.
- Pass attempts, completions and `pass_share` in evaluation rise.
- Goals come back.
- Whether players walk after their own first touch when it rolls more than 0.9 m (a slow way round the no-dribble rule).

**Results** (greedy evaluation, 200 episodes)

| Update | Goals | Ends out of play | Ends lost ball | Time-outs | Episode length | Passes tried / completed | Loose share |
|---|---|---|---|---|---|---|---|
| 1 (run 2 weights, training rollouts) | 11% | 22% | 67% | 0% | 8.0 s | – | – |
| 50 | 0.5% | 48% | 44% | 8% | 7.0 s | 0.63 / 0 | 0.21 |
| 100 | 0% | 100% | 0% | 0% | 3.5 s | 1.08 / 0.19 | 0.79 |
| 450–550 (best stretch) | 10–11% | ~64% | ~30% | ~4% | ~5 s | 0.8–1.7 / ≤0.015 | 0.74–0.81 |
| 1000 | 0% | 62% | 38% | 0% | 4.0 s | 2.03 / 0.005 | 0.69 |
| 2000 | **0%** | **77%** | 23% | 0% | **3.9 s** | **1.18 / 0.005** | 0.65 |

Training return at the end: +0.09 per episode, made of `advance` +0.11, `chase` +0.01, `loose` −0.02 and `hold` 0. `pass` paid nothing: about 1 completed pass in 200 games.

**Conclusions**
- **The policy learned to end the episode by kicking the ball away within about 4 s.** It picks up the `advance` reward early, then kicks once (about 1.2 pass-button presses per game, 92% failed), and the ball goes out of play. That end costs nothing: `pass_fail` and `attack_fail` are both out of the reward. Ending early avoids `hold` (which starts at 1.5 s and is now never paid) and most of `loose`.
- **This is the mirror image of the stalling trap.** Run 4's probe stalled because time-outs were the free ending. With `hold` charging for standing, the free ending became "ball out of play", and the policy took it within 100 updates. Every free way to end an episode becomes the policy if staying in play is charged.
- **Passing still didn't appear.** Forced to release the ball, the policy kicked it away rather than to a teammate. A completed pass was too rare (under 1%) for +0.3 to show up in the advantage.
- Goals returned briefly around updates 450–550 (10%) and were then unlearned.
- **No-dribble didn't work as intended (found after the run).** In GRF a touch knocks the ball about 4–5 m/s away, and a player who stops doesn't trap it. Ball distance traces are identical with no-dribble on and off. So "stand on the ball" really meant about 3 steps to kick before the ball rolled loose; a pass pressed after that never struck the ball. This explains most of the 92% failed passes and the balls rolling out of play. Steering the carrier onto the moving ball keeps it, but that is just dribbling at 5 m/s. A real "hold the ball still" needs an engine change (like the keeper branch's magnet), which is ruled out. With the ball at his feet, a short pass aimed exactly at the nearest teammate completed 7 of 21 times (scripted, difficulty 0.05).

**Next run should change**
1. Make losing the ball a cost: put `attack_fail` (−0.1 on out of play or a lost ball) back in, or add `pass_fail` at a small value (e.g. −0.1). Leave `hold` in so stalling stays costly. Then both free endings are gone, and only a goal or a completed pass pays.
2. Make completed passes easy enough to be found at random, e.g. start the receiver open and close by, before raising difficulty.
3. Consider warm-starting from run 2 at difficulty 0.05 first: difficulty 0.5 and no dribbling arrived together, so we can't tell which one hurt.

---

## Run 5: `runs/3v2_support/20261203_104758_s1` (finished: more goals, still no passes)

> **Status: finished** 2026-12-03 12:42, all 2000 updates. Warm start from run 2 at difficulty 0.05, dribbling allowed.

Command:
```bash
conda activate grf
nohup caffeinate -ims python -m mappo.run --preset 3v2_support --seed 1 \
    --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt > runs/3v2_support.log 2>&1 &
```

**Reward**
```
r = goal + beta(t) * (advance + chase + pass + loose + pass_fail)
```

| Term | Status | What it pays |
|---|---|---|
| `goal`, `advance`, `chase` | unchanged | As run 2 |
| `pass` | as run 3 | +0.3 per completed pass, first 2 per episode |
| `loose` | as run 3 | Up to −0.03 per step while nobody has the ball after our first touch, paused while our pass is in the air, at most −1 per episode. This is the term that charges for dropping the ball with nobody going after it. |
| `pass_fail` | **new in the reward** | **−0.1** per pass that ends with them on the ball, play stopped or the episode over (weight 1/3 of the logged −0.3) |
| `hold` | **removed** | It charged for keeping the ball; with dribbling allowed it pushes toward kicking the ball away early (run 4) |

**Changes from run 2**

| Change | Run 2 | Run 5 | Why |
|---|---|---|---|
| Rewards | `goal, advance, chase` | + `pass`, `loose`, `pass_fail` | Pay for completed passes; charge for a ball nobody chases and for a pass to nobody |
| Layout | wide players ~17 m from the ball, slightly behind | **one wide player (random side) ~9.5 m away**, 1.6 m ahead of the ball and wider than the defenders (`ss_support` [0.03, 0.11]) | Make a completed pass likely enough to be found by chance |
| Dribbling | allowed | allowed | No-dribble doesn't work in this engine (run 4) |
| Difficulty | 0.05 | 0.05 | 0.05 / 0.5 / 0.95 made no measurable difference to how defenders go for the ball |

Unchanged: entropy 0.01, fetch 0.5, start depth [0, 0.7], gamma 0.99, a fresh learning-rate decay, 2000 updates.

**Checks before launch**
- Placement, real engine: exactly one wide player is brought in, either side at random, wider than the defenders (test).
- 2-update smoke run from run 2's weights: all six terms active, goals 23–31% on the new layout.
- 82 tests pass.

**What to watch**
- `pass_share` and completed passes per game in evaluation rise from ~0.
- Out-of-play endings stay low (3% in the smoke run from run 2's weights), with no run-4-style kick-away.
- Goals at or above run 2's ~20%.

**Results** (greedy evaluation, 200 episodes; update 50 stands in for run 2's policy on the new layout)

| Update | Goals | Lost ball | Out of play | Passes tried / completed per game | Ball loose |
|---|---|---|---|---|---|
| 50 | 17% | 69% | 12% | 0 / 0 | 0.49 |
| 500 | 22.5% | 66% | 12% | 0 / 0 | 0.31 |
| 1000 | 23% | 60% | 17% | 0 / 0 | 0.30 |
| 1500 | 34% | 47% | 17% | 0 / 0 | 0.34 |
| 1750 (best) | 36.5% | 38% | 24% | 0 / 0 | 0.33 |
| 2000 | **31%** | 47% | 21% | **0 / 0** | 0.28 |

Sampled-action evaluation tracked it (27.5–34.5% over the last 500 updates). Training stayed stable (KL ≤ 0.012, explained variance 0.4–0.6).

**Conclusions**
- **Goals up from ~17–20% to ~31–36%, lost balls down from ~70% to ~45%,** with no passing at all. The gain comes from dribbling better, together with `loose` (the ball is loose 28% of the time, against 49% at the start). This is the first clean run with `loose` and it helped.
- **Passing never started: 0–0.03 pass presses per game for the whole run.** The close receiver can't help if the button is never pressed. Where a kick is allowed, the ball head's entropy is 0.02–0.06 nats (uniform would be 2.08), so run 2's "never pass" choice is effectively fixed and entropy 0.01 doesn't loosen it. `pass_fail` hardly fired (−0.01 at most), so it wasn't what held passing back.
- Out-of-play endings rose from 12% to ~21%, likely more shots going wide as the policy shoots more. Not checked.
- The warm start from run 2 carries its no-pass habit into every run: runs 3, 4 and 5 all started there and none learned to pass.

**Next options**
1. **Re-initialise only the ball head's output layer** (keep everything else from run 5), so on-ball pass/shoot/none start near uniform with the same rewards and layout. This is the cheapest test of whether the inherited habit is the blocker.
2. **Train from scratch** with run 5's rewards and layout. Slower (run 1 + run 2 took ~4 h to reach 20%), but nothing is inherited.

---

## Scripted checks after run 5 (2026-12-03, no training)

**Test 1a: kick power** (`python -m outfield.scripted.pass_power_check`). A short pass to the close support player (~9.6 m away), 40 held-out seeds, 3v2_support scene with fetch 1.0:

| Power | Struck | Arrived | Receiver kept it 1 s | Launch speed |
|---|---|---|---|---|
| 0.1–0.3, "ideal" (d − 3)/32, engine assist | 19 | 19 | 15–19 of 19 | 10–14 m/s |
| 0.5 | 19 | 19 | 2 of 19 (19 with situational accuracy off) | 18 m/s |
| 0.8 / 1.0 | 19 | 5 / 2 | 0 | 25 m/s |
| run 5's own power (~0.98) | 19 | 2 | 0 | 25 m/s |

- **Run 5's kick power is 0.98 everywhere** (50 greedy games: 10th–90th percentile 0.976–0.990, a 34.5 m short pass). The policy has one Beta power for every kick, and since it never passes, only shots train it.
- **The first touch matters at pace:** at 0.5 every pass arrives, but the receiver loses 17 of 19 unless situational accuracy is off.

**Test 1a-bis: presses that never strike the ball** (`python -m outfield.scripted.pass_strike_check`):
- **In 21 of the 40 seeds the pass was never struck.** The passer was running 3.1–3.6 m/s after the fetch's first touch (the 19 that struck: 1.9–3.4 m/s, mostly under 3). The wind-up turned him ~75° toward the receiver, and the ball rolled off.
- **The adapter still emitted `left_foot`** in 21 of 21, so the env counted a pass attempt and `pass_fail`. Across all 7 kick buttons at power 0 this happened in 144 of 280 presses.
- **The speeds separate cleanly.** Ball speed relative to the passer: no strike 2.3–4.2 m/s, sprint touch ≤ 3.5, slowest real strike 6.9 (chip).
- **Pressing later fixes most of them:** walking at the ball and pressing 1 s later, 35 of 40 struck and 27 arrived.

---

## Run 6: `3v2_pass_power` probe, `runs/3v2_pass_power/20261203_154923_s1` (finished: goals collapsed, no completed passes)

> **Status: probe finished** 2026-12-03, 100 updates (~11 min), warm-started from run 5. Not extended: see the results below before a full run.

Command:
```bash
conda activate grf
nohup caffeinate -ims python -m mappo.run --preset 3v2_pass_power --seed 1 \
    --set run.init_from=runs/3v2_support/20261203_104758_s1/checkpoint.pt > runs/3v2_pass_power_probe.log 2>&1 &
```

**Reward** (unchanged from run 5)
```
r = goal + beta(t) * (advance + chase + pass + loose + pass_fail)
```

| Term | Status | What it pays |
|---|---|---|
| `goal`, `advance`, `chase`, `pass`, `loose` | as run 5 | |
| `pass_fail` | as run 5, but now only for **struck** passes | −0.1 per pass that ends with them on the ball, play stopped or the episode over. A press where he loses the ball before striking it is now a `missed` event: no attempt, no `pass_fail`. |

**Changes from run 5**

| Change | Run 5 | Run 6 | Why |
|---|---|---|---|
| Kick power | one Beta for every kick | **one Beta per kick type** (`model.power_per_kick`): 7 pairs, the pair of the chosen ball action | Shots pulled the shared power to 0.98, so every pass was a 34.5 m pass (Test 1a) |
| Pass power at the start | run 5's 0.98 | **short and through ball at mean 0.2 (9.4 m)**; high and long at 0.18, the lowest their shape allows (19 m / 21 m); concentration 6 | Test 1a: power 0.1–0.2 arrives and is kept |
| Shot power | | **run 5's pair, copied** into shot, curl shot and chip | Keep the shooting that made run 5's goals |
| Ball head | run 5's (entropy 0.02–0.06 where a kick is allowed, never presses pass) | **output layer re-initialised** (`run.reinit` `ball_head`, gain 0.01): near uniform | The inherited "never pass" habit blocked every run since run 2 |
| Kick bookkeeping | `left_foot` whenever the ball leaves the kicker | `left_foot` only if the ball moves away at ≥ 5.5 m/s relative to him, else `missed` | Test 1a-bis: phantom passes and shots |
| Evaluation | | adds missed presses per game, pass completion %, mean power per kick type, ball-head entropy where a kick is allowed, passer speed at the press (struck / missed) | |

Unchanged: layout (close support player), difficulty 0.05, dribbling allowed, entropy 0.01, fetch 0.5, start depth [0, 0.7], gamma 0.99, learning-rate decay (over the 100 updates), evaluation every 50 updates with 200 episodes.

**Checks before launch**
- **252 tests pass** (238 before, 14 new):
  - a ball leaving the kicker below 5.5 m/s relative to him is `missed`, not `left_foot`; in the real engine, seed 900000 gives `missed` and seed 900001 `left_foot`
  - `rewards.py` ignores `missed`
  - the power pair follows the ball action (the stored one in the log-probability), and power doesn't count when the ball action is none
  - run 5's shared pair loads into the shot types
  - `reinit` changes only the parts named
  - after `reinit`, the ball head's entropy is ln 8 ± 0.02 where every kick is legal
- **2-update smoke run from run 5** (`runs/3v2_pass_power/smoke_20261203`, 20-episode evaluations):
  - The warm start and reinit printed what they did: shot types took run 5's pair; pass types start at mean 0.20 (short, through ball) and 0.18 (high, long).
  - Ball-head entropy where a kick is allowed: **0.47 before the reinit, 2.03 after** (ln 8 = 2.08).
  - KL 0.007 / 0.003, clip fraction 0.08 / 0.03.
  - In evaluation:
    - Mean power where a kick is allowed: short pass 0.22, through ball 0.19, high / long 0.17–0.18, shots 0.77–0.90.
    - 0.5–0.75 passes kicked per game, at most 0.05 completed, 0 missed.
    - 1.2–1.9 presses per game expired (pressed with the ball in reach, never on his foot).
    - 0 goals.
    - 2 of 20 sampled games at update 2 ended in a goal against (random kicks from the re-opened head).

**What to watch**
- Ball-head entropy where a kick is allowed: starts near ln 8 = 2.08. Watch whether it settles on a mix that includes passing, or collapses back to "none" / shot.
- Passes kicked and completed per game, and completion %: whether struck passes complete at the ~100% Test 1a saw at power 0.2.
- Mean short-pass power: whether it stays near 0.1–0.3, or drifts up toward the shot power.
- Missed presses per game, and the passer's speed at the press (struck vs missed): whether the policy learns to press while slower.
- Goals: run 5 had 31% greedy. Re-opening the ball head will cost goals at first; check that they come back.
- Out of play: whether random kicks from the re-opened ball head send the ball out.

**Results** (200 evaluation episodes, greedy / sampled)

| Update | Goals | Lost ball / out / time-out / own goal | Passes kicked / completed per game | Completion | Missed presses per game | Kicks pressed that never reached the ball, per game | Ball-head entropy where a kick is allowed | Power: short / high / long / through / shots |
|---|---|---|---|---|---|---|---|---|
| run 5, final | 31% / – | 47% / 21% / 1% / 0 | 0 / 0 | – | – | – | 0.02–0.06 | 0.98 (shared) |
| 50 | 0% / 0% | 52–54% / 16–17% / 16–22% / 1–3% | 0.54 / 0.01 and 0.46 / 0 | 3% / 0% | 0.02 / 0.01 | 1.4 / 1.3 | 1.43 / 1.38 | 0.25 / 0.14 / 0.28 / 0.18 / 0.85–0.89 |
| 100 | 0% / 1.5% | 52–55% / 13–18% / 16–22% / 2–3% | 0.55 / 0 and 0.51 / 0 | 0% / 0% | 0 / 0.01 | 1.1 / 1.05 | 0.98 / 1.03 | 0.20 / 0.10 / 0.25 / 0.23 / 0.92–0.93 |

- Our team touched the ball in 63–69% of games (run 5: 100%), and the ball was loose 74–86% of the time after the first touch (run 5: 28%).
- All struck kicks were passes: 0.5 per game, and no shots were struck.
- Passer speed at the press: struck passes 2.9 m/s (about 100 per evaluation); missed passes 2.4–3.8 m/s (2 per evaluation).
- Training: entropy where a kick is allowed fell from 2.03 to ~0.9. Goals stayed at 0–7% the whole run. The learning-rate decay reached 0 at update 100 (KL 0).

**Conclusions**
- **Re-opening the ball head to uniform broke the policy's play off the ball.** With "none" at 1/8, a player presses a kick on most steps the ball is in reach. That includes a loose ball whose path comes within 2 m, and the wind-up then holds him on the kick direction instead of letting him run onto it. Result: 1.1–1.4 such presses per game, a third of games with no touch at all, and run 5's dribble-and-shoot gone.
- **The per-kick power did what it was meant to:** passes stayed at 0.20–0.25 and shots at run 5's ~0.9.
- **Passes still didn't complete: 0.5 kicked per game, ~0 completed.** Unlike Test 1a, the aim comes from the move head and the receiver isn't always ~9.6 m away. At a fixed ~9.4 m length, a pass to the far player (~17 m) stops halfway. This is unverified: I didn't check where the passes went.
- **The phantom-pass fix mattered little in policy play:** under 0.02 missed presses per game.

**Next options**
1. Re-initialise the ball head with "none" favoured (e.g. bias so that none ≈ 0.9 and each kick ≈ 0.014) instead of uniform. Passes still get tried several times per possession, but dribbling and chasing survive.
2. Allow kicks only for the player on the ball (raw owner, or a dribble gap within ~1 m), not for incoming loose balls. This removes the presses that never reach the ball.
3. Log where struck passes go (target player, distance, length vs. power) before tuning power further.

## Fresh start, stage A: `A_1v0` (pending)

New outfield player trained from scratch (no warm start from runs 1–6), with a curriculum that starts from the simplest drill.

**Setup**
- Drill `ss_1v0_attack`: one attacker v their keeper (the builder now takes 1–5 v 0–5 in attack mode). Random start anywhere in their half: `ss_start_x ∈ [0, 0.85]`, `ss_start_y ∈ [−0.3, 0.3]` (new option), attacker ~1 m behind the ball. No scripted first touch.
- Reward (stage A): `goal + approach`. `approach` is potential-based: Φ = p (ball's closeness to their goal, whoever has it), paid as 0.99 Φ′ − Φ. Φ′ stays the ball's real position on the last step, so no ending is free (lesson from runs 4 and 6), and a loop nets only the discount.
- `power_per_kick` on from the start, so later stages warm-start without reshaping the model.
- PPO as `3v2_attack`; 500 updates (0.8M env steps, ~11 min at ~1,260 steps/s on the Mac). The shaping fade (50M steps) has barely started by the end.

**Results:** pending.

## Curriculum stages D1a–D4a: drills, reward keys, scene mixes, HPC scripts (pending)

Everything needed to train the curriculum is in place (commits B2, B1, B3, B4). No training run yet: the numbers below are 2-update smoke runs on the Mac and only show that each stage runs end to end.

**Scenes**
- Defend drills `ss_{n}v{m}_defend`: one of their attacks per episode. The ball starts in our half with their first attacker on it, our defenders between the ball and our goal. Ends on a goal, the ball out of play, a foul, us winning the ball, or after 300 steps.
- Stage 2 scenes: `academy_pass_and_shoot_with_keeper`, `academy_run_pass_and_shoot_with_keeper`, `ss_2v1_attack`.

**Stages** (one preset each; PPO as `A_1v0`, `power_per_kick` on, no shaping fade)

| Preset | Scenes | Reward (weights) | Gate, greedy evaluation |
|---|---|---|---|
| `D1a_shoot` | `ss_1v0_attack`, start x 0.6 to 0.85 | goal 1, shot_on_target 0.1, shot_wide −0.05, out_off_us −0.3, timeout −0.3 | goals ≥ 70% |
| `D1b_shoot` | `ss_1v0_attack`, start x 0.0 to 0.85 | as D1a | goals ≥ 60% |
| `D2_pass` | the three stage 2 scenes, a third each | D1a + pass_first 0.1, lose_ball −0.3, advance 0.2 | goals ≥ 60%, completed pass in ≥ 25% of pass-and-shoot attacks |
| `D3a_defend` | `ss_1v1_defend` 50%, stage 2 scenes 50% | defend: goal 1, win_ball 0.3, foul −0.3; stage 2 scenes keep the D2 reward | conceded ≤ 40%, ball won ≥ 30%, stage 2 goals within 5 points of D2 |
| `D3b_defend` | `ss_2v2_defend` 50%, stage 2 scenes 50% | as D3a + duty_pot 1 | as D3a |
| `D4a_match` | `ss_3v3_match` 70%, earlier drills 30% | goal 1, result 1, shot_on_target 0.1, shot_wide −0.05, out_off_us −0.3, pass_first 0.1, lose_ball −0.3, advance_attack 0.2, win_ball 0.3, foul −0.3, duty_pot 1 | win rate ≥ 50% over 200 matches |

Gates use 500 episodes (D4a: 200 matches). Every evaluation prints one `GATE PASS` or `GATE FAIL` line.

**Other changes**
- Scene mixes: each env worker plays one scene, assigned by mix weight. Rewards and metrics are kept per scene.
- New kick event `first_time`: the engine strikes a loose ball without ever naming the player owner, so those kicks were logged as `expired` and shots in `ss_1v0_attack` were invisible. Only the new reward keys and shot metrics read it.
- Threads: env workers run single-threaded. The learner uses `run.torch_threads` (default min(8, cores // 6)).
- HPC: `hpc/` holds the overlay setup, build and test, `train.sbatch` and a submit script for the first batch (stages 1 and 2). Not run on the HPC yet.

**Smoke runs** (2 updates of 8 envs × 200 steps, greedy evaluation of 16 episodes, 1,050–1,330 steps/s)

| Preset | Result | Gate |
|---|---|---|
| `D1a_shoot` | goals 62.5%, 1.0 struck shot per game, median shot distance 13.1 m | fail |
| `D1b_shoot` | goals 0% | fail |
| `D2_pass` | goals 0%, completed pass 0% | fail |
| `D3a_defend` | conceded 6.2%, ball won 12.5% | fail (ball won) |
| `D3b_defend` | conceded 12.5%, ball won 6.2% | fail (ball won) |
| `D4a_match` | win rate 0% (4 matches) | fail |

D1a's 62.5% is 16 episodes after two updates, starting 8 to 22 m from goal; it is not a trained result.

**First HPC batch:** `D1a_shoot` → `D1b_shoot` → `D2_pass`, seed 1, budgets 5 M, 5 M and 25 M env steps, each stage warm-started from the one before and stopped if its gate fails. Steps in `hpc/README.md`.

**Results:** pending.

## Stage B pass reward: how the game's AI passes, and `pass_done` (2026-12-07, no training)

**Question:** why did the `pass` reward (runs 3–6) never see a completed pass, and what would a pass reward look like that credits the passes our agents can actually make?

**How the game's AI passes** (`python -m outfield.scripted.ai_pass_trace 20`): `academy_pass_and_shoot_with_keeper`, the game's AI on our side, 20 episodes, each player's chosen command read with the engine's `get_last_commands`.
- Every episode, same pattern: the passer presses short pass on **step 2**, 1.5 m from a **loose** ball he never owns (a first-time pass). He runs at it 11° off the line to the receiver, so he strikes it at ~3.1 m/s **without turning** (run 6's passers turned ~75° at the same speed and lost the ball before striking it, Test 1a-bis).
- The pass command carries no direction: the engine picks the target. The ball leaves at ~18 m/s, 5–7° off the receiver, over **~24.5 m** (about power 0.68 on our short-pass distance formula; inferred, not measured).
- The receiver slows to 0–2 m/s and moves across the ball's path, letting it come to him. Then: control or trap and shoot (12 of 20), or a **first-time shot without ever owning the ball (8 of 20)**. 9 goals.
- After the pass the passer sprints forward on a run (~70–85° off the pass line). Nothing in our rewards pays for that.

**What that means for the old term:** `pass` / `pass_fail` count a pass only on a `left_foot` event, which needs the passer to have owned the ball, and settle it only when a teammate becomes the raw owner. **None of the AI's 20 passes would register as a pass at all**, and the 8 first-time finishes (5 of the 9 goals) would not count as completed either.

**New keys in `outfield/env/rewards.py`** (indicators; the preset's weight sets the size; Stage B plan: `pass_done` 0.35, `pass_bonus` 0.1):

| Key | Fires |
|---|---|
| `pass_done` | 1 per completed pass, first `PASS_DONE_PAID_MAX` = 2 of the episode. A pass starts with a struck kick of ours with a pass button (`left_foot` **or `first_time`**). It is completed when a different one of ours becomes the raw owner **or strikes the ball on himself** (any button, first time included) before anyone else has it. It fails when they have it, play stops, the episode ends or it has been loose for 4 s. The passer taking it back, or the pass itself going in, is neutral. |
| `pass_bonus` | On our goal: the episode's completed passes beyond the paid 2, at most 5. Reading of "additional passing pays +0.1 only if the episode ends in a goal"; to confirm. |

**Engine check** (`python -m outfield.scripted.stage_b_pass_check`): the AI's pass copied through our own heads and adapter (no AI on the ball), 20 seeds per row.

| Script | Pass struck | `pass_done` paid | old `pass` paid | Goals |
|---|---|---|---|---|
| Pass power for the receiver's distance (≈ 0.68), receiver shoots first time | 20/20 | **20/20** | 0/20 | 5/20 |
| Same, receiver controls it, then shoots | 20/20 | **20/20** | 0/20 | 2/20 |
| Power 0.2 (run 6's starting short-pass power, ~9.4 m), receiver controls it | 20/20 | 7/20 | 0/20 | 0/20 |

**Conclusions**
- **The old `pass` term could not have credited a first-time pass**, which is how the game's AI passes in this drill. The curriculum `pass_first` already counts first-time strikes (20/20 here too), but only the first pass of each attack. `pass_done` is its every-pass version, capped at 2.
- **Starting pass power matters:** at 0.2 only 7 of 20 arrived over ~25 m. Stage B needs `model.power_per_kick` with pass power starting near the drill's pass distance, not 9 m.
- **The first-time reception path never fired in the engine:** our scripted receiver always became the owner before striking. It is covered by a unit test only.
- **The goals and time-outs in the check say little about the reward.** They come from the crude receiver script, which never goes to a ball that stops out of reach.
- No Stage B preset yet: the −1 at episode end, what counts as losing the ball and the drill layout are still open.

## Stage B preset `B_4v4` and its first smoke test (2026-12-07)

**Preset** (`mappo/presets.py`, `stage_b_4v4`): `ss_4v4_attack` 70% + the two academy pass scenes 15% each, ball at a random spot in their half, 45 s, γ 0.995. Reward: goal 1, `pass_done` 0.35 (first 2), `pass_bonus` 0.1 (passes beyond 2, on a goal), `no_shot` −0.3 (no goal and no struck shot from inside 27.2 m), `far_goal`, `chase`. Warm start from drill 1 with per-kick power (passes start at 16 m, `model.pass_init_m`) and the ball head re-initialised with "none" at 0.9 (`run.reinit ball_head_none`). Fetch 0.5 and `chase` were added after smoke 1.

Why these sizes: with −1 for losing the ball before a shot, a pass only pays above ~74% completion (0.35p = 1 − p); with −0.3, above ~46%. At γ 0.995 (~20 s horizon) a 120 s episode's end is invisible from its start, so holding the ball would look free. A shot from anywhere cancelling the penalty would keep drill 1's long shots, hence the 27.2 m range and `far_goal`.

**Smoke 1** (`runs/B_4v4/20261207_193411_s1`, 200 updates, 320k steps, 12.3 min; no fetch, no chase):
- Passes started: 0.4–0.7 struck per game in the 4v4 drill (drill 1: 0), 0.03–0.09 completed, then 0.09 / 0 by update 200.
- The re-opened ball head kicked the loose opening ball at once (~1 first-time kick per game): we had the ball in only 21–38% of games, ~50% ended out of play, goals 0–3%. In the academy scenes nobody went back to the ball after a missed kick (greedy: 100% time-outs).
- **Bug found: goals against in an attack drill.** GRF ends an episode on a change of possession only once some team has owned the ball (`prev_ball_owned_team != -1`). Attack drills start with the ball loose, so after a first-time kick of ours (never owned) that they picked up, play went on: they attacked and scored (3–15% `goal_against`), and winning it back gave `won_ball`. **Fixed:** `OutfieldEnv` now ends an attack drill (any scene that ends on possession change and isn't a defend drill) as soon as they have the ball. Smoke 1's lost-ball and goal numbers are not comparable with later runs.
- Also added: `shaping_gamma` env option so the potential terms (`chase`, `approach`, `duty_pot`) use the run's γ (0.995 here) and stay unfarmable; evaluation reports `passes_done` / `pass_done_share` (the old `passes` only count `left_foot` passes); attack drills take `ss_duration`.

**Smoke 2** (`runs/B_4v4/20261207_195351_s1`, fetch 0.5, `chase`, the fix; 200 updates, 320k steps, 11.7 min). 4v4 drill, 34 episodes per evaluation:

| Update | Goals (greedy) | Had the ball | Passes struck / completed per game (greedy) | Games with a completed pass (greedy / sampled) | Ball-head entropy where a kick is allowed |
|---|---|---|---|---|---|
| 50 | 12% | 97% | 0 / 0 | 0% / 0% | 0.83 |
| 100 | 9% | 94% | 0 / 0 | 0% / 3% | 0.64 |
| 150 | 3% | 79% | 0.53 / 0.24 | 24% / 12% | 0.31 |
| 200 | 12% | 94% | 0.65 / 0.29 | **29% / 26%** | 0.16 |

- The fix worked: no `goal_against` or `won_ball` endings; we had the ball in 79–97% of games (smoke 1: 21–38%).
- **Completed passes appeared and grew** in the 4v4 drill (29% of greedy games by update 200), while the ball head's entropy fell from 0.8 to 0.16: it is settling on a choice that now includes passing. Whether that holds needs a longer run.
- Goals 3–12%; ~80% of games end with them on the ball (keeper saves and intercepted passes included; first pass intercepted in ~21–27% of games). `pass_bonus` never paid (no goal after 3+ passes).
- **Academy scenes: no passes at all**; the receiver of the opening ball shoots from the wing, median 27.6 m from the centre of their goal, just outside the 27.2 m range, so `no_shot` fires in nearly every game. With 1 worker each they got 1/8 of the experience.


## Stage B full run, the engine-seed bug, smoke 3 (2026-12-08)

**Full run** `runs/B_4v4/20261207_205510_s1` (6250 updates, 10M steps, 7 h 20 min, from drill 1): the 4v4 drill learned to pass (greedy: completed pass in 44% of games at update 500, 71% at the end; 0.97 completed per game) but goals stayed flat at 11-15% (evaluation then). Training reported 41-48% goals: **not real**, see the bug below.
- **Exploit (reward audit check 4):** two completed passes (+0.7) then losing the ball without a shot (-0.3) = +0.4, more than shooting at a ~13% goal rate. It shot 0.31 times per game; `no_shot` fired in 71%.

**Bug: every episode of an engine replayed the same random draws.** We always set `game_engine_random_seed`, and GRF re-applies the config's value at every reset (upstream leaves it unset, so it's random). A scene with a fixed start played the identical game whenever the actions repeated: the training worker on `academy_pass_and_shoot_with_keeper` (seed 1002) scored 20/20 with one memorised 27.6 m shot in 1.7 s, against 1/20 on a fresh engine. That worker made most of the training goal rate. Evaluation games had the same flaw. **Fixed:** `OutfieldEnv.reset()` gives episode k of an engine made with seed s the seed s + k x 1,000,003; `reset(seed=s)` still replays exactly. Same setup after the fix: 2/20. Every earlier run on `OutfieldEnv` had it (fixed-start scenes worst; `ss_*` drills vary their start). **Re-evaluated with the fix, the full run's final checkpoint scores 9% (greedy, 200 episodes), not 13%.**

**Reward changes:** `pass_done` paid only when the attack then gets a shot from within 27.2 m or scores (held until then, forfeited otherwise); `far_goal` and `no_shot` measure the shot the same way (shooter's distance, first-time shots included).

**Reward audit** (`docs/reward_audit.md`) of this shape: goal dominance pass (best without a goal 0.7 < worst in-range goal 1.0); no free exit pass; safe strategy pass (p* <= 0); pass break-even c* = 0.46-0.74 vs 85% measured completion, pass; caps pass; chase gamma = ppo.gamma pass; **discount visibility weak** (45 s: a time-out's -0.3 is worth -0.03 from the start, cheaper than losing the ball when no shot is reachable); **junk shots** (a shot counts by where the shooter stands, not where it goes: 2 passes + a harmless shot from 26 m = +0.7).

**Smoke 3** `runs/B_4v4/20261208_054903_s2` (200 updates from the full run, ball head kept, seed 2, constant lr, 10.5 min). 4v4 drill, greedy, 34 episodes per evaluation (+-5 points):

| Update | Goals | Completed pass | Shots per game (median distance) | `no_shot` | Lost ball | Time-out |
|---|---|---|---|---|---|---|
| start (full run, re-evaluated, 200 eps) | 9% | | | | | |
| 50 | 3% | 56% | 0.44 (24 m) | 65% | 88% | 0% |
| 100 | 9% | 21% | 0.65 (26 m) | 62% | 82% | 0% |
| 150 | 3% | 24% | 0.38 (25 m) | 74% | 88% | 0% |
| 200 | 3% | 56% | 0.26 (21 m) | 76% | 85% | 0% |

- The pass+lose exploit is gone: `pass_done` now pays ~0.03 per game (passes are rarely followed by a shot in range).
- Goals did not rise in 200 updates (3-9% vs 9%; within noise, no gain). 82-94% of games end with them on the ball, most before any shot in range: getting into range against four defenders is the bottleneck, not the reward for passing.
- Audit check 9 (signal share, per game): `no_shot` -0.3 x ~0.74 = -0.22 vs goals ~0.03 and `pass_done` ~0.01: the penalty carries ~80% of the signal.
- The stalling risk (check 8) did not show: time-outs 0-3%.

**Smoke 4** `runs/B_4v4/20261208_060646_s3` (350 updates from the full run, close starts `ss_start_x` [0.6, 0.85], no reinit, seed 3, constant lr, 19.2 min). Evaluated on the 4v4 drill from the same close starts, greedy, 200 episodes:

| Checkpoint | Goals | Completed passes per game | Shots per game (median) | `no_shot` | Lost ball | Out of play |
|---|---|---|---|---|---|---|
| full run (start) | 38% | 0.23 | 0.90 (18.9 m) | 12% | 39% | 23% |
| smoke 4 (end) | 36.5% | 0.00 | 0.96 (20.1 m) | 12% | 41% | 23% |

- **No gain in goals** (difference within the ~3.4-point noise) and **passing collapsed to zero**: the gate's completed pass was 0% from update 50 on. From close starts the policy shoots straight away.
- The full run's checkpoint already scores 38% from close starts (vs 9% from the whole half): the close-start curriculum needs nothing new; the hard part is getting from the half to the box.
- Audit check 9 (per game): goal 0.37, `pass_done` 0, `no_shot` -0.036: goals carry ~90% of the signal, so the shape is not being exploited. The reward still favours pass-then-shot over shot (+0.35); the policy didn't find it, likely because ball-head entropy was 0.03-0.10 and a pass from close range rarely improves the shot.
- Ran with the lid closed without pausing only because it finished before the clamshell sleep; `SleepDisabled` was still 0.

**Smoke 5** `runs/B_4v4/20261208_073607_s4` (350 updates from the full run, mid starts `ss_start_x` [0.3, 0.6], ball head re-initialised with `ball_head_none`, seed 4, constant lr, 21.2 min). 4v4 drill from the same mid starts, 200 episodes:

| Checkpoint | Goals (greedy / sampled) | Passes attempted / completed per game | Shots per game (median) | `no_shot` | Lost ball |
|---|---|---|---|---|---|
| full run (start) | 2% / 1% | 1.49 / 1.18 | 0.17 (26.8 m) | 89% | 89% |
| smoke 5 (end) | 19% / 16% | 0.00 / 0.00 | 0.72 (24.7 m) | 49% | 73% |

- **Goals rose from 2% to 19%** (well outside the ~3-point noise): the policy now dribbles into range and shoots.
- **Passing disappeared again.** The `ball_head_none` re-initialisation erased the checkpoint's pass choice (each kick ~1.4% where allowed); ball-head entropy rose to 0.23-0.33 but no pass was rediscovered in 350 updates. Dribble-and-shoot was the nearer route to the reward.
- Audit check 9 (per game, greedy): goal 0.19, `no_shot` -0.3 x 0.49 = -0.15, `pass_done` 0: goals ~57% of the signal. Median shot 24.7 m, close to the 27.2 m line that cancels `no_shot` (junk-shot weak point), but 26% of shots score, so not junk only.
- The in-training gate (all scenes, 48 episodes) read 0-12.5%, below the separate 4v4 evaluation.

**Smoke 6** `runs/B_4v4/20261208_083418_s5` (300 updates from the full run, mid starts [0.3, 0.6], ball head kept, seed 5, constant lr, 17.5 min). 4v4 drill, mid starts, 200 episodes:

| Checkpoint | Goals (greedy / sampled) | Passes attempted / completed per game | Shots per game (median) | `no_shot` | Lost ball |
|---|---|---|---|---|---|
| full run (start) | 2% / 1% | 1.49 / 1.18 | 0.17 (26.8 m) | 89% | 89% |
| smoke 6 (end) | 0.5% / 0% | 0.90 / 0.42 | 0.37 (26.9 m) | 79% | 89% |

- **Worse than smoke 5 on every count.** Passing survived but degraded (completion 79% -> 47%), and goals stayed at ~0.
- Shots doubled but sit at a median of 26.9 m, just inside the 27.2 m line that cancels `no_shot` and releases `pass_done`: 74 shots, 1 goal. This is the junk-shot weak point showing.
- Audit check 9 (per game, greedy): `no_shot` -0.3 x 0.79 = -0.24, `pass_done` 0.35 x 0.09 = +0.03, goal 0.005: **fail**, goals carry ~2% of the signal; the policy is learning to escape `no_shot`, not to score.

**Reward changes (env config, off by default):** `no_shot_range_m` (only a shot struck from within that distance, or one on target from within the shooting range, cancels `no_shot` and releases `pass_done`); `on_target_box_m` (`on_target` pays in full from within that distance, linearly less out to the range, 0 beyond; first-time shots tracked). Audited before use: with `on_target` +0.1 in the box, goal dominance margin 0.2, soft-shot-at-the-keeper break-even p* = 0.09; +0.3 would fail goal dominance.

**Smoke 7** `runs/B_4v4/20261208_102736_s6` (300 updates from smoke 5's checkpoint, mid starts, `no_shot_range_m` 20, ball head kept, seed 6, 16.5 min): 14% goals (greedy, 200 eps, mid starts), no passes, 0.67 shots per game at a median 29.8 m (37% on target), `no_shot` 82%. It kept smoke 5's long shooting. Chained off a smoke test, so not compared with the full run.

**Smoke 8** `runs/B_4v4/20261208_104408_s7` (300 updates from the full run, mid starts, `no_shot_range_m` 20, `on_target_box_m` 16.5 with `on_target` weight 1, ball head kept, seed 7, 17.6 min). 4v4 drill, mid starts, greedy, 200 episodes:

| Checkpoint | Goals | Passes attempted / completed per game | Shots per game (median) | `no_shot` | Lost ball |
|---|---|---|---|---|---|
| full run (start) | 2% | 1.49 / 1.18 | 0.17 (26.8 m) | 89% | 89% |
| smoke 8 (end) | 0% | 1.01 / 0.38 | 0.04 (31.0 m) | 100% | 92% |

- **It stopped shooting.** From mid starts the full run's policy almost never reaches 20 m, so every ending it can reach is worth the same -0.3: the reward is flat and there is nothing to learn from but the chase shaping.
- Audit check 9: `no_shot` -0.3 x 1.00 per game, every other term ~0: **fail** (no signal toward goals). The tighter rule closed the junk-shot exit but also removed the only reachable gradient; smoke 5 worked because 27.2 m was reachable.

**Progressive midfielding, PM1** `runs/B_4v4/20261208_111226_s8` (300 updates from the full run; start bands `ss_start_x` [[0.6, 0.85, 0.7], [0.3, 0.6, 0.3]] (new: weighted bands); smoke 8's reward; ball head kept; seed 8; 17.3 min). 4v4 drill, greedy, 200 episodes per row:

| Starts | Full run goals | PM1 goals | Completed passes per game (full run -> PM1) | Shots per game (median) full run -> PM1 | Lost ball |
|---|---|---|---|---|---|
| near box [0.6, 0.85] | 38% | 27% | 0.23 -> 0.02 | 0.90 (18.9 m) -> 0.77 (19.1 m) | 39% -> 53% |
| midfield [0.3, 0.6] | 2% | 2% | 1.18 -> 0.10 | 0.17 (26.8 m) -> 0.43 (32.0 m) | 89% -> 80% |
| 70/30 mix | 28% | 20% | 0.50 -> 0.06 | 0.71 -> 0.72 | 49% -> 62% |

- **Goals fell near the box (38% -> 27%, beyond the ~4.5-point noise of the difference) and stayed at 2% from midfield.** The rule (PM1 >= full run + 5 points on the mix) failed, so PM2 (50/50) did not run.
- Passing collapsed: completion near the box 92% -> 10%, from midfield 79% -> 20%.
- **The kick choice became noisy:** ball-head entropy where kicks are allowed rose from 0.07 to 0.54 after update 150 (in evaluation 0.14 -> 0.71); power entropy rose too (-0.69 -> -0.41). Smoke 4 (close only) and smoke 8 (mid only) stayed at ~0.1. Cause not established.
- From midfield it shoots more but from further out (median 32 m; 27% on target): those shots earn nothing under the 20 m rule.

**PM1b** `runs/B_4v4/20261208_115226_s8`: PM1 with the old 27.2 m `no_shot` rule (`no_shot_range_m` unset), everything else the same (seed 8, 17.9 min). Greedy, 200 episodes:

| Starts | Full run | PM1 (20 m rule) | PM1b (27.2 m rule) |
|---|---|---|---|
| near box | 38% | 27% | 37% |
| midfield | 2% | 2% | 2.5% |
| 70/30 | 28% | 20% | 25% |

- The 27.2 m rule kept goals level (all within noise); the 20 m rule caused PM1's drop. Ball-head entropy stayed at ~0.1 (PM1: 0.54), so the noisy kick choice came with the 20 m rule too.
- No gain anywhere, midfield included: from midfield 0.49 shots per game at a median 27.4 m (just inside the line; 12% on target), `no_shot` 76%, completed passes 1.18 -> 0.34. Near the box it no longer passes (0.01 attempted) and shoots at once (0.98 shots, median 19.8 m).
- Audit check 9 (70/30, per game): goal 0.25, `no_shot` -0.08, `on_target` ~+0.03: goals ~70% of the signal, pass.

## Midfielder_Policy: a middle-third drill paid for reaching the final third (2026-12-08)

The B_4v4 overnight run (`runs/B_4v4/20261207_205510_s1`) is now **Midfielder_Policy**, copied to `checkpoints/Midfielder_Policy/`. Six smoke tests couldn't get it from midfield into shooting range, so it trains on a new drill and reward (preset `Midfielder_Policy`):
- **Drill `ss_4v4_midfield`** (new small-sided mode): 4 v 4 plus keepers, one of ours on the ball anywhere in the middle third (x -1/3 to 1/3), 45 s. No end on a lost ball or the ball going out (play restarts). Ends when one of ours is on the ball in their final third (x >= 1/3: dribble, received pass, or a kick we reach first, first-time strikes included), one of theirs is on it in ours (x <= -1/3), a goal, or the time-out.
- **Rewards:** `final_third` +1 (counts as a goal: releases `pass_done`, pays `pass_bonus`, no `no_shot`); `their_third` -1; `possession` +-0.001 per open-play step ours / theirs; `chase`, `goal`, `pass_done` 0.35, `pass_bonus` 0.1, `no_shot` -0.3, `far_goal` unchanged.

**Reward audit** (before the smoke test):

| Check | Result |
|---|---|
| 2. Goal dominance | Best without a reach +0.15 (hold the ball to the time-out) vs >= +1 for a reach (0.55 in theory, if they held it 44 s). Pass |
| 3. No free exit | Out of play restarts, a lost ball plays on, the time-out costs -0.3. Pass |
| 4. Safe strategy | Holding to the time-out +0.15; p* 0.21-0.54 depending on what a lost ball costs. Main risk: stalling with the ball; watch the time-out share (halve possession if > 10%) |
| 5. Pass break-even | c* ~0.6 vs 79% completion from midfield. Pass, with a caveat |
| 6. Caps | Without a reach at most +0.45 (possession). Pass |
| 7. Potential | chase gamma 0.995 = ppo.gamma; ending with the ball loose pays +0.005 per metre to it (minor). Pass |
| 8. Discount visibility | 0.995^450 = 0.10: the time-out's -0.3 is -0.03 from the start. Weak, see 4 |

**Baseline** (greedy, 200 episodes; random policy 30 episodes):

| Policy | Final third (ours) | Their third | Goals against | Time-out | Net possession per game | Completed passes per game |
|---|---|---|---|---|---|---|
| random | 3% | 90% | 0% | 7% | -4.8 s | 0 |
| Midfielder_Policy (start) | 6% | 85% | 6.5% | 2.5% | -1.2 s | 1.06 |

- Check 9 on the baseline (weighted, per game): `their_third` -0.85, `no_shot` -0.28, `final_third` +0.06, the rest within +-0.05. The signal is the defeat, not the reach: they get into our third in 85% of games. The policy was only ever trained to attack.
- Stalling is not a problem yet: 2.5% time-outs.

**Smoke 1** `runs/Midfielder_Policy/20261208_133439_s1` (300 updates from `checkpoints/Midfielder_Policy`, seed 1, constant lr, 18.3 min). Greedy, 200 games:

| Policy | Final third (ours) | Their third | Time-out | Net possession per game | Passes per game |
|---|---|---|---|---|---|
| start | 6% | 85% | 2.5% | -1.2 s | 1.44 attempted |
| smoke 1 | 90% | 9.5% | 0.5% | +3.5 s | 0 |

- **It dribbles:** reaches the final third in 4.4 s on average, ours on the ball 88% of the time; the ball head collapsed to "none" (entropy 0.00 from update 100): no passes, no shots. Even across start depth (79-100% from every band of the middle third).
- **Stalling: no.** Training time-outs peaked at 21% (updates 126-175) with net possession about even, then fell to ~1%. The two greedy time-outs had them on the ball 59% of the time.
- Audit check 9 (weighted, per game): `final_third` +0.90, `their_third` -0.10, `no_shot` -0.03, `possession` +0.035: the reach carries the signal. Pass.
- **Rival difficulty barely matters:** the same checkpoint (100 greedy games each) reaches the final third in 92% at `ss_difficulty` 0.05, 84% at 0.5, 84% at 0.95 (difference within noise). Matches the earlier note that the setting has little visible effect.

Smoke 1 is saved as **`checkpoints/Aggressive_MF`** (it attacks by dribbling only).

**Midfielder_Pass** (preset): Midfielder_Policy with `final_third_needs_pass` (a reach pays and ends the game only after a completed pass in the same attack; a solo dribble in plays on) and `ss_their_ball` 0.5 (half the games start with one of theirs on the ball, the layout mirrored). The scripted first touch no longer walks one of ours at their carrier once they've had the ball. Baselines, greedy 200 games: Midfielder_Policy reach 2%, their third 91%, 0.65 completed passes per game; Aggressive_MF reach 0%, their third 93% (its solo dribble no longer ends the game; it loses the ball and they counter).

**Midfielder_Pass smoke 1** `runs/Midfielder_Pass/20261208_140942_s2` (from `checkpoints/Midfielder_Policy`, seed 2): **stopped at update 219 of 300; it won't work.** In training games our reach stayed at 0-0.5% in every 25-update window, theirs at 82-95%; net possession fell from -3.5 s to -7 s per game; ball-head entropy 0.02-0.07 (no exploration of passes). Time-outs 5-17% were them holding the ball, not us stalling. Cause: the reward is too sparse; a pass followed by a reach happens in ~2% of the start policy's games, so the +1 is almost never seen. Next: the same rule with starts near the final-third line (below).

**Midfielder_Pass near-line smoke** `runs/Midfielder_Pass/20261208_142909_s3` (the same rule; 70% of our kick-offs at x 0.15-0.33, 36-46 m from their goal, 30% the middle third; their kick-offs in the middle third via the new `ss_their_start_x`; seed 3): **stopped at update 64.** Reach 2.0% then 0.0%, theirs 92-94%, paid passes 0.04 then 0 per game, ball-head entropy 0.01-0.02. Starting near the line didn't help: the policy isn't pressing pass at all, so the bottleneck is exploring kicks, not distance. Next: a ball-head entropy bonus (`ppo.entropy_ball`).

**Midfielder_Pass near-line + ball-head entropy bonus** `runs/Midfielder_Pass/20261208_143329_s4` (as the near-line smoke, plus `ppo.entropy_ball` 0.05 constant, the post-fix scaling; seed 4): **stopped at about update 110.** Ball-head entropy rose 0.03 -> 0.10 -> 0.21 and levelled off, but paid passes and our reach stayed at 0 from update 50; theirs 83-92%; net possession fell to -8 s per game. Greedy evaluation at update 50: we touched the ball in only 35% of games, 0 passes attempted: the extra kick variety went into kicking the loose opening ball away first time. Conclusion so far: without the bonus the kick choice stays on "none"; with it, the variety goes into giving the ball away, not into passes. Candidate next step: `ss_support` (an open teammate close to the carrier) so a completed pass is easy to find.

**Midfielder_Pass near-line + `ss_support`** `runs/Midfielder_Pass/20261208_144321_s5` (near-line starts, their kick-offs in the middle third, an open wide teammate ~9.5 m from the ball in our kick-offs, `ss_support` [0.03, 0.11]; no entropy bonus; seed 5): **stopped at update 166.** The best start of the Midfielder_Pass runs: reach 6.0% / 4.0% / 7.5% / 6.0% and paid passes 0.05-0.09 per game over updates 1-100. Then it declined like the others: reach 1.4% and 0.9%, paid passes 0.01, net possession -6 to -7 s, theirs 86-93%. Likely cause: their reach into our third (-1.3) ends 86-93% of games and dominates what is learned. Next: the same test at gamma 0.99.

**Same at gamma 0.99** `runs/Midfielder_Pass/20261208_145427_s5` (identical, `ppo.gamma` = `shaping_gamma` = 0.99): **stopped at update ~130.** Reach 4.6 / 3.8 / 4.9 / 5.9% and paid passes 0.04-0.06 over updates 1-100, then 0% and 0 in updates 101-125, net possession -7.4 s, theirs 92%; ball-head entropy jumped 0.05 -> 0.12 at the collapse. The same course and the same collapse point as gamma 0.995 (same seed): gamma isn't the cause. Next: their kick-offs off.

**Their kick-offs off** `runs/Midfielder_Pass/20261208_150521_s5` (as the gamma 0.99 run, plus `ss_their_ball` 0: every game starts on our ball; seed 5; 23.7 min). **The first Midfielder_Pass run where passing built up instead of collapsing.** Training reach 7% -> 12-20% -> 24.5% in the last 25 updates, paid passes 0.08 -> 0.26 per game, theirs 85% -> 68-73%; no collapse at updates 101-125. Greedy, 200 games, their kick-offs off:

| Checkpoint, starts | Final third (ours) | Their third | Time-out | Completed passes per game | Net possession |
|---|---|---|---|---|---|
| Midfielder_Policy, near-line | 14% | 85% | 0% | 0.94 | -3.7 s |
| smoke, near-line | 26% | 66% | 7.5% | 0.72 | -5.2 s |
| smoke, middle third only | 9.5% | 86% | 4% | 0.65 | -4.6 s |

- **What it learned: the first pass to the open teammate across the line.** Reaching games last 2.1 s on average with the ball in flight 80% of the time. By start: 49% from x 0.25-0.34 (36-41 m from their goal), 19% from 0.11-0.25, **0% from anywhere further back**.
- **Stalling: no.** The 6 time-out games (3%) had the ball loose or play stopped 89% of the time; ours 2%.
- Audit check 9 (near-line, weighted, per game): `their_third` -0.66, `no_shot` -0.22, `final_third` +0.26, `pass_done` +0.10, possession -0.05: still dominated by their reach into our third.
- Saved as **`checkpoints/midfield_in_training`**.
- Conclusion: their kick-offs were what drowned the passing signal (the same setup with them on collapsed at update ~110, twice). Next: move the starts back step by step (progressive midfielding) so the pass has to come from further out.

## Possible improvements

*(Item 2, rewarding passing, was tried in run 3 and run 4; neither produced passing. The `pass` term could not have credited a first-time pass: see "Stage B pass reward" above.)*

1. **Continue from run 2 with a fresh learning-rate schedule** (`--set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt`). This is the cheapest way to tell whether the ~20% plateau is real or caused by the learning-rate decay. A constant or slower-decaying learning rate would avoid the dead last stretch.
2. **Reward passing.** Put `progression` back in, which pays ball progress only after a completed pass and was fixed against punting. Alternatively, add a small bonus for a completed pass. Currently nothing rewards the third attacker for drawing a defender, which fits the ~70% lost-ball rate.
3. **Watch greedy episodes from run 2 before changing rewards.** Check whether the ball is lost to tackles while dribbling, to intercepted passes, or to loose balls the defenders reach first. The fix depends on which.
4. **Speed choice.** Look at which speed the policy has settled on. If it is always sprint or always walk, raise the entropy bonus for that head alone or check its mask. A fixed sprint would make dribbles easy to tackle.
5. **Turn the scripted first touch off gradually** (0.5 → 0.25 → 0) now that the policy reaches the ball on its own. This also makes evaluations unassisted.
6. **Check that `ss_difficulty` actually reaches the game engine.** Difficulty 0.05 / 0.5 / 0.95 made no measurable difference to how the opponents go for the ball. If the setting isn't applied, the opponent strength we report is wrong, and making the drill harder later won't work.
7. **Curriculum after the 3v2 plateau.** Move to `ss_3v3_attack`, then match-like scenes, warm-starting each time. Keep `attack_fail` off or very small to avoid the stalling trap.
8. **Evaluation.** Run evaluations with 500+ episodes, or several seeds, when comparing runs. At 200 episodes the ±3-point noise is as large as many of the changes we're trying to measure.
