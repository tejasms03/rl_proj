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

## Possible improvements

*(Item 2, rewarding passing, was tried in run 3 and run 4; neither produced passing.)*

1. **Continue from run 2 with a fresh learning-rate schedule** (`--set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt`). This is the cheapest way to tell whether the ~20% plateau is real or caused by the learning-rate decay. A constant or slower-decaying learning rate would avoid the dead last stretch.
2. **Reward passing.** Put `progression` back in, which pays ball progress only after a completed pass and was fixed against punting. Alternatively, add a small bonus for a completed pass. Currently nothing rewards the third attacker for drawing a defender, which fits the ~70% lost-ball rate.
3. **Watch greedy episodes from run 2 before changing rewards.** Check whether the ball is lost to tackles while dribbling, to intercepted passes, or to loose balls the defenders reach first. The fix depends on which.
4. **Speed choice.** Look at which speed the policy has settled on. If it is always sprint or always walk, raise the entropy bonus for that head alone or check its mask. A fixed sprint would make dribbles easy to tackle.
5. **Turn the scripted first touch off gradually** (0.5 → 0.25 → 0) now that the policy reaches the ball on its own. This also makes evaluations unassisted.
6. **Check that `ss_difficulty` actually reaches the game engine.** Difficulty 0.05 / 0.5 / 0.95 made no measurable difference to how the opponents go for the ball. If the setting isn't applied, the opponent strength we report is wrong, and making the drill harder later won't work.
7. **Curriculum after the 3v2 plateau.** Move to `ss_3v3_attack`, then match-like scenes, warm-starting each time. Keep `attack_fail` off or very small to avoid the stalling trap.
8. **Evaluation.** Run evaluations with 500+ episodes, or several seeds, when comparing runs. At 200 episodes the ±3-point noise is as large as many of the changes we're trying to measure.
