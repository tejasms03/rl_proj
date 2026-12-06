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

## Run 4: DAgger with the game's AI as teacher, 11 v 11: `runs/dagger/11v11_20261205_s0`

Branch `DAgger`, 2026-12-05. Imitation, not PPO: the student plays and each outfield player is
handed to the game's built-in AI in short bursts (`OutfieldEnv.step(teacher=...)`). The AI's
command on those steps (`get_last_commands`) is the label for the state the student led it
into. Code: `mappo/dagger.py`, `mappo/dagger_eval.py`, `mappo/imitate_labels.py`.

Command:
```bash
python -m mappo.dagger --init runs/3v2_attack/20261201_215850_s1/checkpoint.pt --scene 11v11 \
    --betas 1.0 0.5 0.3 0.2 0.2 0.2 --matches 8 --eval-matches 8 --final-matches 32 --envs 8 \
    --out runs/dagger/11v11_20261205_s0
```

**Why 11 v 11: the teacher gate failed in the 3v2 drill.** Same 200 seeds, first-touch fetch off
(`runs/dagger/gate_20261205`): run 2 greedy scored in 21.5% ± 2.9 of attacks, the AI in
3.0% ± 1.2. The AI plays the drill like a full match: it keeps the ball until the 30 s run out
(69% time-outs), so copying it there would cost goals. In 11 v 11 at equal strength the gate
passes (`runs/dagger/gate11_20261205`, 32 matches):

| 11_vs_11_stochastic, both teams 0.95 | Goal difference per match |
|---|---|
| Run 2 actor, greedy | −3.56 ± 0.49 (0 goals scored in 32 matches) |
| Run 2 actor, sampled | −5.16 ± 0.39 |
| Game AI as our team | +0.03 ± 0.21 (brief's reference: +0.00 ± 0.22) |

**Hyperparameters that affect learning**

| Group | Setting | Value |
|---|---|---|
| Start | Weights | run 2 checkpoint: actor trained here; critic and value norm copied unchanged |
| | Model | as run 2 (own 128, set 64, trunk 256, meanmax pooling, `stack_frames` 1) |
| Scene | Scenario | `11_vs_11_stochastic`, left and right difficulty 0.95 (also scales player stats) |
| | Ball | `ai_on_ball=False`: our players carry it themselves |
| | Instructions | none (sampler off, columns 0–84 zero) |
| | Keeper | built-in AI |
| | Set pieces | `game_mode != 0`: all our outfield players handed to the AI, never labelled. Without this the run 2 actor froze a match on a free kick for 2,930 of 3,000 steps |
| | Engine seed per game | `reseed=True` (new seed every reset; `env.reseed=False` restores the old behaviour) |
| Mixing | Teacher share β per iteration | 1.0, 0.5, 0.3, 0.2, 0.2, 0.2 (β = 1: the AI plays all match, plain behaviour cloning) |
| | Burst request | probability β / (8 · (1 − β)) per student step, per player |
| | Off-ball burst | 8 steps from the first real hand-off |
| | On-ball burst | until the AI chooses a kick or he loses the ball, at most 40 steps |
| | Hand-off wait | a request with no hand-off in 20 steps is dropped (held buttons are released first, one per step) |
| | Student while collecting | sampled actions |
| | Matches per iteration | 8 (collection seeds 1000–1047) |
| Labels | Row kept only if | requested, handed, engine `external` = 0, and this burst already had a fresh AI choice |
| | Move | idle below velocity 1.0; else the command's direction (no flip) |
| | Speed | sprint ≥ 6.5, close control 2.5–4.25, else walk; not trained where the command has no movement |
| | Ball / defend | a kick (short, long, high pass, shot) or slide only on the step of a new choice; ball head unused for 10 steps after a kick; unused on headers, traps, deflections etc. |
| | Never labelled | curl shot, chip, through ball, pressure, team pressure, keeper rush, kick power |
| | Labels outside the student's masks | dropped (ball 76 in total, others 0) |
| | Input rebuild | sprint / dribble input bits on labelled rows set from the teacher's previous speed label (a hand-off releases them, so they read 0 otherwise) |
| Training | Loss | sum over move, speed, ball, defend of masked cross-entropy, **no class weights** |
| | Optimiser | Adam, lr 3e-4, eps 1e-5, batch 1024, gradient clip 10, kept across iterations |
| | Epochs | 4 per iteration over all rows gathered so far (DAgger aggregation) |
| | Row cap | 1.5 M (not reached: 534 k rows at the end) |
| | Held out | one match in eight, by match |
| | Chosen iteration | lowest label loss on the final held-out set (iteration 5) |
| Evaluation | Per iteration | 8 matches, seeds 920000–920007, greedy, set pieces to the AI |
| | Final | 32 matches, seeds 930000–930031, original and chosen actor on the same seeds |

**Results**

| Iteration | β | Rows (new) | Kick labels | Held-out move top-1 (±1 sector) | Speed top-1 | Eval goal difference (8 matches) |
|---|---|---|---|---|---|---|
| before | — | — | — | — | — | −5.12 ± 1.19 |
| 0 | 1.0 | 235,607 | 405 | 41% (69%) | 86% | −5.12 ± 0.95 |
| 1 | 0.5 | 109,526 | 75 | 46% (72%) | 88% | −2.62 ± 0.91 |
| 2 | 0.3 | 63,654 | 35 | 48% (73%) | 89% | −2.88 ± 0.79 |
| 3 | 0.2 | 42,407 | 19 | 48% (73%) | 89% | −3.25 ± 0.65 |
| 4 | 0.2 | 41,877 | 20 | 49% (73%) | 90% | −4.12 ± 0.72 |
| 5 | 0.2 | 41,165 | 9 | 48% (73%) | 90% | −2.62 ± 0.60 |

Final, 32 matches on the same seeds: chosen actor −4.03 ± 0.35, original −3.19 ± 0.36, paired
difference **−0.84 ± 0.54**. Neither scored a goal.

**Conclusions**
- **DAgger as run here does not help.** The paired final difference is negative and within noise.
  The per-iteration evaluations swing by ±1.5 goals on 8 matches, so they can't rank iterations.
- **The copy never kicks.** Kicks are about 0.2% of labelled rows. With an unweighted loss the
  ball head learned "none" everywhere: held-out pass recall 0, no pass or shot requested in any
  evaluation match (the original actor at least shot 280 times in the final 32). This is the
  first thing to fix: weight kick classes on rows where a kick is allowed (the brief allows it),
  or train the ball head only on those rows.
- **Movement is copied only partly.** Move top-1 48% (73% within one sector), below the
  brief's proposed 60% / 85%, and flat after iteration 2. Possibly the action-space ceiling
  (brief trap 3.14), possibly too little data for 10 different roles.
- **The hand-off works as designed.** `external` matched the hand-off on every step; requests
  reached the AI in about 1 step; on-ball bursts ended in a kick 33–43% of the time.
- **Inputs:** after the rebuild, sprint / dribble means still differ between labelled and
  student rows (largest gap 0.43 → 0.19 over the iterations). The gap closes as the student
  copies the teacher's sprinting.
- **The critic was not trained.** A PPO fine-tune from this checkpoint would start with a critic
  that doesn't match the actor (brief trap 3.11).

**Checkpoint:** `runs/dagger/11v11_20261205_s0/checkpoint.pt` (iteration 5). It is not better than
run 2 in 11 v 11, so don't use it as a base yet.

---

## Runs 5–7: DAgger with weighted kicks, a strict kick mask and a kick threshold (11 v 11)

Branch `DAgger`, 2026-12-05/06. Same set-up as run 4 except the rows below. Labelled data is now
saved per iteration (`<run>/data/iter<i>.npz`, with `meta.json`), and `--retrain <data>` replays
training without playing.

**Hyperparameters that changed from run 4**

| Setting | Run 5 `11v11_kw100_s0` | Run 6 `11v11_strict_kw100_s0` | Run 7 `11v11_thr_s0` |
|---|---|---|---|
| Ball-head loss | kick labels ×100 on rows where a kick is allowed (weighted mean) | same | same |
| Kick mask | any ball within 2 m (as before) | **strict**: only one's own or a loose ball (`strict_kick_mask=True`, now the env default) | strict |
| Kick decision | argmax | argmax | **shift of the "none" logit chosen for the best kick F1 on calibration matches** (folded into the weights) |
| Matches | 8 per iteration | 8 per iteration | **40 at β = 1**, then 8 per iteration |
| Epochs per iteration | 4 | 4 | **10** |
| Split by match id % 8 | 7 held out | 7 held out | **6 calibration** (shift, iteration choice), **7 test** |
| Iteration choice | weighted held-out loss | same | weighted calibration loss |

**Results** (held-out / test labels on rows where a kick is allowed; play: final 32 matches on
seeds 930000–930031, paired with the original run 2 actor)

| | Run 4 | Run 5 | Run 6 | Run 7 |
|---|---|---|---|---|
| Pass precision / recall | — / 0 | 5% / 65% | 5% / 70% | 9% / 37% |
| Pass within ±3 steps P / R | — | — | — | 30% / 48% |
| Predicted / labelled kick rate | 0 / 2.4% | 29% / 2.4% | 33% / 2.4% | 12% / 3.0% |
| Move top-1 (±1 sector) | 48% (73%) | — | 47% (73%) | 51% (75%) |
| Pass requests / strikes / completed | 0 / 0 / 0 | 1,075 / 70 / 9 | 652 / 84 / 13 | 261 / 71 / 8 |
| Shot requests | 0 | — | 2 | 0 |
| Goals for / against | 0 / 129 | 0 / — | 1 / 129 | 0 / 122 |
| Paired goal difference vs original | −0.84 ± 0.54 | −0.75 ± 0.63 | −0.25 ± 0.57 | −0.06 ± 0.42 |

Run 7 chose iteration 2 (shift −1.75); calibration loss was best there and rose afterwards (10
epochs per iteration over the whole aggregate: the β = 1 rows are seen ~60 times). DAgger
iterations after the first added 1–48 kick labels each.

**Kick diagnostics (Step 5c, on 8 β = 1 matches, run-5 actor)**

| Test | Result | Reading |
|---|---|---|
| Timing | exact-step pass precision 5% (random at the same count 2.5%); the model's top-55 rows hit a real kick within ±3 steps 58% of the time | ranks kick moments; weight 100 + argmax over-fires |
| Ranking / data | held-out ROC-AUC 0.77, PR-AUC 0.11 (base 0.025); ROC 0.50 / 0.60 / 0.67 at 2 / 4 / 7 training matches | more data helps; no over-fitting |
| Scope | ball loss on has-ball rows only: no gain | dropped |
| Inputs | teammates and opponents zeroed: ROC 0.69 → 0.69 | the kick decision barely uses them |
| Direction | move top-1 on kick rows 36% | kicks often go the wrong way |
| Wind-up | 4 matches: 146 of 153 pass presses without the ball, none struck; all 7 with the ball struck | led to the strict kick mask (presses 153 → 70, strikes 7 → 15) |

Weight sweep on 40 β = 1 matches (16 epochs, test): kick weight 1 / 10 / 100 → F1 0.137 / 0.140 /
0.163, PR-AUC 0.08 / 0.08 / 0.11, pass P / R 9% / 33%, 9% / 32%, 11% / 24%. Accuracy levels off
by ~epoch 10.

**Defence report** (`python -m mappo.defence_report`, `runs/dagger/defence_20261205`, 16 matches
each on seeds 950000–950015, open play while they have the ball)

| | Game AI | Run 2 actor | Run 6 copy |
|---|---|---|---|
| Goals against per match | 0.56 | 4.00 | 3.12 |
| Share of open play defending | 26% | 45% | 54% |
| Our nearest player to their carrier | 2.7 m | 18.1 m | 8.4 m |
| Someone within 5 m | 87% | 12% | 20% |
| Our players goal-side of the ball | 3.7 | 1.8 | 2.7 |
| Lane carrier → goal blocked | 71% | 23% | 44% |
| Back-line height / team length | 38 m / 30 m | 46 m / 47 m | 34 m / 31 m |
| After a loss, players ahead of the ball running back | 61% | 1% | 46% |
| Their possessions we win back | 83% | 4% | 9% |

The copy learned the AI's shape but not its ball-winning. Smoke tests (8 matches each, our player(s)
nearest their carrier changed):

| | Copy | Pressure button | Pressure, no direction | Sprint at the carrier | AI on nearest 1 | AI on nearest 2 |
|---|---|---|---|---|---|---|
| Someone within 5 m | 19–23% | 30% | 21% | 59% | 43% | 57% |
| Possessions won back | 7–9% | 9% | 14% | 29% | 21% | 23% |
| Goals against per match | 3.1–3.8 | 2.75 | 4.75 | 4.38 | 3.88 | 3.25 |

The pressure button barely closes down; movement does; but even closing down with the AI itself
on two players doesn't lower goals against: the AI defends as a whole team, and the copy also
loses the ball fast (17.5% of their possessions end in a goal against, 1.9% for the AI).

Weighting the move / speed loss ×3 or ×10 within 15 m of their carrier (`--carrier-weight`):
near-carrier move top-1 0.50 / 0.50 / 0.49 for weight 1 / 3 / 10. No gain.

**Imitation ceiling near their carrier** (37,244 calibration and test rows, β = 1):

| Predictor of the AI's move label | Top-1 |
|---|---|
| run straight at the ball | 0.13 |
| keep moving as now (own velocity, an input) | 0.49 |
| the copy | 0.50 |
| the AI's own previous command (not an input) | 0.77 |

The AI points within 45° of the ball only 41% of the time (it takes angles, gets goal-side).
The copy has learned momentum, not the AI's decisions; its single-frame input can't show which
way the AI is about to turn.

**Conclusions**
- **The copy plays a little better but doesn't win more.** Run 7 is level with the run 2 actor
  (−0.06 ± 0.42), passes better (27% of presses strike, 8 of 71 strikes completed vs ~57% for the
  AI) and never shoots or scores.
- **The gains came from data volume, the strict mask and the threshold, not from DAgger's
  later iterations.** Those add few kick labels and over-train.
- **Three limits are structural:** the AI's pressure is invisible to the labels, kick timing is
  ambiguous at the step level, and the AI's off-ball turns aren't predictable from one frame.

**Checkpoint:** `runs/dagger/11v11_thr_s0/checkpoint.pt` (run 7, iteration 2, kick shift −1.75
in the weights): the best copy so far, level with run 2 in 11 v 11.

---

## Runs 8–9: is the copy's input the bottleneck? Offline probes on β = 1 data (2026-12-06)

No play, no PPO: fresh actors (run 2's sizes) retrained on 40 β = 1 matches (the AI plays every
outfield player), with more input, to see whether the copy can then predict the AI's move.
Same loss as run 7 (kick labels ×100), 10 epochs, epoch chosen on calibration matches (id % 8 = 6),
reported on test matches (id % 8 = 7, 147 k rows). Code: `mappo/stack_probe.py`.

"Change steps" are the 22% of rows where the AI's move label differs from its previous one: the
moments it decides something. "Repeat the previous label" scores 0 there by construction, so
this is the column that tells input from inertia.

**Run 8: frame stacks and the previous action** (`runs/dagger/stack_probe_20261206`, run 7's
`iter0.npz`). Branch `DAgger`.

| Input | Move top-1 | Near carrier (±1) | Change steps | Near carrier, change steps |
|---|---|---|---|---|
| Repeat previous label (no model) | 0.776 | 0.762 (0.863) | 0 | 0 |
| k1: one frame (run 7's input) | 0.525 | 0.499 (0.758) | 0.086 | 0.076 |
| k1p: + own previous action | 0.778 | 0.762 (0.863) | 0.001 | 0.001 |
| k4: last 4 frames | 0.567 | 0.549 (0.791) | 0.117 | 0.107 |
| k4p: 4 frames + previous action | 0.777 | 0.761 (0.863) | 0.004 | 0.003 |

- With the previous action the copy learns "repeat" (behaviour cloning's copycat problem): it
  reaches the 0.77 reference from epoch 1 and predicts almost no change. The 0.77 "ceiling" in
  the run 5–7 table is the repeat predictor itself, so it can't show whether input is missing.
- Four frames help a little (+5 points near carrier, change steps 0.086 → 0.117).
- Speed is already copied: 0.861 in every variant vs 0.859 for "repeat the previous speed"; the
  rebuilt sprint / dribble input bits carry the previous speed label.

**Run 9: the team AI's state as input** (`runs/dagger/roles_probe`, data `runs/dagger/roles_b1_s0`,
the same 40 matches replayed with roles: identical row count). Branch `dagger-roles`.

New engine getter `get_team_roles(side)` (read only; `grf_tools/roles_check.py` PASS over a full
match: positions identical with and without reading, frame exact). Per player: formation target
(`GetAdaptedFormationPosition`), man-marked opponent, designated possession player, team-pressure
and attacking-run players, forward support, offside-trap line, their carrier. Features relative to
the player (`mappo/team_roles.py`). The other team's engine positions are mirrored: (−x, −y) in
our frame (marker-to-mark median 7 m mirrored, 26 m not). The team-pressure flag is never on
(the AI uses team pressure only for a human's button); the dynamic role never changed in a match
and is already in the actor input.

| Input | Move top-1 | Near carrier (±1) | Change steps | Near carrier, change steps |
|---|---|---|---|---|
| Run toward the formation target (no model) | 0.167 | 0.094 (0.223) | 0.124 | 0.081 |
| Run at the marked opponent (no model) | 0.031 | 0.035 (0.081) | 0.026 | 0.026 |
| k1 | 0.523 | 0.493 (0.755) | 0.088 | 0.087 |
| k4 | 0.568 | 0.549 (0.787) | 0.117 | 0.106 |
| k1r: one frame + roles | 0.532 | 0.509 (0.769) | 0.124 | 0.120 |
| k4r: 4 frames + roles | 0.567 | 0.545 (0.795) | **0.145** | **0.121** |
| k4t: 4 frames + roles without the target | 0.569 | 0.552 (0.793) | 0.133 | 0.121 |

Pass mark set before the run (plan): change steps near carrier ≥ ~0.25 would make team role the
missing input. **Result: 0.121, not met.**

**Conclusions**
- **Neither the delayed picture nor the team AI's state explains the AI's decisions.** Four
  frames plus every team-level variable the engine keeps lift change-step accuracy from 0.09 to
  0.12–0.15; the AI's turns stay ~85% unpredictable to the copy.
- Most of the team-roles gain doesn't need the formation target (k4t ≈ k4r near the carrier);
  the AI rarely runs straight at its target (17%) or at its man (3%).
- Not measured, a guess: what's left lives inside each player's own AI controller (its
  delayed mental image, timers, random numbers), not in team state we can expose cheaply.
- **Consequence:** stop chasing imitation accuracy. Use the copy (run 7) only as a starting
  point for PPO, and judge it by play, not label accuracy. Shadow labels (engine patch on `ppo`,
  merged here) still help with kick labels on the student's own states; they don't fix moves.
- Don't feed the previous action as an input (copycat). Frame stacking (k4) is a small, safe gain.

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
