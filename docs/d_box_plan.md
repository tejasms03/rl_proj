# D_box: defending our third

## Drill
- **Start:** their kick-off in our third, as the defend drills start now (`ss_start_x` −0.72 to −0.36, random y).
- **Curriculum:** 2v1, then 3v2, then 4v4.
- **Out of play restarts the game** (it no longer ends it): a throw-in, a goal kick, or a corner to them if we put
  it behind. Ending the game on the ball going out is the free exit that caused the "kick it out" trap in run 4.
- **Fouls restart the game:** a free kick, or a penalty if the foul is in the box.
- **Success:** we win the ball and secure it, meaning one of ours carries or passes it out of our third (x > −1/3),
  or we keep it for 3 s. Winning it and losing it straight back is not a full success.
- **Failure:** a goal against.
- **Time-out:** 30 s. Holding them off for 30 s is acceptable defending: neutral to slightly negative.

## Lessons from the checkpoint log that apply here
- **Every free ending becomes the policy** (run 4's kick-out, the stalling probe's time-out). Here that covers the
  keeper too: a catch that counts as success is a free exit (finding 1 below).
- **Repeatable bonuses get farmed** (checkpoint bands, B_4v4's pass-twice-and-lose-it: +0.4 beat shooting). Uncapped
  `win_ball` repeats the same pattern (finding 2).
- **A dominant failure signal drowns the learning signal.** Midfielder_Pass collapsed twice while their reach into our
  third (−1) ended 86–93% of games; it built passing only once their kick-offs were off. D_box is all their
  kick-offs, so get a baseline of check 9 (signal share) before training, as the Midfielder_Policy audit did.
- **Failure costs that are large early teach "never try"** (runs 2–5, no passing). Keep foul costs small; D3a's rule:
  if fouls pass 20% of their attacks, raise the foul cost then, not before.
- **Don't re-initialise the ball head**: `ball_head_none` erased the passing in smoke 5 and it never came back.
- **`ss_difficulty` changes nothing visible** (0.05 / 0.5 / 0.95 gave the same results): the curriculum has only player
  count as a difficulty knob.
- **The defend drills have never been trained**: D3a/D3b only had 2-update smoke runs (conceded 6–12%, ball won
  6–12%).
- **Noise**: ±3 points at 200 episodes. Use 500 for gates.
- **Code facts**: `win_ball` includes the keeper and can fire every time they lose the ball; `foul` already fires
  for penalties (FREE_KICK *or* PENALTY); `chase` uses φ′ = 0 at a termination, not the real φ′ (ending with the ball
  loose pays +0.005 per metre, a known minor quirk from the Midfielder audit).

## Reward (audited; changes from the first draft in bold)
| Term | Weight | Function |
|---|---|---|
| goal (against) | −1.0 | Ends the game. |
| win_ball | +0.5 | One of our **outfield players** takes the ball in open play. **Paid once per game.** Play goes on. |
| secured (new) | +0.5 | An **outfield player of ours** carries or passes the ball out of our third (x > −1/3), or we keep it 3 s in open play. Ends the game. |
| **saved (new ending)** | **0** | **Our keeper holds the ball: ends the game with no win_ball and no secured.** |
| shot_against (new) | −0.2 × xG | Each of their shots, xG proxy at the shooter's spot; paid on blocks and saves too. |
| penalty_conceded (new) | **−0.2** | **A foul in our box. Same as any foul: the goal term already charges the penalty if they score.** `foul` must not fire as well. |
| foul | −0.2 | Any other free kick we give away. |
| possession | 0.001 / step | ±1 per step (ours / theirs), as the existing term. At most −0.3 over 30 s. |
| danger (new, potential) | k = 0.3 | **φ = −0.3 × p², p = closeness of the ball to our goal (the `advance` curve, mirrored), while the possession memory's team is theirs**, else 0. Paid as γ·φ′ − φ, γ = `ppo.gamma`, φ′ real at the end. |
| chase | 1.0 | Pull toward loose balls in our third, as now. |

No duty terms: `duty_pot` is off and `env.sampler` stays false, as in the whole Midfielder line.

## Reward audit (docs/reward_audit.md)

### Findings in the first draft
1. **The keeper's catch is a near-full success.** `win_ball` includes the keeper and he can hold the ball 3 s, so a
   save paid +1. Letting them shoot from 25 m (proxy xG 0.035) was then worth 0.965 × 1 − 0.035 ≈ **+0.93**,
   about as much as winning the ball outright. That strategy beats pressing unless pressing wins ~19 balls per extra
   goal conceded. **Fix:** a keeper catch ends the game as `saved` (0); win_ball and secured count outfield players only.
2. **`win_ball` can be farmed.** It fires every time they lose the ball, and losing it back costs nothing extra (danger
   telescopes to 0). Three win-lose cycles in 30 s pay +1.5, more than securing it (+1). Fails check 2 and check 6. **Fix:**
   pay once per game. (The alternative, −0.5 when they win it back before it is secured, works too but is one more term.)
3. **A penalty cost more than a goal.** −0.7 + `foul` −0.2 + the goal if they score it: about −1.6 at a real
   penalty's ~75%. The policy would learn to let them shoot rather than tackle in the box (check 5). **Fix:** −0.2,
   with no foul on top.
4. **The xG danger curve is flat in most of our third.** The proxy is 0.019 at 30 m, 0.035 at 25 m, 0.10 at 16.5 m
   and 0.50 at 6 m. So φ moves by <0.01 between "central at 30 m" and "wide at 30 m": it gave no signal for pushing them
   wide or back, only for keeping them out of the six-yard box. **Fix:** p² from the `advance` curve (table below).
5. **Danger on the raw owner paid us at their shots.** With φ = 0 whenever the ball is loose, a shot or pass of theirs
   dropped φ to 0 and paid +0.3 × xG at the moment they struck it. The total still telescopes to 0, but the reward came
   at the wrong moment. **Fix:** use the possession memory's team (the ball in flight from their shot stays theirs).
6. **A corner is not "real danger" in either curve.** The corner flag has xG 0.013 (p² curve: −0.04). Kicking it
   behind costs only what the corner leads to, through the goal term. Not a fail: measure corners conceded per game in
   the smoke. If kicking it behind rises, add `corner_conceded` −0.1.

Danger values, k = 0.3:

| Ball (their possession) | xG-based φ (draft) | p²-based φ (fixed) |
|---|---|---|
| 36 m central (our third's edge) | −0.003 | −0.034 |
| 36 m, 25 m wide | −0.002 | −0.011 |
| 30 m central | −0.006 | −0.060 |
| 25 m central | −0.011 | −0.088 |
| 16.5 m, 15 m wide | −0.013 | −0.104 |
| 16.5 m central (box edge) | −0.031 | −0.146 |
| 11 m central | −0.067 | −0.191 |
| 6 m central | −0.149 | −0.237 |
| corner flag | −0.004 | −0.042 |

### Audit of the fixed shape
| Check | Numbers | Result |
|---|---|---|
| 1. Endings | secured (win + secure): +1 minus possession, ≥ +0.7. Saved: −0.2 × xG minus possession, about −0.05 to −0.3. Time-out: −0.3 at worst (they hold it all 30 s). Goal against: −1 − shot_against − possession, ≥ −1.35. Won then lost, then time-out: about +0.2 | — |
| 2. Success dominance | Best non-success ending: won then lost, then time-out, ≈ +0.2 (win_ball once). Worst success: +0.7. Margin 0.5 | Pass |
| 3. No free exit | Out of play and fouls restart play; the keeper's catch is 0, not +1; a foul or penalty costs −0.2 | Pass |
| 4. Safe strategy | R_safe = deep block that concedes shots from range ≈ −0.05 (saved) to −0.3 (time-out). Pressing pays if each extra goal conceded buys ≥ 0.9 extra secured balls (draft: 19, from finding 1) | Pass |
| 5. Tackle | Win +0.5 (plus +0.5 if secured) vs foul −0.2: c* = 0.2 / 0.7 = 0.29 counting only the foul. A beaten tackle in the box: −0.2 plus a penalty goal (~0.75) ≈ −0.95 → c* ≈ 0.65 in the box. That is high by design, but watch for "never tackle": tackles per game in the smoke | Pass with a caveat |
| 6. Caps | win_ball once (+0.5), secured once (ends the game), possession ≤ ±0.3; shot_against can only cost us. Positive terms without success ≤ +0.5 + 0.03 < +1 | Pass |
| 7. Potential terms | danger at `ppo.gamma` with φ′ real; chase at `ppo.gamma` with φ′ = 0 at a termination (+0.005 per metre with the ball loose at a goal against: ≤ ~0.1, minor, known) | Pass with a caveat |
| 8. Discount visibility | γ 0.995: secured at 10 s is worth 0.61, at 30 s 0.22. No terminal penalty on the time-out (its cost is per step). γ 0.99 would give 0.37 / 0.05: keep 0.995 | Pass |
| 9. Signal share | Not yet measured: run a baseline first (step 3 below) | To do |

## Initialisation: warm start from Midfielder_Pass
`run.init_from=checkpoints/midfield_in_training/checkpoint.pt` (`runs/Midfielder_Pass/20261208_150521_s5`), `reinit=[]`.

Why not random:
- **Success here is an attacking act.** `secured` needs carrying the ball out or a first pass. The drill1 → B_4v4 →
  Midfielder line built exactly that (26% reach, first pass across the line). From random weights it would learn
  `win_ball` and rarely reach `secured`: it would win the ball and lose it again.
- **Compatible.** Same model settings (`model.pass_init_m` 16, one power per kick type). `init_from` loads only the
  weights and value norm, with a fresh optimiser, counters and config (`mappo/config.py:111`). Every stage so far was
  warm-started across player counts.
- **No 4v4 stage in this project has been trained from random.**

Caveats:
1. **No defending in it.** midfield_in_training trained with `ss_their_ball` 0. The run with 0.5 collapsed (see the
   checkpoint log). Defending is new either way.
2. **Forgetting.** A pure defending drill will wear away the passing. Mix in about 25% `ss_4v4_midfield` with the
   Midfielder_Pass reward and options (`final_third_needs_pass`) through `env.scenario_mix` and `reward.by_scene`, as
   `d3a_defend` does in `mappo/presets.py`.
3. **Gamma.** The checkpoint was trained at 0.99. Use `ppo.gamma` = `shaping_gamma` = 0.995, as audit check 8 assumes
   (0.22 over 30 s, against ~0.05 at 0.99). The critic relearns anyway, because the reward is new.
4. **Ball head:** no reinit. It passes now, and securing the ball by a pass should use that.

## Steps
1. Env: restarts instead of endings for out of play and fouls in the D_box scene (defend mode currently sets
   `end_episode_on_out_of_play`; reuse midfield mode's play-on). Add the `secured` ending (outfield player, x > −1/3 or
   3 s in open play) and the `saved` ending (keeper holds it). `win_ball`: outfield players only, once per game in
   D_box. Add the reward terms `secured`, `shot_against`, `penalty_conceded` (and `foul` not firing on a penalty) and
   `danger` (p² curve, possession-memory team). Add tests for each.
2. Preset `D_box` in `mappo/presets.py`: the scene at the current curriculum size, mix 75 / 25 with
   `ss_4v4_midfield`, gamma 0.995, warm start as above, no sampler.
3. Baseline: midfield_in_training greedy on the D_box scene, 200 games, before training. Record the endings and
   check 9 (signal share). If goals against dominate the way their third did in Midfielder_Pass (> 80% of the signal),
   start at 2v1 with starts further from goal (−0.5 to −0.36) before the full band.
4. Smoke test: ~200 updates at 2v1 from midfield_in_training. Compare the midfield-scene reach rate against its 26%
   (greedy, starts near the line).
5. Optional control: the same 200 updates from random weights. Expect a similar win_ball rate and a much lower
   secured share.

## Verification
- `pytest tests/`.
- Smoke metrics: secured / saved / goal against / time-out shares, games won and then lost straight back, tackles and
  fouls per game (fouls > 20% of games → raise foul), penalties, corners conceded, check 9 signal share, and the
  midfield-scene reach rate against midfield_in_training.
