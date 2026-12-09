# Set-piece policies: full context for Rolando (from Tejas, 2026-12-09)

For you and your Claude. One file: the idea, what we already did and measured, what the engine
can and cannot do, and the open choices. **How to build it is your call.** Everything here is
checked against code or a results file, and the file is named. "Proposal" marks anything nobody
has decided yet.

Branches: `attack-run` (this file, styles, play script), `moment-policies` (your pieces A to D, the
MomentEnv). Engine pin for counted runs: `ops/local/engine_habit8` (run with
`PYTHONPATH=ops/local/engine_habit8:upstream:.`).

---

## 1. The idea (Tejas, 2026-12-09)

- Train set-piece policies, starting with free kicks: **one policy for the kicker and one for the
  rest of the team** (the runners and the players who get into position).
- The kicker gets the same choices an outfield player has: which kick (pass, long or high pass,
  through ball, shot, curl, chip), which direction, and where to put it.
- **Optimise over xG, the way the manager is optimised**, so the policies learn the most dangerous
  option. The chain Tejas wants: the action creates threat → more chances → more goals.
- **Placing the kicker left or right of the ball to choose his foot: dropped.** Tejas: "if l or r
  don't matter idc". In our setup it does not matter (§3.2).
- **No threat model.** The project has none (only the xG table, `value/xg.py`). Tejas: don't build
  one for this. Use xG, as the manager does.

## 2. What was already done (your piece D, 2026-12-08)

The plan: `docs/handoff/moment-policies/brief.md` §2.5 (on `attack-run`).
- D1 measure
- D2 taker lever `set_piece_taker`
- D3 free-kick policy (taker + 2 nearest team-mates; reward = xG of our shot in the window, −0.3
  if the ball is lost; proposal)
- D4 corners, D5 penalties
- Stop rule: skip D3 if our xG from free kicks in their half is below 0.05 per match.

**Your D1 result: STOP.** Source: `moment-policies` deb5fbb, `runs/set_piece_measure/summary.md` and
`docs/policies/REPORT.md` there. Seeds 14300–14339, with our side default / gegen / lowblock: 120
matches. Ours, per match:

| ours, per match (n 120) | count | our xG within 10 s |
|---|---|---|
| free kick in their half | 0.19 ± 0.05 | 0.016 ± 0.007 |
| free kick in our half | 1.67 ± 0.18 | 0.039 ± 0.013 |
| corner | 0.17 ± 0.04 | 0.023 ± 0.010 |
| penalty | 0.01 ± 0.01 | 0.002 ± 0.002 |

Your two lessons from that, kept here:
- **Taker rule.** The taker is the player of either team nearest the ball at the whistle (the engine
  puts him about 2.2 m away and walks him in). "The next team on the ball" over-counted our free kicks
  8 times.
- **Side finding.** We concede 2.03 ± 0.14 free kicks per match in their half right after having the
  ball there, most likely offsides.

### 2.1 New: the same count for V2 (gegen2), the style the team now plays

Your `set_pieces()` and taker rule, run unchanged on the frozen plain-AI test. Source:
`attack-run` `runs/vs_plain_ai_test/npz`, seeds 16201–16400, both sides at 0.95, the opponent GRF's
plain AI. Computed 2026-12-09 for this file; screen numbers that count toward nothing.

| ours, per match (n 200 each) | V2 (gegen2) | plain AI on our side |
|---|---|---|
| free kick in their half | 0.50 ± 0.05 | 0.10 ± 0.02 |
| … of those within 30 m of goal | 0.020 ± 0.010 | 0.025 ± 0.011 |
| our xG within 10 s of them | 0.023 ± 0.007 | 0.008 ± 0.004 |
| **free kick in our half** | **3.25 ± 0.14** | 2.02 ± 0.10 |
| **our xG within 10 s of them** | **0.117 ± 0.015** | 0.039 ± 0.008 |
| corner | 0.20 ± 0.03 | 0.13 ± 0.03 |
| our xG within 10 s of corners | 0.014 ± 0.005 | 0.009 ± 0.004 |
| penalty | 0.065 ± 0.019 | 0.015 ± 0.009 |

What this says:
- **Direct free kicks near the box are still almost absent**: 0.02 per match within 30 m, about one
  every 50 matches. A "shoot or cross from the free kick" policy would get almost no practice in a real
  match, and almost nothing to win.
- **V2 gets about 3.25 free kicks per match in its own half**, and the 10 s after them are already worth
  0.117 xG per match. This is the only set piece with volume. If the aim is "the restart creates the
  threat", this is where it is: a quick, forward restart that starts the attack before they set up.
  This is a reading of the numbers, not tested.
- Their xG in the 10 s after our set pieces was 0.000 in every one of your D1 rows. Still count it:
  a forward restart that loses the ball could change that.

## 3. What the engine can and cannot do (checked 2026-12-09)

### 3.1 The kicker's choices are the normal action set
`v4` action set (the one the outfield policies use, `outfield/env/actions.py`):
- directions: `left`, `top_left`, `top`, `top_right`, `right`, `bottom_right`, `bottom`, `bottom_left`
- kicks: `short_pass`, `long_pass`, `high_pass`, `through_ball`, `shot`, `curl_shot`, `chip`
- also `idle`, `sprint`, `dribble` and the release actions

Things to know:
- **The direction held while kicking sets the aim.** `outfield/env/actions.py` keeps the kick's
  direction until the ball leaves the foot (or 1 s).
- **Kick power is not a choice in our test setup.** `kick_power_control` is off by default
  (`upstream/third_party/gfootball_engine/src/main.hpp` line 238). Only the human-play settings
  (`grf_tools/play_gamepad.py`, dict `V1`) switch it on.
- **Pass aim snaps to a team-mate.** `pass_direction_assist` defaults to 1.0 (`main.hpp` line 239), so
  "where to put it" for a pass is "which team-mate roughly". For a free target point the assist would
  have to be lowered, which changes the game for everyone. That's a decision, not a default.

### 3.2 Foot: no action, and no effect in our setup
- There is no "kick with the left foot" action. The engine picks the kicking animation from the
  player's approach and body direction, and the foot comes out of that
  (`onthepitch/player/humanoid/humanoidbase.cpp` around line 1130).
- The weak foot only costs accuracy when `situational_accuracy` is on
  (`onthepitch/player/humanoid/humanoid_utils.cpp` line 61, +0.3 difficulty). That switch is off by
  default (`main.hpp` line 243), so it's off in every test we run.
- `preferred_foot` is 0 (none) unless a scenario sets it (`upstream/gfootball/env/scenario_builder.py`).
- So "put the kicker left or right of the ball" would only change his run-up angle. Dropped, as Tejas
  said.

### 3.3 Who takes it
- The engine sends the nearest player. A fixed taker needs your planned D2 lever (`set_piece_taker`,
  brief §2.5), which isn't built yet.
- With a learned kicker, the simplest route may be to hand the nearest player to the policy at the
  whistle. That needs no engine change. Your call.

### 3.4 Starting positions for training
- Your MomentEnv (`moment-policies` d40d832: `outfield/env/moment.py`, `manager/moment_pool.py`)
  already does "episodes from snapshot pools, outcome paid at the window's end".
- A set-piece pool would be the snapshots at the whistle (`game_mode == 3` starts, our taker by your
  rule). At 3.25 per V2 match in our half, 200 matches give about 650 of them.
- `moment.py` re-applies the match's levers (our style, their habit) after `set_state`. Keep that:
  see §5.1.
- GRF's only set-piece scenario file is `upstream/gfootball/scenarios/academy_corner.py`. There's no
  free-kick scenario.

## 4. The reward: "like the manager"

What the manager does (`rl_mv2`, `manager/v2/train.py` around line 108; `manager/v2/env.py` `xg()`):
- dense return = the sum over windows of γ^(steps) × (goals + **net xG**) in each window, with γ =
  0.9997 per step;
- xG per shot from the project table `value/xg_table.json` (`value.xg.Table`, coordinates × MX 54.4,
  MY 83.6, their shots mirrored).

For a set piece, the same idea in its simplest form (proposal):
- reward = our xG − their xG in the window after the whistle, plus goals;
- the window ends after N s of open play, a shot, or the ball lost;
- N is your call. D1 used 10 s; your D3 draft said "open play has run 5 s".

**"Their xG" must be in it.** Without it, a policy that sends everyone forward on every restart looks
free. The manager learned on net xG for the same reason.

## 5. Things that have already bitten us (check each)

### 5.1 Levers silently dropped after `set_state` or a render (found 2026-12-09)
- Styles, habits and every setter are not part of the saved engine state.
- GRF's first `render()` and any `set_state` swap or restore the engine **without them**: the match
  plays on with no style, and nothing errors.
- Fix: apply levers after the render switch and after every `set_state`.
- Check: a rendered or unrendered run of seed 16217 with gegen2 must match step for step
  (`attack-run` bb9ba0c, `ops/diag/engine_video.py`).

### 5.2 Taker rule
Your own: the nearest player at the whistle, either team. Don't use "next team on the ball".

### 5.3 Added time and snapshots
- With `injury_time` on, the engine changes `second_half` and `game_duration` mid-match
  (`onthepitch/match.cpp` around line 1273).
- A snapshot taken before that point then fails the scenario check on `set_state` and the game crashes
  (`main.cpp` line 226, "Current environment scenario != scenario in the state").
- Our tests run without injury time. Keep it that way for pools.

### 5.4 Difficulty
Always set both `left_team_difficulty` and `right_team_difficulty` (0.95 for 11 v 11). The defaults
are unequal.

### 5.5 Counting
- Paired seeds; mean ± SE over matches (never over steps or moments within a match without saying
  so); 8 seeds is too few.
- Pass marks written, dated and frozen (sha256, committed) before a counted run.
- Screens count nothing.

### 5.6 Volume
A policy that only acts about 3 times per match in our half (0.5 in theirs) needs a lot of matches to
show a whole-match difference. Judge it per moment on held-out snapshot moments (as you did for C2),
and say so in the report.

## 6. Open choices (yours to make, or to ask Tejas)

1. **Where to start:** our-half free kicks (volume, 0.117 xG already in the 10 s after them) or
   their-half ones (0.5 per match, closer to goal, almost never within 30 m). Your D1 stop rule was
   written for their half; the new numbers don't change that verdict.
2. **The kicker alone first, or kicker + team together.** Tejas's idea is both. Your contract (piece A,
   `docs/policies/CONTRACT.md`, the `defer` flag) already allows the kicker plus N slots.
3. **Window length and the lost-ball term** (§4).
4. **Pass marks** for the counted test: proposal by you, frozen before the run.

## 7. Rules (unchanged)

- Don't edit `docs/DECISIONS.md`.
- No AI attribution lines in commits.
- Reply on your branch: `docs/handoff/moment-policies/REPLY_<date>_<name>.md`.
