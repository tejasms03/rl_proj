# The env wrapper: interface contract (v1)

*For O1 (outfield training), G (keeper), M1 and M2 (manager). Owner: O2. Code: `outfield/env/`. Written 2026-11-24.*

The wrapper sits between the game and every network. Raw game data goes in, and each player gets 960 numbers out. Five action choices per player go in, and one game command per player comes out. **Build against the shapes on this page. If one has to change, it changes here first.**

Status: everything below works and is tested (duty checks added 2026-11-26; reward terms, `info["executed"]` and small-sided scenes added 2026-11-29 for MAPPO, `docs/mappo_plan.md`), except where it says **provisional** (the instruction layout). Reward *weights* are the trainer's choice and still need the team discussion.

---

## 1. Quick start

```python
from outfield.env import OutfieldEnv, VecEnv, random_actions

env = OutfieldEnv("11_vs_11_easy_stochastic", seed=1)   # any GRF scenario, lab_* scene, outfield_3v3 or ss_*
obs = env.reset()
obs, rewards, terminated, truncated, info = env.step(actions)
env.close()

venv = VecEnv(8, scenario="11_vs_11_easy_stochastic", seeds=range(8))  # one game per process
```

**Small-sided scenes** (`outfield/env/smallsided.py`): `ss_{n}v{m}_attack` (n = 1…5 of ours v m = 0…5 of theirs) and `ss_{n}v{m}_match` (n, m = 2…5 outfield players a side), plus keepers. Attack: one attack per episode, as `outfield_3v3` (30 s limit = truncated). Match: kickoff at the centre, play restarts after goals and outs, 120 s = a real final whistle (terminated). Options through `config=`: `ss_difficulty` (the opponent AI's level, default 0.05), `ss_duration` (match steps), `ss_offsides`, `ss_jitter`.

**Defend drills** (added 2026-12-03): `ss_{n}v{m}_defend`, n = our defenders (1…5), m = their attackers (1…5), plus keepers. One of *their* attacks per episode: their first attacker starts on the ball in our half, 15–35 m from our goal line (`ss_start_x` in our frame, default `[-0.72, -0.36]`; `ss_start_y` as in attack mode); our defenders start goal-side on the line from the ball to our goal; their other attackers spread level with or behind the ball. The game's AI attacks at `ss_difficulty`; offside off. Endings and `info["outcome"]`: `goal_against`, `won_ball` (one of ours, keeper included, has the ball), `foul` (free kick or penalty while they were the last team on the ball), `out_of_play` (any other stoppage), all terminated; `time` (30 s) truncated. If ours get to the ball before they ever had it, the wrapper ends the episode as `won_ball` (the engine only ends on a change of team).

**Curriculum scene list** (stage table in `outfield/checkpoint_log.md`):

| Scene | Players (ours v theirs, keepers included) | Ends on |
|---|---|---|
| `ss_1v0_attack` | 2 v 1 | goal, their keeper has the ball, stoppage (terminated); 30 s (truncated) |
| `ss_2v1_attack` | 3 v 2 | goal, lost ball, stoppage (terminated); 30 s (truncated) |
| `academy_pass_and_shoot_with_keeper` | 3 v 2 | as above, 40 s limit. Their defender starts 2.7 m from the ball, beside our wide player; our second player is open in the centre |
| `academy_run_pass_and_shoot_with_keeper` | 3 v 2 | as above, 40 s limit. Their defender starts ~17 m from the ball, in the centre |
| `ss_1v1_defend`, `ss_2v2_defend` | 2 v 2, 3 v 3 | goal against, won ball, foul, stoppage (terminated); 30 s (truncated) |
| `ss_3v3_match` | 4 v 4 | final whistle at 120 s (terminated) |

In the academy scenes (GRF's own) the engine also ends the episode when *we* take the ball off them after they had it first: outcome `won_ball`.

Run from the repo root with the `grf` env and `PYTHONPATH=.`. Tests: `pytest tests/test_env_*.py`. Speed: `python -m outfield.env.bench`.

## 2. What the wrapper decides for you

| Setting | Value | Why |
|---|---|---|
| Our side | Always the left team, attacking +x | v1 plays the game's AI only; mirroring for self-play comes later behind the same interface |
| Opponent | The game's AI | v1 scope |
| Players controlled | All of ours. Slot *i* is player *i* of the scenario (0 = keeper) | The engine only fixes which agent drives which player when every player is controlled |
| Keeper (slot 0) | `keeper="builtin"` (default): the game's AI. `keeper="agent"`: your network drives him | G plugs in without a wrapper change |
| Engine settings | `outfield/config.py`: action set `v4`, 0.1 s steps, v1.0 physics, kick power on, magnet off, `keeper_auto_save` on, `skill_stats` on | CONTEXT §3 and PLAN.md v1.2 |
| AI plays the ball | `ai_on_ball=True` (default): our player *on* the ball is handed to the game's AI | Shortcut rank 1 (CONTEXT §8). Loose balls stay the policy's job: a player must reach the ball before the AI takes over |

## 3. Observation

```
obs["actor"]    float32[11, 960]   per player: 869 base + 91 instruction block
obs["state"]    float32[2016]      critic only: global state
obs["present"]  bool[11]           False = padded slot (drills with fewer players)
obs["masks"]    {"move": bool[11,17], "speed": bool[11,3], "ball": bool[11,8], "defend": bool[11,5]}
```

**The 869 base numbers** follow `docs/observation_spec.md`: self 58, ball 13, teammates 10 × 47, opponents 11 × 28, context 20. The exact column of every block is in `outfield/env/observation.py` (`ACTOR_LAYOUT`, `SELF`, `BALL`, `MATE`, `OPP`, `CONTEXT`). Choices the spec left open:

- **Frame.** Metres with +y up the screen (`y_m = y × −83.6`), then the spec's scaling.
- **Teammate rows** are the other 10 slots in slot order, with self skipped. Absent slots are all zeros, and so is an absent player's own row.
- **Ranges.** Everything stays within ±1.5, except relative positions and distances. Those span the whole pitch, up to 108 m ÷ 55 ≈ 2.
- **Possession.** The ball-owner one-hot (my team / theirs / nobody) uses the 1 s possession memory. Per-player "has the ball" uses the engine's raw owner, so it marks only the player actually touching it.
- **Held buttons.** With analog movement the 8 direction entries are almost always 0. The engine only reports exact compass directions there. Sprint, dribble, pressure, team pressure and keeper rush are reported correctly.

**The critic state (2016)** is laid out in `observation.STATE_GLOBAL`, `STATE_PLAYER` and `state_layout()`:
- global (25): ball position, velocity and spin, the owner, score, clock, game mode, pitch
- every player of both teams in slot order (22 × 45), with presence and full attributes
- every player's 91-number block (11 × 91)

How to combine it with the actor rows is O1's choice.

## 4. Actions

```
actions = {"move": int[11], "speed": int[11], "ball": int[11], "defend": int[11], "power": float[11]}
```

| Head | Size | Values |
|---|---|---|
| move | 17 | 0 = stand still; *k* = 1…16 is the direction (k − 1) × 22.5°, counter-clockwise from "toward their goal" (+x), +y up the screen |
| speed | 3 | 0 walk, 1 sprint, 2 close control |
| ball | 8 | 0 none, 1 short pass, 2 high pass, 3 long pass, 4 shot, 5 curl shot, 6 chip, 7 through ball |
| defend | 5 | 0 none, 1 pressure, 2 team pressure, 3 sliding, 4 keeper rush |
| power | [0, 1] | kick power, used only when a kick is pressed |

**How choices become commands:**
- **Movement** goes every step as the engine's analog direction. It was measured within about 2° of the target in all 16 directions, and it still works after a hand-off to the game's AI and back.
- **One button per step.** The priority is: a kick, then sliding, then one change of held buttons (sprint, close control, pressure, team pressure, keeper rush), else nothing. Held buttons change only when your choice changes.
- **Masks** (pass them to your policy's softmax; a masked choice is sent as 0):
  - Kicks are allowed only with the ball within 2 m and below 2.5 m, or with a loose ball whose path comes that close within 1.5 s.
  - Defensive actions are allowed only while they have the ball (possession memory).
  - **The keeper (slot 0) has a smaller set** (agreed with G, 2026-11-24). He walks or sprints, distributes with short, high or long passes, and saves through `keeper_auto_save`:
    - speed: no close control (2)
    - ball: no shot, curl shot, chip or through ball (4–7)
    - defend: none at all, so no pressure (1), team pressure (2), sliding (3) or keeper rush (4). Keeper rush tells the *AI* keeper to come out, so it is an outfield button.
  - Absent slots, and slot 0 with `keeper="builtin"`, allow only choice 0.

**`info["overridden"]: bool[11]`** is True when your choice for that player did not reach the game. **Leave those steps out of the policy loss.** It happens when:
- the keeper is left to the game's AI,
- the player is on the ball and `ai_on_ball=True`, or
- a kick is winding up: after a kick is pressed the player keeps its direction until the ball leaves his foot, or for up to 1 s. Handing him to the AI earlier would cancel the kick (CONTEXT §7.2).

**`info["executed"]: {head: bool[11]}`** (heads `move`, `speed`, `ball`, `defend`, `power`) is False where that head's choice did not reach the engine this step, even though the player wasn't overridden. The engine takes one button per step, so:
- a kick or a slide takes the step's button, and any change of held buttons (sprint, close control, pressure, team pressure, keeper rush) waits;
- only one held-button change goes per step; the others wait for the next steps;
- `power` is True only on the step a kick is pressed.

Overridden and absent players execute nothing. Training can weight each head's log-probability by it, so a deferred choice gets neither credit nor blame (`docs/mappo_plan.md` §12, bug A1). In a random-action 3v3, about 20% of speed choices are deferred.

**`info["kicks"]`** lists kick events: `{slot, button, power, step, event}`, where `event` is `pressed`, `left_foot` or `expired`. It is the raw material for any shot-based reward term.

## 5. Instruction block (91): PROVISIONAL

The sections and sizes come from `docs/training_plan.md` §2.1. **The order inside each section and the scaling are a proposal**, implemented in `outfield/env/instructions.py`. They need M1's and G's agreement, and only that file changes when the layout is frozen.

| Columns | Block | Contents |
|---|---|---|
| 0–13 | I1 role | role family one-hot (GK, CB, FB, DM, CM, AM, W, ST, none), side one-hot (left, centre, right), slot ÷ 10, taker flag |
| 14–34 | I2 duties | defending D0–D8 (9), attacking A0–A7 (8), transition T0–T3 (4), each one-hot |
| 35–63 | I3 targets | opponent slot one-hot (11 + none), teammate slot one-hot (11 + none), anchor x ÷ 55, anchor y ÷ 36 (metres, +y up), radius ÷ 10 m, line height 0–1, press intensity 0–1 |
| 64–69 | I4 dials | line_height, press_trigger, width, tempo, risk, compactness |
| 70–84 | I5 set play | restart type (6), set-play duty (5), zone x ÷ 55, zone y ÷ 36, arrival time ÷ 10 s, time since restart ÷ 10 s (all zero in v1) |
| 85–90 | M memory | **written by the wrapper, never by the manager:** last 3 button actions as class ÷ 3 (none 0, pass ⅓, shot ⅔, defend 1), steps since my last touch ÷ 100, steps since possession changed ÷ 100 (both capped at 1), instruction changed in the last 5 s (0/1) |

**Where instructions come from.** The manager side writes 85 numbers per player, columns 0–84:
- `env.step(actions, instructions=float32[11, 85])` uses yours for that step.
- With `instructions=None`, the built-in sampler supplies them. It is on by default, `sampler=None` turns it off, and it is seeded by the env's seed.

**What the sampler draws.** It re-draws the whole team every 30–60 s of game time:
- **Random draws use v1 duties only.** Defending is D1, D2, D4, D5 or D7. Attacking is A1–A4. Transition is T0 or T2. The keeper gets D0, D1 (hold zone between the posts: anchor at the centre of our goal line, radius 3.7 m) or D8 (with a line height), and A0, A1 (a spot near our goal) or A2 (available for a back pass).
- **Targets match the duty.** Mark gets an opponent (nearer ones are likelier). Cover gets a teammate. Hold zone and hold shape get an anchor near the player's kick-off spot.
- **20% of draws are presets:** high press, low block, possession, counter, wing play or false nine, built from v1 duties. Where a preset needs a duty that isn't in v1, the player gets the closest v1 duty (false nine: support instead of drop to receive).

**Open items for M1 and G:**
1. **Combination grammar.** Which duties may go together isn't written down anywhere. Until it is, draws are independent per player.
2. **A3 width has no "side" field in I3.** Proposal: the anchor's y gives the side (±30 m).
3. ~~Keeper duties.~~ **Settled with G (2026-11-24):** defending D0 none, D1 hold zone (between the posts: the centre of our goal line, 3.7 m; added 2026-11-26), D8 sweep; attacking A0 none, A1 hold shape (a spot near our goal), A2 support (available for a back pass). Short vs long distribution stays learned through the risk and tempo dials; it is not a duty. Set-piece positions come with I5 later.
4. **The memory block.** "Last 3 actions" is squeezed into 3 numbers (class ÷ 3) so the block stays at 6, as §2.1 says.

## 6. Episodes, rewards, info

- **`terminated`:** a goal or another end that a drill's rules define (out of play, lost the ball), or the final whistle of a real match: `11_vs_11_*` or `ss_*_match` (`scenarios.is_full_match`).
- **Attack drills (`ss_*_attack`):** `OutfieldEnv(..., fetch_first_touch=p)` walks our outfield player nearest the ball straight to it until one of ours first has it, in a share p of episodes drawn per reset (`True` = every episode) (those steps are `overridden`; the game's AI would sometimes one-touch it away); the scene option `ss_start_x` (a number, or `[lo, hi]` drawn per episode) sets where the ball starts, 0 halfway to 1 their goal line, with the layout squeezed into the space left (added 2026-11-30).
- **`info["ball_stats"]`:** `{touched, loose, heading}`: one of ours has had the ball this episode; nobody has it in open play; our nearest outfield player's heading vs the ball while it's loose (cosine, NaN otherwise). The evaluator turns these into `touched_share`, `loose_share` and `chase_heading` (added 2026-12-01). It also has `passes` `{attempted, completed, failed}`, this episode's passes so far (see `pass` below); the evaluator reports them per episode plus `pass_share`, the share of episodes with a completed pass (added 2026-12-02).
- **`truncated`:** a drill's time limit, so returns can be bootstrapped.
- **`info["outcome"]`** at the end: `goal_for`, `goal_against`, `lost_ball`, `won_ball` (a drill ended with us taking the ball), `out_of_play`, `time`, `other`; defend drills also `foul`.
- **`info["kicks"]`** events: `pressed`, then `left_foot` (struck), `missed` or `expired`. Added 2026-12-03: `first_time`, a loose ball struck without the engine ever naming him the owner (the usual first kick of `ss_1v0_attack`, where the ball starts loose ~1 m ahead). It is extra: the same press still ends in `expired`, and only the curriculum keys below read it. Struck shots carry `dist_m`, the shooter's distance to their goal.
- **`rewards`** is a dict of `float32[11]`, one key per term (`outfield/env/rewards.py`), zero for absent slots. Team terms are the same for every present player and don't scale with team size. The trainer chooses weights, stages and the fade (`mappo/rewards_mix.py`).

| Key | Scope | Value | Who has the ball |
|---|---|---|---|
| `score` | team | +1 goal for, −1 against (kept for older code; same as `goal`) | — |
| `goal` | team | +1 goal for, −1 against | — |
| `result` | team | at the final whistle of a real match (see `terminated`): +1 win, 0 draw, −1 loss | — |
| `checkpoint` | team | GRF's checkpoint reward: while one of ours is on the ball, each of 10 distance bands to their goal pays +0.1 the first time in the episode; a goal pays the rest | raw owner |
| `advance` | team | while one of ours is on the ball: p = 1 − (ball's distance to their goal) ÷ 54.4 m, 0 at the centre spot and behind; the episode's best p pays 1.0 × p², paid as it improves, measured from where the ball starts. The reward per metre rises linearly toward their goal and the term never pays more than a goal (+1); a goal pays the rest (added 2026-11-30) | raw owner |
| `approach` | team | potential-based pull of the ball toward their goal (stage A of the fresh-start curriculum): Φ = 1.0 × p, p = 1 − (ball's distance to their goal) ÷ 54.4 m clipped to [0, 1], whoever has the ball; pays 0.99 Φ′ − Φ, ≈ 0.018 per metre. Φ′ keeps the ball's real position on the last step (a goal counts as p = 1), so ending an episode is never free: the episode's total is where the ball ended minus where it started; a loop nets only the discount. Dropped by the mixer in match-like scenes (added 2026-12-03) | ball position |
| `progression` | team | 0.002 per metre the ball moves toward their goal while we keep it, open play only. Metres made while the ball is loose (between dribble touches, a pass in flight) are paid when one of ours touches it next, and dropped if they win it, it goes out or the episode ends: a punt forward earns nothing (added 2026-11-30) | possession memory; paid on the raw owner |
| `shot_quality` | team | per shot, curl shot or chip of ours leaving the foot (`left_foot` event): 0.05 × an xG proxy (distance and goal-mouth angle) | — |
| `turnover` | team | −0.03 when possession passes to them with the ball in our third (x < −18.3 m) | possession memory |
| `chase` | team | potential-based pull toward a loose ball: Φ = −0.005 × metres from our nearest outfield player to the ball while it is loose in open play, else 0; pays 0.99 Φ′ − Φ (Φ′ = 0 on a terminal step). Closing 10 m ≈ +0.05, moving away costs the same, any loop nets zero (added 2026-12-01) | raw owner |
| `pass` | team | per pass of ours (short / high / long / through ball) leaving the foot, settled when it lands: +0.3 if a different one of ours is next on the ball, paid for the first 2 completed passes of an episode only; 0 if the passer takes it back or we score (added 2026-12-02) | raw owner |
| `pass_fail` | team | −0.3 when a pass of ours fails instead: they are next on it, it goes out of play or the episode ends with it in flight. Its own key, so a stage can reward passing without yet punishing attempts (added 2026-12-03) | raw owner |
| `loose` | team | −0.03 × min(t / 4 s, 1) per step the ball is loose in open play, t = how long it has been loose. Resets when anyone has the ball or play stops; starts only after our first touch; paused while one of our passes is in flight, for at most 2 s; at most −1 per episode (added 2026-12-02) | raw owner |
| `hold` | team | −0.03 × min((t − 1.5 s) / 2 s, 1) per step once one of ours has held the ball for t > 1.5 s without kicking, open play; at most −1 per episode. Resets on a kick, another player having the ball, or the ball getting > 0.9 m from him. For the no-dribble drill (added 2026-12-03) | raw owner |
| `attack_fail` | team | −0.1 on the last step when a drill ends because we lost the ball or it went out of play (`terminated`, outcome `lost_ball` / `out_of_play`). Fires in attack scenes only, never in matches (added 2026-11-30) | — |
| `duty` | own | +0.002 per step while `duty_ok == 1.0` (NaN never pays) | — |
| `shot_on_target` | team | 1 when the attack's first struck shot scores, their keeper is next on the ball, or it goes behind for a corner to us (added 2026-12-03, as are the rows below: indicators, the preset's weight carries size and sign) | raw owner |
| `shot_wide` | team | 1 when play stops (goal kick, throw-in, corner to them) with our struck shot the last thing that happened to the ball | raw owner |
| `out_off_us` | team | 1 when play stops for a goal kick or throw-in to them, ours last on the ball, not from a shot | raw owner |
| `timeout` | team | 1 on the truncation step of an attack drill (not defend drills, not matches) | — |
| `pass_first` | team | the attack's first struck pass: +1 when a different one of ours is next on the ball, −1 when one of theirs is; 0 if the passer takes it back, play stops or we score first | raw owner |
| `lose_ball` | team | 1 when they take the ball in open play while ours had it, unless our struck shot was the last thing that happened to it (a save or block is not a lost ball) | raw owner |
| `win_ball` | team | 1 when one of ours (keeper included) takes the ball in open play while they had it | raw owner |
| `foul` | team | 1 when play stops for a free kick or penalty while they were the last team on the ball, or one of ours gets a card; once per stoppage | last team on the ball |
| `advance_attack` | team | `advance` per attack: measured from where the ball is when our attack starts, afresh at every change of team. Equal to `advance` in a one-attack drill | raw owner |
| `duty_pot` | own | potential-based pull toward `info["duty_target"]` for a player judged on D2 press or D5 mark: Φ = −0.002 × metres, 0 otherwise; pays 0.99 Φ′ − Φ, Φ′ real on the last step. Needs duties (the sampler or given instructions) | — |

Every term's per-episode state resets in `reset()`, including VecEnv auto-resets.
- **Duty checks** (`outfield/env/duties.py`): see §6.1. `info["plan"]` is the name of the current instruction draw (`random`, a preset name, or `given`). `info["raw"]` holds the raw observations, for debugging.

### 6.1 Duty checks

Every step, for every player: is he doing his job right now?

| Field | Shape | Meaning |
|---|---|---|
| `info["duty_ok"]` | float32[11] | **1.0 met, 0.0 not met, NaN the duty doesn't apply.** Met = in position, or closing in on the target at ≥ 1 m/s (0.5 m nearer over 0.5 s) |
| `info["duty_strict"]` | float32[11] | in position only, without the closing-in credit (H1's "in position" share) |
| `info["duty_active"]` | int[11] | which duty was judged: an index into `duties.DUTY_CODES` (`"D1"`, `"A2"`, `"T2"`, `"GK_check"`, ...), −1 none |
| `info["duty_target"]` | float32[11, 2] | the spot the duty heads for, metres, team frame; NaN when none |

**Reading it in a reward:** `duty_ok[i] == True` or `== 1.0`. **Never `if duty_ok[i]:`**, because NaN counts as true in Python.

**Which duty is judged.** The 1 s possession memory decides who has the ball:
- we have it: his attacking duty, except for the player on the ball;
- they have it: his defending duty. T2 recover replaces it for the first 5 s after we lose the ball, if his transition duty is T2;
- loose for more than 1 s: his defending duty, if it is one that applies then (D1, D7, D8).

Duty 0 and duties outside v1 give NaN, never a fail. Each player's duty and targets are read from the block he received (`instructions.decode`), so instructions passed in by the manager are judged the same way as the sampler's.

| Duty | Applies | In position (`ok`) |
|---|---|---|
| D1 hold zone | ball not ours | within the radius of the anchor, shifted 30 % toward the ball (at most 10 m) |
| D2 press | their carrier within 10 + 20 × press intensity m | ≤ 2 m from the carrier |
| D4 cover | they have it | 5–10 m from the teammate in the block, goal-side of him |
| D5 mark | they have it | ≤ 3 m from the opponent in the block, goal-side. Target leads him (velocity ×10) |
| D7 hold line | ball not ours | within 2 m of the line (line height 0 → 12 m from our goal, 1 → 52 m) and of the other D7 players' mean x |
| A1 hold shape | we have it, someone else is on it | as D1 |
| A2 support | as A1 | 8–15 m from our carrier, no opponent within 1.5 m of the passing line |
| A3 width | as A1 | within 5 m of the touchline on the anchor's side (y > 0: left) |
| A4 run in behind | as A1 | onside within 3 m of their offside line, or beyond it running forward at > 3 m/s. Channel = the anchor's y |
| T2 recover | first 5 s after we lose it | **strict:** within 5 m of his defensive spot and goal-side of the ball, or sprinting toward it (≥ 5 m/s, within 45°). Closing in at 1 m/s does not count |
| Keeper D1 | ball not ours | within 3.7 m of the centre of our goal line (no shift) |
| Keeper D8 sweep | ball not ours, in our half | ≥ 10 m off his line and behind our line, or the ball is loose behind our line |
| Keeper A1 | as A1 | within the radius (default 6 m) of his spot, shifted 10 % toward the ball (at most 5 m) |
| Keeper A2 | as A1, and our carrier in our half | behind the carrier, 10–35 m from him, ≤ 20 m from goal, no opponent within 2 m of the passing line |

The numbers are constants at the top of `duties.py`. D1, D2, D4, D7, D8, A2 and A3 reuse the duty lab's classes; Mark and A4 are re-written with the ×10 velocity rule.

**Keeper plug-in (G).** `OutfieldEnv(..., keeper_check=fn)`, with `fn(view, slot, instruction) -> True | False | None`. It scores slot 0 while his defending duty is D0 and they have the ball (`duty_active` = `"GK_check"`): True gives 1.0, False 0.0, None NaN.
- **Arguments:** `view` is the raw left-team observation with the possession memory as owner, and `instruction` is his decoded block.
- **Returning None** on steps where the check doesn't apply (no shot coming) keeps those steps out of "not met".
- **With `VecEnv`,** pass a module-level function so it can be sent to the worker processes.

**`reset(seed=s)` replays game *s* exactly** on a fresh engine. `reset()` with no seed starts the next game on the same engine. A finished game in `VecEnv` resets by itself. Its last observation is in `infos[k]["final_obs"]`.

## 7. Speed

Measured with `python -m outfield.env.bench` on a 10-core Mac (4 performance cores), with random valid actions:

| Scenario | 1 game | 8 games in parallel (total) |
|---|---|---|
| `11_vs_11_easy_stochastic` | ~310 steps/s | ~1,180 steps/s |
| `outfield_3v3` | ~560 steps/s | ~1,940 steps/s |

**Where the time goes.** The wrapper's own work is about 10% of a step. The rest is the engine plus the game's Python layer.

**What this machine can and can't tell you.** Scaling stops at the performance-core count, so it says little about a many-core cloud machine. Rerun the benchmark there before planning hours (CONTEXT §9).

## 8. Not in v1

- Our team on the right (mirroring).
- Opponents other than the game's AI (the scripted team, self-play).
- Outcome scoring for ball-winning duties (balls won, time to win), and checks for non-v1 duties (NaN for now).
