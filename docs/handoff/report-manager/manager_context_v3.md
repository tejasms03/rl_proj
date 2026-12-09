# Manager: how the system works now, how we got here, what comes next (context v3, 2026-12-09)

**For:** whoever writes or checks the report (and their AI). It **replaces** `manager_section.md`
and `manager_section_v2.md` as the description of the system. Those two stay useful as evidence
of earlier steps, but where they describe the manager they are outdated (see §8).

**What to do with it:** read the whole report against this file and list every place where the
report still describes an older design, quotes a superseded number, or proposes something already
tested. §8 is a checklist of the inconsistencies we already know about. Do not "fix" numbers from
memory: every number here names the file it comes from. If the report says something this file
does not cover, mark it "not verified" and ask Tejas; do not guess.

**Labels used throughout:**
- **Frozen test** = pass mark written, dated, sha256-frozen and committed before the run, on fresh
  seeds. Only these give verdicts.
- **Screen** = spare seeds, used to pick or diagnose. Counts nothing and must be labelled "screen"
  in the report.
- **Interim** = a run still going; the number will change.
- Numbers are mean ± SE over matches (n = matches), paired by seed when two arms are compared.
  Points: win 3, draw 1, loss 0.
- Marks: 🟢 / 🔴 better / worse beyond 2 SE; ↗🟢? / ↘🔴? a lean under 2 SE; ⚪ under 0.5 SE.
- **Hypothesis** = an explanation not tested. **Proposal** = not decided; Tejas's call.

Paths are in the team repo. Branch `attack-run` unless another branch is named. `rl_mv2` =
branch `manager-v2`; v1 = branch `manager-v1` (Aniketh).

---

## 0. The system in one paragraph (use this for the abstract / intro)

All 11 of our players are controlled by **Google Research Football's own game AI**, running in our
patched engine (keeper: the engine's built-in keeper). We do **not** train the players. We changed
the engine so the team's behaviour can be set from Python through **levers**: one function per
behaviour, e.g. how high the back line holds, how many players press, a player's position offset,
a player's on-ball habit. Combinations of levers make whole-team **styles** (gegenpress, low block,
…). The **manager** is a small neural network trained with PPO (a reinforcement-learning method).
During a match it picks which style our team plays, and it decides when something happens (a goal,
a shot against, the ball won or lost in a dangerous area, or 30 s with nothing). The **opponent**
models the demo: one human controlling one player on a team that otherwise keeps the game AI's
default shape. So in simulation the opponent is the game AI with one **on-ball habit** on all its
outfield players (short passer, long ball, dribbler, quick counter, through ball, crosser). **The
results so far:** one style, **gegen2** (gegenpress plus midfield dropping for second balls), beats
every other style against every habit at every strength. A manager therefore has nothing to gain
by switching, and both trained managers (v1, v2) learned "always play gegen". **V2 = always gegen2**
(frozen). V3 needs new styles that beat gegen2 somewhere, built from where the human habits lose
the ball (the scout, §6.2).

---

## 1. How the design changed: the old proposal vs now

The report's early sections may still describe the **original proposal** (2026-11): an RL-trained
team whose manager gives each player **duties**. That design is no longer the system. Timeline,
each row with its source:

| date | what was decided / found | source |
|---|---|---|
| 2026-11-11 | **Original proposal:** the manager directs players individually with per-player **duties** (defending / attacking / transition) + six team dials; players are RL networks trained to carry out duties; six preset tactics as starting points. v1 pick a preset, v2 edit 1-2 players' duties, v3 archetype swaps | `docs/roles/manager.md` (still says this), `docs/CONTEXT.md` lines 115-116, 158-163 |
| 2026-12-02 | Check first whether tactics change results at all, with a **rule-based team** (scripted duties; the game AI plays the ball) | `docs/DECISIONS.md` lines 17-18 |
| 2026-12-02/03 | Rule-based team: six presets, shape changed but results did not (0 of 15 pairs > 2 SE); the team was also built wrong (zones = kick-off spots); counter-tactic tables failed their confirmations | `manager_section.md` §2; `docs/DECISIONS.md` lines 52, 63-65, 71, 84 |
| 2026-12-03 | **Engine finding:** "AI difficulty" scales every player's stats on that side (0.3 + 0.7 × difficulty), whoever controls them. Fair comparisons set both sides | `docs/DECISIONS.md` lines 97-98 |
| 2026-12-03 | Most of the gap to the hard AI is how our scripted team plays, not player quality → the next step was copying the engine AI (imitation) | `docs/DECISIONS.md` line 99 |
| 2026-12-06 | **Imitation of the AI's moves: dead end** at our inputs (oracle test, pre-registered). Use the game AI itself as our team instead | `docs/DECISIONS.md` lines 126-127 |
| 2026-12-06 | Game AI vs game AI, 7 team styles: picking the style per opponent gains nothing (pre-registered FAIL); one fixed style ("compact") beats the rest | `docs/DECISIONS.md` lines 118-119 |
| 2026-12-07 | **Plan frozen: the manager switches the game-AI team's tactic mid-match** (no duties, no trained players) | `docs/DECISIONS.md` line 128 |
| 2026-12-07/08 | Per-player **levers** built in the engine and tested one by one (marking, runner, counter, press, high line, offsets, …); most make players do the move but do not change xG | `manager_section.md` §3 |
| 2026-12-08 | **New framing:** the demo opponent is one human controlling one player; his team keeps the default shape, so opponents differ only in **on-ball habits**. Styles are built to answer habits | `manager_section.md` §4 |
| 2026-12-08 | Gegenpress and low block pass their frozen tests vs the default team | §4.1 below |
| 2026-12-09 | Manager v1 (Aniketh) trained: collapses to always-gegen | §5.1 |
| 2026-12-09 | gegen2 adopted; manager v2 frozen as always-gegen2; add-ons, score-state rules: no edge | §5.2-§5.5 |
| 2026-12-09 | V2 beats GRF's hard AI (frozen, PASS); scout handed to Aniketh; rendering drops levers unless set after the switch | §6 |

**What is gone from the design** (the report must not present these as the current system):
per-player duties, the duty "instruction block", RL-trained outfield players inside the manager's
team, the rule-based team, the six presets (high press / low block / possession / counter / wing
play / false nine), the "answer sheet", the gated "dhoom" option, scouting by reading a style
label, decisions every fixed 10 s. These belong to the history paragraph or are left out.

**Still running elsewhere in the team, not part of the manager system:** moment policies (Rolando,
Rodrigo: hand a player to a trained policy for a moment; status as of 2026-12-08 in
`evidence_v2/moment_policies_REPORT.md`), keeper v3 (G). The manager's matches use the engine's
built-in keeper (`manager/v2/env.py` docstring). The 2026-12-07 decision "keeper v3 in the
manager's team" (`docs/DECISIONS.md` line 129) is not what the manager env does now.

---

## 2. The match setup (every manager run)

- Engine: patched GRF (`upstream/third_party/gfootball_engine`). Runs import it with
  `PYTHONPATH=<pinned engine>:upstream:.`; current pin `ops/local/engine_habit8` (crosser v4 +
  double-team step-out v2; checked identical on ordinary matches to the previous build).
- Scenario `11_vs_11_stochastic`, full matches: 3000 engine steps. **Units:** 10 steps = 1 s of
  play (players sprint up to about 0.9 m per step, measured 2026-12-09); the match clock shows
  90 min, so minute = step / 3000 × 90.
- Both sides' AI difficulty is set explicitly and asserted after every reset (GRF's defaults are
  unequal: left 1.0, right 0.6). Evaluation strengths (`manager/v2/env.py` `GAPS`):
  weaker 0.5 v 0.95, equal 0.95 v 0.95, stronger 0.95 v 0.5 (ours v theirs). GRF's own "hard"
  level is 0.95.
- Our side = left: game AI on slots 1-10 + built-in keeper, style applied with
  `manager/style_registry.py` `apply_style` (always clears the previous style first).
- Their side = right: game AI with one habit on slots 1-10 (`set_on_ball_style`).
- v2 training only: strength drawn per match, ours and theirs each U[0.4, 1.0]; in half the matches
  one of their outfield players gets all base stats set to one value U[0.3, 1.0] (stands in for the
  human-controlled player) (`manager/v2/env.py` `draw_random`).

## 3. Levers, styles and habits (exact definitions)

### 3.1 Engine levers used by the styles (`upstream/gfootball/env/football_env_core.py`)
`set_team_tactics` (the AI's formation dials), `set_high_line(hold_m, fallback, length_m)`,
`set_press(chasers, line_m, push_m)`, `set_press_cover`, `set_press_slide`, `set_press_window`,
`set_marking`, `set_counter`, `set_position_offset`, `set_on_ball_style`, `set_step_out`,
`set_runner`, `set_mindset`, `set_player_stats`. Each is off by default and checked to change
nothing when off ("inert").

### 3.2 Styles (`manager/style_registry.py`, `STYLES`)

| style | definition |
|---|---|
| default | the engine AI untouched |
| gegen | formation pushed up (own-half dials 0.30 / 0.35), high line `set_high_line(65, 0.25, 22)` (holds about 65 m, drops back slowly, team at most 22 m long, released when the ball is in our third), press `set_press(3, 50, 10)` (3 nearest players press), press cover 0.3, no sliding tackles in the press |
| **gegen2** | gegen + without the ball the holding midfielder (slot 6) 10 m deeper and slots 5 and 7 5 m deeper (picks up second balls) |
| lowblock | deep formation (defending own-half 0.95, depth 0.45), centre-back (slot 2) marks their striker (slot 9), front three (8-10) counter-run for 4 s after a regain and stand 15 m higher when defending |
| lowblock_cp | lowblock + 4 s counter-press after losing the ball |
| lb_trap | lowblock + the front three press only in their third (screen; not adopted) |
| gegen2_keep | gegen2 + all our outfield players on-ball "short passer" (screen; not adopted) |
| gegen2_chase | gegen2 + on-ball "through ball" + full-backs 10 m higher in attack (screen; not adopted) |

Comparison asked for by Tejas (descriptive, not tested): gegen is close to Flick's high line
(high line, short team, aggressive press), but the engine has no stepping offside trap (the line
holds, it does not step up on the pass), and with the ball our players use the engine's default
on-ball play. gegen2 is a more cautious version (midfield sits deeper).

### 3.3 Human habits (opponent) (`elizacontroller.cpp`, `set_on_ball_style` docstring)

| habit | rule in the engine | signature check (their side, habit − none, 24 seeds 10731-10754, screen) |
|---|---|---|
| short_passer | never panic-clears, prefers short, favours near targets | pass length −1.55 ± 0.37 m 🟢 |
| long_baller | prefers long / high balls, favours far targets | pass length +1.36 ± 0.46 m 🟢 |
| dribbler | a pass must be much better than carrying on | carry per possession +11.70 ± 1.18 m 🟢 |
| quick_counter | forward targets for 5 s after a regain | forward share +0.131 ± 0.043 🟢 |
| through_ball | passes to runners heading past their last defender | passes received behind our line +1.75 ± 0.71 🟢 |
| crosser (v4) | wide in the final third → high ball to the box; in their attacking half he steers wide | crosses attempted +2.33 ± 0.59 🟢 (v1-v3 failed) |

Sources: `evidence_v2/habit_check_summary.md`; crosser `runs/habit_check/cross_attempts.md`.

## 4. Styles: results before the manager

### 4.1 Frozen tests vs the default team (their default AI, 0.95 v 0.95)
- **Gegenpress PASS** (40 seeds 10761-10800): back line +7.97 ± 1.16 m, regains in their half
  +7.68 ± 1.05, xG against −0.377 ± 0.118, xG for not lower (+0.18 ± 0.14); goal difference
  +0.45 ± 0.28 (reported, not a pass mark) (`runs/gegenpress_test/summary.md`).
- **Low block**: xG against −0.60 ± 0.11 🟢 but the test FAILed on one check later judged a design
  mistake; corrected test never run (`manager_section_v2.md` §4).

### 4.2 gegen2 vs gegen (screen, 264 matches, spare seeds 11101-11124)
Pooled over habits and gaps (n=240 pairs): xG against **−0.152 ± 0.039 🟢**, points +0.071 ± 0.112
⚪, net xG +0.079 ± 0.071 (recomputed 2026-12-09 from the screen's match files with
`manager.second_ball_screen`; table per habit × gap in `runs/second_ball_screen/summary.md`).
Points never 🔴 in any cell → adopted as part of the style (add-on rule, §7.2).

### 4.3 Every style vs every habit at every strength (screen, data for manager v2 C)
1080 matches, seeds 15001-15020 × 18 habit × gap combos × 3 styles (`runs/manager_v2/reader/summary.md`,
branch `manager-v2`). Points vs always-gegen2 per habit (n=60 each): low block + counter-press −0.07 to
−0.40, default −0.28 to −0.68. **No style beats gegen2 against any habit.** When weaker, low block
concedes less (xG against −0.17 ± 0.05, n=120) but loses points (−0.29 ± 0.12).

## 5. The manager

### 5.1 Manager v1 (Aniketh; `docs/manager_v1/REPORT.md` on `manager-v1`)
- **Choices:** default, gegen, lowblock_cp. **Opponents:** 5 habits × 3 strengths.
- **Decisions are event-triggered**: goal either side, shot against, ball won/lost in open play in
  our third (x < 35 m) or theirs (x > 70 m), at least 5 s (50 steps) after the last decision; else
  after 30 s (300 steps). About 18 decisions per match. (An earlier fixed-10 s version was stopped at
  update 2 and is not used.)
- **Observation (13 numbers):** goal difference, time, current style (3), and opponent signals from
  play: carry per spell, passes per spell, quick forward share, through passes, possession both
  sides, shots both sides. **Never** the habit name, strength or seed.
- **Learning:** PPO, policy and value nets 64 × 64 (tanh), lr 3e-4, clip 0.2, entropy 0.01.
  Reward = match points at full time only; each decision's return = gamma^(steps to the end) × points,
  gamma 0.9997 per step. 100 updates × 30 matches = 3000 matches (seeds 15001-15799).
- **Result (screen, seeds 15800-15899):** the trained policy picks gegen at **all 1881** decisions
  = always-gegen (+0.00 ± 0.00 points). The shuffled-observation control learned the same drift. It
  beats always-default (+0.41 ± 0.15 points 🟢) and always-lowblock_cp (+0.19 ± 0.14).
- **Hand rules (Aniketh's screen):** low block when ahead after 60 min: +0.04 ± 0.03 points vs
  always-gegen (n=100); low block played in 52-54 of the 100 matches but changed the result in only 2 (after 60 min) or 5 (whenever ahead) (`docs/manager_v1/REPORT.md` §7b).
- **Hypothesis (his):** full-time points are too sparse a signal for ~18 decisions per match; and the
  styles leave little to gain by switching.

### 5.2 Manager v2 (Tejas; branch `manager-v2`, `docs/manager_v2/`)
Planned changes (picked 2026-12-09 morning from a rated fix list): gegen2 replaces gegen, crosser
habit added, random strength in training, observation +2 (`their_pass_len_m`, `their_crosses`;
15 numbers), denser reward option. What happened:
- **v2a (dense net-xG reward)**: stopped at update 14 by Tejas's choice: low block always loses
  net xG to gegen, so that reward points at always-gegen2 (hypothesis).
- **C (habit reader + style table)**: a softmax regression reads the habit from play. Held-out
  accuracy 0.39 (chance 0.17); 0.84-0.92 after 45 min when it is confident (p > 0.6); the dribbler
  is read best (558 of 673). The style table (rule written before the run: replace gegen2 only if
  better by > 1 SE) chose **gegen2 for every habit** (§4.3). So manager C = always gegen2.
- **Frozen v2 = always gegen2** (`docs/manager_v2/RESULT.md`). The reader is kept for when a style
  beats gegen2 somewhere.

### 5.3 Add-ons per weak spot (screens, `runs/v2prep_screen/summary.md`, `confirm.md`)
1584 matches, spare seeds 11101-11124, every add-on vs its base style over all 6 habits × equal /
weaker: A crosser answers (gg_second, lowblock_cp), B midfield double-teams the carrier (lb_double2),
C lb_trap, D full-backs mark wingers (lb_markwing). **0 of the 🟢 cells confirmed** on fresh seeds
11125-11148. lb_double2 was 🔴 overall (points −0.44 ± 0.13 equal, −0.38 ± 0.10 weaker, n=144).

### 5.4 Score-state styles (screen, `runs/manager_v2/style_search/`, 1080 matches, seeds 15021-15040)
Pre-registered read-out (`docs/manager_v2/STYLE_SEARCH.md`): points in matches where the rule played,
🟢 beyond 2 SE needed.
- keep the ball when ahead (gegen2_keep): played in 214 of 360; points +0.02 ± 0.05 ⚪; xG for
  +0.07 ± 0.05, xG against −0.04 ± 0.02 (leans) → **no edge**. Hypothesis: when gegen2 leads the
  match is already won (stronger: +0.04 ± 0.03, n=106).
- chase when behind from minute 60 (gegen2_chase): played in only 49 of 360; points +0.08 ± 0.12
  → **no edge**; too few matches where gegen2 trails late.

### 5.5 What the manager results mean
With the current styles, a manager has nothing to exploit: gegen2 is best everywhere we measured.
The research question becomes "find styles that beat gegen2 in some situation, then teach the
manager when to call them". That is the V3 pipeline (§7).

## 6. Running now / handed out (2026-12-09)

### 6.1 Is our team better than GRF's own hard AI? (frozen test, DONE: PASS)
`runs/vs_plain_ai_test/PREREGISTERED.md` (frozen 2026-12-09, commit abb6785; results f82e65a,
`runs/vs_plain_ai_test/summary.md`). Both sides the game AI at 0.95 (GRF's "hard"); opponent plain (no
habit, no style); ours: plain, gegen, gegen2 (= V2); seeds 16201-16400, 200 per arm, 600 matches.

| ours vs GRF hard AI (n=200) | W / D / L | points per match | net xG |
|---|---|---|---|
| plain (same AI) | 59 / 76 / 65 | 1.26 ± 0.08 | +0.07 ± 0.06 |
| gegen | 107 / 64 / 29 | 1.93 ± 0.08 | +0.90 ± 0.05 |
| gegen2 (V2) | 111 / 75 / 14 | 2.04 ± 0.08 | +1.06 ± 0.06 |

Paired by seed, arm − plain: gegen points +0.66 ± 0.12 🟢, net xG +0.82 ± 0.08 🟢, xG against
−0.44 ± 0.04 🟢; **gegen2 points +0.78 ± 0.11 🟢, net xG +0.99 ± 0.08 🟢, xG against −0.62 ± 0.04 🟢**.
**P1 and P2 PASS for both.** Control (plain v plain goal difference) −0.06 ± 0.08: OK. (At 32 seeds the
control read −0.44 ± 0.18 with level xG: finishing luck that evened out; reported here so nobody quotes
the early number.) gegen2 − gegen on the same seeds (reported, not a pass mark; computed from `matches.jsonl`): points
+0.12 ± 0.11 ⚪-lean, net xG +0.17 ± 0.08 🟢, xG against −0.17 ± 0.03 🟢 (second balls cut chances against the
plain AI too).

### 6.1b Rendering (found 2026-12-09; matters for the demo)
GRF's first `render()` on a match that has started saves the state, swaps in a new engine and restores
the state (`football_env_core.py` lines 721-733). Our levers (styles AND the opponent's habits) are not
part of that state, so they are **silently dropped**. Switch rendering on first (or create the env with
rendering on), then apply styles. Done that way, a rendered match equals the unrendered one step for step
(seed 16217, gegen2, all 3000 steps identical; `ops/diag/engine_video.py`, commit bb9ba0c). Rendering does
not change how the team plays. The same applies after any `set_state` (replays): re-apply the style
(`grf_tools/play_gamepad.py --ai-style`, commit 3907258, does this). Also: with added time on, the engine
changes `second_half` / `game_duration` mid-match; a replay from before that point fails the engine's
scenario check and crashes the game (`main.cpp` line 226). Play with `--no-injury-time` until fixed.

### 6.2 Scout: where the human habits lose the ball (handed to Aniketh, branch `scout`)
First look (screen, 576 saved matches, `runs/habit_weakness/summary.md`), per match vs gegen2:
- the dribbler loses the ball most (31.1 ± 1.0), most in his own third (11.5 ± 0.7), and gives us
  the most shots from it (4.85 ± 0.44 within 15 s);
- the long ball loses it least (24.5 ± 0.8) and gives us the fewest shots (2.12 ± 0.39);
- against our low block, the crosser loses 13.4 ± 0.8 balls per match in our third.

The scout (`manager/scout.py`, `scout_report.py`, `scout_check.py`, `ops/scout_loop.sh`;
`docs/handoff/scout/`) plays every habit vs gegen2 and lowblock_cp at 3 strengths, seeds
20001-20200 (7200 matches). It logs every ball lost (where, how, pressure, possession time, shot
after it) and where they enter our third. The report gives each habit's weak spots and safe
routes. Pass marks are proposals (Tejas's call). It has not started yet on Aniketh's machine.

## 7. The pipeline for the next version (V3)

1. **Find where each habit is weak** (scout, §6.2).
2. **Design counter-styles** from those weak spots. Candidates (hypotheses, untested): against the
   crosser, a low block that breaks fast down the flank the cross came from; against
   through-ball / quick-counter / long-ball passes, a midfield that sits in the passing lanes; the
   press already exploits the dribbler and short passer.
3. **Screen each candidate against its base style over every habit × gap** (the add-on rule, 7.2),
   on spare seeds.
4. **Confirm every 🟢 cell on fresh seeds.**
5. **Situation cards** for what survives: where it pays (score, time, strength), what it costs
   elsewhere, verdict.
6. **Retrain the manager** only once some style beats gegen2 somewhere: the reader (v2 C) or PPO,
   with the confirmed styles as choices.
7. **Final manager test** (pre-registered, fresh seeds; see §8 item 8 on the seed range).
Also open: a stepping offside trap (engine patch, proposal) to get closer to a Flick-style line.

### 7.1 Version gate (Tejas's rule)
Before training any new manager version: a fix list rated "vN must / could be vN+1 / not
important", and Tejas picks.

### 7.2 Add-on rule (Tejas's rule, 2026-12-09, the way second balls were adopted)
Test each add-on / variant against its base style over every habit × gap:
- no 🔴 anywhere (points or net xG) → part of the style for good;
- 🔴 somewhere but 🟢 somewhere (points, net xG or xG against) → a manager option, called where 🟢,
  with a situation card;
- no 🟢 → out. 🟢 cells are re-run on fresh seeds before they count.

## 8. Known inconsistencies to check in the report and older docs

1. **Duties.** Any text describing per-player duties, an instruction block, duty checks, RL-trained
   players carrying out instructions, or "v2: edit 1-2 players' duties" describes the 2026-11
   proposal, not the system. `docs/roles/manager.md` still says this (lines 9-32).
2. **The six presets** (high press, low block, possession, counter, wing play, false nine) and the
   rule-based team: superseded twice: first by game-AI team styles (2026-12-06), then by
   lever-built styles (2026-12-08).
3. **Fixed 10 s decisions.** `manager_section_v2.md` §1 says v1 "handed over with fixed 10 s
   decisions". Wrong as of the v1 that was trained: v1 decides on events (§5.1).
4. **"Low block beats a human who goes long / gegenpress beats one who keeps the ball"**
   (`manager_section.md` §4 table) and **"which style is best leans by the opponent's habit"**
   (`manager_section_v2.md` §0 item 5, §5): superseded. No cycle in the frozen test; with gegen2 no
   style beats it against any habit (§4.3).
5. **"The manager's job is to read the game and switch style"** (`manager_section_v2.md` §0 item 6):
   still the aim, but the result so far is that switching gains nothing with the current styles
   (§5).
6. **H2 wording.** The early research question (a manager that changes instructions mid-match
   beats the best fixed tactic) is answered "not with the styles we have": both managers = always
   one style.
7. **Next-steps lists** in `manager_section.md` §8 and `manager_section_v2.md` §8 are done or
   replaced: v1 trained (collapsed), add-ons screened (none confirmed), low block's corrected test
   never run.
8. **Final-test seeds.** The v1 brief calls seeds 9001-9256 "the final manager test, pre-registered".
   No pre-registration for that test exists in `runs/`. Seeds 9001-9128 were already played by the
   effect census on 2026-12-08 (`runs/effect_census`, 512 matches, lever test, compact team). For a
   final test on fresh seeds, use 9129-9256 or a new range (proposal, Tejas's call).
9. **Keeper.** `docs/DECISIONS.md` (2026-12-07) says keeper v3 in the manager's team; the manager env
   uses the engine's built-in keeper.
10. **"Better than the hard AI"**: now shown on results too (§6.1, frozen, n=200): gegen2 +0.78 ± 0.11
    points vs the plain AI. Older text quoting only gegenpress's +0.45 ± 0.28 goal difference (40 seeds,
    a lean) is superseded.
11. **Numbers quoted from screens as results.** Every number from spare seeds must say "screen".
12. Unsourced claims flagged before (`manager_section.md` §1): "+0.81 against the AI's default style"
    and "a manager trained on these styles settled on always-compact within 30 minutes". The second
    now has a real counterpart: v1 settled on always-gegen (§5.1).

## 9. Open decisions (Tejas)
- Scout pass marks (`docs/handoff/scout/brief.md` §4).
- Final-test seed range (§8 item 8).
- Low block's corrected frozen test: run or drop.
- Whether the stepping offside trap goes in.

## 10. Files (copies in `evidence_v3/` in the zip)
`manager_v1_REPORT.md`, `manager_v2_RESULT.md`, `manager_v2_PLAN.md`, `STYLE_SEARCH.md`,
`reader_summary.md`, `style_search_summary.md`, `second_ball_screen_summary.md`,
`v2prep_screen_summary.md`, `v2prep_confirm.md`, `habit_weakness_summary.md`,
`vs_plain_ai_PREREGISTERED.md`, `gegenpress_test_summary.md`, `cross_attempts.md`,
`style_registry.py`, `roles_manager.md` (the outdated role description, for comparison).
