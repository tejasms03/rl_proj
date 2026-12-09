# Manager section, update 2 (2026-12-08, late): everything since `manager_section.md`

For whoever writes the Manager section, its tables and the conclusion of the report. Replaces §4-§8
of `manager_section.md` (keep its §1-§3: go/no-go and per-player levers are unchanged). Every number
names its file; copies are in `evidence_v2/` in this zip (paths in the `rl_marking` checkout, branch
`attack-run`). **"Frozen test"** = pass mark written, dated and sha256-frozen before the run, fresh
seeds. **"Screen"** = spare seeds, picks or diagnoses, counts nothing: label it as a screen in the report.
Mean ± SE over matches, paired by seed. Points: win 3, draw 1, loss 0.

## 0. The story in six lines (abstract / intro)

1. The demo opponent is one human controlling one player; his team keeps the default shape, so
   simulated opponents vary only in **on-ball habits**.
2. We built two whole-team **styles** from per-player engine levers: **gegenpress** (high line held
   compact, 3-player press) and **low block** (deep shape, marking, counter runs).
3. Gegenpress passed its frozen test against the default (line +8 m, regains in their half +7.7,
   xG against −0.38).
4. Low block concedes least and attacks least; in screens it loses fewest matches when we are the
   weaker side (21% vs gegenpress 36%), mostly by drawing.
5. Which style is best leans by the opponent's habit (screen): low block vs long balls / short
   passing, gegenpress vs dribbling / quick counters / through balls.
6. So the manager's job is to read the game (score, time, the opponent's habit) and switch style;
   styles can now be switched mid-match cleanly, and v1 manager training has been handed over.

## 1. Corrections to `manager_section.md` (first version)

| first version says | current | source |
|---|---|---|
| §0.5 / §5: gegenpress xG against −0.36 ± 0.14 (screen) | superseded by the frozen test: −0.377 ± 0.118 (n=40) | `evidence_v2/gegenpress_test_summary.md` |
| §4 table: gegenpress beats a human who keeps the ball, low block one who goes long | frozen test pass mark 2 and 4: **no cycle** between short passer and long ball (gegenpress better against both alike; low block's edge differs by +0.292 ± 0.182, not > 2 SE). The leans appear with the newer habits (§5, screen) | `evidence_v2/gegenpress_test_summary.md`, `evidence_v2/low_block_test_summary.md` |
| §8.2 "low block + counter (Aniketh)" | low block done on Tejas's machine (§4); Aniketh now trains the v1 manager (§8) | — |
| §7 event-triggered decisions | v1 handed over with fixed 10 s decisions (simplest first); events stay a v2 option | `docs/handoff/manager-v1/brief.md` |

## 2. Gegenpress: frozen test (pre-registered, commit e8801c9; results 7068c9b)

Gegenpress vs default, their default AI, equal strength 0.95 v 0.95, seeds 10761-10800 (40 pairs = 80
matches). Style: dial 0.30 / 0.35, `set_high_line(65, 0.25, 22)`, `set_press(3, 50, 10)`,
`set_press_cover(0.3)`, no press slides.

| measure (want) | gegenpress − default | pass mark |
|---|---|---|
| back line height, m (↑) | +7.97 ± 1.16 (40) 🟢 | higher > 2 SE |
| regains in their half per match (↑) | +7.68 ± 1.05 (40) 🟢 | higher > 2 SE |
| team length, m (↓) | −3.50 ± 0.36 (40) 🟢 | not longer |
| xG against (↓) | −0.38 ± 0.12 (40) 🟢 | not higher |
| xG for (↑) | +0.18 ± 0.14 (40) 🟢 | not lower |
| goal difference (↑) | +0.45 ± 0.28 (40) | reported |
| possession (↑) | +0.088 ± 0.017 (40) | reported |
| won back within 10 s (↑) | +0.015 ± 0.018 (40) | reported |

**Pass mark 1: PASS.** Pass mark 2 (another 40 seeds, 10801-10840): xG gain over default +0.91 ± 0.21
vs short passer, +0.78 ± 0.17 vs long ball; difference +0.13 ± 0.29 → better against both alike, no
cycle. Control (default vs short passer on two seed sets) within 2 SE, as it should be.

## 3. Human-habit opponents (signature screen, their side, 24 seeds 10731-10754)

Each habit is set on all 10 of their outfield players (`set_on_ball_style`). "Signature" = the habit
changes what it should, > 2 SE vs no habit (`evidence_v2/habit_check_summary.md`):

| habit | signature measure (their side) | habit − none |
|---|---|---|
| short passer (v3) | pass length, m | −1.55 ± 0.37 🟢 |
| long ball (v2) | pass length, m | +1.36 ± 0.46 🟢 |
| dribbler | carry per possession, m | +11.70 ± 1.18 🟢 |
| quick counter | forward share of passes within 5 s of a regain | +0.131 ± 0.043 🟢 |
| through ball (v2) | passes received beyond our last defender | +1.75 ± 0.71 🟢 |
| crosser (v1-v3) | crosses attempted per match | v3 +0.75 ± 0.49 🔴 not > 2 SE: parked |

Engine fact behind the crosser failure (and two other failed attempts): a bonus added *after* the
engine's pass filters never reaches targets those filters drop (`elizacontroller.cpp`,
`tacticalImprovementThreshold` / `passThreshold` / `passMinimum`).

## 4. Low block

**Frozen test (commit 3b9cd2a; results 612ddb6)**, low block vs default, their default, 40 seeds
10905-10944: xG against −0.60 ± 0.11 🟢, xG for not lower (−0.09 ± 0.13) 🟢, back line deeper
−8.43 ± 0.68 🟢, goal difference +0.83 ± 0.21 (reported); **FAIL** on "front three's lead on the ball
at a regain higher" −8.79 ± 0.57 🔴. That check was a design mistake (compared with the default
instead of the deep block without outlets; a deep shape always has its front three further from the
ball). The verdict stands as FAIL; a corrected pre-registration is pending (Tejas).
Pass mark 4 (cycle vs short passer / long ball): FAIL, +0.29 ± 0.18 (n=40).

**Why it does not attack (diagnosis on the screen matches, `evidence_v2/attack_chain_summary.md`,
`evidence_v2/attack_zones.md`):** after a regain in our half, low block is as good as gegenpress at
every link (still ours after 2 s, middle third, final third), e.g. equal strength: reaches the middle
third +0.080 ± 0.037, n=70 pairs. The gap is **where the ball is won**:

| per match, weaker side (0.5 v 0.95), n=72 pairs | gegenpress | low block | low block − gegenpress |
|---|---|---|---|
| balls won in their third | 9.71 | 1.72 | −7.99 ± 0.59 |
| shots after those regains | 1.67 | 0.29 | −1.38 ± 0.16 |
| shots after a regain in our own third | 0.03 | 0.04 | +0.01 ± 0.03 |
| all shots | 2.60 | 0.61 | −1.99 ± 0.20 |

About 70% of the shot gap comes from regains in their third at every strength.

**Fixes tried (screens):**
- Short outlet after a deep regain (engine prototype): the outlet's short pass was under 10% safe in
  101 of 110 checks; even forced, it changed 5 of 564 regains (`evidence_v2/outlet_screen_RESULT.md`).
- 4 s counter-press on top of low block, 288 matches (`evidence_v2/lb_counterpress_screen_summary.md`):
  defence holds (xG against ±0.02), balls won in their third +0.57 ± 0.34 (weaker) and +1.22 ± 0.51
  (equal), net xG vs gegenpress still −0.33 ± 0.10 (weaker) / −0.38 ± 0.14 (equal).

## 5. Styles × habits × strength (screens, seeds 11101-11124)

**Strength gap** (dribbler, quick counter, through ball pooled, n=72 matches per row;
`evidence_v2/style_gap_screen_summary.md`, `lb_counterpress_screen_summary.md`):

| strength (ours v theirs) | style | xG for | xG against | net xG | win / draw / loss |
|---|---|---|---|---|---|
| weaker 0.5 v 0.95 | gegenpress | 0.93 | 0.65 | +0.28 ± 0.10 | 38 / 26 / 36 % |
| | low block + counter-press | 0.26 | 0.31 | −0.05 ± 0.05 | 18 / 61 / 21 % |
| | low block | 0.22 | 0.31 | −0.09 ± 0.05 | 12 / 62 / 25 % |
| | default | 0.57 | 1.22 | −0.65 ± 0.09 | 7 / 38 / 56 % |
| equal 0.95 v 0.95 | gegenpress | 1.42 | 0.37 | +1.05 ± 0.10 | 61 / 31 / 8 % |
| | low block + counter-press | 0.90 | 0.23 | +0.67 ± 0.08 | 58 / 35 / 7 % |
| | default | 0.91 | 0.69 | +0.22 ± 0.10 | 36 / 32 / 32 % |
| stronger 0.95 v 0.5 | gegenpress | 1.77 | 0.19 | +1.58 ± 0.09 | 86 / 10 / 4 % |
| | low block | 1.31 | 0.04 | +1.27 ± 0.07 | 74 / 25 / 1 % |
| | default | 1.63 | 0.35 | +1.28 ± 0.11 | 79 / 11 / 10 % |

Gegenpress has the best net xG at every strength; low block loses fewest matches when weaker.

**By habit, equal strength** (24 seeds each, `evidence_v2/style_habit_screen_summary.md`):

| their habit | net xG low block − gegenpress | points low block − gegenpress | xG against low block − gegenpress |
|---|---|---|---|
| long ball | +0.03 ± 0.20 | +0.42 ± 0.37 | −0.24 ± 0.10 |
| short passer | −0.21 ± 0.23 | +0.21 ± 0.32 | −0.20 ± 0.10 |
| dribbler | −0.38 ± 0.16 | −0.38 ± 0.33 | −0.16 ± 0.08 |
| through ball | −0.59 ± 0.22 | −0.21 ± 0.32 | −0.08 ± 0.09 |
| quick counter | −0.68 ± 0.22 | −0.58 ± 0.29 | −0.13 ± 0.11 |

Leans (only quick counter on points reaches 2 SE): low block for long balls and short passing,
gegenpress for dribbling, through balls and quick counters. This is the choice the manager learns.

## 6. Switching styles mid-match (`evidence_v2/style_switch_check.txt`)

`manager/style_registry.py` defines each style as setter calls (`apply_style` clears the old style
first). Check: kick-off via the registry identical to the saved screen match (2 of 2); every
mid-match switch identical to a fresh environment given only the new style (12 of 12); control
(switch without clearing) differs, so the check can see leftovers. **ALL PASS.**

## 7. Moment policies (Rolando, Rodrigo; `evidence_v2/moment_policies_REPORT.md`)

- A, hand a player from the AI to a trained policy and back mid-match: PASS (inert, clean handback).
- C, `Aggressive_MF` as low block's carrier, frozen test (40 matches, 436 regains): FAIL: final
  third reached −0.083 ± 0.023, ball lost +0.139 ± 0.020 (85% of deep regains have an opponent within 2 m).
- D, set pieces: stopped: our free kicks in their half 0.19 ± 0.05 per match, worth ~0.02 xG.
- B, counter-press hunters (Rodrigo): engine baseline wins the ball back within 10 s in 0.83 ± 0.02
  of windows (8 matches, `evidence_v2/hunters_baseline_summary.md`); training next.
- C2, residual carrier after deep regains: training now.

## 8. Next (for "remaining work")

1. **v1 manager** (Aniketh, handed over): every 10 s picks default / gegenpress / low block +
   counter-press from score, time and opponent signals (never the habit name or strength); reward =
   match points; proposed pass mark: points per match manager − always-gegenpress > 2 SE on fresh seeds.
2. **Add-ons per weak spot** (screen running): full-backs mark wingers vs through balls, midfield
   double-teams dribblers, midfield drops for second balls vs long balls.
3. Low block's corrected frozen test (role: lose fewer matches when weaker).
4. The final manager test (pre-registered, seeds 9001-9256).

## Files in `evidence_v2/`
Copies as of 2026-12-08 late: both frozen tests (pre-registration + summary), habit signatures,
style screens (habit, gap, counter-press), attack diagnosis, outlet result, switch check, Rolando's
report, Rodrigo's baseline.
