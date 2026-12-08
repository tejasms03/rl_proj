# Manager section: everything for Preliminary Report 2 (and after), 2026-12-08

For whoever writes §V-E (Manager), Table IV, Table V and the conclusion. Every number names its
file (paths are in the `rl_marking` checkout, branch `attack-run`; copies of the files are in
`evidence/` in this zip). "Screen" = spare seeds, picks a setting, counts nothing. "Pre-registered"
= pass mark frozen (sha256) before the run. Mean ± SE over matches, paired by seed.

## 0. The story in five lines (for the abstract / intro)

1. Go/no-go: switching whole-team shapes does not pay; one shape (compact) beats the rest.
2. So the manager's levers moved to individual players, built into the engine (each off by default,
   inert-checked), each tested on replayed moments and in whole matches.
3. Most levers make players do the move but do not change xG; we diagnose where each move breaks
   (space, numbers, timing, engine rule) and fix that link.
4. New framing (2026-12-08): the demo opponent is **one human controlling one player**; his team
   keeps the default shape, so he varies only on-ball habits. The manager picks between **styles
   that answer habits**: gegenpress vs a human who keeps the ball, low block + counter vs one who
   goes long. Levers are fixed only as far as a style needs them; xG is the pass mark of the style.
5. First result of that framing: a gegenpress shape built on a new engine lever (high line held
   compact) concedes less xG than the default (screen, −0.36 ± 0.14).

## 1. Corrections to the current draft (Preliminary Report 2)

| draft says | correct / current | source |
|---|---|---|
| Table IV marking "no closer, fail" | marking v4 (right slots): marker 7.58 ± 0.33 m closer after 3 s, within 3 m of his man +0.72 ± 0.02, mean distance 2.82 ± 0.14 m: PASS on movement (40 matches); xG not measured | `evidence/marking_tight_v4_summary.md` |
| overlapping full-back "pass" | passes "does not hurt" (shots against +0.156 ± 0.095) and "full-back goes forward" (+5.0 ± 0.6 m), but does not raise xG: 4 fix rounds, latest xG for −0.019 ± 0.013 vs no overlap (35 matches, screen) | `evidence/overlap_race_summary.md`, HANDOVER §5 |
| "Compact stays the base shape, the manager's choice becomes who runs and how many" | superseded by styles vs human habits (§0 item 4) | this file §4-§6 |
| conclusion: "a manager that assigns roles … on top of compact" | roles by real position whole-match test **FAIL** (pre-registered, 128): shots against −0.141 ± 0.081 (not lower by 2 SE); with mindset anchors xG for vs roles −0.114 ± 0.067 FAIL | `evidence/roles_matches_summary.md` |
| "+0.81 against the AI's default style (16 matches)" for compact | NOT FOUND in DECISIONS.md: the +0.81 there (line 62) is low block vs wing play in the 2026-12-03 style table. Confirm the source before keeping | `docs/DECISIONS.md` line 62 |
| "A manager trained on these styles settled on always-compact within 30 minutes" | source not found in `rl_marking` (DECISIONS / runs). Confirm (maybe another branch) or drop | — |
| Table IV mixes "move happens" and "does not hurt" passes | add a column "what was tested", or split | — |

## 2. Go/no-go checks on the manager (already in the draft; numbers for reference)

- Rule-based team, six presets: shape changed, results did not (0 of 15 pairs > 2 SE).
- Game AI as our team, 7 styles (`manager/style_counter.py` STYLES), 0.95 v 0.95: compact best,
  +0.50 ± 0.11 vs all 7 opponents on sealed seeds (`docs/DECISIONS.md` 2026-12-06).
- Counter-style per opponent vs compact −0.03 ± 0.04 GD; switch by score state −0.06 ± 0.08 (64
  sealed seeds); by strength gap: compact best at every gap: all FAIL (draft Table IV).
- Engine fact found here: `position_*_ownhalf_factor` works opposite to its name (0.15 pushes the
  team up and stretches it, line 55 m, length 46 m, GD −3.1 vs default; 0.85 makes it compact,
  length 21 m) (`docs/DECISIONS.md` 2026-12-03, line 103).

## 3. Per-player levers: where each stands (method: `evidence/METHOD.md`)

Method per lever: write the move as a chain of links → measure each on replayed match moments
(`manager/situation_replay.py`) → the first link that does not move is the break point → name the
cause (space / numbers / timing / engine rule, with the code line) → build fixes as engine options
→ screen → pre-register → whole matches. A lever board prints each lever's chain as a progress bar
(`ops/diag/lever_board.py`, `evidence/lever_bars.md`).

Readiness ladder (agreed 2026-12-08): L0 built (inert) → L1 the player does the move → L2 every link
before xG 🟢, no-harm checks measured and none 🔴 → L3 the same on a pre-registered run. xG is judged
on the style, not the lever.

| lever | what it does | result | where it breaks / cause | readiness |
|---|---|---|---|---|
| `set_runner` | named attacking runner | PASS: winger in behind 5.7% → 18.1% | — | — |
| `set_marking` v4 | named defender on a named attacker | PASS on movement (−7.58 ± 0.33 m, 40) | xG and no-harm not measured | L1 |
| `set_counter` v4 | front three run in behind after a regain | runners +3.29 ± 0.23 m, in behind +0.048 ± 0.017 | breaks at "open lane to a runner" (+0.012 ± 0.013, 38): 7+ of theirs goal-side in 60% of regains (numbers) | L1 |
| press (3 hunters, cover 0.3, no slides) | hunters close the carrier, team pushes up | whole matches PASS on "no harm" (xG for +0.05 ± 0.07, shots against −0.01 ± 0.10, 128) | replay: won back in 10 s +0.02 ± 0.05; ours goal-side of the ball −0.43 ± 0.11 🔴; 4.9 ours v 5.2 theirs near the ball; upstream's own team-press trigger is disabled in the engine (`teamAIcontroller.cpp` line 223) | L1 |
| `set_overlap` + fixes (rounds 1-3b) | full-back overlaps the winger, runs into the box, cross judged by race to landing spot | ball reaches the full-back 5% → 32%; striker in box +0.40 ± 0.12; high balls chosen 4/907 → 61/584 decisions | xG for −0.019 ± 0.013 vs none: the overlap takes the ball from a winger who used to shoot; engine rules found: one attacking runner at a time (`SelectAttackingRunPlayer`), offside hold (`forceNoOffside`, `elizacontroller.cpp:867`), cross rated 0.002 because every defender near the landing spot counts plus 2.5 s (`_GetPassingOdds`) | L1 |
| `set_position_offset` (Aniketh) | move a player's spot | deep striker PASS −13.09 ± 0.74 m; full-back up FAIL +9.49 ± 0.56 (of 15) | `forceNoOffside`: a spot behind their line is offside (target wrong, not lever) | parked |
| sweeper keeper (Aniketh) | keeper sweeps behind the line | rule fires, keeper out only +1.05 ± 0.44 m | hypothesis: keeper's move command pushed last in his queue (`elizacontroller.cpp`) | parked |
| roles by real position + mindset | each player plays his real position | FAIL (pre-registered, 128) | §1 | dropped |
| your-idea mindset (attackers) | attackers think like strikers | FAIL: xG for −0.23 ± 0.06, shots against +0.39 ± 0.12 | 69-90% of shots against within 10 s of a loss | dropped |
| build-up idea | midfielder drops to receive | mid 7 +3.1 ± 0.4 m; open options −0.008 ± 0.015 | does not open passing options | dropped (no style needs it vs one human) |
| **`set_high_line` (new)** | back line may hold high, drop-back scaled, team length capped, released in our third | see §5 | — | L1 (inside gegenpress) |

## 4. The new framing (2026-12-08): styles against a human's habits

- **Opponent.** Demo = a human controls one player of the other team; his other 10 keep the engine's
  default shape (assumption: GRF gives the human no tactics menu). So the opponent varies only in
  on-ball habits: short passing, dribbling, long balls, counters, crosses, long shots.
- **Consequence 1.** Our training opponents (7 team-shape styles, picked from the seed) vary on an
  axis a human cannot change; we need opponents = default shape + one on-ball habit.
- **Consequence 2.** The manager's choice is between styles that answer habits:
  | our style | beats a human who mostly… | levers |
  |---|---|---|
  | gegenpress | keeps the ball (short passes, dribbles) | high line, press, (counter from high regains: dropped for now) |
  | low block + counter | goes long, counters, crosses | deep block (works), tight marking, counter from deep regains |
- **Consequence 3.** Fix the styles; fix a lever only as far as a style needs it. Dropped: roles,
  mindset, build-up, offset full-back, sweeper (comes back only if the high line concedes balls in
  behind).
- **Research question, reframed (proposal):** H2 becomes "a manager that reads the human's habit and
  picks the answering style beats the best single fixed style against a mix of habit opponents".

## 5. Gegenpress: the high-line lever and the first screens

**Engine rule found** (`teamAIcontroller.cpp`, CalculateSituation): the back line is capped at the
offside-trap line, never higher than `startDistance` = 30-50 m from our goal, and drops 20-30 m
behind the ball (`offsetX`); the formation centre moves with the own-half dial. Push the dial up and
the front goes up while the back stays: the 46 m stretch.

**Lever** `set_high_line(side, hold_m, fallback, length_m)`: back line may hold up to hold_m from
goal, the drop-back is scaled by fallback, the formation span is capped at length_m; released (line
and formation height back to upstream) when the ball is within 35 m of our goal. Inert when off
(`INERT: identical` vs the previous build, each version).

**Screens** (game AI 0.95 v 0.95, 24 spare seeds 10701-10724, arm − default; `evidence/high_line_screen_summary.md`):

| measure (want) | old dial only (0.15) | dial 0.30 + lever cap 22 + press | + release in our third (try 3) |
|---|---|---|---|
| back line height (↑), default 43.4 m | +11.4 ± 1.0 | +10.7 ± 1.2 | +7.6 ± 1.7 |
| team length (↓), default 29.5 m | +16.8 ± 0.5 🔴 | −1.7 ± 0.6 | −3.3 ± 0.6 |
| we win the ball higher (↑) | +1.3 ± 2.0 | +10.9 ± 1.7 | +7.5 ± 2.5 |
| regains in their half per match (↑), default 15.5 | — | +7.3 ± 1.2 | +5.9 ± 1.6 |
| xG against (↓), default 0.72 | +2.51 ± 0.21 🔴 | +0.05 ± 0.16 | **−0.36 ± 0.14 🟢** |
| xG for (↑), default 1.03 | −0.57 ± 0.16 🔴 | +0.42 ± 0.22 | +0.25 ± 0.19 |
| possession (↑), default 0.54 | −0.16 ± 0.02 🔴 | +0.10 ± 0.02 | +0.09 ± 0.02 |
| goal difference (↑), default 0.62 | −2.46 ± 0.42 🔴 | −0.08 ± 0.38 | +0.33 ± 0.27 |

Diagnosis that led to try 3: with the carrier in our third, the back four stood +6 m higher and only
~0.4 of ours were goal-side of him (default 1.67): the own-half dial alone does this (+6.9 ± 0.6 m).
Fix: formation height back to upstream once the ball is in our third.
Still breaking: "won back within 10 s of losing it" flat in every arm (default 0.77; try 3
+0.01 ± 0.03); press tuning (4 hunters, line 65 m) did not beat 3 hunters / 50 m. Status: L1, screen
only, not pre-registered.

## 6. Human-habit opponents (signature check, their side, 24 seeds 10731-10754; `evidence/habit_check_summary.md`)

Engine: per-player on-ball style (`SetOnBallStyle`); habits set on all 10 outfield players.
v1 changed only the pass TYPE to the same target (pass length could not move); v2/v3 also pick the
target by distance.

| measure (their side) | short passer v3 | long ball v2 |
|---|---|---|
| pass length (m), none 9.84 | −1.55 ± 0.37 🟢 | +1.36 ± 0.46 🟢 |
| forward share of passes, none 0.59 | −0.062 ± 0.031 (more sideways) | +0.036 ± 0.024 |
| possession, none 0.49 | +0.014 ± 0.029 (flat) | −0.005 ± 0.024 |

Possession does not rise for the short passer (hypothesis: tackles and loose balls decide
possession, not pass choice). Signature accepted on pass length + forward share (2026-12-08).

## 7. Manager design question (parked until the styles are done)

Fixed 10 s decisions vs reacting any time. Agreed direction: keep reflexes in the engine (inside the
style: release the line, counter-press, track a runner); the manager decides on **events** (ball won
or lost in a zone, goal, shot against, or 30 s since the last decision) with a minimum gap (~5 s),
because a style takes seconds to show, the human's habit shows over minutes, and very short decisions
get almost no xG signal. The trainer already handles uneven decision lengths (γ^Δt, `info["dt"]`),
and has `MIN_GAP` / `SWITCH_COST` (`manager/env.py`).

## 8. Next (for the "remaining work" paragraph)

1. Gegenpress: press "won back" link (slides on? hunters' angle), then a pre-registered run.
2. Low block + counter (Aniketh): counter from deep regains, tight marking, to L3.
3. Style duel against habit opponents: gegenpress must beat the short passer and lose to the long
   ball (and low block the reverse), on xG, > 2 SE: the rock-paper-scissors check.
4. Manager trained on habit opponents with event-triggered decisions; ladder vs best fixed style.

## Files in `evidence/`
Copied as they are in `rl_marking` on 2026-12-08 (run summaries, pre-registrations, method, the
lever bars, the hand-over). `decisions_manager_rows.md` = every `docs/DECISIONS.md` row about the
manager, styles and levers.
