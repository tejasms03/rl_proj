# gegen2_wing: pass marks (written 2026-12-09, before any counted match)

Style (manager/style_registry.py): gegen2 + wingers (slots 8, 10) and full-backs (1, 4) on-ball "crosser"
+ full-backs 10 m higher in attack. Defence identical to gegen2. Engine ops/local/engine_jockey7,
RL_OFFSIDE_AWARE=2. Smoke match (seed 11201, not counted): crosses for 4 vs 0.

## 1. Against every habit (manager/wing_screen.py), gegen2_wing minus gegen2, paired by seed
Seeds 11201-11224; 6 habits x gap {equal, weaker}; their habit on all outfield players.
- Signature first: crosses for must be 🟢 (> 2 SE up) pooled over habits in both gaps; if not, the style is
  not wing play and nothing below is read.
- Add-on rule (Tejas, 2026-12-09): no 🔴 beyond 2 SE on points or net xG in any cell -> part of the style
  (candidate to replace gegen2); 🔴 somewhere and 🟢 somewhere (points, net xG or xG against) -> a manager
  option, only where its 🟢 cell is 🟢 again on fresh seeds 11225-11248; no 🟢 anywhere -> out.

## 2. Against the human bot v2 (manager/human_bot_screen.py --mode tactics --tactics gegen2_wing)
Seeds 19201-19240, paired with the gegen2_last rows of runs/human_bot/tactics.jsonl (same seeds, same bot).
Barca goal difference, gegen2_wing minus gegen2_last: better against a human-like opponent if > 2 SE;
worse if < -2 SE; otherwise no difference shown. Win and loss rates reported, not marks.

## Addendum (2026-12-09, before any `wing` match): wing play as a style of its own
Tejas: wing play is a style, not a gegen2 add-on. `wing` = engine's own defence (no press) + attacking width
1.0 (engine default 0.9) + wingers and full-backs "crosser" + full-backs 10 m higher in attack.
Same seeds, habits, gaps and engine as section 1.
- Signature: crosses for 🟢 vs default pooled, both gaps; else not read.
- wing − default, by the add-on rule of section 1 (default is its base; confirmation on 11225-11248).
- wing − gegen2 head-to-head (gegen2 rows of section 1, same seeds): reported, and wing "beats gegen2"
  in a cell only if points > 2 SE there and again on the fresh seeds.
- Against human bot v2: wing − gegen2_last, same rule as section 2.
Note (gegen2_wing, first 9 pairs, short passer equal, seen before writing this): points -1.33 ± 0.53,
crosses not up. Section 1 is unchanged and runs to the end.

## Stopped (2026-12-09): gegen2_wing screen stopped at 54 of 576 matches by Tejas's choice ("wing as its own
style"); not counted, nothing read from it beyond the note above. Sections 1-2 are void; the `wing` addendum runs.

## Re-ordered (2026-12-09): Tejas only cares how a style does against human players. The wing habit screen
(wing − default over AI habits) stopped at 12 matches, not counted. Only the bot part of the wing addendum runs:
wing − gegen2_last against human bot v2, seeds 19201-19240, rule of section 2.

## Addendum 3 (2026-12-09, before any counted wing_cover match): rest defence for wing play
Tejas: when Cancelo goes, Rodri covers. wing_cover = wing + while we have the ball the holding mid (6) 12 m deeper
and the centre-backs (2, 3) 8 m wider. Shape check (seed 19201, not counted): CBs 9 -> 21 m apart, holding mid
6 m behind them (with -25 m he sat 13 m behind: too deep, so -12 kept).
Against human bot v2, seeds 19201-19240, xG recorded, paired:
- Fix works if bot xG (xG against) of wing_cover − wing is < 0 beyond 2 SE.
- Reported: net xG and goal difference vs wing and vs gegen2_last (better/worse beyond 2 SE).

## Addendum 4 (2026-12-09, before any wing_cp match)
wing_cover result (40 paired vs wing, bot): your xG against +0.15 ± 0.12, mark (< 0 beyond 2 SE) NOT met; the rest
defence did not cut the bot's chances. Tejas: "wing play with press as soon as we lose". wing_cp = wing + the
counter-press of lowblock_cp (3 nearest press for 4 s after losing the ball, set_press(3, 50, 0), window 4 s).
Against human bot v2, seeds 19201-19240, paired:
- Fix works if bot goals of wing_cp − wing < 0 beyond 2 SE (goals, not detector xG: the shot detector misses
  shots on the run, found 2026-12-09).
- Reported: goal difference vs wing and vs gegen2_last (beyond 2 SE), bot shots, win / loss rates.
