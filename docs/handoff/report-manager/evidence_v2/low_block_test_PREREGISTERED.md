# Low-block test: pre-registration (2026-12-08, agreed by Tejas before any counted match)

Script: `manager/low_block_test.py`. Engine `ops/local/lib_style1` (inert-checked). Game AI 0.95 v 0.95,
`11_vs_11_stochastic`, engine keepers, full matches, every arm on every seed, paired by seed,
mean ± SE over matches. Smoke on seed 10700 (not counted).

Low block = own-half dial 0.95, defence depth 0.45 + marking (CB A slot 2 on their striker slot 9)
+ counter on the front three (slots 8, 9, 10), 4 s window + front three held 15 m further forward
while defending (set_position_offset defend (15, 0)). Chosen on spare seeds 10881-10904
(runs/low_block_screen). Gegenpress = as in runs/gegenpress_test/PREREGISTERED.md.

## Pass mark 3 (low block ready as a style), seeds 10905-10944, theirs default
Low block minus default. PASS only if all:
1. xG against lower by > 2 SE;
2. xG for not lower by > 2 SE;
3. back line (line_height_def_m) deeper by > 2 SE;
4. front three's lead on the ball at a regain in our half (front_lead_m) higher by > 2 SE.
Reported only: team length, goal difference, possession, regain height.

## Pass mark 4 (cycle with gegenpress), seeds 10945-10984
Ours {gegenpress, low block} x theirs {short_passer, long_baller}. Edge = (xG for - xG against) with
low block minus with gegenpress, per seed. PASS if edge vs long ball minus edge vs short passer > 0 by
> 2 SE. Reported only: each edge on its own and which style is better against each habit.
Written in advance: if it fails and gegenpress is better against both, these two habits do not give a
cycle; the next step is a through-ball habit, not more tuning.

## Control
Default vs short_passer: net xG on seeds 10945-10984 minus on 10985-11024, paired by order. Must be
within 2 SE of 0.
