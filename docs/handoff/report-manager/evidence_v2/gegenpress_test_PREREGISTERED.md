# Gegenpress test: pre-registration (2026-12-08, written and agreed by Tejas before any counted match)

Script: `manager/gegenpress_test.py`. Engine: `ops/local/lib_style1` (set_high_line released in our
third; habits short_passer pull 0.6, long_baller pull 0.2), inert check vs the previous build:
`INERT: identical`. Game AI 0.95 v 0.95, `11_vs_11_stochastic`, engine keepers, full matches.
Gegenpress = own-half dial 0.30 / 0.35 + set_high_line(65 m, 0.25, 22 m) + set_press(3, 50 m, 10 m),
cover 0.3, slides off (chosen on spare-seed screens 10701-10724, runs/high_line_screen). Smoke on seed
10700 (not counted). Every arm on every seed; paired by seed; mean ± SE over matches.

## Pass mark 1 (high-line lever + press as a style: L3), seeds 10761-10800, theirs default
Gegenpress minus default. PASS if all:
1. back line height (line_height_def_m) higher by > 2 SE;
2. regains in their half per match higher by > 2 SE;
3. team length (team_length_def_m) not higher by > 2 SE;
4. xG against not higher by > 2 SE;
5. xG for not lower by > 2 SE.
Reported, not pass marks: goal difference, possession, won back within 10 s, distance to carrier.

## Pass mark 2 (style test against human habits), seeds 10801-10840
Arms: ours {default, gegenpress} x theirs {short_passer, long_baller}. Net = xG for - xG against.
Gain(habit) = net with gegenpress - net with default, per seed.
- (a) Gain(short_passer) > 0 by > 2 SE.
- (b) Gain(short_passer) - Gain(long_baller) > 0 by > 2 SE.
(a)+(b): gegenpress answers the short passer and its edge depends on the habit (the manager has
something to learn). (a) only: better against both alike (no cycle). Not (a): does not answer him.
Control (must be within 2 SE of 0): net of default vs short_passer on 10801-10840 minus on
10841-10880, paired by index.
