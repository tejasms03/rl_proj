# Situation replay: offset_v3

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- fb_x_m, attacking - none: +9.488 ± 0.565 -> moved > 2.5 SE

**PASS 🟢** (pass: either primary measure moves by more than 2.5 SE)

| measure | none | home - none | attacking - none | inverted - none | deep_striker - none |
|---|---|---|---|---|---|
| fb_x_m | 1.920 | +0.000 ± 0.000 (40 matches, 240 situations) | +9.488 ± 0.565 (40 matches, 232 situations) | +2.540 ± 0.506 (40 matches, 231 situations) | -0.483 ± 0.532 (40 matches, 223 situations) |
| fb_out_m | 15.491 | +0.000 ± 0.000 (40 matches, 240 situations) | -0.551 ± 0.518 (40 matches, 232 situations) | -7.017 ± 0.774 (40 matches, 231 situations) | -0.950 ± 0.401 (40 matches, 223 situations) |
| st_x_m | 21.669 | +0.000 ± 0.000 (40 matches, 240 situations) | -0.902 ± 0.338 (40 matches, 232 situations) | -0.689 ± 0.343 (40 matches, 231 situations) | -13.088 ± 0.743 (40 matches, 223 situations) |
| side_a | -0.750 | +0.000 ± 0.000 (40 matches, 240 situations) | -0.002 ± 0.024 (40 matches, 232 situations) | -0.029 ± 0.033 (40 matches, 231 situations) | +0.031 ± 0.020 (40 matches, 223 situations) |
| steps | 40.864 | +0.000 ± 0.000 (40 matches, 317 situations) | -3.374 ± 2.028 (40 matches, 317 situations) | -2.422 ± 2.242 (40 matches, 317 situations) | -3.049 ± 1.626 (40 matches, 317 situations) |

## Profiles (pass mark: PREREGISTERED.md)

Move = profile − none on the same snapshot (metres, forward / outward for that player). Toward = move along the ordered direction. Per match first, then mean ± SE over matches.

| profile | player | ordered (dx, dy) | forward move | outward move | toward | mean move to spot | per-moment distance | matches (moments) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| home | 1 | (0, 0) | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | 0.00 | 0.00 ± 0.00 | 40 (240) | control OK 🟢 |
| attacking | 1 | (15, 0) | +9.49 ± 0.56 | -0.55 ± 0.52 | +9.49 ± 0.56 | 5.54 | 7.34 ± 0.66 | 40 (232) | FAIL 🔴 (5.5 m from spot) |
| inverted | 1 | (5, -10) | +2.54 ± 0.51 | -7.02 ± 0.77 | +7.41 ± 0.76 | 3.87 | 6.95 ± 0.72 | 40 (231) | FAIL 🔴 (3.9 m from spot) |
| deep_striker | 9 | (-15, 0) | -13.09 ± 0.74 | +0.00 ± 0.00 | +13.09 ± 0.74 | 1.91 | 7.36 ± 0.50 | 40 (223) | PASS 🟢 |

## Verdict (by hand, 2026-12-08, against PREREGISTERED.md and its addendum)

- 🟢 deep striker (striker, slot 9, 15 m deeper): −13.09 ± 0.74 m, 1.9 m from the spot. PASS.
- 🔴 attacking (full-back, slot 1, 15 m up): +9.49 ± 0.56 m, 5.5 m from the spot. FAIL.
- 🔴 inverted (full-back 1, 5 m up, 10 m in): (+2.54, −7.02), 3.9 m from the spot. FAIL.
- Control exactly 0; `INERT: identical`; frozen files OK before and after; 40 matches (7721-7760),
  223-240 moments.

**Diagnosis (after the run, not part of the pass mark).**
- The possession fix worked: the attacking move hardly depends on how long we kept the ball any
  more (+8.5 / +10.5 / +10.4 m for 0-3 / 3-6 / 6-7 s; v2 was +9.5 / +11.4 / +13.1).
- The shortfall is a **forward cap**: by where the full-back stood with no order, the move is
  +12.5 m when he started in our half (target x ≈ 11 m), +11.2 m from 0-10 m (target ≈ 17 m), and
  **−0.2 m** when he already stood 10 m+ into their half (target ≈ 34 m, 37 moments). Something
  stops him going further forward, most likely the formation's front bound or the onside line
  (`frontXBound` in `GetAdaptedFormationPosition`, or the offside handling), which the offset does
  not bypass. The inverted profile's smaller forward part (+2.5 of 5) fits the same cap.
- Backward and sideways moves are not capped: deep striker PASS (v2 and v3), inward −7.0 of −10.
- Usable now: drop deep (any player), and sideways shifts with about 70% of the ordered distance;
  pushing a player up is capped near their last line.
