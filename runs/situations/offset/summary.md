# Situation replay: offset

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- lb_x_m, attacking - none: +13.513 ± 0.571 -> moved > 2.5 SE

**PASS 🟢** (pass: either primary measure moves by more than 2.5 SE)

| measure | none | home - none | attacking - none | inverted - none | deep_striker - none |
|---|---|---|---|---|---|
| lb_x_m | -3.846 | +0.000 ± 0.000 (40 matches, 235 situations) | +13.513 ± 0.571 (40 matches, 226 situations) | +4.455 ± 0.478 (40 matches, 229 situations) | -0.302 ± 0.441 (40 matches, 226 situations) |
| lb_out_m | 4.668 | +0.000 ± 0.000 (40 matches, 235 situations) | -0.988 ± 0.411 (40 matches, 226 situations) | -6.512 ± 0.407 (40 matches, 229 situations) | +0.154 ± 0.326 (40 matches, 226 situations) |
| cf_x_m | 9.294 | +0.000 ± 0.000 (40 matches, 235 situations) | -0.783 ± 0.580 (40 matches, 226 situations) | -1.629 ± 0.430 (40 matches, 229 situations) | -11.362 ± 0.717 (40 matches, 226 situations) |
| left_side | 0.779 | +0.000 ± 0.000 (40 matches, 235 situations) | -0.037 ± 0.055 (40 matches, 226 situations) | -0.008 ± 0.021 (40 matches, 229 situations) | +0.037 ± 0.037 (40 matches, 226 situations) |
| steps | 41.165 | +0.000 ± 0.000 (40 matches, 309 situations) | +0.702 ± 1.795 (40 matches, 309 situations) | -0.088 ± 1.514 (40 matches, 309 situations) | +0.643 ± 1.815 (40 matches, 309 situations) |

## Profiles (pass mark: PREREGISTERED.md)

Move = profile − none on the same snapshot (metres, forward / outward for that player). Toward = move along the ordered direction. Distance = |move − ordered offset|. Per match first, then mean ± SE over matches.

| profile | player | ordered (dx, dy) | forward move | outward move | toward | mean move to spot | per-moment distance | matches (moments) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| home | 3 | (0, 0) | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | 0.00 | 0.00 ± 0.00 | 40 (235) | control OK 🟢 |
| attacking | 3 | (15, 0) | +13.51 ± 0.57 | -0.99 ± 0.41 | +13.51 ± 0.57 | 1.79 | 6.72 ± 0.46 | 40 (226) | PASS 🟢 |
| inverted | 3 | (5, -10) | +4.45 ± 0.48 | -6.51 ± 0.41 | +7.82 ± 0.48 | 3.53 | 7.44 ± 0.43 | 40 (229) | FAIL 🔴 (3.5 m from spot) |
| deep_striker | 2 | (-15, 0) | -11.36 ± 0.72 | +0.00 ± 0.00 | +11.36 ± 0.72 | 3.64 | 7.07 ± 0.50 | 40 (226) | FAIL 🔴 (3.6 m from spot) |

## Verdict (by hand, 2026-12-08, against PREREGISTERED.md)

- 🟢 attacking (LB +15 m forward): +13.51 ± 0.57 m, mean move 1.8 m from the spot. PASS.
- 🔴 inverted (LB +5 forward, 10 m inward): forward +4.45 ± 0.48 (on target), inward only
  6.51 ± 0.41 of 10 m; mean move 3.5 m from the spot (mark 3 m). FAIL.
- 🔴 deep striker (CF 15 m deeper): −11.36 ± 0.72 m of −15; 3.6 m from the spot. FAIL.
- Control (home = none): exactly 0. Frozen files OK before and after. 40 matches, 226-235 moments.
- Both failures move strongly the right way (> 15 SE) but stop about 3.5 m short: some engine rule
  pulls the player partly back (brief 1 expects offside-line pull, laziness or the possession
  blend). Planned per the pre-registration: trace, bypass for players with an offset, v2 on seeds
  7641-7680.
- Not tested here: the RB (slot 6) did not move at all for dy ±10 in the diagnostic (seed 7690).
