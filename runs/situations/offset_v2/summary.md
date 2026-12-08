# Situation replay: offset_v2

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- lb_x_m, attacking - none: +11.203 ± 0.465 -> moved > 2.5 SE

**PASS 🟢** (pass: either primary measure moves by more than 2.5 SE)

| measure | none | home - none | attacking - none | inverted - none | deep_striker - none |
|---|---|---|---|---|---|
| lb_x_m | -5.209 | +0.000 ± 0.000 (40 matches, 242 situations) | +11.203 ± 0.465 (40 matches, 233 situations) | +4.629 ± 0.387 (40 matches, 232 situations) | -0.373 ± 0.348 (40 matches, 233 situations) |
| lb_out_m | 3.454 | +0.000 ± 0.000 (40 matches, 242 situations) | +0.661 ± 0.339 (40 matches, 233 situations) | -6.318 ± 0.431 (40 matches, 232 situations) | +0.041 ± 0.258 (40 matches, 233 situations) |
| cf_x_m | 10.522 | +0.000 ± 0.000 (40 matches, 242 situations) | -0.005 ± 0.498 (40 matches, 233 situations) | -1.443 ± 0.333 (40 matches, 232 situations) | -13.007 ± 0.957 (40 matches, 233 situations) |
| left_side | 0.727 | +0.000 ± 0.000 (40 matches, 242 situations) | +0.008 ± 0.021 (40 matches, 233 situations) | -0.031 ± 0.019 (40 matches, 232 situations) | -0.021 ± 0.030 (40 matches, 233 situations) |
| steps | 40.607 | +0.000 ± 0.000 (40 matches, 323 situations) | -1.810 ± 1.405 (40 matches, 323 situations) | -1.441 ± 1.269 (40 matches, 323 situations) | -0.893 ± 1.507 (40 matches, 323 situations) |

## Profiles (pass mark: PREREGISTERED.md)

Move = profile − none on the same snapshot (metres, forward / outward for that player). Toward = move along the ordered direction. Distance = |move − ordered offset|. Per match first, then mean ± SE over matches.

| profile | player | ordered (dx, dy) | forward move | outward move | toward | mean move to spot | per-moment distance | matches (moments) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| home | 3 | (0, 0) | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | 0.00 | 0.00 ± 0.00 | 40 (242) | control OK 🟢 |
| attacking | 3 | (15, 0) | +11.20 ± 0.47 | +0.66 ± 0.34 | +11.20 ± 0.47 | 3.85 | 5.97 ± 0.41 | 40 (233) | FAIL 🔴 (3.9 m from spot) |
| inverted | 3 | (5, -10) | +4.63 ± 0.39 | -6.32 ± 0.43 | +7.72 ± 0.48 | 3.70 | 6.67 ± 0.46 | 40 (232) | FAIL 🔴 (3.7 m from spot) |
| deep_striker | 2 | (-15, 0) | -13.01 ± 0.96 | +0.00 ± 0.00 | +13.01 ± 0.96 | 1.99 | 8.20 ± 0.58 | 40 (233) | PASS 🟢 |

## Verdict (by hand, 2026-12-08, against PREREGISTERED.md)

- 🟢 deep striker (CF 15 m deeper): −13.01 ± 0.96 m, 2.0 m from the spot. PASS.
- 🔴 attacking (LB +15 m): +11.20 ± 0.47 m, 3.9 m from the spot. FAIL (v1 was +13.51, PASS).
- 🔴 inverted (LB +5, 10 m in): (+4.63, −6.32), 3.7 m from the spot. FAIL (v1: 3.5 m).
- Control exactly 0; frozen files OK before and after; 40 matches, 232-242 moments.
- The 2-seed trial (7690-7691) had all three within 2.4 m: two seeds were not enough.

**Diagnosis (after the run, not part of the pass mark).** The shortfall shrinks the longer we
keep the ball after the trigger: attacking moves +9.5 / +11.4 / +13.1 m and inverted −3.9 / −5.1 /
−7.8 m in moments where we kept it 0.1-3 / 3-6 / 6-7 s of the 3-10 s window. The engine scales an
attack offset by its possession estimate (`possessionBias`, a fading average that builds up over
seconds), so the offset is only partly on during the first seconds of possession. A v3 that
switches the attack/defend offset on actual possession would address this; not in this job's
pre-registration.
