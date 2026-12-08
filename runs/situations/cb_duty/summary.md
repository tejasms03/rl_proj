# Situation replay: cb_duty

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- given_away, ball_player - stopper: +0.012 ± 0.043 -> within 2.5 SE
- kept_10s, ball_player - stopper: +0.018 ± 0.052 -> within 2.5 SE

**FAIL 🔴** (pass: either primary measure moves by more than 2.5 SE)

| measure | stopper | given - stopper | ball_player - stopper |
|---|---|---|---|
| released | 0.963 | -0.007 ± 0.015 (58 matches, 216 situations) | -0.011 ± 0.016 (58 matches, 216 situations) |
| given_away | 0.347 | +0.060 ± 0.037 (58 matches, 216 situations) | +0.012 ± 0.043 (58 matches, 216 situations) |
| completed | 0.616 | -0.067 ± 0.035 (58 matches, 216 situations) | -0.023 ± 0.040 (58 matches, 216 situations) |
| gain_m | 2.141 | +2.171 ± 0.622 (46 matches, 112 situations) | +1.228 ± 0.724 (47 matches, 105 situations) |
| kept_10s | 0.593 | +0.009 ± 0.047 (58 matches, 216 situations) | +0.018 ± 0.052 (58 matches, 216 situations) |
| ball_dx_m | 15.411 | -1.167 ± 1.833 (58 matches, 216 situations) | -0.639 ± 1.949 (58 matches, 216 situations) |
| held_steps | 17.074 | +0.716 ± 1.279 (58 matches, 216 situations) | +0.571 ± 1.964 (58 matches, 216 situations) |
