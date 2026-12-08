# Situation replay: overlap_fincheck

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- c_got, both - fix: -0.012 ± 0.015 -> within 2.5 SE

**FAIL 🔴** (pass: either primary measure moves by more than 2.5 SE)

| measure | fix | none - fix | box - fix | cross - fix | both - fix |
|---|---|---|---|---|---|
| c_got | 0.305 | -0.204 ± 0.054 (35 matches, 105 situations) | -0.012 ± 0.015 (35 matches, 105 situations) | +0.000 ± 0.000 (35 matches, 105 situations) | -0.012 ± 0.015 (35 matches, 105 situations) |
| c_st_x_1s | 14.749 | -1.126 ± nan (1 matches, 2 situations) | +6.085 ± 0.953 (19 matches, 28 situations) | +0.000 ± 0.000 (20 matches, 30 situations) | +6.085 ± 0.953 (19 matches, 28 situations) |
| c_st_x_2s | 16.059 | -0.861 ± nan (1 matches, 2 situations) | +9.269 ± 1.432 (18 matches, 26 situations) | +0.000 ± 0.000 (19 matches, 27 situations) | +9.272 ± 1.433 (18 matches, 26 situations) |
| c_st_x_3s | 15.244 | -0.800 ± nan (1 matches, 2 situations) | +10.194 ± 1.765 (15 matches, 21 situations) | +0.000 ± 0.000 (16 matches, 23 situations) | +10.225 ± 1.770 (15 matches, 21 situations) |
| c_st_box_1s | 0.000 | +0.000 ± nan (1 matches, 2 situations) | +0.132 ± 0.075 (19 matches, 28 situations) | +0.000 ± 0.000 (20 matches, 30 situations) | +0.132 ± 0.075 (19 matches, 28 situations) |
| c_st_box_2s | 0.000 | +0.000 ± nan (1 matches, 2 situations) | +0.250 ± 0.101 (18 matches, 26 situations) | +0.000 ± 0.000 (19 matches, 27 situations) | +0.250 ± 0.101 (18 matches, 26 situations) |
| c_st_box_3s | 0.043 | +0.000 ± nan (1 matches, 2 situations) | +0.400 ± 0.121 (15 matches, 21 situations) | +0.000 ± 0.000 (16 matches, 23 situations) | +0.400 ± 0.121 (15 matches, 21 situations) |
| c_box_us_1s | 0.100 | +0.000 ± nan (1 matches, 2 situations) | +0.132 ± 0.075 (19 matches, 28 situations) | +0.000 ± 0.000 (20 matches, 30 situations) | +0.132 ± 0.075 (19 matches, 28 situations) |
| c_box_us_2s | 0.111 | +0.000 ± nan (1 matches, 2 situations) | +0.139 ± 0.079 (18 matches, 26 situations) | +0.000 ± 0.000 (19 matches, 27 situations) | +0.139 ± 0.079 (18 matches, 26 situations) |
| c_box_us_3s | 0.261 | +0.000 ± nan (1 matches, 2 situations) | +0.333 ± 0.116 (15 matches, 21 situations) | +0.000 ± 0.000 (16 matches, 23 situations) | +0.333 ± 0.116 (15 matches, 21 situations) |
| c_zone_frames | 13.750 | +0.000 ± nan (1 matches, 2 situations) | -1.742 ± 1.068 (20 matches, 30 situations) | +0.000 ± 0.000 (21 matches, 32 situations) | -1.742 ± 1.068 (20 matches, 30 situations) |
| c_zone_and_mate | 1.969 | +0.000 ± nan (1 matches, 2 situations) | +3.300 ± 1.527 (20 matches, 30 situations) | +0.000 ± 0.000 (21 matches, 32 situations) | +3.300 ± 1.527 (20 matches, 30 situations) |
| c_mate_in_box_frames | 1.969 | +0.000 ± nan (1 matches, 2 situations) | +3.300 ± 1.527 (20 matches, 30 situations) | +0.000 ± 0.000 (21 matches, 32 situations) | +3.300 ± 1.527 (20 matches, 30 situations) |
| c_hold_frames | 20.375 | +0.500 ± nan (1 matches, 2 situations) | -1.758 ± 1.301 (20 matches, 30 situations) | +0.000 ± 0.000 (21 matches, 32 situations) | -1.758 ± 1.301 (20 matches, 30 situations) |
