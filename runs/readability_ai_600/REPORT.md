# SECOND TRY (pre-registered, marks 2-3 only): Scout on the hard-AI team (140 matches, window 600 steps = 60 s; we play compact, both sides difficulty [0.95, 0.95])

## 1. Pass marks

| mark | result | value |
|---|---|---|
| 1. Leakage control: shuffled-label accuracy within 2 SE of 1/7 | 🟢 | 14.9% ± 0.7% (mean of 100 shuffles by match, SE across shuffles; one shuffle: SD 7.2%); leak grep on scouting.py: no matches |
| 2. Readable: 7-class test accuracy ≥ 70% | 🔴 | 65.4% ± 5.3% (42 test matches, 200 windows; chance 14%) |
| 3. Readable except the pair: 6-class (compact + deep_block merged) ≥ 70% | 🔴 | 66.9% ± 5.4% |
| 4. Danger stable: same #1 in consecutive valid windows ≥ 60% | 🔴 | 14.9% ± 2.1% (121 matches, all; pairs without a #1 skipped: 186) |
| 5. Danger attackers: #1 is AM or CF ≥ 60% | 🔴 | 8.9% ± 1.3% (134 matches, all; valid windows without a #1: 164) |

Classifier chosen by 5-fold CV over training matches: **softmax, λ = 0.01**. Inner CV accuracy: centroid: 57.0%, softmax λ=0.001: 67.5%, softmax λ=0.01: 68.1%, softmax λ=0.1: 60.2%, softmax λ=1: 53.2%.
Other classifier on the test set (not used for the marks): centroid 53.7%.
Split by match: first 70% of each style's matches by seed train (98), the rest test (42). The 6-class figure counts a compact/deep_block mix-up in the 7-class predictions as correct (no retraining). Danger marks use all matches (no fitting).

## 2. Confusion matrix (test windows; rows = true style, columns = predicted)

| true \ predicted | default | deep_block | compact | narrow | wide | press_low | press_high | accuracy |
|---|---|---|---|---|---|---|---|---|
| default | 6 | 0 | 0 | 0 | 0 | 10 | 12 | 21% |
| deep_block | 0 | 28 | 2 | 0 | 0 | 0 | 0 | 93% |
| compact | 0 | 1 | 29 | 0 | 0 | 0 | 0 | 97% |
| narrow | 0 | 0 | 0 | 30 | 0 | 0 | 0 | 100% |
| wide | 2 | 0 | 1 | 0 | 19 | 1 | 3 | 73% |
| press_low | 10 | 0 | 2 | 0 | 2 | 13 | 3 | 43% |
| press_high | 5 | 0 | 0 | 0 | 2 | 11 | 8 | 31% |

## 3. Features: mean ± SE per style (all matches; match means, SE across matches)

| feature | default | deep_block | compact | narrow | wide | press_low | press_high |
|---|---|---|---|---|---|---|---|
| their_height_def | 47.19 ± 1.71 | 35.58 ± 0.29 | 47.98 ± 0.38 | 42.38 ± 1.68 | 48.55 ± 0.90 | 46.37 ± 1.33 | 48.03 ± 1.42 |
| their_height_att | 47.32 ± 3.47 | 39.13 ± 1.83 | 47.02 ± 0.69 | 39.44 ± 3.93 | 53.45 ± 0.77 | 46.59 ± 2.40 | 52.82 ± 2.00 |
| their_backline_def | 37.84 ± 1.93 | 32.72 ± 0.23 | 42.28 ± 0.38 | 32.73 ± 1.90 | 39.57 ± 0.95 | 37.13 ± 1.45 | 38.92 ± 1.53 |
| their_width_att | 33.29 ± 2.33 | 33.54 ± 1.37 | 38.25 ± 0.62 | 16.63 ± 1.67 | 42.16 ± 0.49 | 34.22 ± 1.67 | 37.52 ± 1.04 |
| their_width_def | 39.19 ± 0.38 | 37.39 ± 0.09 | 37.60 ± 0.16 | 21.39 ± 0.14 | 45.24 ± 0.43 | 38.99 ± 0.37 | 38.78 ± 0.30 |
| their_length_def | 29.49 ± 0.98 | 10.52 ± 0.29 | 16.45 ± 0.22 | 31.41 ± 0.92 | 28.58 ± 0.42 | 29.33 ± 0.63 | 28.73 ± 0.68 |
| their_press | 0.53 ± 0.05 | 0.27 ± 0.03 | 0.21 ± 0.02 | 0.48 ± 0.05 | 0.59 ± 0.02 | 0.40 ± 0.04 | 0.62 ± 0.03 |
| their_press_high | 0.36 ± 0.05 | 0.09 ± 0.03 | 0.09 ± 0.02 | 0.28 ± 0.04 | 0.31 ± 0.04 | 0.24 ± 0.04 | 0.37 ± 0.05 |
| their_possession | 0.33 ± 0.03 | 0.29 ± 0.02 | 0.47 ± 0.02 | 0.30 ± 0.04 | 0.42 ± 0.02 | 0.27 ± 0.03 | 0.36 ± 0.03 |
| their_ball_wide | 0.15 ± 0.02 | 0.11 ± 0.01 | 0.09 ± 0.01 | 0.12 ± 0.02 | 0.18 ± 0.02 | 0.13 ± 0.02 | 0.16 ± 0.02 |
| their_ball_progress | 1.52 ± 0.23 | 1.07 ± 0.16 | 0.55 ± 0.10 | 1.45 ± 0.24 | 1.61 ± 0.10 | 1.59 ± 0.18 | 1.69 ± 0.19 |
| their_counter_speed | 3.29 ± 0.86 | 5.04 ± 0.66 | 2.12 ± 0.41 | 3.92 ± 0.70 | 5.58 ± 0.54 | 3.78 ± 1.04 | 4.69 ± 0.79 |
| their_pass_len | 8.98 ± 0.80 | 7.70 ± 0.57 | 10.60 ± 0.32 | 7.43 ± 0.88 | 11.39 ± 0.59 | 8.59 ± 0.78 | 9.83 ± 0.61 |
| their_passes | 3.29 ± 0.36 | 3.66 ± 0.27 | 5.74 ± 0.28 | 3.82 ± 0.57 | 4.20 ± 0.27 | 2.96 ± 0.32 | 3.76 ± 0.41 |

Sign check (brief 3.3): their_height_def deep_block 35.6 m < default 47.2 m: 🟢. Width: narrow 21.4 m < wide 45.2 m: 🟢.

## 4. Danger readout

Role of danger #1 (valid windows with a #1, all matches):

| role | windows | share |
|---|---|---|
| CM (5) | 286 | 56.7% |
| LM (6) | 50 | 9.9% |
| RM (7) | 44 | 8.7% |
| CF (9) | 44 | 8.7% |
| RB (3) | 37 | 7.3% |
| CB (1) | 33 | 6.5% |
| LB (2) | 10 | 2.0% |

CB/LB/RB as #1: 15.9% (under 20%).

Danger #1 features, mean per style (valid windows with a #1):

| style | own_half_share | mean_x_m | space_m | is_forward |
|---|---|---|---|---|
| default | 0.70 | -4.84 | 4.03 | 0.05 |
| deep_block | 0.87 | 9.82 | 4.29 | 0.13 |
| compact | 0.78 | 2.01 | 5.45 | 0.17 |
| narrow | 0.61 | -1.81 | 4.36 | 0.11 |
| wide | 0.66 | -2.33 | 4.76 | 0.06 |
| press_low | 0.72 | -1.82 | 4.36 | 0.05 |
| press_high | 0.71 | -1.63 | 4.46 | 0.05 |

## 5. Accuracy by window index (test set) and windows dropped by the open-play rule

| window | test accuracy | SE | test windows | dropped (all matches) | mean open share |
|---|---|---|---|---|---|
| 0 | 65.9% | 7.4% | 41 | 4 / 140 | 0.96 |
| 1 | 75.0% | 6.8% | 40 | 5 / 140 | 0.95 |
| 2 | 56.1% | 7.8% | 41 | 6 / 140 | 0.94 |
| 3 | 66.7% | 7.5% | 39 | 7 / 140 | 0.94 |
| 4 | 69.2% | 7.4% | 39 | 10 / 140 | 0.93 |

Dropped by the ≥ 50% open-play rule: 32 of 700 windows (4.6%).
Time per match: 16.6 s (mean wall time per process). Goal difference (compact vs each style): +0.27 ± 0.08.

## 6. Changes from the brief

Second try after marks 2 and 3 both failed at 300 steps (PREREGISTERED.md, mark 3). Same seeds 5001-5140, recorded again with `--window 600`. Only marks 2-3 are judged here; marks 4-5 are judged at 300 steps (`runs/readability_ai/REPORT.md`). Changes from the brief: see that report's section 6.
