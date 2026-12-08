# Scout on the hard-AI team (140 matches, window 300 steps = 30 s; we play compact, both sides difficulty [0.95, 0.95])

## 1. Pass marks

| mark | result | value |
|---|---|---|
| 1. Leakage control: shuffled-label accuracy within 2 SE of 1/7 | 🟢 | 14.5% ± 0.7% (mean of 100 shuffles by match, SE across shuffles; one shuffle: SD 6.7%); leak grep on scouting.py: no matches |
| 2. Readable: 7-class test accuracy ≥ 70% | 🔴 | 61.2% ± 5.3% (42 test matches, 400 windows; chance 14%) |
| 3. Readable except the pair: 6-class (compact + deep_block merged) ≥ 70% | 🔴 | 64.5% ± 5.7% |
| 4. Danger stable: same #1 in consecutive valid windows ≥ 60% | 🔴 | 15.2% ± 2.1% (119 matches, all; pairs without a #1 skipped: 710) |
| 5. Danger attackers: #1 is AM or CF ≥ 60% | 🔴 | 9.0% ± 1.2% (134 matches, all; valid windows without a #1: 564) |

Classifier chosen by 5-fold CV over training matches: **softmax, λ = 0.001**. Inner CV accuracy: centroid: 49.6%, softmax λ=0.001: 66.4%, softmax λ=0.01: 65.1%, softmax λ=0.1: 57.4%, softmax λ=1: 47.9%.
Other classifier on the test set (not used for the marks): centroid 50.8%.
Split by match: first 70% of each style's matches by seed train (98), the rest test (42). The 6-class figure counts a compact/deep_block mix-up in the 7-class predictions as correct (no retraining). Danger marks use all matches (no fitting).

## 2. Confusion matrix (test windows; rows = true style, columns = predicted)

| true \ predicted | default | deep_block | compact | narrow | wide | press_low | press_high | accuracy |
|---|---|---|---|---|---|---|---|---|
| default | 10 | 0 | 4 | 1 | 3 | 25 | 15 | 17% |
| deep_block | 0 | 53 | 7 | 0 | 0 | 0 | 0 | 88% |
| compact | 1 | 7 | 50 | 0 | 1 | 1 | 0 | 83% |
| narrow | 0 | 0 | 0 | 60 | 0 | 0 | 0 | 100% |
| wide | 3 | 0 | 1 | 0 | 42 | 3 | 2 | 82% |
| press_low | 18 | 0 | 3 | 1 | 6 | 24 | 7 | 41% |
| press_high | 18 | 0 | 1 | 0 | 4 | 20 | 9 | 17% |

## 3. Features: mean ± SE per style (all matches; match means, SE across matches)

| feature | default | deep_block | compact | narrow | wide | press_low | press_high |
|---|---|---|---|---|---|---|---|
| their_height_def | 48.28 ± 1.77 | 36.11 ± 0.42 | 45.88 ± 0.63 | 43.02 ± 1.67 | 48.25 ± 0.80 | 47.00 ± 1.34 | 48.80 ± 1.44 |
| their_height_att | 43.84 ± 3.56 | 32.71 ± 1.41 | 44.85 ± 1.01 | 37.10 ± 4.01 | 51.79 ± 0.93 | 41.74 ± 2.68 | 48.61 ± 2.80 |
| their_backline_def | 38.91 ± 1.96 | 33.03 ± 0.33 | 40.32 ± 0.58 | 33.51 ± 1.90 | 39.34 ± 0.83 | 37.75 ± 1.46 | 39.67 ± 1.54 |
| their_width_att | 31.18 ± 2.51 | 28.47 ± 1.17 | 36.24 ± 0.85 | 16.00 ± 1.72 | 41.44 ± 0.80 | 30.87 ± 1.96 | 34.52 ± 1.56 |
| their_width_def | 39.10 ± 0.37 | 37.34 ± 0.23 | 36.07 ± 0.51 | 21.34 ± 0.17 | 44.73 ± 0.47 | 39.05 ± 0.37 | 38.95 ± 0.26 |
| their_length_def | 29.43 ± 0.91 | 11.09 ± 0.36 | 16.25 ± 0.28 | 30.94 ± 1.00 | 28.27 ± 0.36 | 29.36 ± 0.63 | 28.77 ± 0.65 |
| their_press | 0.47 ± 0.04 | 0.18 ± 0.02 | 0.21 ± 0.02 | 0.41 ± 0.04 | 0.50 ± 0.03 | 0.34 ± 0.04 | 0.53 ± 0.04 |
| their_press_high | 0.28 ± 0.04 | 0.05 ± 0.02 | 0.06 ± 0.01 | 0.20 ± 0.03 | 0.21 ± 0.02 | 0.16 ± 0.02 | 0.25 ± 0.04 |
| their_possession | 0.33 ± 0.03 | 0.29 ± 0.02 | 0.47 ± 0.02 | 0.31 ± 0.04 | 0.41 ± 0.02 | 0.27 ± 0.03 | 0.36 ± 0.03 |
| their_ball_wide | 0.15 ± 0.02 | 0.09 ± 0.01 | 0.09 ± 0.01 | 0.14 ± 0.02 | 0.18 ± 0.02 | 0.12 ± 0.01 | 0.15 ± 0.02 |
| their_ball_progress | 1.39 ± 0.18 | 1.12 ± 0.15 | 0.53 ± 0.07 | 1.39 ± 0.20 | 1.39 ± 0.10 | 1.39 ± 0.19 | 1.60 ± 0.20 |
| their_counter_speed | 3.64 ± 0.72 | 3.92 ± 0.46 | 1.68 ± 0.37 | 3.90 ± 0.77 | 5.19 ± 0.54 | 2.53 ± 0.79 | 4.23 ± 0.82 |
| their_pass_len | 7.34 ± 0.80 | 5.93 ± 0.49 | 8.54 ± 0.38 | 6.33 ± 0.82 | 9.09 ± 0.59 | 6.33 ± 0.57 | 7.51 ± 0.61 |
| their_passes | 1.68 ± 0.18 | 1.83 ± 0.14 | 2.87 ± 0.14 | 1.90 ± 0.28 | 2.12 ± 0.16 | 1.49 ± 0.16 | 1.89 ± 0.21 |

Sign check (brief 3.3): their_height_def deep_block 36.1 m < default 48.3 m: 🟢. Width: narrow 21.3 m < wide 44.7 m: 🟢.

## 4. Danger readout

Role of danger #1 (valid windows with a #1, all matches):

| role | windows | share |
|---|---|---|
| CM (5) | 396 | 51.6% |
| LM (6) | 85 | 11.1% |
| RM (7) | 74 | 9.6% |
| CF (9) | 67 | 8.7% |
| RB (3) | 61 | 7.9% |
| CB (1) | 58 | 7.6% |
| LB (2) | 27 | 3.5% |

CB/LB/RB as #1: 19.0% (under 20%).

Danger #1 features, mean per style (valid windows with a #1):

| style | own_half_share | mean_x_m | space_m | is_forward |
|---|---|---|---|---|
| default | 0.79 | -6.61 | 3.68 | 0.07 |
| deep_block | 0.88 | 4.92 | 3.96 | 0.14 |
| compact | 0.88 | 0.58 | 4.46 | 0.13 |
| narrow | 0.71 | -5.34 | 3.68 | 0.09 |
| wide | 0.77 | -3.03 | 4.17 | 0.05 |
| press_low | 0.78 | -4.42 | 3.84 | 0.07 |
| press_high | 0.80 | -4.98 | 3.91 | 0.08 |

## 5. Accuracy by window index (test set) and windows dropped by the open-play rule

| window | test accuracy | SE | test windows | dropped (all matches) | mean open share |
|---|---|---|---|---|---|
| 0 | 56.1% | 7.8% | 41 | 3 / 140 | 0.98 |
| 1 | 62.5% | 7.7% | 40 | 6 / 140 | 0.95 |
| 2 | 67.5% | 7.4% | 40 | 6 / 140 | 0.95 |
| 3 | 66.7% | 7.5% | 39 | 6 / 140 | 0.95 |
| 4 | 65.0% | 7.5% | 40 | 6 / 140 | 0.95 |
| 5 | 56.1% | 7.8% | 41 | 8 / 140 | 0.93 |
| 6 | 65.0% | 7.5% | 40 | 8 / 140 | 0.94 |
| 7 | 60.0% | 7.7% | 40 | 7 / 140 | 0.94 |
| 8 | 62.5% | 7.7% | 40 | 9 / 140 | 0.93 |
| 9 | 59.0% | 7.9% | 39 | 9 / 140 | 0.93 |

Dropped by the ≥ 50% open-play rule: 68 of 1400 windows (4.9%).
Time per match: 17.0 s (mean wall time per process). Goal difference (compact vs each style): +0.27 ± 0.08.

## 6. Changes from the brief

**Outcome.** Mark 1 passes (the test is valid). Marks 2-5 fail at 30 s; the pre-registered
second try at 60 s (`runs/readability_ai_600/REPORT.md`) also fails marks 2-3 (7-class 65.4% ± 5.3%,
6-class 66.9% ± 5.4%). Per brief section 4: style labels aren't readable to the 70% mark; the
manager gets the raw features only. The danger readout as defined can't drive "mark their #1".

**What is and isn't readable.** Shape styles are: narrow 100%, deep_block 88%, compact 83%,
wide 82% (30 s). The expected compact/deep_block confusion is small (7 + 7 windows). The misses
are default, press_low and press_high (17-41%), confused with each other: the press setting
doesn't show in these 14 features (their_press differs little: 0.47 / 0.34 / 0.53).

**Danger readout.** Danger #1 is a CM in 52% of windows (AM/CF 9%), at mean x about −5 m (just
inside our half): "owns the ball in our half" picks up midfield circulation, not attackers. In
564 of 1,332 valid windows nobody owned the ball in our half; stability 15%. Defenders as #1:
19% (under the 20% flag). A different definition is needed (e.g. most advanced, or touches in
our final third); not tried here.

**Changes from the brief** (all in `docs/handoff/scouting/DECISIONS.md`, before recording):
- `their_width_att/def` = y span of their outfield players (was mean |y|). The plan step 7 shape
  check failed with mean |y| (narrow 13.0 vs wide 12.7 m) because a narrow block sits shifted to
  the ball side; the span gives 21.5 vs 46.1 m (brief: 22.5 vs 45.6). Amendment in
  PREREGISTERED.md before any match.
- Danger tie-break: further into our half (lower x) first; the brief's "higher mean x first" read
  as a frame slip. "In our half" uses the owner's own x on his steps (brief 3.8), open play only.
- Leak grep extended with a word boundary on `their` (pinned feature names start with `their_`).
- `readability_ai shape` (plan step 7) and `probe` (freeze diagnostic) added.

**Observed while running (other owners).** Two stalls in `AIManagerEnv` matches, seen in the
smoke run: (1) goal kicks not taken: seed 5004, game_mode 2 with the ball on our 6-yard line
for 92 s to full time (keeper v3, Bernard); (2) corner hold: seed 5007, our CM keeps the ball at
(44, −21) m from step 600 to 3000 (game AI players, Rolando/Rodrigo, or engine). Goal-kick stalls
are dropped by the open-play rule (4.9% of windows dropped); corner holds count as open play and
stay in. Repro: `python -m manager.readability_ai probe --style narrow --seed 5004`. Not
investigated further (out of scope).

**Setup notes.** PyTorch has to come from conda-forge in the `grf` env (pip's wheel aborts on a
second libomp). Time per match on Aniketh's Mac: 17.0 s per process, 8 in parallel; 140
matches about 5 min.
