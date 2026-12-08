Main run: 784 matches (seeds 1-16). GD = left goals - right goals, mean over seeds. Rows: our (left) style; columns: opponent (right) style.

| left \ right | default | deep_block | compact | narrow | wide | press_low | press_high | row mean |
|---|---|---|---|---|---|---|---|---|
| default | +0.50 | -0.44 | -0.50 | -0.06 | +0.06 | +0.69 | +0.38 | +0.09 |
| deep_block | +0.44 | +0.00 | -0.06 | +0.06 | +0.94 | +0.19 | +0.19 | +0.25 |
| compact | +0.81 | +0.06 | -0.25 | +0.06 | +1.06 | +1.00 | +1.38 | +0.59 |
| narrow | +0.81 | -0.38 | -0.19 | +0.56 | +0.50 | +0.25 | +0.25 | +0.26 |
| wide | +0.00 | -0.56 | -1.06 | -0.75 | +0.31 | -0.12 | -0.12 | -0.33 |
| press_low | -0.06 | -0.38 | -0.62 | -0.38 | +0.69 | +0.19 | -0.06 | -0.09 |
| press_high | +0.19 | +0.06 | -0.56 | -0.56 | +0.31 | +0.25 | -0.12 | -0.06 |

Typical SE of one cell: 0.25 goals.

Mirror checks (should be 0 within 2 SE):
- same style both sides, mean GD +0.17 ± 0.09 🟢
- GD(a,b) + GD(b,a), mean +0.18 ± 0.10 🟢

Shape checks (the right side's style really applies):
- right defending width: narrow 22.5 ± 0.1 m, wide 45.6 ± 0.1 m
- right defending height (team mean, m from own goal): deep_block 36.2 ± 0.2, default 47.5 ± 0.5

Test 1, cross-fitted counter gain (picks on one half of the seeds, scored on the other):
- picked on even, scored on odd: fixed = compact; counters = default→narrow, deep_block→press_high, compact→narrow, narrow→narrow, wide→compact, press_low→compact, press_high→compact; gain -0.04
- picked on odd, scored on even: fixed = compact; counters = default→compact, deep_block→compact, compact→deep_block, narrow→deep_block, wide→deep_block, press_low→compact, press_high→compact; gain -0.07
- **gain -0.05 ± 0.07 goals per match (n = 16 seeds): FAIL 🔴** (pass: > 2 SE)

Picks from all 16 main seeds: fixed = compact; counters = default→compact, deep_block→compact, compact→deep_block, narrow→narrow, wide→compact, press_low→compact, press_high→compact
Test 2, sealed seeds 17-32: **gain -0.03 ± 0.04 (n = 16): FAIL 🔴** (pass: > 2 SE)
- best fixed style (compact) vs all opponents on sealed seeds: GD +0.50 ± 0.11
