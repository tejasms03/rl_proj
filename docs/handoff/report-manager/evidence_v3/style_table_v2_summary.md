# Our styles vs every human habit at every strength (SCREEN, seeds 15001-15020, 1080 matches; data runs/manager_v2/habit_data)

Strength = ours v theirs AI difficulty: weaker 0.5 v 0.95, equal 0.95 v 0.95, stronger 0.95 v 0.5. n = 20 matches per cell.

## 1. Each style's own record (points per match, W / D / L, net xG)

| their habit | strength | gegen2 (V2) | low block + counter-press | default (plain AI) |
|---|---|---|---|---|
| short_passer | weaker | 1.20 pts, 5/9/6, net xG +0.38 | 0.80 pts, 0/16/4, net xG -0.07 | 0.30 pts, 1/3/16, net xG -1.14 |
| short_passer | equal | 2.25 pts, 13/6/1, net xG +1.39 | 2.20 pts, 12/8/0, net xG +0.84 | 1.50 pts, 8/6/6, net xG +0.32 |
| short_passer | stronger | 2.45 pts, 15/4/1, net xG +1.71 | 2.70 pts, 17/3/0, net xG +1.57 | 2.65 pts, 17/2/1, net xG +1.58 |
| long_baller | weaker | 1.10 pts, 3/13/4, net xG +0.07 | 0.95 pts, 2/13/5, net xG -0.10 | 0.90 pts, 4/6/10, net xG -0.90 |
| long_baller | equal | 1.85 pts, 9/10/1, net xG +0.61 | 1.65 pts, 7/12/1, net xG +0.44 | 1.50 pts, 8/6/6, net xG +0.06 |
| long_baller | stronger | 2.70 pts, 17/3/0, net xG +1.47 | 2.70 pts, 17/3/0, net xG +1.42 | 2.40 pts, 14/6/0, net xG +1.16 |
| dribbler | weaker | 1.35 pts, 6/9/5, net xG +0.45 | 1.00 pts, 2/14/4, net xG -0.00 | 0.45 pts, 2/3/15, net xG -0.48 |
| dribbler | equal | 2.10 pts, 12/6/2, net xG +0.98 | 2.25 pts, 13/6/1, net xG +0.67 | 1.20 pts, 4/12/4, net xG +0.10 |
| dribbler | stronger | 2.60 pts, 17/1/2, net xG +1.88 | 2.35 pts, 14/5/1, net xG +1.63 | 2.40 pts, 15/3/2, net xG +1.28 |
| quick_counter | weaker | 1.25 pts, 6/7/7, net xG +0.21 | 0.85 pts, 1/14/5, net xG -0.06 | 0.35 pts, 1/4/15, net xG -1.10 |
| quick_counter | equal | 2.20 pts, 13/5/2, net xG +0.93 | 1.65 pts, 7/12/1, net xG +0.69 | 1.70 pts, 9/7/4, net xG -0.11 |
| quick_counter | stronger | 2.75 pts, 18/1/1, net xG +1.73 | 2.50 pts, 15/5/0, net xG +1.23 | 2.65 pts, 17/2/1, net xG +1.09 |
| through_ball | weaker | 1.20 pts, 5/9/6, net xG +0.19 | 0.95 pts, 1/16/3, net xG -0.01 | 0.85 pts, 3/8/9, net xG -0.49 |
| through_ball | equal | 2.30 pts, 13/7/0, net xG +1.22 | 2.00 pts, 11/7/2, net xG +0.73 | 1.45 pts, 7/8/5, net xG +0.19 |
| through_ball | stronger | 2.80 pts, 18/2/0, net xG +1.63 | 2.70 pts, 17/3/0, net xG +1.28 | 2.70 pts, 17/3/0, net xG +1.21 |
| crosser | weaker | 1.30 pts, 6/8/6, net xG +0.30 | 1.10 pts, 3/13/4, net xG -0.15 | 0.60 pts, 2/6/12, net xG -0.31 |
| crosser | equal | 2.05 pts, 11/8/1, net xG +1.11 | 2.10 pts, 11/9/0, net xG +0.82 | 1.40 pts, 7/7/6, net xG +0.35 |
| crosser | stronger | 2.80 pts, 18/2/0, net xG +1.82 | 2.65 pts, 17/2/1, net xG +1.26 | 2.10 pts, 12/6/2, net xG +1.24 |

## 2. Other styles minus gegen2, paired by seed (want ↑ on points and net xG, ↓ on xG against)

| their habit | strength | low block+cp: points | low block+cp: net xG | low block+cp: xG against | default: points | default: net xG |
|---|---|---|---|---|---|---|
| short_passer | weaker | ↘🔴? -0.40 ± 0.28 | 🔴 -0.45 ± 0.20 | 🟢 -0.25 ± 0.12 | 🔴 -0.90 ± 0.33 | 🔴 -1.52 ± 0.30 |
| short_passer | equal | ⚪ -0.05 ± 0.33 | 🔴 -0.55 ± 0.22 | ↘🔴? +0.05 ± 0.08 | ↘🔴? -0.75 ± 0.40 | 🔴 -1.06 ± 0.25 |
| short_passer | stronger | ↗🟢? +0.25 ± 0.27 | ↘🔴? -0.14 ± 0.27 | ⚪ -0.03 ± 0.09 | ↗🟢? +0.20 ± 0.28 | ⚪ -0.13 ± 0.34 |
| long_baller | weaker | ↘🔴? -0.15 ± 0.28 | ↘🔴? -0.17 ± 0.15 | ↗🟢? -0.24 ± 0.15 | ↘🔴? -0.20 ± 0.34 | 🔴 -0.97 ± 0.24 |
| long_baller | equal | ↘🔴? -0.20 ± 0.34 | ↘🔴? -0.17 ± 0.30 | ↘🔴? +0.07 ± 0.14 | ↘🔴? -0.35 ± 0.40 | 🔴 -0.55 ± 0.26 |
| long_baller | stronger | ⚪ +0.00 ± 0.25 | ⚪ -0.04 ± 0.23 | ↗🟢? -0.11 ± 0.06 | ↘🔴? -0.30 ± 0.30 | ↘🔴? -0.31 ± 0.26 |
| dribbler | weaker | ↘🔴? -0.35 ± 0.32 | 🔴 -0.45 ± 0.15 | ↗🟢? -0.12 ± 0.10 | 🔴 -0.90 ± 0.35 | 🔴 -0.93 ± 0.22 |
| dribbler | equal | ↗🟢? +0.15 ± 0.28 | ↘🔴? -0.31 ± 0.20 | ↗🟢? -0.05 ± 0.09 | 🔴 -0.90 ± 0.42 | 🔴 -0.88 ± 0.28 |
| dribbler | stronger | ↘🔴? -0.25 ± 0.23 | ↘🔴? -0.25 ± 0.28 | ↗🟢? -0.06 ± 0.08 | ↘🔴? -0.20 ± 0.37 | ↘🔴? -0.60 ± 0.36 |
| quick_counter | weaker | ↘🔴? -0.40 ± 0.32 | ↘🔴? -0.27 ± 0.20 | ↗🟢? -0.21 ± 0.14 | 🔴 -0.90 ± 0.37 | 🔴 -1.31 ± 0.25 |
| quick_counter | equal | ↘🔴? -0.55 ± 0.28 | ↘🔴? -0.24 ± 0.19 | ↗🟢? -0.11 ± 0.08 | ↘🔴? -0.50 ± 0.37 | 🔴 -1.04 ± 0.22 |
| quick_counter | stronger | ↘🔴? -0.25 ± 0.23 | 🔴 -0.50 ± 0.19 | ↗🟢? -0.09 ± 0.08 | ⚪ -0.10 ± 0.28 | 🔴 -0.64 ± 0.24 |
| through_ball | weaker | ↘🔴? -0.25 ± 0.30 | ↘🔴? -0.20 ± 0.17 | ↗🟢? -0.20 ± 0.12 | ↘🔴? -0.35 ± 0.30 | 🔴 -0.68 ± 0.26 |
| through_ball | equal | ↘🔴? -0.30 ± 0.37 | ↘🔴? -0.48 ± 0.26 | ⚪ -0.02 ± 0.10 | 🔴 -0.85 ± 0.39 | 🔴 -1.03 ± 0.27 |
| through_ball | stronger | ↘🔴? -0.10 ± 0.18 | 🔴 -0.35 ± 0.14 | ↘🔴? +0.04 ± 0.06 | ⚪ -0.10 ± 0.23 | ↘🔴? -0.42 ± 0.25 |
| crosser | weaker | ↘🔴? -0.20 ± 0.30 | 🔴 -0.45 ± 0.22 | ⚪ +0.00 ± 0.11 | 🔴 -0.70 ± 0.33 | 🔴 -0.61 ± 0.25 |
| crosser | equal | ⚪ +0.05 ± 0.29 | ↘🔴? -0.29 ± 0.23 | ↗🟢? -0.07 ± 0.09 | ↘🔴? -0.65 ± 0.42 | 🔴 -0.76 ± 0.29 |
| crosser | stronger | ↘🔴? -0.15 ± 0.25 | 🔴 -0.56 ± 0.17 | ⚪ +0.01 ± 0.05 | 🔴 -0.70 ± 0.25 | 🔴 -0.57 ± 0.22 |

## 3. Pooled over strengths (n = 60 per habit)

| their habit | low block+cp − gegen2 points | default − gegen2 points | gegen2 points per match |
|---|---|---|---|
| short_passer | ⚪ -0.07 ± 0.17 | 🔴 -0.48 ± 0.20 | 1.97 |
| long_baller | ↘🔴? -0.12 ± 0.17 | ↘🔴? -0.28 ± 0.20 | 1.88 |
| dribbler | ↘🔴? -0.15 ± 0.16 | 🔴 -0.67 ± 0.22 | 2.02 |
| quick_counter | 🔴 -0.40 ± 0.16 | 🔴 -0.50 ± 0.20 | 2.07 |
| through_ball | ↘🔴? -0.22 ± 0.17 | 🔴 -0.43 ± 0.18 | 2.10 |
| crosser | ↘🔴? -0.10 ± 0.16 | 🔴 -0.68 ± 0.19 | 2.05 |
