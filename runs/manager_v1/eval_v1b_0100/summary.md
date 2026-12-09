# Manager v1 evaluation (runs/manager_v1/eval_v1b_0100; paired by (seed, habit, gap), mean ± SE over matches)

## Per arm (mean ± SE, n = matches)

| arm | n | points (want ↑) | goal_diff (want ↑) | goals_against (want ↓) | xg_for (want ↑) | xg_against (want ↓) | net_xg (want ↑) |
|---|---|---|---|---|---|---|---|
| manager | 100 | 1.86 ± 0.12 | 0.76 ± 0.15 | 0.42 ± 0.08 | 1.30 ± 0.08 | 0.43 ± 0.05 | 0.87 ± 0.11 |
| always_default | 100 | 1.45 ± 0.13 | 0.06 ± 0.15 | 0.78 ± 0.10 | 0.89 ± 0.07 | 0.78 ± 0.06 | 0.11 ± 0.10 |
| always_gegen | 100 | 1.86 ± 0.12 | 0.76 ± 0.15 | 0.42 ± 0.08 | 1.30 ± 0.08 | 0.43 ± 0.05 | 0.87 ± 0.11 |
| always_lowblock_cp | 100 | 1.67 ± 0.11 | 0.52 ± 0.12 | 0.21 ± 0.05 | 0.77 ± 0.07 | 0.21 ± 0.03 | 0.57 ± 0.08 |
| random_choice | 100 | 1.73 ± 0.13 | 0.53 ± 0.13 | 0.48 ± 0.07 | 1.10 ± 0.07 | 0.52 ± 0.05 | 0.59 ± 0.10 |

## manager − each arm (paired)

| vs arm | n | points (want ↑) | goal_diff (want ↑) | goals_against (want ↓) | xg_for (want ↑) | xg_against (want ↓) | net_xg (want ↑) |
|---|---|---|---|---|---|---|---|
| always_default | 100 | +0.41 ± 0.15 🟢 | +0.70 ± 0.17 🟢 | -0.36 ± 0.11 🟢 | +0.41 ± 0.09 🟢 | -0.35 ± 0.06 🟢 | +0.76 ± 0.11 🟢 |
| always_gegen | 100 | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  |
| always_lowblock_cp | 100 | +0.19 ± 0.14 ↗🟢? | +0.24 ± 0.15 ↗🟢? | +0.21 ± 0.08 🔴 | +0.53 ± 0.09 🟢 | +0.22 ± 0.06 🔴 | +0.30 ± 0.10 🟢 |
| random_choice | 100 | +0.13 ± 0.14 ↗🟢? | +0.23 ± 0.17 ↗🟢? | -0.06 ± 0.10 ↗🟢? | +0.20 ± 0.09 🟢 | -0.08 ± 0.06 ↗🟢? | +0.28 ± 0.10 🟢 |

Check, manager − always_gegen points with SE over seeds (mean of each seed's matches): +0.000 ± 0.000 (n=100 seeds, 100 matches).

Check, manager − random_choice points with SE over seeds (mean of each seed's matches): +0.130 ± 0.141 (n=100 seeds, 100 matches).

## manager − always_gegen, points, by gap and by habit (paired)

| group | n | points diff (want ↑) |
|---|---|---|
| weaker | 35 | +0.00 ± 0.00  |
| equal | 35 | +0.00 ± 0.00  |
| stronger | 30 | +0.00 ± 0.00  |
| short_passer | 20 | +0.00 ± 0.00  |
| long_baller | 20 | +0.00 ± 0.00  |
| dribbler | 20 | +0.00 ± 0.00  |
| quick_counter | 20 | +0.00 ± 0.00  |
| through_ball | 20 | +0.00 ± 0.00  |

## manager: style chosen by score and time (share of decisions; counts are decisions, not samples)

| score | time | decisions | default | gegen | lowblock_cp |
|---|---|---|---|---|---|
| behind | 0-30 min | 42 | 0% | 100% | 0% |
| behind | 30-60 min | 78 | 0% | 100% | 0% |
| behind | 60-90 min | 95 | 0% | 100% | 0% |
| level | 0-30 min | 548 | 0% | 100% | 0% |
| level | 30-60 min | 346 | 0% | 100% | 0% |
| level | 60-90 min | 221 | 0% | 100% | 0% |
| ahead | 0-30 min | 96 | 0% | 100% | 0% |
| ahead | 30-60 min | 202 | 0% | 100% | 0% |
| ahead | 60-90 min | 253 | 0% | 100% | 0% |

Manager switches per match: 0.0 (n=100 matches).
