# Manager v2 C: habit reader + style table (SCREEN data, training seeds 15001-15020)

Reader: softmax regression on 14 features (time + mean observation since kick-off); fit on seeds 15001-15015 (11341 decisions), checked on 15016-15020 (3814 decisions). Chance = 0.17.

Accuracy: train 0.43, held-out 0.39.

| minute | held-out accuracy (want ↑) | share with p > 0.6 | accuracy when p > 0.6 | n decisions |
|---|---|---|---|---|
| 15-30 min | 0.31 | 0.19 | 0.63 | 773 |
| 30-45 min | 0.35 | 0.17 | 0.73 | 806 |
| 45-60 min | 0.40 | 0.16 | 0.92 | 765 |
| 60-75 min | 0.42 | 0.14 | 0.84 | 758 |
| 75-90 min | 0.49 | 0.18 | 0.84 | 712 |

Held-out confusion (rows = true habit, columns = read as): short_passer, long_baller, dribbler, quick_counter, through_ball, crosser

| true \ read | short_passer | long_baller | dribbler | quick_counter | through_ball | crosser |
|---|---|---|---|---|---|---|
| short_passer | 237 | 46 | 111 | 49 | 81 | 110 |
| long_baller | 76 | 86 | 125 | 68 | 140 | 123 |
| dribbler | 45 | 3 | 558 | 23 | 18 | 13 |
| quick_counter | 115 | 126 | 82 | 125 | 93 | 81 |
| through_ball | 107 | 22 | 46 | 79 | 227 | 148 |
| crosser | 108 | 33 | 60 | 84 | 109 | 257 |

Style table: points per match, style minus always_gegen2, paired by (seed, gap), mean ± SE (n). A style replaces gegen2 only if better by > 1 SE (rule written before the run).

| their habit | low block + counter-press (want ↑) | default (want ↑) | style the manager plays |
|---|---|---|---|
| short_passer | lowblock_cp -0.07 ± 0.17 (60) | default -0.48 ± 0.20 (60) | **gegen2** |
| long_baller | lowblock_cp -0.12 ± 0.17 (60) | default -0.28 ± 0.20 (60) | **gegen2** |
| dribbler | lowblock_cp -0.15 ± 0.16 (60) | default -0.67 ± 0.22 (60) | **gegen2** |
| quick_counter | lowblock_cp -0.40 ± 0.16 (60) | default -0.50 ± 0.20 (60) | **gegen2** |
| through_ball | lowblock_cp -0.22 ± 0.17 (60) | default -0.43 ± 0.18 (60) | **gegen2** |
| crosser | lowblock_cp -0.10 ± 0.16 (60) | default -0.68 ± 0.19 (60) | **gegen2** |
