# D1: our set pieces now (game's hard AI both sides, nothing handed over)

Seeds 14300-14339 (40), each with our side default, gegen and lowblock; theirs one habit per seed in rotation (short_passer, long_baller, dribbler, quick_counter, through_ball). Per match, mean ± SE over matches (n). xG: shots within 10 s of the set piece starting, project table.

| set piece (ours) | style | per match | our xG per match (10 s) | our shots per match | their xG per match (10 s) |
|---|---|---|---|---|---|
| free kick, their half | default | 0.05 ± 0.03 (40) | 0.008 ± 0.008 (40) | 0.03 ± 0.02 (40) | 0.000 ± 0.000 (40) |
| free kick, their half | gegen | 0.47 ± 0.12 (40) | 0.038 ± 0.019 (40) | 0.10 ± 0.05 (40) | 0.000 ± 0.000 (40) |
| free kick, their half | lowblock | 0.05 ± 0.03 (40) | 0.000 ± 0.000 (40) | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) |
| free kick, their half | all | 0.19 ± 0.05 (120) | 0.016 ± 0.007 (120) | 0.04 ± 0.02 (120) | 0.000 ± 0.000 (120) |
| free kick, our half | default | 1.95 ± 0.23 (40) | 0.053 ± 0.027 (40) | 0.12 ± 0.06 (40) | 0.000 ± 0.000 (40) |
| free kick, our half | gegen | 2.85 ± 0.36 (40) | 0.064 ± 0.029 (40) | 0.15 ± 0.07 (40) | 0.000 ± 0.000 (40) |
| free kick, our half | lowblock | 0.20 ± 0.07 (40) | 0.000 ± 0.000 (40) | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) |
| free kick, our half | all | 1.67 ± 0.18 (120) | 0.039 ± 0.013 (120) | 0.09 ± 0.03 (120) | 0.000 ± 0.000 (120) |
| corner | default | 0.17 ± 0.06 (40) | 0.000 ± 0.000 (40) | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) |
| corner | gegen | 0.25 ± 0.09 (40) | 0.046 ± 0.025 (40) | 0.12 ± 0.06 (40) | 0.000 ± 0.000 (40) |
| corner | lowblock | 0.10 ± 0.05 (40) | 0.022 ± 0.015 (40) | 0.05 ± 0.03 (40) | 0.000 ± 0.000 (40) |
| corner | all | 0.17 ± 0.04 (120) | 0.023 ± 0.010 (120) | 0.06 ± 0.02 (120) | 0.000 ± 0.000 (120) |
| penalty | default | 0.03 ± 0.02 (40) | 0.007 ± 0.007 (40) | 0.03 ± 0.02 (40) | 0.000 ± 0.000 (40) |
| penalty | gegen | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) |
| penalty | lowblock | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) | 0.00 ± 0.00 (40) | 0.000 ± 0.000 (40) |
| penalty | all | 0.01 ± 0.01 (120) | 0.002 ± 0.002 (120) | 0.01 ± 0.01 (120) | 0.000 ± 0.000 (120) |

Our free kicks in their half: 23; distance to goal median 54 m; 9% within 30 m. A shot within 10 s after 22% of them (50% of those within 30 m).

**Stop rule (plan step 20): our xG from free kicks in their half 0.016 ± 0.007 per match (all styles, 120 matches): below 0.05.**
