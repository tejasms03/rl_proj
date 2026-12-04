# Decisions: scouting branch (merge into docs/DECISIONS.md)

| Date | Decision | Value | Evidence |
|---|---|---|---|
| 2026-12-03 | Scout window valid when ≥ 50% of its steps are open play (brief's proposal); restart steps count toward the window length but not toward any feature | `MIN_OPEN = 0.5` | brief 3.5 |
| 2026-12-03 | A pass between two of their players counts when the new owner is held ≥ 3 steps (0.3 s); length = ball position at the passer's last touch to the receiver's first | `PASS_HOLD = 3` | brief 3.6 |
| 2026-12-03 | Counter speed: net ball movement toward our goal 50 steps after they win the ball (open play); events whose 50 steps run past the window end are skipped | `COUNTER_STEPS = 50` | brief 2.1 |
| 2026-12-03 | Empty phase (e.g. they never had the ball in the window): that feature is 0 so `features()` stays finite | | `tests/test_scouting.py` |
| 2026-12-03 | Shuffled-label control: SE across permutations, not across matches (every test match shares the same permutations; by-match SE read 23% ± 0.8% on null synthetic data and false-failed) | 100 permutations; null synthetic data: 17.0% ± 1.1% | dry run on synthetic data |
| 2026-12-03 | Classifier for the pass marks chosen by 5-fold CV over training matches (centroid vs softmax λ ∈ {0.001…1}); test set scored once | | `runs/readability/PREREGISTERED.md` |
| 2026-12-03 | `record` asserts left_team_difficulty == right_team_difficulty and saves both per match (difficulty scales every player's stats on that team) | 0.6 / 0.6 (TwoTeamEnv default) | brief update 2026-12-03 |
