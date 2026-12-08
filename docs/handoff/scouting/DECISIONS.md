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
| 2026-12-07 | Scout retargeted to the hard-AI team (brief `docs/handoff/scout_ai`): `danger()` added, `Scout` interface unchanged | DANGER_K = 3, DANGER_NAMES = own_half_share, mean_x_m, space_m, is_forward | `tests/test_scouting.py` (14 pass) |
| 2026-12-07 | "In our half" for danger = the owner's own x < 0 on steps he owns the ball (not the ball's x), open play only | owner's state, brief 3.8 | `test_danger_their_half_counts_for_nothing` |
| 2026-12-07 | Danger tie-break: equal own-half steps → further into our half (lower x in our frame) first. The brief says "higher mean x first"; in our frame that is the LESS advanced player, read as a frame slip. Ties are rare (integer step counts) | lower mean x first | ask Tejas |
| 2026-12-07 | Our nearest outfield player for `space_m`: rows with left_team_roles != 0 (rows 1-10 when roles are missing) | | `test_danger_space_to_nearest_outfield_player` |
| 2026-12-07 | Leak grep extended to `their|opponent|ai_env` with a word boundary on `their` (the pinned feature names start with `their_`); comments in scouting.py reworded to "right team" | `sides\[1\]|plan|sampler|info|\btheir\b|opponent|ai_env` | `readability_ai.leak_check` |
| 2026-12-07 | `readability_ai.STYLES` is a literal tuple, asserted equal to `ai_env.NAMES` in `record`, so `fit` runs without the engine | | |
| 2026-12-07 | Plan step 7 shape check is `readability_ai shape` (narrow, wide, deep_block, default; seed 5999) | | dry run on a fake env catches a wrong frame |
| 2026-12-07 | Danger checks (marks 4-5) use all matches (nothing is fitted); role of each danger player saved per window from our raw `right_team_roles` | | |
| 2026-12-07 | `their_width_att` / `their_width_def` changed from mean \|y\| to the y span of their outfield players (name, order, shape unchanged). Found by the plan step 7 shape check before any recording | live path, seed 5999: mean \|y\| narrow 13.0 m vs wide 12.7 m (FAIL); span narrow 21.4 m vs wide 46.7 m; style_counter config path span 21.2 vs 46.7 m (brief: 22.5 vs 45.6). Mean \|y\| reads where a block sits sideways, not how wide it is | `readability_ai shape --config-path`, `test_width_is_span_not_side` |
| 2026-12-07 | PyTorch must be installed in the `grf` env from conda-forge (`conda install -c conda-forge pytorch`), not pip: the pip wheel's own libomp aborts next to the env's (OMP Error #15). Not in environment.yml | | Aniketh's Mac |
