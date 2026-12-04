# Readability test: pre-registered before `fit` (2026-12-03)

Written before any match was recorded. Values are the brief's proposals (section 4); the
project owner confirms them before `fit` is run. If any value changes, the change and the
time are written here before `fit`.

**Status: proposed, awaiting confirmation by the project owner (Tejas).**

## Data
- Opponent (right): `ScriptedTeam(dials=True)` + `FixedPlan(style)`, whole match. Six styles.
- Ours (left): `ScriptedTeam(dials=True)` + `FixedPlan(ours)`, `ours` drawn per match with
  `np.random.default_rng(seed)`.
- 20 matches per style, seeds 1001-1120 (style index × 20 + k + 1001), each seed once.
- `11_vs_11_stochastic`, `ball_magnet: True`, `ai_difficulty` 0.6 both sides (TwoTeamEnv default; `record` asserts left == right and saves both values per match).
- Window 300 steps (30 s), non-overlapping, 10 per match. Valid if ≥ 50% of its steps are
  open play (`game_mode == 0`). Passes count when the new owner is held ≥ 3 steps (0.3 s).

## Split and classifiers
- By match: first 70% of each style's matches by seed train (14), the rest test (6).
- Features standardised with training mean and SD only.
- Candidates: nearest centroid; softmax regression with L2 λ ∈ {0.001, 0.01, 0.1, 1}.
- The candidate with the best 5-fold cross-validation accuracy over TRAINING matches (folds by
  match) is the one scored on the test set. The test set is scored once.
- Accuracy = mean over test matches of each match's window accuracy; SE across matches.
- 5-class accuracy: a possession ↔ wing_play mix-up in the 6-class predictions counts as correct.
- Shuffled-label control: style labels permuted across training matches, 100 permutations,
  same pipeline; mean accuracy with SE across permutations.

## Pass marks
1. Leakage control: shuffled-label accuracy within 2 SE of 1/6.
2. Readable: 6-class test accuracy ≥ 80% (chance 17%).
3. Readable except the known pair: if 2 fails, 5-class accuracy ≥ 80%.

If 1 fails, nothing else counts. If 2 and 3 both fail at 300 steps, the same is run once more
with 600-step windows (`--window 600`, `runs/readability_600`), labelled second try.
