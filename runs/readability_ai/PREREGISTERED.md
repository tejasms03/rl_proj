# Scout on the hard-AI team: pre-registered before any match (2026-12-07)

Pass marks copied from `docs/handoff/scout_ai/brief.md` section 4 (Tejas's proposals, sent
2026-12-07); confirmed by Aniketh on 2026-12-07 before recording. Any change is written here,
with the time, before `fit`.

## Data
- Both sides: game AI at difficulty 0.95 (`AIManagerEnv`; `record` asserts left == right).
  Our keeper: keeper v3. We play `compact` all match.
- Right team: one of the 7 engine styles (`manager.ai_env.NAMES`) for the whole match.
- 7 styles × 20 matches = 140, seeds 5001-5140 (style index × 20 + k + 5001).
- Window 300 steps (30 s), non-overlapping, 10 per match; valid if ≥ 50% open play.
- Split by match: first 14 of each style's matches by seed train, last 6 test.
- Classifier: nearest centroid or softmax (L2 λ ∈ {0.001, 0.01, 0.1, 1}), the best by 5-fold CV
  over training matches; test set scored once. Accuracy = mean over test matches of window
  accuracy, SE across matches.
- Shuffled-label control: labels permuted across training matches, 100 permutations, SE across
  permutations.

## Pass marks
1. Leakage control: shuffled-label accuracy within 2 SE of 1/7 (14.3%). If it fails, nothing else counts.
2. Readable: 7-class test accuracy ≥ 70% (chance 14%).
3. Readable except the known pair: if 2 fails, 6-class (compact + deep_block merged) ≥ 70%.
   If 2 and 3 both fail: once more with `--window 600` (`runs/readability_ai_600`), labelled second try.
4. Danger readout, stable: the same player is danger #1 in two consecutive valid windows in
   ≥ 60% of pairs (per-match share over all 140 matches, mean, SE across matches; pairs where
   either window has no #1 are skipped and counted).
5. Danger readout, attackers: danger #1 is AM or CF (roles 8-9) in ≥ 60% of valid windows with a
   #1 (per-match share, mean, SE across matches).

## Amendment (2026-12-07 23:58 ET, before any match was recorded)
`their_width_att` / `their_width_def` are now the y span of their outfield players (was mean
|y|), because the step-7 shape check failed with mean |y| (narrow 13.0 m vs wide 12.7 m) while the
span separates them (21.4 vs 46.7 m). Pass marks unchanged.
