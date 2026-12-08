# Situation replay: overlap

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- fb_gain_3s_m, overlap - none: +4.023 ± 0.667 -> moved > 2.5 SE

**PASS 🟢** against `PREREGISTERED.md`: fb_gain_3s_m, overlap − none, +4.02 ± 0.67 m (6.0 SE, higher;
mark: higher by more than 2.5 SE). The tool's own header (either direction) agrees here.

| measure | none | overlap - none |
|---|---|---|
| fb_gain_3s_m | 3.546 | +4.023 ± 0.667 (31 matches, 67 situations) |
| fb_ahead_5s | 0.060 | +0.110 ± 0.055 (31 matches, 67 situations) |
| pass_to_fb_10s | 0.060 | +0.060 ± 0.047 (31 matches, 67 situations) |
| crosses_10s | 0.045 | -0.032 ± 0.032 (31 matches, 67 situations) |
| shots_10s | 0.239 | -0.048 ± 0.032 (31 matches, 67 situations) |
| xg_10s | 0.086 | -0.022 ± 0.014 (31 matches, 67 situations) |
| xg_against_10s | 0.006 | -0.007 ± 0.007 (31 matches, 67 situations) |
| lost_10s | 0.612 | -0.012 ± 0.057 (31 matches, 67 situations) |
| free_kick | 0.060 | -0.065 ± 0.045 (31 matches, 67 situations) |

## Verdict and notes (by hand, 2026-12-08)

- 🟢 Primary: the paired full-back's largest forward gain within 3 s rises from 3.5 m to 7.6 m,
  +4.02 ± 0.67 m (31 matches, 67 moments, seeds 7301-7340). PASS.
- Secondary: ahead of the ball within 5 s 6% → 17%, +0.11 ± 0.06 (2.0 SE).
- Free kicks not higher (−0.065 ± 0.045): the overlap does not foul or run offside here.
- Shots −0.048 ± 0.032 and xG −0.022 ± 0.014 within 10 s are lower by about 1.5 SE (not
  significant); passes to the full-back +0.06 ± 0.05, crosses −0.03 ± 0.03. Whether the run helps
  the attack is not shown; the whole-match check (shots against) is next.
- Most moments are on the left (LM receiving); the RM rarely receives in their half in these
  matches, so the right pair is thinly tested.
- Frozen files checked OK before and after the run.
