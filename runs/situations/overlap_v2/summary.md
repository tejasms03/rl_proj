# Situation replay: overlap_v2

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- fb_gain_3s_m, overlap - none: +4.964 ± 0.569 -> moved > 2.5 SE

**PASS 🟢** (pass: either primary measure moves by more than 2.5 SE)

| measure | none | overlap - none |
|---|---|---|
| fb_gain_3s_m | 3.380 | +4.964 ± 0.569 (35 matches, 90 situations) |
| fb_ahead_5s | 0.089 | +0.098 ± 0.038 (35 matches, 90 situations) |
| pass_to_fb_10s | 0.056 | +0.016 ± 0.036 (35 matches, 90 situations) |
| crosses_10s | 0.089 | -0.007 ± 0.026 (35 matches, 90 situations) |
| shots_10s | 0.122 | +0.026 ± 0.029 (35 matches, 90 situations) |
| xg_10s | 0.042 | +0.008 ± 0.009 (35 matches, 90 situations) |
| xg_against_10s | 0.000 | +0.000 ± 0.000 (35 matches, 90 situations) |
| lost_10s | 0.556 | -0.005 ± 0.047 (35 matches, 90 situations) |
| free_kick | 0.044 | +0.014 ± 0.018 (35 matches, 90 situations) |

## Verdict (by hand, 2026-12-08, against PREREGISTERED.md)

- 🟢 Primary: the paired full-back's largest forward gain within 3 s, overlap − none,
  +4.96 ± 0.57 m (8.7 SE; 35 matches, 90 moments, seeds 7801-7840). PASS. The real full-backs
  (slots 1 and 4, manager/slots.py) run further than v1's wrong players (+4.0 m).
- Secondary: ahead of the ball within 5 s +0.10 ± 0.04.
- Free kicks +0.014 ± 0.018 (not higher). Shots +0.026 ± 0.029, xG +0.008 ± 0.009 within 10 s
  (not significant). Passes to the full-back +0.02 ± 0.04, crosses −0.01 ± 0.03.
- By side (per moment): winger 8 -> full-back 1: 38 moments, mean gain diff +4.7 m; winger 10 -> full-back 4: 52 moments, mean gain diff +4.6 m.
- free kicks none 4 overlap 5 of 90.
- Frozen files OK before and after.
