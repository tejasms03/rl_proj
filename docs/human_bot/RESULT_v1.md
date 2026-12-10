# Human bot v1: validation result (2026-12-09, seeds 19001-19020, marks in PREREGISTERED.md)

PASS: 10 of 10 measures close (mark: >= 8). CONTROL holds: the default AI is not close on 4 of 6.
| Measure | Him (10 games) | Bot v1 (20) | Default AI (20) |
|---|---|---|---|
| pass_len_m | 14.47 +- 0.58 | 12.23 +- 0.44 | 10.88 +- 0.37 |
| through_share | 0.23 +- 0.02 | 0.31 +- 0.04 | 0.22 +- 0.02 |
| crosses | 0.10 +- 0.10 | 0.05 +- 0.05 | 0.58 +- 0.18 (not close) |
| carry_per_spell_m | 5.25 +- 0.67 | 4.60 +- 0.21 | 10.27 +- 1.09 (not close) |
| passes_per_spell | 0.35 +- 0.04 | 0.35 +- 0.02 | 0.77 +- 0.07 (not close) |
| pass_forward_share | 0.61 +- 0.05 | 0.58 +- 0.03 | 0.42 +- 0.02 (not close) |
| held_sprint | 0.70 +- 0.08 | 0.59 +- 0.01 | - |
| held_team_pressure | 0.09 +- 0.03 | 0.10 +- 0.01 | - |
| slides_per_match (median) | 7.5 | 8.3 | - |
| switches_per_match | 81.4 +- 10.6 | 74.4 +- 1.2 | - |
Notes: his slide counts range 0-163 per game, so that measure is close almost by default; pass length is
close by the 25% rule. Goals per match: him 0.80 scored / 2.07 conceded; bot 0.28 / 3.10; default AI 0.43 / 0.96.
Tejas then explained his recovery (circle rush, then L2 jockey), which v1 lacked: superseded by bot v2
(PREREGISTERED_v2.md). The v1 tactics run was stopped after 36 of 720 matches; not counted.
