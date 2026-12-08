# Situation replay: marking_tight_v2

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- dist_3s_on_m, marking - none: -17.368 ± 0.513 -> moved > 2.5 SE

Condition (1) met; condition (2) not met (6.60 m, see the end) -> **overall FAIL 🔴** (the pre-registration needs both)

| measure | none | marking - none |
|---|---|---|
| steps_3s_on | 41.026 | +1.319 ± 1.154 (30 matches, 348 situations) |
| dist_3s_on_m | 24.127 | -17.368 ± 0.513 (30 matches, 282 situations) |
| within_3m_3s_on | 0.008 | +0.432 ± 0.022 (30 matches, 282 situations) |
| dist_last2s_m | 23.787 | -17.242 ± 0.643 (30 matches, 282 situations) |

Pass mark (2): mean distance with the order, 3 s on: 6.60 ± 0.44 m (30 matches) -> not under 5 m 🔴. Overall verdict needs (1) and (2).
