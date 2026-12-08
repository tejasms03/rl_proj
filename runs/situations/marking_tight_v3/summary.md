# Situation replay: marking_tight_v3

Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference (arm - base, same snapshot), averaged per match; mean ± SE over matches.

- dist_3s_on_m, marking - none: -15.280 ± 0.524 -> moved > 2.5 SE

**PASS 🟢** (pass: either primary measure moves by more than 2.5 SE)

| measure | none | marking - none |
|---|---|---|
| steps_measured | 17.761 | +1.061 ± 0.899 (40 matches, 461 situations) |
| dist_3s_on_m | 19.427 | -15.280 ± 0.524 (39 matches, 209 situations) |
| within_3m_3s_on | 0.015 | +0.542 ± 0.029 (39 matches, 209 situations) |

Pass mark (2): mean distance with the order: 4.20 ± 0.26 m (39 matches) -> under 5 m 🟢. Overall verdict needs (1) and (2).

**Overall: PASS 🟢** (both: (1) distance lower by 15.3 ± 0.5 m, about 29 SE; (2) 4.20 ± 0.26 m with the order, under 5 m).
