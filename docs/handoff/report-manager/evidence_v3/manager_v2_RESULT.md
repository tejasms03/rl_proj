# Manager v2: result (2026-12-09)

**Frozen v2 = always gegen2** (gegen + second balls). No learner or rule beats it with the v2 style set.

Evidence (all SCREENS, spare seeds):
- v1 (Aniketh): the trained manager = always gegen at all 1881 decisions; hand rules that switch to low block
  when ahead: +0.04 points (n=100) (`docs/manager_v1/REPORT.md` §5, §7b).
- v2 C (`runs/manager_v2/reader/summary.md`, 1080 matches, seeds 15001-15020 x 18 habit x gap): against every
  habit and at every strength, no style beats gegen2 on points; low block + counter-press -0.07 to -0.40,
  default -0.28 to -0.68 (n=60 per habit). Second balls removed gegen's one weak spot (long balls), which was
  low block's only habit edge. Low block still concedes less when weaker (xG against -0.17 +- 0.05, n=120) but
  costs points (-0.29 +- 0.12).
- So: a manager only adds value once some style beats gegen2 somewhere. The habit reader (held-out accuracy
  0.39, chance 0.17; dribbler read right 558/673) is kept for when one does.

Next (v3 base): search for a style that beats gegen2 in some game state (`docs/manager_v2/STYLE_SEARCH.md`).
