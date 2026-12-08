# Slot-fix re-test, whole matches: pre-registration (2026-12-08, before any counted match)

Why: role labels do not match positions (manager/slots.py). (a) The press cover chose its back line
by label (CB/LB/RB = slots 3-6), so two real defenders (1, 2) could chase and two midfielders held;
fixed in the engine (lib_slotfix: back line and holding midfielder by formation spot). The
press_noslide PASS was with the old back line. (b) The census mindset arm put mindset 1.0 on slot 1,
a full-back; it cost +0.48 ± 0.12 shots against. A theory check (16 seeds, not counted) found fewer
of us behind the ball when we lose it (7.6 -> 7.0) and 3x the chances against. Tejas's fix:
attacking mindset only on attackers, with anchors (holding midfielder and full-backs stay back).

Method: `manager/slotfix_matches.py`, whole matches as the census (compact, keeper v3, AI 0.95 v
0.95, opponent style from the seed, full time, stall breaker off), engine lib_slotfix (inert check
passed). Seeds 10201-10328 (128), every arm played on every seed. Arms: off; press (3 hunters, 50 m,
push 10 m, cover 0.3, no slides; fixed back line); mind_att (mindset 1.0 on 8, 9, 10, 7);
mind_anchor (mind_att + mindset 0.25 on 6, 1, 4). Smoke (seed 6052, not counted) before this file.

Pass marks (arm - off, paired by seed, mean ± SE over 128 matches):
- press: (1) xG for not lower by more than 2 SE AND (2) shots against not higher by more than 2 SE.
- mind_anchor: (1) xG for not lower by more than 2 SE AND (2) shots against not higher by more
  than 2 SE.
Reported, no pass mark: mind_att - off; mind_anchor - mind_att on xG against and shots against
(does the anchor close the space); goal difference, goals, freezes for every arm.

Decision: press PASS -> it stays the base of Gegenpressing. mind_anchor PASS -> Kamikaze and the
attacking styles use mindset only with anchors. FAIL -> trace, fix, re-test.
