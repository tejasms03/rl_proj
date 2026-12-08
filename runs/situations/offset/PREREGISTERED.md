# Position-offset test, situation check: pre-registration (2026-12-08, before any counted replay)

**Why.** `set_position_offset(side, player, attack=(dx, dy), defend=(dx, dy))` exists and is inert
when unused, but nobody has checked a player actually stands where told (brief B). No engine
change on this branch; engine `ops/local/engine_ref` (Aniketh's pinned attack-run build, the
inert reference).

**Setup.** `manager/situation_offset.py` on `manager/situation_replay.py`: all-AI 11 v 11, both
difficulties 0.95, our shape `STYLES["compact"]`.
- Trigger: settled possession in their half: we have owned the ball for 20 steps (2 s) with the
  ball at x > 0, open play (a loose ball between our touches keeps the count). ≥ 50 steps apart,
  up to 12 per match.
- Arms from the same snapshot (attack offsets; defend (0, 0)): none; home (LB slot 3, (0, 0));
  attacking (LB 3, (15, 0)); inverted (LB 3, (5, −10)); deep striker (CF slot 2, (−15, 0)).
- Measure: the player's mean position over 3-10 s after the trigger (from when he could have
  arrived), only while we keep the ball (stop when they own it, or at a restart). Forward = toward
  their goal; the LB's outward = toward his own touchline, whose side is taken in each trace from
  our LM (slot 10) and RM (slot 1). Move = arm − none on the same snapshot.
- Seeds 7601-7640 (40 matches). Per match: mean move over its moments; then mean ± SE over matches.

**Pass mark, per profile (attacking, inverted, deep striker).** PASS if both:
1. the move along the ordered direction ("toward") is **more than 2.5 SE** above 0; and
2. the **mean move ends within 3 m of the ordered offset**: |mean move − (dx, dy)| ≤ 3 m, using the
   mean over matches of each component.
Reported, no pass mark: the per-moment distance to the spot (spread of individual moments).

**Control.** home: setting (0, 0) removes the offset, so the arm must equal none (both components
within 2 SE; replays are exact, so exactly 0 is expected). If it moves, the measure is broken and
nothing else is read.

**Decided before freezing, from the 2-seed trial (seeds 7690-7691, not counted):** "within 3 m" is
the mean move (individual moments vary by 6-8 m while the means landed 0.6-3.1 m from the spot);
the outward side comes from LM/RM in each trace (a fixed sign was wrong: diagnostic on seed 7690,
LM +17 m, RM −23 m; ordered out the LB moved +9 m, ordered in −6 m). Same diagnostic: the RB
(slot 6) did not move at all for dy ±10; not part of this test, reported in the summary.

**Decision.** PASS profile → usable in styles. FAIL → trace one moment (positions and
`get_last_commands("left")`), find the engine rule pulling him back, bypass it for players with an
offset, rebuild, inert check, re-test as v2 on seeds 7641-7680.
