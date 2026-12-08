# Making a lever create an impact: the method (2026-12-08)

A lever "works" only when the football move it is for ends in chances. A null on xG is never the
answer; it means the move breaks somewhere. Find where, find why, try fixes until it creates an
impact or the cause is shown to be out of reach.

## Steps

1. **Write the move as a chain.** Each link is one football event with a measure on the same
   paired snapshots (situation replay: lever off vs on, same moment).
2. **Find the first broken link.** Measure every link, off vs on. The first link that does not move
   (or moves the wrong way) is the break point. Everything after it is downstream, not a cause.
3. **Name the cause at the break point.** Candidate causes, each with its own measure:
   - space: is the player free (nearest opponent), is the lane open;
   - numbers: ours vs theirs in that zone;
   - timing: does the option exist when the decision is made;
   - the engine rule that makes the decision (file:line), and its numbers at those moments.
   Labelled "measured" or "hypothesis" until measured.
4. **List several fixes for that cause.** Each one an engine or lever change, off by default,
   inert-checked (`INERT: identical`).
5. **Screen the fixes** on spare seeds (not counted): does the broken link move? Keep the ones that
   do. Cheap: 10-15 seeds, the break-point measure only.
6. **Pre-register and test the survivor(s)** on fresh seeds: pass mark on the broken link (> 2.5 SE),
   then the next links reported. If the next link now breaks, go back to step 3 for that link.
7. **Impact test, whole matches:** xG for higher by > 2 SE, and shots against not higher by > 2 SE.
   Only this says the lever is ready for styles and training.

Stop rule: a lever gets at most three fix rounds; if the break point does not move after three, it
goes back to the owner with the diagnosis (what was tried, what each did).

## Lever 1: overlapping full-back (easiest: one move, two players, one engine decision)

Chain (winger 8 with full-back 1, winger 10 with full-back 4):

| link | measure | status |
|---|---|---|
| 1. winger receives in their half | trigger | ✅ |
| 2. full-back runs past him | forward gain 3 s: +5.0 ± 0.6 m | ✅ (overlap v2) |
| 3. full-back free, lane open, in time | d_on_any, d_fb_free_m, d_lane_m, d_first_on_s vs d_spell_s | measuring (overlap_diag) |
| 4. winger passes to him | pass_to_fb_10s 5.6% -> 7.2% (+0.02 ± 0.04) | ❌ first break |
| 5. full-back crosses / cuts back into the box | crosses_10s | downstream |
| 6. someone attacks the cross (men in the box, ours vs theirs) | to add | downstream |
| 7. shot, xG | xg_10s +0.008 ± 0.009 | downstream |

Causes at link 4, each with its measure:
- A. Engine pass rating (hypothesis, read in code): the winger rates mates by straight-line
  distance to the goal centre (weight 2 + 6 x mindset, vs 0.7 for space;
  `elizacontroller.cpp` ~908-1000, `player.cpp:546`). A full-back on the touchline is barely
  closer to goal than the winger. Measure: d_fr_gap at moments the overlap is on.
- B. Space: full-back marked or lane cut. Measure: d_fb_free_m, d_lane_m.
- C. Numbers: 2 v 2 or worse on the flank, not 2 v 1. Measure: d_flank_us vs d_flank_them.
- D. Timing: the winger decides before the full-back is past him. Measure: d_first_on_s vs
  d_spell_s (how long the winger keeps it).

Fixes by cause (screen several, keep what moves link 4):
- A1. Bonus in the winger's rating for the overlapping full-back while the overlap is on
  (three sizes).
- A2. Rate the overlapping full-back by "can he cross from there" (near the byline, wide of
  the box) instead of goal-centre distance.
- B1. Run on the outside line only when the lane is open; otherwise hold level (underlap off).
- C1. Third man: striker 9 or mid 7 makes a run to the near post at the same time (runner lever).
- D1. Winger holds: does not cut inside for up to 1.5 s while his full-back is behind him.
- Next link (5), if it then breaks: the full-back's own choice near the byline (cross vs cut
  inside); a cross/cut-back preference while the overlap is on.

Pass marks (proposed, Tejas's call, frozen before the counted run):
- link 4: pass_to_fb_10s higher by > 2.5 SE;
- impact (situations): xg_10s higher by > 2.5 SE; free kicks and xG against not higher by > 2 SE;
- impact (whole matches): xG for higher by > 2 SE, shots against not higher by > 2 SE.

Then the same method, in order of chain length: counter runs, press, marking (whole match), mindset.
