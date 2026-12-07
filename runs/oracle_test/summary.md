# Oracle-value test: result (2026-12-06)

Pass marks: `PREREGISTERED.md` (SHA-256 in `frozen.sha256`, written before recording).
30 matches AI vs AI at 0.95 both (seeds 201-222 train, 223-224 validation, 225-230 test).
Top-1 move accuracy (within one sector after the slash), test matches; gain over BASE near their
carrier paired by match, mean ± SE over 6 matches.

| Inputs | all rows | choice rows | near carrier | near, choice rows | near gain vs BASE |
|---|---|---|---|---|---|
| BASE (physics + own-velocity direction) | 0.508 / 0.735 | 0.432 / 0.662 | **0.479** / 0.733 | 0.397 / 0.657 | |
| + formation spot (static, moving, role) | 0.511 / 0.738 | 0.441 / 0.673 | 0.477 / 0.735 | 0.399 / 0.664 | −0.002 ± 0.003 |
| + marking | 0.512 / 0.741 | 0.434 / 0.667 | 0.479 / 0.736 | 0.397 / 0.660 | +0.001 ± 0.002 |
| + time to ball, sent to ball / presser / runner | 0.512 / 0.739 | 0.434 / 0.666 | 0.476 / 0.735 | 0.390 / 0.657 | −0.003 ± 0.002 |
| + smoothed possession | 0.510 / 0.735 | 0.432 / 0.661 | 0.476 / 0.731 | 0.393 / 0.655 | −0.003 ± 0.001 |
| + ball's 3-3.5 s average, offside line | 0.511 / 0.738 | 0.434 / 0.665 | 0.479 / 0.734 | 0.394 / 0.655 | −0.000 ± 0.002 |
| **ALL** | 0.519 / 0.749 | 0.454 / 0.686 | **0.484** / 0.745 | 0.414 / 0.677 | **+0.005 ± 0.003** |

Keep-moving alone, near their carrier: 0.483 (O1: 0.49). O1's copy: 0.50.

No-model check (training matches, choice rows with a moving label): the AI's move points straight
at its formation spot 19.9% (moving spot 18.9%), at the player it marks 6.7%, at the ball 12.9%,
at the ball's 3 s average 7.8% (O1: formation 17%, marked 3%; ball 0.13).

**Verdict (pre-registered): supports O1.** Gate passed (BASE 0.479 >= 0.47); ALL 0.484 < 0.55 and
the gain (+0.005 ± 0.003) is not > 2 SE. None of the team-level values the AI reads makes its move
more predictable. Not exposed here: the support-position force field, the hunting defend
position and the controller's own memory. Exposing those is exposing the decision itself, which
only helps if the AI runs alongside our network.
