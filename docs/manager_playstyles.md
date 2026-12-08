# Manager: from best structure to real playstyles (2026-12-08)

Frame for every report on the manager work.

## Round 1: what structure does this game play best in?

The team-style tests (style matrix, gate test, manager training on the 7 team-wide styles of
`manager/style_counter.py`) asked which team shape wins. Answer: **compact** beats every shape at
equal strength (0.95 v 0.95), and no switching rule beats always-compact (gate test, pre-registered
FAIL; training collapses onto compact within 30 min). The team dials only change shape (depth,
width, focus, chase distance); they really apply (narrow defends 22.5 m wide, wide 45.6 m), but
nobody's job changes, so "wide" was a wide block, not wing play. Round 1 gave us the base
structure, not playstyles.

Round 1 was deliberately an optimisation problem: find the best structure once and fix it, so
the shape does not become another fluid dial the manager (or we) must search over every match.
Compact is the fixed base; round 2's levers sit on top of it.

## Round 2: playstyles from individual levers

A playstyle is defined by a few players (false 9: the striker; wing play: wingers and full backs),
so the manager needs per-player levers, as engine "calls" for both teams. Each lever is checked
inert when unused, then for a behaviour change against a pass mark written first (paired seeds,
mean ± SE over matches).

| Lever | Result |
|---|---|
| Marking (`set_marking`) | FAIL 🔴: CB-striker distance −1.28 ± 0.64 m; engine marking keeps the marker near goal (runs/marking) |
| Named runner (`set_runner`) | PASS 🟢: winger level with / beyond their last defender 5.7% → 18.1% of our possession, +12.4 ± 2.8 pts; shots +0.69 ± 0.37, xG +0.26 ± 0.14 (no pass mark) (runs/attack_run) |
| Formation spot per player (`set_position_offset`) | written, to test |
| Support man, press leader, line height | planned |

Side fix: about 5% of matches froze (a player standing on the ball, his marker never tackling).
The manager env ends a frozen match (`end_stalls`); the engine option `stall_breaker` is under
test (runs/stall).

Next: styles built from these levers, each with a measured signature; then the "how to beat each
style" table (their style × our answer × strength gap, counters picked on half the seeds and
scored on the other); train the manager only if the best answer depends on the opponent.

## Placeholder predictions (untested guesses, 2026-12-08)

By strength gap: much stronger → compact + aggressive runners; slightly stronger → compact + one
runner; equal → compact + a runner chosen against their shape (counter-play most likely here);
weaker → deep compact + one counter-runner, little pressing.

By their style (equal strength): wing play → compact and narrow, let them cross; false 9 →
compact, holding mid tight, line held; high press → runners in behind; park the bus (not built yet:
a bundle of existing dials, deep + short + narrow + low press, signature to check) → stretch
them wide + a runner, expect draws; their striker making all runs → a deep line, not a high one
(offside is rare, ~0.3 calls a match).

Overall bet: compact stays the base; the manager's real skill is who runs and how many. Most
likely wrong: the "much stronger" row (more attackers may just invite counters).

## Limits (2026-12-08)

- Dials and calls only steer players the game AI controls. An agent- or human-driven player
  ignores them (today: our keeper v3). Mixed teams would need the instruction given to those
  agents as an input they are trained to follow (`outfield/env/instructions.py` is the start).
- A human with a gamepad controls one player at a time; the other 10 are game AI and can follow
  dials and calls, but the human has no way to choose them. A human can only play a style through
  the player they hold.
