# Attacking-run check: pre-registration (2026-12-08, before any match)

Question: does naming the attacking runner (engine patch `set_runner`) change what that player
does?

Background (census, 8 matches, seeds 4101-4108, no pass mark): the AI starts 16.4 ± 4.2 runs per
match, a run is on for 31% ± 8% of our open-play possession; of 129 runs, the left winger
(slot 10) started 11.

Setup: `manager/attack_run_check.py`; compact all match, keeper v3, AI outfield 0.95 vs AI 0.95
(opponent style from the seed), seeds 4201-4232, each played twice: no runner named vs our left
winger (slot 10) named as the runner for the whole match. Paired by seed.

Measure: over the steps we have the ball in open play, the share in which the winger is level
with or beyond their last outfield defender (within 2 m).

Stall rule: a match is a stall if at any point the ball's path over 300 consecutive open-play
steps is under 3 m. Pairs with a stall in either match are left out of the main test (counted
and reported; the all-pairs table is reported too).

Pass mark: with the winger named, that share is higher than without by more than 2 SE (paired,
mean ± SE over the kept matches). Runs started, his mean x, shots, xG, goals and goal difference
are reported with no pass mark.

Control (done first): the patch is inert when unused, positions identical to the unpatched engine
with every player AI (seeds 1 and 2, 1500 steps, 0.95 both sides).

Decision: PASS -> the runner is a candidate manager option (next: whether it changes xG, as its
own pre-registered test). FAIL -> no runner option.
