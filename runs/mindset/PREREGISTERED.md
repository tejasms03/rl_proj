# Mindset check: pre-registration (2026-12-08, before any match)

Question: does setting a player's mindset (engine patch `set_mindset`) change what he does on
the ball?

Background: the engine gives each role one mindset (GK/CB 0, FB/DM 0.25, CM/wide 0.5, AM 0.75,
CF 1.0). It sets how much a player values passing forward over keeping it safe (forward weight
2 + 6 x mindset, pass risk floor 0.2 x (1 - mindset)), panic clearances (mindset < 0.25), and
off-ball laziness, defensive help and chase distance. Formation spot is not touched.

Setup: `manager/mindset_check.py`; compact all match, keeper v3, AI outfield 0.95 vs AI 0.95
(opponent style from the seed), seeds 4501-4532, each played twice: both centre-backs (slots 4
and 5) as the engine gives them (0) vs both at 0.5 for the whole match. Paired by seed. Stall
breaker on if the stall breaker v2 check (runs/stall_v2) passed, else off; the same in both
matches of a pair.

Measure: forward gain per completed centre-back pass (receiver's x when he gets the ball minus
the centre-back's x at his last touch, m), averaged per match.

Stall rule: a match that freezes (ball path over 300 open-play steps < 3 m; the env ends it) is
a stall. Pairs with a stall in either match, or with no completed centre-back pass in either
match, are left out of the main test (counted; the all-pairs table is reported too).

Pass mark: with the centre-backs at 0.5, forward gain per completed pass is higher than as given
by more than 2 SE (paired, mean ± SE over the kept matches). Share of passes gaining > 5 m,
passes and balls lost, their depth, shots, xG for and against, goals and goal difference are
reported with no pass mark.

Control (done first): the patch is inert when unused, positions identical to the unpatched
engine with every player AI (seeds 1 and 2, 1500 steps, 0.95 both sides).

Decision: PASS -> mindset is a lever for building styles (ball-playing CB, defensive winger,
false 9 with an offset) in the runner x style test. FAIL -> styles use runner and formation
offsets only.
