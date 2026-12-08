# Counter runs, situation check: pre-registration (2026-12-08 11:50, before any counted replay)

Why: the named runner works (runs/attack_run: winger in behind 5.7% -> 18.1%, +0.124 ± 0.028), but
the engine only starts a run in settled possession (GetBestPossessionTeam, every 500 ms, rating
gate), and its off-the-ball run only fires when the fading possession estimate is high, so nobody
runs in the first seconds after a turnover.

Engine change (Tejas's logic, `set_counter(side, player, window_s)`, build lib_counter, inert check
passed): for window_s after we win the ball in open play (actual possession), a listed player
sprints to a spot 4 m beyond their last outfield defender, in his own lane (override in
default_def/mid/off). Setting it while we already have the ball (first activation) starts a window.
Smoke (seeds 6001-6002, 12 situations, not counted): runners +8.9 m further forward at 4 s; ball
lost within 10 s +0.19.

Method: `manager/situation_counter.py`, seeds 7001-7040 (40 matches; the range planned for
Aniketh's handoff), engine shim engine_counter, every player game AI, both 0.95, compact. Trigger:
we win the ball in open play in our half (>= 5 s apart, <= 12 per match). Arms: none vs counter
(slots 1 RM, 2 CF, 10 LM, window 4 s). 10 s, stopping at the first restart.

Primary (counter - none, per situation, averaged per match, mean ± SE over matches): xg_10s, our
xG in the 10 s (project xG table, shot detector as manager/ai_env.py).
Pass mark: xg_10s higher by more than 2.5 SE.
Control: x_gain_4s_m (runners' mean forward gain at 4 s) higher by more than 2.5 SE; if not, the
duty did not run and the primary is not judged.
Reported with no pass mark: in_behind_4s, shots_10s, xg_against_10s, lost_10s, free_kick.

Decision: PASS -> whole-match check (does it cost possession / shots against), then into styles.
FAIL with the control passing -> the runs happen but do not make chances: look at whether the
carrier is left without a pass (lost_10s) and whether the ball is played to the runners; fix
(e.g. one runner instead of three, or a run timed to a forward pass), re-test on new seeds.
