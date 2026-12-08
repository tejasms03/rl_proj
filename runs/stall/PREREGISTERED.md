# Stall-breaker check: pre-registration (2026-12-08, before any match with the breaker)

Question: does the engine option `stall_breaker` end the frozen matches?

The freeze (diagnosed on seed 4209, unpatched engine, no orders): our player stands on the ball
near their box, out wide; their defender marking him waits goal-side 3 m away and never tackles,
because upstream never lets a marking defender go for the ball, the unmarking defenders are
15-20 m away (beyond the chase distance) and the AI's team press is disabled upstream. The
breaker lets the marker of the ball carrier chase like an unmarking defender once the carrier
has had the ball for > 3 s and moves < 1.8 m/s (average over 2 s). Off by default.

Setup: `manager/stall_check.py`; compact all match, keeper v3, AI 0.95 v 0.95 (opponent style from
the seed), no orders, every match played to full time. A freeze = the ball's path over 300
consecutive open-play steps is under 3 m (as manager.ai_env).
  A. Seeds 4104, 4106, 4209, 4223 (each froze before with no orders), breaker on.
  B. Seeds 4301-4364, breaker off and on, paired.

Pass mark: no freeze in A, and no freeze in B with the breaker on. Goal difference, goals, xG and
shots against (on - off, mean ± SE over the 64 pairs) are reported with no pass mark.

Control (done first): with the breaker off the patched engine is inert (positions identical to
the unpatched engine, every player AI, seeds 1 and 2, 1500 steps, 0.95 both sides).

Decision: PASS -> propose turning the breaker on for manager training (a separate choice: it
changes every match, so earlier results are not directly comparable). FAIL -> rely on ending
frozen matches in the env (end_stalls), as now.
