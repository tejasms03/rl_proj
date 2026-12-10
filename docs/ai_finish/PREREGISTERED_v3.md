# AI finishing fix v3: pre-registered pass marks (written 2026-12-09, before any v3 run)

Tejas, 2026-12-09: "if it ain't broke, don't fix it"; shooters only get more accurate, never less.
v1 failed (docs/ai_finish/RESULT_v1.md). v3 keeps only the two parts that fix something broken:
(a) an open-goal shot is never backed by a pass; (b) penalties aim within +-3.0 m (was +-5 m, posts 3.66).
The run-direction pull and the post target are unchanged (in his games, shots running across goal scored
most: 42% of 38). Switch: RL_AI_FINISH team bitmask, off by default; play_gamepad --ai-finish sets 2.
Engine: runs/local/engine_finish3, lib 3bd7e6bc.

A. Inert (done before this file): switch unset vs engine_shotlog, AI-only and policy-player: identical.
B. Drill, the same 384 paired jobs (finish_drill.py), on (RL_AI_FINISH=1) vs the off run already made
   (fin_drill_off.json; off is bit-identical by A):
   PASS 1: open goal, goals per attempt, on minus off > 2 SE.
   PASS 2 (no harm): keeper on line, on minus off not below -2 SE.
C. Matches, 40 paired seeds 18601..18640, AI vs AI (left built-in 1.0; right gegen2_last, jockey all,
   open goal, offside aware, both difficulties 1.0), off vs on (RL_AI_FINISH=2):
   PASS 3: right-team goals per match, on minus off, not below -2 SE.
   CEILING (not a flood): on minus off <= +1.0 goals per match.
D. Penalties: code check only (too rare to count): every planned aim inside the posts.

Ships as off-by-default, then on in play_gamepad if Tejas likes it, only if A, PASS 1-3 and the ceiling hold.
Also (descriptive, no mark): the off-arm match shot log is used to study tight-angle shots (step 3).
