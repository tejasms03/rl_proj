# Mindset on attacking players, situation check: pre-registration (2026-12-08, before any counted replay)

Why: set_mindset was tested only on centre-backs (runs/mindset, runs/situations/cb_mindset): they
stood 2.3 ± 0.9 m higher but passed no differently (both FAIL); their on-ball choice was then given
its own lever (set_on_ball_style, PASS). Mindset also feeds attacking decisions (shooting, risky
passes, pushing forward), never tested on midfielders and wingers.

Method: `manager/situation_mindset_att.py`, seeds 6101-6140 (40 matches, new), engine shim
engine_counter (mindset unchanged since lib_mind1; counter lever unused), every player game AI, both
0.95, compact. Trigger: one of slots 1 (RM), 7-9 (CM), 10 (LM) gets the ball in open play in their
half (>= 5 s apart, <= 12 per match). Arms: those five players' mindset low 0.25 vs high 1.0.
Smoke (seed 6001, 9 situations, not counted): the tool runs; no numbers used.

Primary (high - low, per situation, averaged per match, mean ± SE over matches): forward_or_shot =
his first on-ball action is a shot, or the next of our players to have the ball has it 5 m or more
nearer their goal.
Pass mark: forward_or_shot higher by more than 2.5 SE.
Reported with no pass mark: first action shares (shot, long/high, short, still carrying at 2 s),
ball lost within 10 s, our shots and xG in 10 s.

Decision: PASS -> mindset is a working lever for attacking players (cautious vs attacking); into the
effect census. FAIL -> trace which decision code ignores mindset for these roles, fix in the engine
(Tejas's logic: the order must change his choice), re-test on new seeds.
