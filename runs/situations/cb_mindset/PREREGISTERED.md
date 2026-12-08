# Situation replay, centre-back mindset: pre-registration (2026-12-08 02:20, before any replay)

Question: does setting both centre-backs' mindset to 0.5 (engine default for CB: 0) change what
a centre-back does when he gets the ball?

Method: `manager/situation_replay.py cb_mindset`. Seeds 4801-4830 (30 matches), every player game
AI, both teams 0.95, our side compact. A snapshot is saved each time one of our centre-backs
(slots 4, 5) gets the ball in open play (at least 5 s apart, at most 12 per match). Each snapshot
is reloaded three times: as given, both CBs at 0.5, both at 1.0, and played on for 10 s with the
whole team. Replay is exact (checked: same snapshot + same arm = identical play; an order
changes play from step 2; clearing it restores identical play).

Primary measures (both, per situation, mind_0.5 - given; averaged per match; mean ± SE over
matches):
- given_away: his release goes to them or out of play before one of ours gets it (0/1).
- gain_m: ground gained by a completed pass (receiver's x - his x at his last touch, m).

Disclosure: the choice of given_away was informed by a peek at the whole-match mindset check
(runs/mindset, 9 pairs: fewer balls lost at 0.5). gain_m was that check's own pass measure.

Pass mark: either primary measure moves (either direction) by more than 2.5 SE (2.5, not 2,
because two measures are tested). Mind 1.0, kept_10s, ball_dx_m, held_steps are reported with
no pass mark.

Decision: PASS -> mindset changes on-ball behaviour; usable for building styles. FAIL -> it does
not change what a centre-back does with the ball in a way we can see.
