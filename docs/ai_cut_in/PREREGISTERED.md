# AI cut-in screen — pass marks, written 2026-12-09 before any match of this screen (branch ai-cut-in)

Switch RL_ALL_CUT_IN=1: the human's two cut-ins (kick, slide) and the same for every AI player (the AI carrier
may break off stride / ball control after its touch into a pass or shot; an AI player within 3 m of the
opponents' ball may break off his stride into a slide). Off = identical to engine_jockey7 (checked before the run).
Set-up as the offside screen (Tejas's game minus the human): right gegen2_last + jockey all + open goal,
difficulty 1.0 both, 3000 steps. Seeds 18101-18140, paired; mean ± SE over matches of the paired on − off.

WORKS (all four), else it is not shown to Tejas as a game option:
1. All 80 matches finish (no crash, no stall).
2. It happens: AI cut-in kicks per match on the on arm, mean > 5.
3. Balance: neither team's goals per match drop by more than 2 SE (on − off); higher is fine (Tejas, 2026-12-09, before the run).
4. Cost: compute seconds per match on − off below +50% of the off mean.
