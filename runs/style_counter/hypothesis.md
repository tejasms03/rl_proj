# Style-counter test: pre-registration (written 2026-12-06, before any match)

Question: for a team that already plays well (the game AI, difficulty 0.95 both sides), does the
best engine tactic style depend on the opponent's style? If yes, a manager has something to learn
on a good team (assumption C for V3). If no, a manager adds little on a strong team.

Setup: `manager/style_counter.py`, game AI vs game AI, 0.95 both, `11_vs_11_stochastic`, one style
per side per match. 7 styles: default, deep_block, compact, narrow, wide, press_low, press_high
(values in STYLES in the script). Left = "us", right = "opponent".

Main run: all 49 pairs x seeds 1-16 (784 matches). G[a,b] = mean over seeds of GD (left - right).

Test 1 (cross-fitted, main run). Picks on one half of the seeds, scored on the other half
(odd/even seeds). Counter pick for opponent b = argmax_a G[a,b]; best fixed style = argmax_a of
the mean over b of G[a,b]. Per seed, gain = mean over b of GD(counter(b), b) - GD(fixed, b).
Mean +/- SE over the 16 seeds. PASS if mean > 2 SE.

Test 2 (sealed, seeds 17-32, never looked at before). Picks from all 16 main seeds, computed by
code. Only the needed pairs are played. Same per-seed gain. PASS if mean > 2 SE.

Reading: both pass -> countering the opponent's style is real on a good team. Test 1 passes and
test 2 fails -> treat as luck (it happened once before: the scripted-team counter table, +0.25,
failed its sealed check). Test 1 fails -> no evidence; report the size and SE anyway.

Also reported, not tests: mirror checks (same style both sides ~0; GD(a,b) + GD(b,a) ~0), shape
checks (narrow vs wide width and deep_block vs default height on the right side), the best fixed
style's GD.

Nothing in this file or the pass marks changes after the main run starts.
