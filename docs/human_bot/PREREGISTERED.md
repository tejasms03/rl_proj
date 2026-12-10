# Human bot + tactics vs the human bot: pre-registered marks (written 2026-12-09, before either run)

Asked for by Tejas, 2026-12-09: build opponents from how he attacks and defends, then run all of our
tactics against them and see whether we need a different tactic.

Bot: manager/human_bot.py (one Madrid player at a time through the PS-controller interface, as the
demo: everyone else default AI). Knobs fitted on seeds 19101-19110 only (5 rounds); frozen at this commit.
Yardstick: manager/human_bot_screen.measure, the same function on his recordings (10 full games from
logs/, 2026-12-09, measured at 10 steps / s) and on bot matches. Setup = the demo: Clasico squads,
V1 settings, both difficulties 1.0, Barca gegen2_last, jockey all, open goal, offside aware, engine jockey7.

## 1. Validation (seeds 19001-19020, bot and default-AI control, against gegen2_last)
Measures (10): pass_len_m, through_share, crosses, carry_per_spell_m, passes_per_spell,
pass_forward_share, held_sprint, held_team_pressure, slides_per_match (median), switches_per_match.
A measure is CLOSE if |bot - him| <= 2 x sqrt(SE_him^2 + SE_bot^2) or <= 25% of his value.
PASS: at least 8 of 10 close.
CONTROL (the yardstick can tell styles apart): the default AI in Madrid's place is NOT close on at
least 3 of the 6 passing/carrying measures.
Known limit, not a mark: the bot is a weaker attacker than him (fit: 0.19 goals and 0.57 shots per
match against his 0.80 and 1.22); Barca's press dispossesses it before it reaches shooting range.

## 2. Tactics (seeds 19201-19240; 9 tactics x {bot, default AI}; same seed = same match start)
Tactics: default, gegen, lowblock, lowblock_cp, gegen2, lb_trap, gegen2_keep, gegen2_chase, gegen2_last.
Per tactic and opponent: Barca goal difference per match (mean +- SE over 40 matches), plus goals
for, goals against, shots each way.
QUESTION "do we need a different tactic vs a human": the tactic with the best goal difference against
the bot (A) and the tactic currently used in the demo (gegen2_last, B): if A - B > 2 SE (paired by
seed), the demo tactic is not the best against a human-like opponent and a different tactic is
warranted (A, or a new one built for it). Otherwise gegen2_last stays.
Also reported, no mark: does the ranking against the bot differ from the ranking against the default AI.
