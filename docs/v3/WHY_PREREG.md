# Why the winner changes with the opponent: pre-registration (2026-12-10, before any counted match)

**Question.** Gegenpress V2 (demo, `gegen2_last`) won against the bot (2.8–0.2); compact
(`r1_compact`) beat it against the engine AI (−0.48 ± 0.18) and head-to-head (+0.38 ± 0.10). Why?
And does compact also beat gegenpress V2 against the bot (never tested)?

**Setup.** `python -m manager.why_test` (seeds 19401–19440): compact and gegenpress V2 against the
bot (difficulty 1.0, the demo setup) and against the engine AI (0.95, the action-space setup), 160
matches. Each match logs every opponent shot (distance, xG, run in behind our last outfielder in
the 5 s before, seconds since they won the ball, goal) and every ball we win from them (after their
carry of ≥ 1 s, after a pass / loose ball, or a short touch; metres from our goal). Engine-AI cells
repeat the action-space test's seeds and settings: they must reproduce its scores exactly.

**Scored test (decided before the run).** Against the bot, compact − gegenpress V2 goal difference,
paired over 40 seeds: > +2 SE compact better; < −2 SE gegenpress V2 better; otherwise no answer.

**Predictions (Tejas's reading, written before the run; reported, not scored).**
1. Against the engine AI, gegenpress V2 allows more of their shots from runs in behind our line than
   compact, and better ones (higher xG per shot).
2. Against the bot, compact allows more shots from range (20 m+) than gegenpress V2.
3. The bot loses the ball after carrying more often than the engine AI does (share of its losses),
   and gegenpress V2 wins more balls back 50 m+ from our goal than compact against the bot.

**Addendum 1 (before the counted run).** A one-match check (seed 19401, gegenpress V2 vs the engine AI)
reproduced the action-space score exactly, but classed almost every ball loss as a short touch: the engine
reports nobody on the ball between a dribbler's touches. Classification changed before any counted
match: pass / loose ball = the ball moved > 5 m after their last touch; carry = lost within 5 m after
the same player had it ≥ 1 s (gaps of ≤ 0.4 s allowed); otherwise short touch.

## Result (2026-12-10, 160 of 160 matches; table `runs/why/summary.md`)

Engine-AI cells reproduced the action-space scores exactly (80 of 80).

**Scored test vs the bot:** compact − gegenpress V2 goal difference −0.39 (2.48 ± 0.19 vs
2.87 ± 0.25 per match, n = 40): **no answer** (within 2 SE), leaning gegenpress V2.

Predictions:
1. Not supported. Against the engine AI, shots from runs in behind (0.43 vs 0.46 per match), xG
   against (0.17 vs 0.17) and xG per shot are level, yet gegenpress V2 concedes 0.43 goals per match
   against compact's 0.12. Only 6 of the 18 engine-AI goals against gegenpress V2 follow a shot the
   detector caught: the goals come from something the shot measure misses (being traced).
2. Opposite. Against the bot, gegenpress V2 allows more shots from 20 m+ (0.28 vs 0.10).
3. Partly. Ball losses after a carry: bot 17%, engine AI 13% of their losses; after a pass or loose
   ball: bot 24%, engine AI 39%. Gegenpress V2 wins the ball back 50 m+ from our goal far more
   than compact against both: bot 34.7 vs 19.7, engine AI 21.2 vs 11.3 per match.
