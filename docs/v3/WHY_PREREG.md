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
