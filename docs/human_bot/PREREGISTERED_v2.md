# Human bot v2: addendum to PREREGISTERED.md (written 2026-12-09, before the v2 validation and tactics runs)

Why: Tejas, 2026-12-09: he recovers by rushing the carrier with circle (pressure) and then jockeying
with L2. Bot v1 (validated 10/10, docs/human_bot/RESULT_v1.md) had neither and conceded 3.1 goals a match
against his 2.07. The v1 tactics run was stopped after 36 matches (kept aside as
runs/human_bot/tactics_oldbot_partial.jsonl, not counted).

Bot v2 = v1 + rush then jockey: carrier 3-8 m away -> hold circle (P_RUSH 0.03 per step) until 2.2 m or
0.3 s, then hold L2 for 1.2 s; sprint let go while jockeying. Fitted on seeds 19101-19110 only; frozen at
this commit. His measures (same 10 games): circle presses 10.9 +- 5.4 per match, circle held 2%, L2 held 10%.

Validation v2: fresh seeds 19021-19040 (none used before). The 10 measures of PREREGISTERED.md plus 3:
held_dribble (L2), held_pressure (circle), rushes_per_match. Same CLOSE rule.
PASS: at least 10 of 13 close. CONTROL unchanged (default AI not close on >= 3 of 6 passing/carrying).
Known limits, not marks: fewer goals scored (fit 0.19 vs his 0.80) and more conceded (fit 2.83 vs 2.07).

Tactics: unchanged from PREREGISTERED.md section 2 (seeds 19201-19240, 9 tactics x {bot v2, default AI},
same question and rule), now with bot v2.

## Addendum (2026-12-09, after 536 of 720 tactics matches and the 80 wing matches, before any xG is computed)
Tejas: goal difference is noisy; chances (xG) say more. From now the screen also records xG of the detected shots
(project xG table value/xg.py, `xg_us` / `xg_them`). Tactics already run against the bot are re-run with xG on the
same seeds (deterministic by seed; goals must match the first run, a check) into runs/human_bot/tactics_xg.jsonl.
Read-out, against the bot: net xG for Barca (xG for − xG against) of each tactic minus gegen2_last, paired;
better/worse beyond 2 SE. Goal difference stays the registered primary measure; xG is reported next to it
and where they disagree, both are shown.
