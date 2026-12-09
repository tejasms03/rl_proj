# Manager v2: what runs and what each result means (written 2026-12-09, before the runs)

Picked by Tejas (2026-12-09 morning) from the v2 fix list after v1 collapsed to always-gegen
(Aniketh, `docs/manager_v1/REPORT.md`: greedy = gegen at all 1881 decisions; hypothesis: full-time points
are too sparse a reward).

In v2: (1) hand-rule go/no-go check; (2) dense reward: each window scored by goal diff + net xG gained in it,
points stay the test measure; (3) gegen2 (gegen + second balls), crosser habit (v4 engine), random strength
U[0.4, 1.0] both sides + a standout opponent player in half the matches. Engine: rl_marking
`ops/local/engine_habit8` (inert vs habit7 / habit6).

Runs (Tejas's Mac, `ops/mv2_guard.sh`, all SCREENS on spare seeds; the counted test needs pass marks frozen first):
1. train `v2a`: 100 updates x 30 matches, seeds 15001-15799, dense reward.
2. eval checkpoint 100 on 15800-15899 (combos rotated, 18): manager, always_gegen2, always_lowblock_cp, random_choice.
3. go/no-go: hand_rule vs always_gegen2, seeds 15800-15839 x all 18 combos (720 pairs).
   hand_rule = gegen2; lowblock_cp when ahead and (after 60 min or weaker); it knows the gap, so it is a
   ceiling check, not a manager.

Read-outs named before the runs (proposals):
- go/no-go: hand_rule − always_gegen2 points > 2 SE -> switching has value at this level; else the style set
  gives a manager nothing to exploit and v3 must change styles, not the learner.
- v2 learns to switch: greedy decisions not gegen2 > 5% of all, and their share differs by situation
  (ahead late vs level) -- the thing v1 did not do.
- v2 better: manager − always_gegen2 points and net xG (screen; the counted test comes later).

## Change of plan, 09:30 (Tejas): stop v2a (net-xG reward), do C then B

Why: Aniketh's hand-rule screen (`runs/manager_v1/screen_rules/summary.md`, n=100): switching on the score is
worth ~+0.04 points; the edge is reading the habit (oracle ~+0.13 at equal). Low block always loses net xG to
gegen, so a net-xG reward points at always-gegen2 (hypothesis). v2a stopped at update 14 (420 matches).

### C: habit reader + style table (written before the runs)
1. Data: always_gegen2, always_lowblock_cp, always_default on training seeds 15001-15020 x all 18 habit x gap
   combos (1080 matches). Gives (a) the manager's observations labelled with the habit, under every style;
   (b) the style table.
2. Reader: multinomial logistic regression, observation -> habit (6 classes), fit on seeds 15001-15015,
   accuracy reported on 15016-15020 by match minute.
3. Table: per habit (pooled over gaps, which the manager can't see): the style with the most points; it
   replaces gegen2 only if better than gegen2 by > 1 SE (paired by seed and gap; proposal: n=60 per habit
   is small, 2 SE would keep gegen2 almost everywhere).
4. Manager C: gegen2 for the first 15 min; after that, at each decision, the table's style for the habit
   the reader names if its probability > 0.6, else gegen2.
5. Screen: manager C vs always_gegen2, seeds 15800-15839 x 18 combos (720 pairs). Read-out: points, net xG;
   share of decisions not gegen2; reader accuracy in these matches.
