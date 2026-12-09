# Scout: where the human habits lose the ball — brief for Aniketh's machine (2026-12-09)

## READ THIS FIRST: how strict this job is

All the code is already written and tested on Tejas's Mac. **Your job is to run it, check it, and report.
You do not write, change, "improve", refactor or extend any code.** Nothing here asks for judgement calls.

1. Run only the commands in `plan.md`, in order, exactly as written (copy-paste; change nothing but the
   folder path in step 1 if yours differs).
2. After every step, compare with "what you should see" in `plan.md`. **If anything differs — an error,
   a FAIL, a number outside its range, a file missing — STOP.** Do not fix it, do not retry with other
   settings, do not work around it. Write the STOP report (§5.2) and push it.
3. Files you may create or change: only `runs/scout/*` (by running the scripts), `ops/local/*` (engine pin,
   logs) and `docs/scout/REPORT.md`. Everything else is read-only. `git status` before each commit must
   show nothing else changed.
4. Never edit `docs/DECISIONS.md`, never write anything under `~/projects/rl_ppo`, never touch another
   branch than `scout`, never kill a process you did not start.
5. Every run: `nice -n 19`, at most 6 processes (the scripts already do this).
6. Commits: plain message, **no "Co-Authored-By" and no "Generated with" lines**.
7. Every number you report comes from a file the scripts wrote, with its path. No number from memory, no
   estimate unless it says "estimate".
8. If this brief, `plan.md` and the code disagree, or something is not covered: STOP and ask Tejas.
   Do not choose.

## 0. The job in one paragraph

Our opponents in the demo are humans; in simulation we model them as six "habits" (on-ball styles of all
their outfield players: short passer, long ball, dribbler, quick counter, through ball, crosser). We want
our own team styles built to exploit each habit, and for that we need to know **where and how each habit
loses the ball, where it never does, and which of its losses turn into chances for us**. The scout plays
every habit against our two main styles at three strengths, logs every ball they lose with its context,
and writes a fixed report. Done = setup checks pass (phase 1), at least 100 full seeds (3600 matches) are
played with all checks passing, and the report is pushed. Seeing that some habits have no clear weak spot
is a valid result: report it as it comes out.

## 1. Background (only what you need)

- Engine: Google Research Football, patched. Team styles are engine setter calls defined in
  `manager/style_registry.py` (`apply_style(core, name)`); the scout uses `gegen2` (high press + high line,
  midfield drops for second balls) and `lowblock_cp` (deep block + 4 s counter-press).
- Habits are set on their 10 outfield players with `core.set_on_ball_style("right", p, habit)` inside
  `manager/v2/env.py` (`ManagerEnv`). The crosser needs the crosser v4 engine change, which is in this
  branch's engine source: that is why you build the engine again (phase 1).
- Strength gaps (`ManagerEnv` `GAPS`): weaker = ours 0.5 v theirs 0.95, equal 0.95 v 0.95, stronger 0.95 v 0.5.
- What made this job: Tejas's first look at 576 saved screen matches (`runs/habit_weakness/summary.md`,
  `manager/habit_weakness.py`): vs our gegen2 the dribbler loses 31.1 ± 1.0 balls per match, 11.5 ± 0.7 in
  his own third, and 4.85 ± 0.44 of his losses become our shots within 15 s; the long ball loses fewest
  (24.5 ± 0.8) and gives us fewest shots (2.12 ± 0.39); vs our low block the crosser loses 13.4 ± 0.8 balls
  in our third per match (n = 48 matches per habit, 24 for long ball vs gegen2). The scout does this at
  scale, with more context per loss, and also finds the routes where they are safe.

## 2. What is built (read-only for you)

| file | what it does |
|---|---|
| `manager/scout.py` | plays the matches; `--seeds FIRST LAST --jobs 6`; each seed = 36 matches (2 styles × 6 habits × 3 gaps); appends `runs/scout/matches.jsonl` and `runs/scout/losses.jsonl`; skips finished matches on restart |
| `manager/scout_report.py` | writes `runs/scout/report.md`: 7 fixed sections (data, losses, cells, weak spots, safe routes, stability, control) |
| `manager/scout_check.py` | 15 checks (schema, consistency, ranges, report sections) + `--golden` (seed 20001 equals Tejas's Mac); exit 1 on any FAIL |
| `ops/scout_loop.sh` | blocks of 10 seeds; after each block: report + checks; stops on any error or FAIL |
| `docs/handoff/scout/golden_20001.json` | the 36 golden results (goals for, against, balls lost) of seed 20001 from Tejas's Mac |

Seeds: **20001-20200 only** (no other work uses them). Never 9001-9256 (final test), 15001-15999 (manager).
Time in every output: "s" = seconds of play, 10 engine steps = 1 s (measured: players sprint at most about
0.9 m per step). A match = 3000 steps = 300 s of play; the match clock shows 90 min, so `minute` = step / 3000 × 90.
Do not convert seconds of play to clock minutes or the other way round in the report.
Entry into our third = the first step of one of their possession spells (loose-ball gaps included) that they own
the ball at x ≥ 70 m after owning it below 70 m; it is credited to the cell where they last owned it before.
Coordinates in every output: metres in **their** attacking frame (x = 0 at their goal line, 105 at ours;
y = left +). Cells: 3 thirds (their third 0-35 m, middle 35-70, our third 70-105) × left (y > 14) /
centre / right (y < -14).

Schemas (pinned: Tejas's later analysis reads these exact keys):
- `matches.jsonl`: seed, style, habit, gap, goals_for, goals_against, losses, their_poss_s, poss_s_by_cell,
  losses_by_cell, entries_into_our_third_by_cell, seconds (= wall-clock seconds the match took to play).
- `losses.jsonl`: seed, style, habit, gap, step, minute, x_m, y_m, cell, how ("pass cut out" /
  "dispossessed"), pass_len_m (null when dispossessed), press_m (our nearest outfield player to their last
  toucher), ours_within_5m, spell_s (seconds they had had the ball), our_shot_15s.

## 3. Quiet failures to watch for (each has its check in plan.md)

### 3.1 Stale engine (happened before, more than once)
Python silently imports another gfootball/engine build and everything "works" with the wrong rules (no
crosser v4: the crosser looks like a normal team). Check: plan steps 9-10 (the exact engine and gfootball paths Python loads) + golden check; every
command starts with `PYTHONPATH=ops/local/engine_scout:upstream:.`.

### 3.2 Wrong checkout picked up (happened 2026-12-09)
`python -m manager.x` loads `manager` from the **current folder** first. Running from the wrong folder
gives "No module named manager.scout" or, worse, an older copy. Check: run every command from the scout
worktree root (`pwd` = the folder from step 1).

### 3.3 Difficulty not applied (happened before)
GRF's defaults are unequal (left 1.0, right 0.6). `ManagerEnv.reset` asserts the configured values; an
AssertionError "difficulty not applied" = STOP.

### 3.4 Machine differences
Your Mac may not reproduce Tejas's numbers bit for bit. The golden check tells us. If it FAILs, STOP and
report both sets of numbers (§5.2): Tejas decides; do not continue.

### 3.5 SE over the wrong unit
Losses inside one match are not independent. The report computes mean ± SE over **matches**. Do not
compute anything over loss events yourself.

### 3.6 Counting a crashed match twice
The scout writes losses before the match row and drops orphan losses on restart. Check: `scout_check`
"losses per match = its loss rows" must PASS after every block.

### 3.7 Disk
No match traces are saved. `losses.jsonl` grew 260 KB for the 36 matches of seed 20001 (about 7 KB a
match, measured); 7200 matches ≈ 52 MB (an estimate). Do not commit `losses.jsonl`.

### 3.8 A measure that is silently always zero (happened 2026-12-09, while building this)
The first version counted "passes into our third" and it came out 0 in nearly every match, because teams in
this engine rarely complete passes (possession spells are short and contested). It looked like a clean table.
Check: `scout_check` "entries into our third are counted" must PASS; any column in report §3 that is 0.00
for every cell of every habit = STOP.

### 3.9 Ball a few metres outside the pitch is real
The engine stops play a moment after the ball crosses a line, so up to a few metres outside is normal (seed
20001: 2 of 940 losses). The checker allows 5 m; beyond that = FAIL = STOP.

## 4. Pass marks (proposals; Tejas's call)

- **P0 setup (blocker):** plan steps 9-10 show the pinned paths; `scout_check --golden` ALL PASS on seed 20001.
- **P1 data:** ≥ 100 full seeds (3600 matches), every block's checks ALL PASS.
- **P2 stability:** in report §6, the top weak-spot cell is the same in odd and even seeds in ≥ 9 of the 12
  habit × style rows. If not: the weak spots are noise at this n; report that.
- **Control (must show no habit effect):** report §7: shuffled spread must be well below the real spread
  (real > 2 × shuffled for both styles). If shuffled ≈ real, the habits do not differ in how much they lose
  the ball: report it.
Outcomes: P1+P2 pass -> Tejas designs counter-styles from §4-§5 of the report; P2 fails -> more seeds or
coarser cells, Tejas decides.

## 5. How to report back

### 5.1 Normal report: `docs/scout/REPORT.md` (sections in this order)
1. Setup: machine, commit of `scout` you ran, the two path lines (plan steps 9-10), golden check output (paste).
2. Data: seeds played, matches, losses (from report §1 and the check output).
3. P0, P1, P2, control: PASS/FAIL each, with the numbers and the report section they come from.
4. The weak spots and safe routes per habit (copy report §4-§5 tables as they are; no interpretation
   beyond one plain sentence per habit, labelled "reading").
5. Anything that went wrong and what you did (should be "nothing" or a STOP).
Commit `docs/scout/REPORT.md`, `runs/scout/report.md`, `runs/scout/matches.jsonl` (with `git add -f`; not
`losses.jsonl`), push to `scout`.

### 5.2 STOP report: `docs/scout/STOP.md`
Which step (number), the exact command, the full output (last 40 lines), what you expected (copied from
plan.md). Nothing else: no diagnosis attempts, no changes. Commit + push to `scout`, tell Tejas.

## 6. What happens afterwards
Tejas uses report §4-§5 to design counter-styles (registry styles) and screens them against gegen2. The
schemas (§2) and the cell definitions must not change: later analysis and new runs append to the same files.
