# Set pieces: free-kick kicker + team policy, trained on net xG — brief for Rolando and Rodrigo (2026-12-09)

## READ THIS FIRST: how strict this job is

Tejas wants your work to be indistinguishable from what his own Claude would do on his Mac: no guessing,
no "improvements", no silent choices. Your Claude must follow these rules exactly.

1. Run only the commands in `plan.md`, in order, exactly as written (copy-paste; change nothing but the
   folder path in step 2 if yours differs).
2. After every step, compare with "see:" in `plan.md`. **If anything differs (an error, a FAIL, a number
   outside its range, a file missing), STOP.** Do not fix it, do not retry with other settings, do not
   work around it. Write the STOP report (§5.2), push it, tell Tejas.
3. Files you may create or change are listed in §2.3, per person. Everything else is read-only.
   `git status --short` before each commit must show nothing else.
4. Code you write (only the engine fix in phase 2 and `manager/set_piece_eval.py` in phase 3) must do
   exactly what §2 specifies, nothing more. No refactors, no extra options, no renames.
5. Never edit `docs/DECISIONS.md`, never write under `~/projects/rl_ppo`, never touch another branch than
   `set-pieces`, never kill a process you did not start, never merge or rebase.
6. Every run: `nice -n 19`, at most 6 GRF processes.
7. Commits: plain message, **no "Co-Authored-By" and no "Generated with" lines**.
8. Every number you report comes from a file a script wrote, with its path. No number from memory, no
   estimate unless it says "estimate".
9. Pass marks (§4) are proposals until Tejas confirms them. They are written, dated and frozen (sha256,
   committed) **before** any counted run. Never change one after seeing a result.
10. If this brief, `plan.md` and the code disagree, or something is not covered: STOP and ask Tejas.
    Do not choose.

## 0. The job in one paragraph

Tejas's idea: train a **kicker policy** for our free kicks (the kicker chooses the kick type, its direction
and where it goes, exactly the choices an outfield player has) and then a **team policy** for the players
around him, both optimised on **net xG** (our xG − their xG + goals for − goals against, the manager's
reward) over the 15 s after the whistle. The infrastructure is built and smoke-tested on branch
`set-pieces`, **except one blocker found on 2026-12-09: when our kicker is under policy control, the engine
takes the free kick itself with the AI's choice, so a trained kicker would learn nothing.** Phase 2 fixes
that. Done = blocker fixed and checked (phase 2), pools built (phase 3), the kicker trained and judged
on held-out free kicks against the AI kicker with a frozen pass mark (phase 4), then the team policy
(phase 5). **A clear "the trained kicker is no better than the AI" is a valid result**: report it as it
comes out.

Who does what: **you two divide the phases between yourselves** and write the split at the top of
the report before you start. Both do phase 1 (each on your own machine). Phase 3 does not need the fix
(§3.6), so phases 2 and 3 can run in parallel, one each; phases 4 and 5 need both.

## 1. Background (only what you need)

- Project: Touchline, patched Google Research Football 11 v 11. Our team is the left team. 10 engine
  steps = 1 s of play; a match is 3000 steps. Raw coordinates × (54.4, 83.6) = metres (x, y).
- Everything you need is on branch `set-pieces` (merge of `moment-policies` a1a563f, Rolando's
  MomentEnv, and `attack-run` 99c7927, V2 styles and engine levers). Read
  `docs/handoff/moment-policies/SET_PIECES_CONTEXT_2026-12-09.md` once: the idea, the engine facts
  (foot: no effect; power: not a choice; passes snap to a team-mate) and the traps. This brief does
  not repeat it.
- The numbers that made this job (from that file, §2 and §2.1):
  - V2 (`gegen2`, the style the team now plays) gets **3.25 ± 0.14 free kicks per match in its own
    half** and **0.50 ± 0.05 in theirs** (0.020 ± 0.010 within 30 m of goal); the 10 s after the
    own-half ones are worth **0.117 ± 0.015 xG per match** to us (n = 200 matches,
    `attack-run` `runs/vs_plain_ai_test/npz`, seeds 16201-16400, vs GRF's plain AI).
  - Rolando's D1 (default/gegen/lowblock, n = 120, seeds 14300-14339): free kicks in their half 0.19 ±
    0.05 per match, our xG within 10 s 0.016 ± 0.007. That was a STOP for direct free kicks; this job
    is about the restart as the start of an attack, mostly in our half.
- The pool for this job is different from both: V2 against the five human habits in rotation (as
  every moment pool). On Tejas's Mac a 2-match smoke pool (seeds 14800-14801) held **2 free kicks**,
  both from seed 14800. So 100 matches give roughly 100-200 moments (an estimate). That is few; the
  plan stops if the training pool has fewer than 150 (§4).

### 1.1 What is built (read-only unless §2.3 lists it)

| file | what it does |
|---|---|
| `manager/set_piece_moments.py` | `SetPieceTrigger`: fires on the first step of each of OUR free kicks (game_mode 3; ours = the team of the player nearest the ball, the keeper excluded); returns (taker, our 3 outfield players nearest the ball). `SetPieceTask`: the first `n_slots` of those are the policy's from the whistle; the window ends 50 steps after play restarts, or on lost / shot / play stopped / 150 steps; the AI then plays on to 150 steps after the whistle; outcome keys `net, xg_for, xg_against, goal_for, goal_against, lost` |
| `manager/moment_pool.py` | `python -m manager.moment_pool set_piece --ours gegen2 --seeds ... --jobs 6 --out <pkl>` builds a pool (habit = `HABITS[seed % 5]`, one snapshot per trigger, at least 50 steps apart, none in the last 100 steps) |
| `outfield/env/moment.py` | `MomentEnv`, task `"set_piece"` (`TASKS`), slices the stored slots to `n_slots`; re-applies our style and their habit after every `set_state` |
| `mappo/presets.py` | presets `SP_kicker` (n_slots 1) and `SP_team` (n_slots 4): reward `net` 1.0, `overrule` −0.005 per non-deferring step, warm start `checkpoints/Midfielder_Policy/checkpoint.pt` (in git), defer head starting at 0.95, 1000 updates, **no gate** (the counted test decides), pools `runs/pools/set_piece_gegen2_train.pkl` / `..._eval.pkl` |
| `mappo/run.py` | `python -m mappo.run --preset SP_kicker --seed 1` trains; output `runs/<preset>/<date>_s<seed>/` (`checkpoint.pt`, `actor.pt`) |
| `ops/diag/set_piece_control_check.py` | the blocker's check (§3.1) |

Smoke on Tejas's Mac (2026-12-09, c6abb2d): `--preset SP_kicker --set run.updates=2 run.eval_every=1
run.eval_episodes=4 env.n_envs=2` on the 2-moment pool ran 2 updates (44-53 steps/s) and saved a
checkpoint. Nothing has been trained for real.

## 2. Exactly what to build

### 2.1 Phase 2: the engine must let our kicker take the free kick

**What happens now.** `ops/diag/set_piece_control_check.py 16219 626` restores one of our free kicks
(seed 16219, step 626) six times: once with the AI kicker, then with a policy kicker walking to the ball
and pressing `long_pass` (direction 1), `short_pass` (5), `high_pass` (13), `shot` (1), and `long_pass`
pressed only at the ball. On Tejas's Mac every line is

    restart at step 5, ball 8 steps later at [  8.8 -13.5]

i.e. the policy's kick is ignored and the AI's kick is taken. Also seen there: a policy kicker who does
not walk in stops about 1.6 m from the ball and play never restarts within 150 steps.

**Where the code is** (read these first; line numbers on `set-pieces` c6abb2d):
- `upstream/third_party/gfootball_engine/src/onthepitch/player/controller/humancontroller.cpp` around
  line 302: during a set piece the taker's controller returns `_SetPieceCommand` (unless a kick button is
  held in action mode 2 or he retains the ball); around line 499 kick buttons are read for the taker.
- `.../player/controller/playercontroller.cpp` line 337, `PlayerController::_SetPieceCommand`: an idle
  movement command ("do not allow running away").
- `.../onthepitch/referee.cpp` line 299: the taker is the AI team controller's `GetPieceTaker()`; line 257:
  the set piece ends when `buffer.taker->TouchAnim() && !buffer.taker->TouchPending()`.

**What is not known** (hypotheses, not facts): whether the kick that restarts play comes from the AI
controller of the taker, from another player than our slot, or from the human controller with the
buttons lost. Find out first with temporary `fprintf(stderr, ...)` lines (removed before commit), and
write what you found in the report.

**The fix must:**
1. Make the policy kicker's own kick (type, held direction) take the free kick when he is the engine's
   taker and is externally controlled.
2. Change nothing when no externally controlled player is the taker: AI-only matches must stay
   step-for-step identical (the inert check, §3.2).
3. Touch only the three files above.

If after two honest attempts the check does not pass, STOP and report what you found (§5.2). Do not try
other approaches (e.g. changing the Python env or the task) without Tejas.

### 2.2 Phase 3: pools and the evaluation script

Pools (seeds proposal, §2.4), all `--ours gegen2`, built with the engine of phase 1:
- `runs/pools/set_piece_gegen2_train.pkl`: seeds 14800-14899
- `runs/pools/set_piece_gegen2_eval.pkl`: seeds 14900-14919 (evaluation during training)
- `runs/pools/set_piece_gegen2_test.pkl`: seeds 14920-14989 (the counted test only; never used before it)

New file `manager/set_piece_eval.py` (the only Python code written in this job). Interface, pinned (phases 4 and 5
and Tejas's later reading use these names):

    python -m manager.set_piece_eval --pool <pkl> --n-slots <1|4> (--checkpoint <actor.pt> | --defer-twice) --out <jsonl>

- For **every** moment of the pool, in pool order, play it twice from its snapshot with `MomentEnv`
  (task `set_piece`, the given `n_slots`): arm A = the policy slots always defer (the AI plays them);
  arm B = the policy, greedy (argmax on every head, defer head included), loaded from the run folder's
  `actor.pt` with `mappo.runner.load_actor` (`--checkpoint` takes that `actor.pt`: `checkpoint.pt` has no
  `model` key, so `load_actor` can't read it; checked 2026-12-09. `actor.pt` is written when training
  finishes, from the final update). With `--defer-twice`, arm B also always defers (the control).
- One JSON line per moment: `snap_seed, snap_step, theirs, a_<key>, b_<key>` for every key of
  `SetPieceTask.keys` except `overrule`, plus `a_outcome, b_outcome, b_overrule_steps`.
- At the end print, for `net`, `xg_for`, `xg_against`, `lost`: mean of (B − A) over moments, and the SE
  computed **over match seeds** (average B − A within each `snap_seed`, then mean ± SE over seeds), with
  n moments and n seeds. Format: `net: B-A +0.012 ± 0.008 (moments 412, seeds 70)`.
- Resumable: skip moments already in `--out`.

### 2.3 Files that may change (by phase)

- Phase 2: only the three engine files in §2.1.
- Phase 3: only `manager/set_piece_eval.py` (new).
- Phases 4-5: `docs/set_pieces/PREREGISTERED.md`, `docs/set_pieces/frozen.sha256` (before the counted
  run), `docs/set_pieces/REPORT.md` (one report, both names in it).
- Any phase: anything under `runs/` (git-ignored, never committed); `docs/set_pieces/STOP_<date>_<name>.md`.
- Commit only the files of your phase; `git pull --ff-only` before you push. A conflict = STOP.

### 2.4 Seeds (proposal; never reuse a seed between pool, screen and test)

| use | seeds |
|---|---|
| inert check (phase 2) | 1 and 2 (`manager.marking_check --inert-trace` fixes them) |
| control check (phase 2) | 16219 step 626 (a diagnostic replay of an existing match; nothing trained or counted on it) |
| training pool | 14800-14899 |
| evaluation pool (during training) | 14900-14919 |
| counted test pool | 14920-14989 |
| training seeds (`mappo.run --seed`) | 1 (kicker), 2 (team) |

These are inside Rolando's range in `docs/policies/REPORT.md` (14001-14999) and unused there as of
c6abb2d. Add them to that table in your report, not in that file.

## 3. Quiet failures to look for

### 3.1 The policy's kick is silently replaced (happened, 2026-12-09)
Training runs, the loss moves, checkpoints save, and the policy learns nothing about the kick because the
engine takes it. Check: `ops/diag/set_piece_control_check.py 16219 626` (plan step 13 before the fix,
step 20 after). Before: six identical lines. After: §4 PM0.

### 3.2 The engine fix changes normal play (inert)
A fix in the human-controller path can change AI-only matches (every player has a controller object).
Check: `manager.marking_check --inert-trace` with the engine before and after the fix, then `--compare`;
must print `INERT: identical`.

### 3.3 A stale or installed engine is imported
`./build.sh` also installs into the conda env, and `PYTHONPATH` order decides what loads. An import of
the wrong copy gives believable numbers. Check: plan steps 9-10 print the exact paths. On Tejas's Mac a
test once ran on the installed old engine without any error (2026-12-09).

### 3.4 The engine pin folder is committed
`ops/local/` is **not** git-ignored on this branch. Put engine pins under `runs/local/` (ignored). Check:
`git status --short` shows nothing under `runs/` or `ops/local/`.

### 3.5 Levers dropped after `set_state`
Styles and habits are not saved in the engine state. `MomentEnv._levers` re-applies them after every
reset to a snapshot. Never call `set_state` yourself in the eval script without calling the same
re-apply. Check: the `--defer-twice` control on the evaluation pool must give B − A = 0.000 exactly on
every moment (plan step 31). Any non-zero = STOP.

### 3.6 The pool depends on the engine build
A pool is engine states. Phase 3 builds pools with the phase 1 engine (before the fix). The fix must be
inert (§3.2), so the pools stay valid; if the inert check fails, the pools must be rebuilt after the fix
is right: STOP and ask.

### 3.7 Train / test leakage
The counted test uses only `set_piece_gegen2_test.pkl` (seeds 14920-14989). Never load it during
training, never tune anything after looking at it, never re-run the test after changing anything. The
SE is over match seeds, not moments (moments of one match are correlated).

### 3.8 Whose free kick it is
The trigger uses Rolando's D1 rule: the team of the nearest player at the whistle. "The next team on the
ball" over-counted ours 8× in D1. Do not change it.

### 3.9 Difficulty
`MomentEnv` takes the pool's match config: `left_team_difficulty` and `right_team_difficulty` 0.95
(`manager/policy_runner.py` `match_config`). The preset's `env.difficulty` 0.05 is used only for `ss_`
drills (`mappo/runner.py` line 71). Check: plan step 28 prints both difficulties from a `MomentEnv`.

### 3.10 Added time
Pools must be built without injury time (a snapshot before added time starts crashes `set_state`,
"Current environment scenario != scenario in the state"). The pool config does not turn it on; do not
add it.

### 3.11 Few moments, big noise
At 1-2 free kicks per pool match the test pool holds roughly 70-140 moments (an estimate). Report n
moments and n seeds next to every number. Do not judge from the training curve.

### 3.12 Commits
No `runs/` data, no `.pt` files, no attribution lines, only your files (§2.3).

## 4. Pass marks (PROPOSALS, Tejas's call; frozen before the counted run)

- **PM0 (phase 2, blocker).** On `set_piece_control_check.py 16219 626`: (a) the AI line is unchanged,
  `restart at step 5, ball 8 steps later at [  8.8 -13.5]`; (b) at least 4 of the 5 policy lines show
  a ball position more than 1 m away from the AI line, and at least 2 of them differ from each other by
  more than 1 m; (c) `INERT: identical`. If (a) differs before your change, it is a platform difference:
  STOP.
- **Pool size.** Training pool ≥ 150 moments, test pool ≥ 60. Fewer: STOP and ask (more seeds is
  Tejas's decision).
- **Control.** `--defer-twice` on the **evaluation** pool (never the test pool before the counted run):
  B − A = 0.000 on every moment, every key.
- **PM1 (phase 4, kicker).** On the test pool, greedy `SP_kicker` (final checkpoint of 1000 updates)
  vs always-defer: `net` B − A > 0 and more than 2 SE above 0 (SE over seeds); and `xg_against`
  B − A not above 0 by more than 2 SE. Pass = the kicker is better than the AI kicker. Fail = it isn't:
  a valid result, report it with the parts (`xg_for`, `xg_against`, `lost`).
- **PM2 (phase 5, team).** Same test with `SP_team` (n_slots 4, warm start from the phase 4 kicker),
  B − A on `net` > 2 SE above 0. Run only if PM1 passed; if PM1 failed, phase 5 is skipped (§6).

## 5. How to report back

### 5.1 The report (`docs/set_pieces/REPORT.md`, one file, both of you)
Sections, in this order:
0. Who did which phase.
1. Verdict in two lines, plain football words.
2. The blocker: what you found (which code took the kick, with file:line), the fix, the PM0 output
   pasted, the inert output pasted.
3. Pools: moments per pool, per habit (from the `moment_pool` print).
4. Tables, every cell from a file with its path: headers say "(want ↑)" or "(want ↓)"; mean ± SE with n;
   mark 🟢 / 🔴 when beyond 2 SE in the good / bad direction, ⚪ under 0.5 SE.
5. What broke and why (never "no effect": say where it breaks).
6. Seeds used (§2.4 table filled in).

### 5.2 STOP report
`docs/set_pieces/STOP_<date>_<name>.md`: the plan step number, the exact command, the full output
(last 40 lines), what you expected (the "see:" line), and nothing else. Commit only that file, push,
message Tejas.

## 6. What happens with the work afterwards

- Tejas will read `REPORT.md` and decide whether the kicker (and team policy) become a manager
  add-on for V2's restarts. So the eval output format (§2.2) and the outcome keys must not drift.
- If PM1 fails, the next step is Tejas's call (e.g. their-half free kicks only, or stop set pieces);
  don't start anything else.
- The engine fix will be merged into Tejas's play engine; keep it small and inert.
