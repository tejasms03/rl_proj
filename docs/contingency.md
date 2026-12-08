# Contingency plans (draft, 2026-12-08)

For each phase of the plan: how it can fail, how we see it, and what we do then. Decided now,
before the results, so a failure doesn't start a new debate. Order of the plan: 0 running tests →
1 runner x style → 2 lever checks → 3 scout → 4 train the manager → 5 final test
(`runs/final/PREREGISTERED.md`) → 6 submission.

Rules for every phase:
- A contingency that picks something *after* seeing results (a style, a lever, a situation)
  needs its own pass mark written first and fresh seeds, like everything else.
- Changes to the final test's pre-registration are allowed only before its first match, with a
  DECISIONS row saying what changed and why.
- Times marked (est.) are estimates. Measured speeds: 390 matches/h on 6 cores (style-counter
  run); manager training `runs/manager_ai_ent05`: 191 updates (48,896 env steps) in 4 h 24 min.

---

## Phase 0: tests running now

**Sweeping (`runs/sweep`, 448 matches)**
- *Q1 fails, sweeping doesn't cut goals against:* drop the rule. Keeper v3 alone, as now. Report
  it as a finding (high-line styles stay punished).
- *Safety fails, some style concedes more with sweeping on:* the rule doesn't go in as is. Using
  it only with the styles where it was safe is a post-hoc pick: it needs the sealed re-check on
  seeds 8101-8132 first.
- *Q2 passes, a style beats compact with sweeping on:* sealed re-check (8101-8132) before
  anything changes. If confirmed, that style + sweeping joins runner x style as a base candidate.

**Stall breaker v2 (`runs/stall_v2`)**
- *Fails:* stall breaker off in every later test (the runner x style and mindset
  pre-registrations already say this). The env still ends frozen matches.
- *Risk this creates:* the final test is void if > 10% of seeds stall. Measure the stall rate in
  runner x style. If it is above 10% with the final setup, amend the final pre-registration
  before its first match (e.g. count a stalled match as played to the freeze), never after.

**Mindset check (`runs/mindset`)**
- *Fails, centre-backs at 0.5 pass no further forward:* mindset is not a lever; it leaves the
  manager's choices.
- *Passes but goals don't move:* it goes to the phase 2 check like any other lever.

## Phase 1: runner x style (1,344 matches)

- *Q1 fails (no confirmed winner):* compact + runner is the base. Already the default.
- *The runner hurts compact (compact + runner below compact, reported with no pass mark):*
  base = compact without a runner. The runner can still enter as a lever if phase 2 shows it
  helps in some situation.
- *Q1 passes at some gaps only:* the base depends on the strength gap, so the manager must see
  the gap. Train with the gap in its observation (`train_ai --band`).
- *Too slow:* the job limits (2 jobs, wait until ~11:30) are what slow it, not the machine. Lift
  them once the sweep test ends. Cutting gaps or seeds after it starts is not allowed.

## Phase 2: lever checks (mindset, marking, position offsets, runner, sweeping)

Each lever needs its own check with a pass mark written first: does it change goal difference
in at least one situation (score state, strength gap, opponent style) by more than 2 SE?

- *No lever passes:* the full manager has nothing to choose beyond the base, so it isn't
  trained, and the final test doesn't run (its claim has nothing to test). Fall back to:
  - the 7-style manager's own final check on seeds 1001-1128 (`manager/eval_ai.py`, already
    written, never run);
  - the report's claim: team styles and per-player levers both shape play; only compact
    changes results; a learned manager finds compact on its own.
- *One lever passes in one situation:* train with a small choice set (base + that lever).
  Smaller is fine; it trains faster.
- *Levers pass alone but hurt together:* shows in progress checks (seeds 501-532) as the manager
  scoring below the best fixed setting. Drop the lever the manager uses least and retrain.
  Note the dropped lever in DECISIONS.
- *A lever check itself stalls or crashes often:* treat it as failed for this round; no reruns
  on new seeds hunting for a pass.
- *Marking passes against a target the test picks:* the manager needs a live way to pick the
  target. See phase 3.

## Phase 3: scout (only if a lever needs the opponent's players)

The scout failed its readability test, danger-player readout included (`cca99a4` on
`scouting`).

- *Marking fails or isn't needed:* no scout in the manager. Report the failed readability test
  as a finding.
- *Marking passes:* replace the danger readout with a plain live count the manager can see:
  their player with the most touches, shots or xG so far in the match (untested). Check first,
  pass mark written before: it names the same player as the test's target in at least X% of
  windows (X set before the run).
- *That check fails too:* mark by role (their striker slot), which needs no scout. Note it.
- Either way the scout's numbers go in **before** training: added later means training again.

## Phase 4: training the full manager

- *It picks one option almost all the time (as before: compact 84%):* not a failure if that
  option is the best. Progress checks decide: if the manager doesn't beat the best fixed setting
  on seeds 501-532, the final test's secondary will fail. Report "the levers help", not "the
  manager helps".
- *No progress:* stop rule set before training: two progress checks in a row with no gain over
  the best fixed setting → stop, keep the best checkpoint so far.
- *Training takes longer than the time left (est.: more options than the 7-style run, which took
  4.4 h for 49k steps):* cut the choice set to the levers that passed by the widest margin; do not
  cut the final test.
- *Crash or engine error:* resume from the last checkpoint (saved every 10 updates). If the same
  seed crashes twice, log it and skip the seed in training (never in the final test).

## Phase 5: final test (seeds 9001-9256)

- *Primary fails:* report it as it is. B - C (the best fixed setting vs compact) still says
  whether the levers help at all.
- *Primary passes, secondary fails:* report "the levers help, the manager's decisions don't
  add to them".
- *Void (> 10% seeds stalled):* report as void. A rerun needs a pre-registration amendment
  written before any final match (see phase 0), not after.
- *Bug found after the run:* rerun on seeds 9301-9556, report both (already in the
  pre-registration).
- *Machine busy:* about 2.6 h (est.). Run on the second machine with the same frozen config
  (`runs/strength_gap_low` used that route).

## Phase 6: submission

- *Results arrive late:* write the report from the DECISIONS log on day 2 with the final-test
  numbers as placeholders; fill them in when the run ends.
- *Demo clips:* only press has an explained clip. Fallback: the plain before/after clips
  (`out/duty_lab/<test>/compare.mp4`), or one explained clip of the final manager.
- *Mac sleeps and rendering stops:* run clip jobs under `caffeinate -d`; numbers-only runs don't
  need the screen.
