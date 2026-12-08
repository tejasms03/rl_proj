# Final test: the full manager vs compact (pre-registration, 2026-12-08, before the manager it tests exists)

Written before the levers are chosen, before the full manager is trained, and before any match on
the seeds below. Nothing here may change after the first match on a final seed. What is not
known yet (the base structure, the levers, the checkpoint) is filled into `frozen_config.json`
by the rules below, and that file is committed before the first final match.

## The claim

The manager, choosing the team's structure and the per-player levers during the match, gets a
better goal difference than playing compact all match.

## What gets filled in later, and by which rule

1. **Base structure:** the outcome of `runs/runner_style` (its own pre-registration): compact +
   runner unless a sealed-confirmed winner replaces it.
2. **Levers in the manager's choices:** a lever goes in only if its own filter check (written
   before its matches) shows it changes goal difference in at least one situation (score state,
   strength gap or opponent style) by more than 2 SE on its main seeds. Sweeping
   (`runs/sweep`) counts as a lever. A lever's own check may not use the final seeds.
3. **The checkpoint:** picked only from progress checks on seeds 501-532 (`manager/eval_ai.py`).
   Its file name and SHA-256 go into `frozen_config.json`.
4. **`frozen_config.json` also records:** the arms' exact settings (below), engine commit, stall
   breaker on/off, magnet (off unless the setup changes, see the magnet check), keeper (v3, plus
   the sweeping rule if it passed).

## Setup

- Our side: game AI outfield at 0.95, keeper as in `frozen_config.json`. Opponent: game AI at
  0.95, its style drawn from the seed (the same opponent for every arm on a seed).
- **Final seeds 9001-9256 (256 seeds).** Checked unused by any run on 2026-12-08. Seeds 1001-1128,
  reserved for the 7-style manager's final check, stay with that check.
- Each seed is played once per arm, the same seed for every arm (paired).
- The manager takes its top choice at each decision (deterministic).

## Arms

- **M, the manager:** the frozen checkpoint.
- **C, compact all match:** no runner, no levers. The baseline named in the claim.
- **B, the best fixed setting:** the base structure with the single fixed lever setting
  (unchanged all match) that scored best on seeds 501-532. Chosen and written into
  `frozen_config.json` before any final match. It separates "the manager's decisions help" from
  "a better fixed setup helps".
- **R, random:** at each decision a choice drawn uniformly from the manager's own options, from
  its own random generator per seed.

## Measure

Goal difference per match (our goals - theirs). Every comparison is paired by seed: mean of the
per-seed difference ± its standard error over seeds.

A seed where any arm's match stalled (the env ends a frozen match) is left out of every
comparison. If more than 10% of seeds are left out, the test is void and reported as void.

## Pass marks (one primary test)

- **Primary, the claim:** M - C > 2 SE. **PASS** = the manager beats compact.
- **Secondary, the manager's decisions matter:** M - B > 2 SE. Without it, a PASS on the
  primary is reported as "the levers help", not as "the manager helps".
- **Reported, no pass mark:** M - R, B - C; results by opponent style; how often each choice is
  used; xG for and against; stall count.

## Rules

- Run once. No reruns, no new seeds, no change of arms or pass marks after seeing any final
  result.
- If a code bug is found after the run: fix it, rerun on seeds 9301-9556 (also unused), and
  report both runs with the bug described. The first run is not deleted or hidden.
- The result, pass or fail, goes into `docs/DECISIONS.md` and the report as it is.

## Cost (estimate)

4 arms x 256 seeds = 1,024 matches. At the measured 390 matches/h (style-counter run, 6 cores),
about 2.6 h. An estimate, not a measurement of this run.
