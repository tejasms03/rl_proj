# Context (paste first): keeper sweep + 1v1 rush test

- Repo `rl_proj`, branch `sweep_rush` (cut from `ppo`). Run from the repo root with
  `PYTHONPATH=upstream:.` and the `grf` conda env.
- Project: patched Google Research Football 11 v 11; both teams game AI (0.95); our keeper is
  Bernard's network `models/keeper_v3.pt`. A "manager" picks our team style; `compact` has won every
  test so far.
- Why: maybe high-line styles lose because v3 never comes off his line. A sweep-only rule did
  nothing (goals against −0.09 per match, noise; `runs/sweep/summary.md`, 448 matches). Goals in
  behind look like 1v1s, so the rule now also rushes the striker.
- Job: run `python -m manager.sweep_full play --jobs <cores>` (672 matches: 7 styles × seeds
  8001-8032 × {v3 alone, v3 + sweep/rush rule, the game's own AI keeper}). The engine arm checks
  whether an engine-side keeper helps where our rule doesn't. Rule in `manager/sweep.py` (`sweep_target`, `rush_target`,
  `SweepEnv`). No code changes. If Q2 passes, also `sealed`. Commit only
  `runs/sweep_full/summary.md` (`git add -f`), push to `sweep_rush`.
- Pass marks (frozen, `runs/sweep_full/PREREGISTERED.md`): Q1 goals against lower by > 2 SE for
  some style, none higher. Q2 some style beats compact by > 2 SE with the rule on, then sealed
  8101-8132. Q3/Q4: the same for the engine keeper.
- Oversights:
  1. Missing `PYTHONPATH=upstream:.` imports old gfootball silently.
  2. Run `./build.sh` after checkout.
  3. `rushes/match` 0 everywhere in the rule arm = bug (0 in the engine arm is by design), not a result: stop and report.
  4. Use the committed `models/keeper_v3.pt` only.
  5. Don't change constants or marks after seeing results; propose in Notes.
  6. SE over seeds, paired.
  7. Both arms on one machine; never mix with the main Mac's data.
  8. Commit no `matches.jsonl`; no attribution lines.
- Full detail: `docs/handoff/sweep_rush/brief.md`, steps: `plan.md`.
