# Plan: imitation job (game AI → MAPPO actor)

Brief sections in [brackets]. Run every command from the repo root in the `grf` conda env, with
`PYTHONPATH=upstream:.`.

## Phase 1: engine and labels on `mappo-of` (BLOCKER)

Nothing else can start until step 9 passes.

1. `git fetch origin && git checkout mappo-of && git status` [2.0]
   - You should see: a clean tree on `mappo-of`.
2. `git merge origin/ppo` [2.0]
   - You should see: `CONFLICT` in `outfield/env/actions.py` and `outfield/env/env.py`, and
     nothing else.
3. Resolve `outfield/env/actions.py` `Adapter.__init__` as in brief §2.0 (keep `ai_slots` and
   `fetch_first_touch`). [2.0]
   - You should see: `grep -c '<<<<<<<' outfield/env/actions.py` prints 0.
4. Resolve `outfield/env/env.py` as in brief §2.0. [2.0]
   - You should see: `grep -c '<<<<<<<' outfield/env/env.py` prints 0, and
     `grep -n "ai_slots=self.ai_slots, fetch_first_touch=False" outfield/env/env.py` finds one
     line.
5. `git add outfield/env/actions.py outfield/env/env.py && git commit -m "Merge ppo (engine command labels, ai_slots) into mappo-of"` [3.18]
   - You should see: a merge commit with no attribution lines.
6. `./build.sh` [2.0, 3.2]
   - You should see: `Installed into .../envs/grf`. The time isn't measured on your machine.
7. ```bash
   PYTHONPATH=upstream:. python -c "import gfootball, gfootball_engine as e; print(gfootball.__file__); print(hasattr(e.GameEnv, 'get_last_commands'))"
   ``` [3.2]
   - You should see: a path ending in `upstream/gfootball/__init__.py`, then `True`.
8. `PYTHONPATH=upstream:. python -m pytest -q tests/test_env_ai_slots.py tests/test_env_actions.py tests/test_mappo_core.py tests/test_smallsided.py tests/test_env_rewards.py tests/test_env_wrapper.py` [2.0]
   - You should see: all pass (on M1's machine, on a trial merge, in about 45 s).
9. Save the 300-step label check below as `scratch_label_check.py` (don't commit it) and run it
   with `PYTHONPATH=upstream:. python scratch_label_check.py`. [1, P0]

   ```python
   import numpy as np
   from outfield.env import OutfieldEnv
   env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, ai_slots=range(1, 11),
                     config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
   obs = env.reset(seed=1)
   C = []
   for _ in range(300):
       a = {h: np.zeros(11, int) for h in obs["masks"]}; a["power"] = np.zeros(11)
       obs, *_ = env.step(a)
       C.append(env._env.unwrapped.get_last_commands("left"))
   C = np.array(C)
   new = C[1:, :, 5] > C[:-1, :, 5]
   print("new/player/step %.2f" % new.mean(), "external max", C[..., 6].max())
   ```

   - You should see: `new/player/step` about 0.41 and `external max 0.0` (M1's machine: 0.41 and
     0.0).
   - **Phase 1 passes when steps 7, 8 and 9 all show the expected output.**

## Phase 2: labels and recording

10. Write `mappo/imitate_labels.py` `heads_from_commands(prev, now)` and
    `tests/test_imitate_labels.py`, with the cases in brief §2.1. [2.1, 3.3, 3.10]
    - You should see: `pytest -q tests/test_imitate_labels.py` passes.
11. Write `mappo/imitate_record.py` [2.2, 3.4, 3.5]. Record 1 match:
    `PYTHONPATH=upstream:. python -m mappo.imitate_record --seeds 1001 --jobs 1 --out runs/imitation/data`
    - You should see: `runs/imitation/data/m_1001.npz` and one line in `matches.jsonl` with its
      seconds and MB. On M1's machine a full match took ~34 s (`runs/probe_hard`, with a
      scripted team). Your time and file size aren't measured: write them down.
    - Stop and shrink the storage if the file is more than ~1/40 of your free disk [3.16].
12. Velocity histogram of movement labels in `m_1001.npz`. [2.1]
    - You should see: peaks near 0, 3.5, 5 and 8 (measured on M1's machine). Set `V_IDLE`,
      `V_DRIBBLE_*` and `V_SPRINT` from it and write them down now.
13. Direction check: for movement labels with velocity ≥ 5, compare `direction_index(dir_x,
    dir_y)` with `direction_index` of `left_dir` 3 steps later × (54.4, −83.6). Do it as is and
    with y flipped. [3.3]
    - You should see: a ±1-sector match ≥ 80% as is, clearly lower when flipped. If it's the
      other way round, stop: the frame is wrong.
14. Pairing check: label accuracy of a trivial "keep moving the way you're moving" rule (move =
    `direction_index` of `self.vel`) at pairing −1, 0, +1. [3.4]
    - You should see: the +1 pairing scores clearly higher (that's the leak). Use the causal
      pairing.
15. Mask conflicts: the share of labels outside the recomputed masks, per head. [3.5]
    - You should see: move and speed 0%; ball a few percent (dropped from the loss).
16. Record 31 more training matches and 8 held-out matches, on as many cores as you can spare:
    `PYTHONPATH=upstream:. nice -n 19 python -m mappo.imitate_record --seeds $(seq 1002 1032) $(seq 5001 5008) --jobs 6 --out runs/imitation/data`
    [2.2, 3.7]
    - You should see: 40 lines in `matches.jsonl`; every match's `external` max 0. Time ≈ 39
      matches × (your step-11 seconds) / jobs — an estimate.

## Phase 3: behaviour cloning

17. Write `mappo/imitate_train.py` [2.3]. Assert in it that no 5xxx or 9xxx seed is in the
    training set [3.7].
    - You should see: the assertion present; one epoch runs on 2 matches without NaN.
18. Train on 8, 16 and 32 matches (`--train 1001-1008`, `1001-1016`, `1001-1032`), held-out
    5001–5008. [2.3, 3.14]
    - You should see: per-head held-out accuracy per epoch in `metrics.jsonl`. Pick the epoch by
      held-out loss only.
19. Shuffled-label control: same as the 32-match run, with labels shuffled across steps within each
    match. [P1]
    - You should see: accuracy drops to about the majority-class rate per head.
20. Check the never-labelled choices: their mean probability on held-out data. [3.12]
    - You should see: near 0 (expected).
21. Warm-start load check:
    `python -m mappo.run --preset 11v11 --set run.updates=1 run.init_from=runs/imitation/bc/<name>/checkpoint.pt`
    [3.9]
    - You should see: it loads and finishes 1 update.
22. Input shift check: play 2 matches with the cloned actor (seeds 9901, 9902, *not* the test
    seeds). Compare the column means of `self.sticky` and instruction columns 85–87 with the
    recorded data. [3.6]
    - You should see: no column differing by > 0.1. Otherwise apply fix (a) or (b) from §3.6,
      retrain, and repeat this step.

## Phase 4: does the copy play like the AI?

23. Write `runs/imitation/PREREGISTERED.md` with the final pass marks (M1 confirms the values).
    Commit it with `git add -f`. [4, 3.8]
    - You should see: the commit exists *before* any 9xxx result.
24. Write `mappo/imitate_eval.py` [2.4]. Test it on 1 match with seed 9901.
    - You should see: an npz that `manager.probe_report.side_metrics(d, 0)` reads without error.
25. Controls: `--control random` and `--control untrained` on seeds 9001–9032. [P2, P3]
    - You should see: both lose heavily.
26. The copy, greedy, `ai_on_ball=False`, seeds 9001–9032. [P2, P3]
    - You should see: GD mean ± SE over 32 matches, plus the P3 behaviour numbers.
27. Secondary rows: sampled actions; `ai_on_ball=True`. Same seeds. [2.4]
    - You should see: two extra rows in the table.
28. Write `runs/imitation/REPORT.md` and the `outfield/checkpoint_log.md` summary. Commit the code,
    the report and the preregistration to `mappo-of` and push. No data, no `.pt` files. [5]
    - You should see: `git log -1` on `origin/mappo-of` shows the commit; `git status` shows no
      `runs/imitation/data` staged.

## What each phase produces

- **Phase 1:** `mappo-of` with the labels engine; the build check; the test pass.
- **Phase 2:**
  - `runs/imitation/data/m_*.npz`: 32 training + 8 held-out matches;
  - velocity cut-offs;
  - direction, pairing and mask-conflict numbers.
- **Phase 3:**
  - `runs/imitation/bc/<name>/{checkpoint.pt, actor.pt, metrics.jsonl}`;
  - the learning curve at 8/16/32;
  - the shuffled control;
  - the input-shift check.
- **Phase 4:** P2/P3 table (copy, random, untrained, and the reference +0.00 ± 0.22); `REPORT.md`.

## Pass and fail

P0–P3 as in brief §4. Every value is a proposal until M1 confirms it in step 23.

## Where the plan stops itself

- **Step 7, 8 or 9 fails:** stop. Report to M1. Nothing downstream is valid on a stale engine.
- **Step 13 shows the flipped frame matching better:** stop and fix the label conversion before
  recording more.
- **Step 18: if 16 → 32 matches adds less than ~1 point on move accuracy,** don't record more.
  That's the ceiling (§3.14).
- **Step 18 fails P1 badly while steps 13–15 passed:** stop before Phase 4. Report "the action
  space can't express the AI". Playing the copy wouldn't tell us more.
- **Step 26 passes P1 but fails P2:** stop this plan. The answer is drift (§3.13): next are DAgger
  rounds with `shadow_commands: 1`, a follow-up plan.

## What could eat the time

- **The merge and the engine build on your machine:** M1's build needed the env's Python forced on
  CMake (already in `build.sh`). The installed old gfootball Python copy also caused confusion
  once.
- **Disk and RAM:** the 960-wide rows (§3.16). Measure at step 11.
- **The off-by-one pairing (§3.4) and the masks (§3.5):** both look fine until play.
- **Input shift (§3.6):** it can need one retrain loop.

## Deliberately NOT in this plan

- MAPPO fine-tuning from the copy, and instruction RL: the next jobs.
- DAgger rounds (relabelling the copy's own states with `shadow_commands: 1`): a follow-up, only if P2 fails.
- Right-team recording (mirrored rows don't exist), keeper imitation (G's), and set pieces.
- Any change to the actor architecture or the `11v11` preset's model settings.
