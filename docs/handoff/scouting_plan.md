# Plan: scouting statistics + readability test

Details for every step: `scouting_brief.md` (section numbers in brackets).

## Phase 1 — set up (blocker: nothing else is worth running until step 9 passes)

1. `git clone https://github.com/tejasms03/rl_proj.git && cd rl_proj` (skip if already cloned)
2. `git fetch origin && git checkout -b scouting origin/ppo`
   - `git log --oneline -1` shows a commit at or after the one that added `docs/handoff/`.
3. `conda env create -f environment.yml` (skip if the `grf` env exists)
4. Linux only: `conda install -n grf -c conda-forge cxx-compiler make` (README "Linux / training machines"; untested on Linux, or use `docker/`)
5. `conda run -n grf ./build.sh --clean`
   - ends without an error.
6. `conda activate grf`
7. `PYTHONPATH=upstream:. python -c "import gfootball, os; print(os.path.dirname(gfootball.__file__))"`
   - prints a path ending in `upstream/gfootball` [3.7].
8. Two-team smoke: run `PYTHONPATH=upstream:. python -m manager.style_matrix --dials --ours low_block --theirs high_press --seeds 1 --jobs 1 --out runs/smoke`
   - one JSON line; `shots_for` + `shots_against` > 0 and `possession` between 0.2 and 0.8 (both teams play).
9. **Blocker passes** when steps 7 and 8 both show what they should. If not, stop and report.

## Phase 2 — the Scout

10. Create `manager/scouting.py` with `FEATURE_NAMES`, `WINDOW = 300`, class `Scout` (`reset`, `update(raw)`, `features`, `valid`) [2.1].
11. Implement the 14 features in the table [2.1], open-play steps only [3.5], keeper by role [3.4], `Possession()` for possession [3.6].
12. Create `tests/test_scouting.py` with the five fake-observation tests [2.4].
13. `PYTHONPATH=upstream:. python -m pytest tests/test_scouting.py -q`
    - all pass.
14. `grep -n "sides\[1\]\|plan\|sampler\|info" manager/scouting.py`
    - no output [3.1].

## Phase 3 — data

15. Create `manager/readability.py` with `record` and `fit` [2.3].
16. Sign check: `PYTHONPATH=upstream:. python -m manager.readability record --matches-per-style 2 --jobs 8 --out runs/readability_smoke`
    - in the saved rows, mean `their_height_def` is smaller for `low_block` than for `high_press` [2.2]. If not, fix the sign before step 18.
17. Write `runs/readability/PREREGISTERED.md`: the pass marks of brief section 4 with the values the project owner chose, window 300, split 70/30 by match.
18. `PYTHONPATH=upstream:. python -m manager.readability record --matches-per-style 20 --jobs 8 --out runs/readability`
    - 120 matches saved; rerunning the command saves nothing new (resume works).

## Phase 4 — the test

19. Choose features and classifier settings using the training matches only [3.11].
20. `PYTHONPATH=upstream:. python -m manager.readability fit --data runs/readability`
    - `runs/readability/REPORT.md` exists with all six sections of brief section 5.
21. Read the shuffled-label line.
    - within 2 SE of 17%. If not: leakage; stop, find it, and don't report accuracy [3.1].
22. Read the our-tactic × their-style count table.
    - every style has matches with several of our tactics [3.3].
23. Only if both 6-class and 5-class fail: rerun steps 18-20 with a 600-step window into `runs/readability_600` and label it "second try" [3.10].

## Phase 5 — hand back

24. Write decision rows in `docs/handoff/DECISIONS_scouting.md` [2.5].
25. `git add manager/scouting.py manager/readability.py tests/test_scouting.py docs/handoff/DECISIONS_scouting.md`
26. `git add -f runs/readability/REPORT.md runs/readability/PREREGISTERED.md`
27. `git commit -m "Scouting statistics and readability test"` (no AI attribution lines) [3.13]
28. `git push -u origin scouting`
    - the branch shows on GitHub; `ppo` unchanged.

---

**What each phase produces.** 1: a working engine (blocker). 2: `Scout` + passing unit tests.
3: `runs/readability`, 120 matches, ~10 windows each (an estimate; the open-play rule drops
some). 4: `REPORT.md` with the pass marks. 5: branch `scouting`.

**Pass / fail.** Shuffled ≈ 17% (within 2 SE); 6-class ≥ 80%, else 5-class ≥ 80% (proposed
values, owner's call, fixed in step 17).

**Where it stops itself.** Step 9 fails → stop, the engine isn't right. Step 16 wrong way round
→ fix before recording. Step 21 fails → leakage; nothing after it counts. 6-class passes at
300 steps → skip step 23.

**What could eat the time.** The Linux build (untested there). A wrong engine import that looks
fine (right team frozen, left side favoured by ~0.9 goals: seen on the other machine). The sign
of "their height". Match time: 87 s per two-team match per process on the macOS laptop
(measured), so 120 matches on 8 processes ≈ 22 min there (an estimate; unknown on your machine).

**Not in this job, on purpose.** Training the manager; the switching opponent; changing any
preset or the rule-based team; the xG reward. All on the other machine.
