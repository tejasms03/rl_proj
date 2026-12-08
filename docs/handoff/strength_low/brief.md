# Brief: strength-gap test, wide band (for Aniketh's machine)

## 0. The job in one paragraph

Run one ready-made test and push the result. The question: **when the two teams differ in
strength, does the best team style change?** If yes, the manager (the network that picks our
team's style every 10 s) has something real to learn: "against a stronger team, play X". If one
style wins at every strength gap, it doesn't. The main Mac is running the same test with strong
teams (both levels 0.65-1.0); you run it with a wider band (both 0.5-0.95, largest gap 0.45). No code to write. A
FAIL ("one style wins everywhere") is a valid, useful result.

## 1. Background you need (and only that)

- Patched Google Research Football (GRF), 11 v 11, 0.1 s per step, 3,000 steps per match.
- Both teams are the game's built-in AI. Our side also has Bernard's keeper network
  (`models/keeper_v3.pt`, in git). `manager/ai_env.py` `AIManagerEnv` runs a match;
  `play_fixed(seed, style, our_difficulty=, their_difficulty=)` plays one whole match with our
  side in one style.
- **Level (difficulty)**, 0 to 1: the engine scales player stats by 0.3 + 0.7·level and adds
  (1 − level) × 100 ms reaction delay. 1.0 is the strongest the game allows.
- **Styles**: 7 team-wide presets in `manager/style_counter.py` `STYLES` (default, deep_block,
  compact, narrow, wide, press_low, press_high), set live with `set_team_tactics`.
- Why this exists: training the manager at equal strength (0.95 v 0.95) always collapsed to
  `compact`; vs mixed opponent styles compact was +0.32 ± 0.08 GD (128 matches), and a
  pre-registered gate test of style switching FAILED (`runs/gate/summary.md`). Open question:
  was that because strength never varied?
- **Gap** = our level − their level. Your 5 gaps: −0.45 (0.5 v 0.95), −0.2 (0.625 v 0.825),
  0 (0.725 v 0.725), +0.2 (0.825 v 0.625), +0.45 (0.95 v 0.5).

## 2. Exactly what to run

- Code: `manager/strength_test_low.py`, a copy of `manager/strength_test.py` where only `OUT`,
  `PAIRS`, seeds and text differ. Do not edit it.
- Pre-registration (pass mark, fixed before any match): `runs/strength_gap_low/PREREGISTERED.md`;
  hashes in `runs/strength_gap_low/frozen.sha256`.
- Main: 7 styles × 5 gaps × seeds 7001-7024 = 840 matches. Our style is fixed all match; the
  opponent's style is drawn from the seed.
- Sealed: for each gap whose best style is not the overall best, that style vs the overall best
  on fresh seeds 7101-7124 (48 matches per such gap).
- Commands (from the repo root):
  - `PYTHONPATH=upstream:. python -m manager.strength_test_low main --jobs <cores>`
  - `PYTHONPATH=upstream:. python -m manager.strength_test_low sealed --jobs <cores>`
- Output: `runs/strength_gap_low/matches.jsonl` (one line per match), `summary.md` (the result).
- **Resuming**: a rerun skips matches already in `matches.jsonl`. Just run the same command again.
- Time: one match took 22.4 s on one core of the main Mac (measured); 8 cores ran ~860 matches/h
  there (measured). Your machine: an estimate until you see the first lines.

## 3. Oversights to look for

### 3.1 The old installed gfootball is imported (happened, 2026-12-03)
Without `PYTHONPATH=upstream:.` Python silently imports an older installed gfootball: no styles,
believable but meaningless numbers. **Check:** `PYTHONPATH=upstream:. python -c "import gfootball;
print(gfootball.__file__)"` must end in `upstream/gfootball/__init__.py` inside your clone.

### 3.2 Stale engine build
The engine is C++; after pulling `ppo` run `./build.sh` or the style patch may be missing.
**Check:** it ends with `Installed into .../envs/grf (Python 3.10)`.

### 3.3 Levels not reaching the engine
`AIManagerEnv.reset` asserts the opponent level is applied. **Check:** in `matches.jsonl` each line
has `"levels": [ours, theirs]` matching its gap (e.g. `"level": -0.45` → `[0.5, 0.95]`). In
`summary.md`, mean GD should rise from gap −0.45 to +0.45; if flat, stop and report.

### 3.4 zsh doesn't split variables (happened)
`P="... -m x"; $P` runs nothing useful in zsh. Type commands out, or run them from a bash script.

### 3.5 Don't change the test after seeing numbers
No edits to `strength_test_low.py`, `PREREGISTERED.md`, `ai_env.py`, `style_counter.py`.
`shasum -a 256 -c runs/strength_gap_low/frozen.sha256` must print OK for all four files before
and after the run.

### 3.6 Sleep kills the run
On a Mac, prefix with `caffeinate -i`. If it dies, rerun the same command (3 resumes).

### 3.7 Seeds
Use only what the script uses (7001-7024, 7101-7124). Don't pass other seeds.

### 3.8 Conventions
Branch `strength_low`, push only that. No AI attribution lines (no "Co-Authored-By", no
"Generated with") in commit messages.

## 4. Pass marks (pre-registered, already committed)

- PASS: at one gap or more, that gap's best style beats the overall best on the sealed seeds by
  more than 2 SE (paired, 24 matches). Else FAIL.
- Sanity first: GD must rise with the gap, or nothing is read.
- Meaning: read together with the strong band on the main Mac. A PASS in either band = the
  manager has something to adapt to.

## 5. How to report back

- `git add -f runs/strength_gap_low/summary.md runs/strength_gap_low/matches.jsonl`
  (`runs/` is git-ignored; `matches.jsonl` is small and is needed to pool both bands).
- Commit on branch `strength_low`, push it.
- Group message: the verdict line from `summary.md`, and the time it took.

## 6. Afterwards

The main Mac pools both bands and decides how the manager is trained (both teams' levels drawn
per match). Don't change the gaps, seeds or the file names, or the bands can't be pooled.
