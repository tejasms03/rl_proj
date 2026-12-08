# Compact context: scout on the hard-AI team (paste into a fresh chat first)

Repo `github.com/tejasms03/rl_proj`. Work on branch `scouting` (yours). First merge `ppo` into it
(clean merge, checked 2026-12-07), then `./build.sh`. Full brief: `docs/handoff/scout_ai/brief.md`.
Steps: `docs/handoff/scout_ai/plan.md`.

**Project.** Patched Google Research Football, 11 v 11, 0.1 s per step, 3,000 steps per match.
Our team = the game's AI (0.95) + Bernard's keeper v3, with a manager that sets its style every
10 s (`manager/ai_env.py` `AIManagerEnv`). Opponent = the game AI (0.95) in one of 7 styles
(`manager/style_counter.py` `STYLES`).

**Why.** Team-wide style switching never beat playing `compact` (gate test FAIL, −0.06 ± 0.08 on
sealed seeds; `runs/gate/summary.md`). The next lever is per-player orders (marking), which needs
the manager to see who their dangerous players are and how they attack.

**Job.**
1. `manager/scouting.py`: keep `Scout` as is; add `danger() -> (ids int64[3], feats float32[3,4])`,
   `DANGER_K = 3`, `DANGER_NAMES = ("own_half_share", "mean_x_m", "space_m", "is_forward")`.
2. `manager/readability_ai.py` (new): `record` with a subclass of `AIManagerEnv` whose `_track` also
   calls `scout.update(raw)`; opponent fixed per match (`opponent=style`), we play `compact`;
   7 styles × 20 matches, seeds 5001-5140, window 300; `fit` as `readability.fit` with 7 classes,
   PAIR = (compact, deep_block), sign check deep_block < default.
3. Unit tests for `danger()` in `tests/test_scouting.py`.
4. `runs/readability_ai/PREREGISTERED.md` committed before recording; `REPORT.md` after `fit`.
5. Do NOT connect to the manager.

**Pass marks (proposals, Tejas confirms):** shuffled labels within 2 SE of 14.3%; 7-class ≥ 70%,
else 6-class (pair merged) ≥ 70%, else retry at 600-step windows; danger #1 same in consecutive
windows ≥ 60%; danger #1 is AM/CF ≥ 60%.

**Oversights.**
1. Run with `PYTHONPATH=upstream:.` or the old installed gfootball is used (styles do nothing).
2. Rebuild the engine (`./build.sh`) after merging `ppo`; check styles change shape.
3. Our frame: we attack +x, our goal −54.4 m; `their_height_def` small = deep.
4. Seeds 1-128, 501-532, 1001-1128, 2001-2016, 3001-3064 are taken: use 5001 up.
5. Keep the equal-difficulty assert (defaults are 1.0 vs 0.6).
6. Never pass `env.their` / `env.opponent` to the scout; extend `leak_check()`.
7. Split and SE by match, never by window.
8. Danger readout uses the owner's state on his steps, not the ball after it moved.
9. Report the role mix of danger #1 (defenders > 20% = design problem).
10. Empty windows: `danger()` returns −1 rows, no NaN, no crash.
11. Pass marks changed only in `PREREGISTERED.md`, before `fit`.
12. Don't edit `ai_env.py`, `style_counter.py`, `docs/DECISIONS.md`; no attribution lines in
    commits; push `scouting` only; don't commit `matches.jsonl`.
13. zsh doesn't split command variables: use bash scripts.
