# Context (paste as the first message of a fresh chat)

**Repo / branch.** Tejas's GRF football project (`tejasms03/rl_proj`). Start from `origin/attack-run`
at or after `f48acf4`; work on a new branch `manager-v1`. Read `docs/HANDOVER.md` §0 (11 hard rules)
first; they override every other file. Supersedes `docs/handoff/aniketh-levers/` (on hold).

**Project in three lines.** Patched Google Research Football 11 v 11, both teams played by the game
AI. We steer our team (left) with C++ "setters"; a fixed set of them is a playstyle. The demo
opponent is one human, so simulated opponents vary only in on-ball habits.

**Why this job.** The best style depends on the opponent and the game state (equal strength, 24
seeds each, `runs/style_habit_screen/`): low block − gegen points per match +0.42 ± 0.37 vs
long_baller, +0.21 ± 0.32 vs short_passer, −0.58 ± 0.29 vs quick_counter. When weaker, low block
loses 21% vs gegen 36% but wins 18% vs 38%. A manager that reads the match can use both.

**The job.**
1. Re-run `python -m manager.style_switch_check` with your engine pin → `ALL PASS` (blocker).
2. `manager/v1/env.py` `ManagerEnv(seed, theirs, gap, min_gap=50, max_gap=300)`: at each event (goal,
   shot against, ball won/lost in our third or theirs; >= 5 s apart) or after 30 s, pick one of `("default", "gegen", "lowblock_cp")` via `manager.style_registry.apply_style`; reward =
   match points at the end; obs = score, time, current style, opponent signals from
   `manager.habit_check.habit_measures` (never the habit name, gap or seed).
3. `manager/v1/train.py` (PPO or REINFORCE, one env per process, ≤ 6, `nice -n 19`), seeds
   15001-15799; eval 15800-15899.
4. `manager/v1/eval.py`: manager vs always_default / always_gegen / always_lowblock_cp /
   random_choice, paired; counted test 15900-15999 only after its pass mark is frozen.

**Pass marks (proposals, Tejas's call).** P0 `ALL PASS`. P1 points: manager − always_gegen > 2 SE.
P2 manager − random_choice > 2 SE. P3 goals against not worse than always_gegen by > 2 SE.
Control that must fail: a manager trained on shuffled observations must not pass P1.

**Oversights.**
1. Setters are not in get_state/set_state and stay on: always `apply_style` (it clears first).
2. Difficulty must be set both sides and asserted after `reset()` (`_env` is None before).
3. Leakage: no habit name / gap / seed / difficulty in obs.
4. Wrong engine: PYTHONPATH must start with your engine pin, then `upstream:.`.
5. SE over matches, never decisions. Windows differ in length: discount by `gamma ** info["dt"]`.
6. One game per process; fresh env each match.
7. Policy collapsing to one style: log style shares and switches.
8. Never tune on 15900-15999; never use 9001-9256.
9. Old jsonl rows missing new keys crashed a run before: compute from traces.
10. Don't edit `manager/style_registry.py`, the engine, `PREREGISTERED.md`, `docs/DECISIONS.md`;
    no AI attribution lines; branch `manager-v1` only.

Full brief: `docs/handoff/manager-v1/brief.md`. Steps: `docs/handoff/manager-v1/plan.md`.
