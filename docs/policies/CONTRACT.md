# Moment policies: contract (proposal, 2026-12-08; Tejas and Rolando to agree)

**What a moment policy is.** A small RL policy that controls a few of our outfield players for a
short window inside a match, while the game's hard AI plays everyone else, and hands them back
afterwards. It exists because some moves stop at an engine decision no lever can change (example:
counter-press hunters reach the carrier but do not win the ball: "won back within 10 s"
+0.015 ± 0.018 in the frozen gegenpress run, `runs/gegenpress_test/summary.md`).

## 1. Interface (code: `manager/policy_contract.py`)

```python
class MyPolicy:                 # satisfies manager.policy_contract.MomentPolicy
    name = "hunters_v1"
    def act(self, obs, slots, shadow) -> dict: ...
```
- `obs`: the `OutfieldEnv` observation: `obs["actor"]` float32[11, 960] (869 base + 91 instruction
  block), `obs["masks"]` {move 17, speed 3, ball 8, defend 5}.
- `slots`: our outfield slots (1-10, observation order, `manager/slots.py`) it controls this step.
- `shadow`: the AI's own choice for every player this step (`get_shadow_commands`, columns
  `function_type, use_movement, dir_x, dir_y, velocity, n_choices, external, checks, agree`;
  needs config `shadow_commands: 1`).
- returns `{move, speed, ball, defend: int[len(slots)], power: float[len(slots)] in [0, 1]}`,
  and optionally `defer: bool[len(slots)]` (added 2026-12-08): True = the game's AI plays that
  player this step (the heads are ignored for him). Checked every step by
  `check_actions(actions, slots, masks)`; `to_env_actions(actions, slots)` makes the 11-row env actions.
- runs every env step (0.1 s), on CPU, deterministic for a given seed.

## 2. Residual, not a replacement

Default for each controlled player each step = the AI's move: `defer` True, so the AI's real
action runs (not a copy mapped from `shadow`, which would be lossy: the AI's direction and velocity
don't map exactly onto 17 moves and 3 speeds). The policy learns when to overrule it (`defer`
False); each overrule costs a little in the reward. `shadow` stays an input: what the AI is about
to do. Reference policies: `DeferAI` (defers always: plays exactly as the AI) and `FollowAI`
(idle on every head, no defer: the players stand; the handover's control). With the policy off, matches must be
identical to the pure AI (`python -m manager.marking_check --inert-trace` / `--compare` →
`INERT: identical`).

## 3. When it is called (per policy; the first one)

| policy | trigger (open play only) | slots | ends when |
|---|---|---|---|
| counter-press hunters | they win the ball off us | our 3 nearest the carrier at the trigger, fixed for the window | we win it back, play stops, or 10 s |

Reward (proposal): +1 won back in the window; −1 they reach our third; small cost per overrule.
Training starts from real "just lost it" moments (`manager/situation_replay.py`: `get_state` /
`set_state` snapshots), not whole matches.

## 4. Mid-match handover (built 2026-12-08, `moment-policies`)

- `OutfieldEnv.set_policy_slots(slots)`: from the next step exactly these outfield slots (1-10)
  take actions from the caller; every other outfield slot is played by the AI. `()` hands all
  back. Returns the masks for the next step. Keeper unchanged. **One exception:** a player handed
  back (or deferred) while winding up a kick finishes it first (at most 1 s), then the AI takes
  him, so a pass or shot the policy chose is never silently dropped. Held buttons are released
  one per step before the AI takes over (as for any AI slot).
- `OutfieldEnv.get_state()` / `set_state(state)`: engine snapshot + the wrapper's own state
  (kick wind-ups, possession memory, step counter, last observation). Picklable; replays exactly
  in the same env, a fresh env, or another process. **Engine levers are not in the snapshot:**
  re-apply the team setups after `set_state` (`policy_runner.setup_ours` / `setup_theirs`).
- `manager/policy_runner.py`: `run_match(policy, trigger, seed, ours_setup, theirs_setup,
  out_dir)`, triggers `CounterPress` (§3), `Periodic`, `Never`. Trace = `engine_styles.play`'s keys
  + `policy_slots` bool[T, 11] + `windows` int[W, 6].
- Checks (`tests/test_moment_handover.py`, `python -m manager.policy_runner --check` /
  `--control N`): handing nothing over changes nothing; deferring every step = the AI exactly;
  a whole match with `DeferAI` hunters in 33 counter-press windows is identical to
  `engine_styles.play`; the AI picks a handed-back player up within 1 s; idle hunters (`FollowAI`)
  play clearly worse; a whole match switching 3 slots every 2 s finishes.

## 5. How a policy is judged

As one more arm in the frozen gegenpress test (`manager/gegenpress_test.py`): won back within 10 s
higher by > 2 SE, and the no-harm checks (xG against, team length, back line height, regains in
their half) not worse by > 2 SE. Pass mark written and frozen before the counted run.

## 6. Staying compatible (both sides, every session)

1. `git fetch origin attack-run`.
2. `PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py tests/test_moment_handover.py -q`
   → 4 passed + 7 passed.
3. Diff these against the commit you built on; flag any interface change before building on it:
   `outfield/env/env.py`, `outfield/env/actions.py`, `manager/policy_contract.py`,
   `upstream/gfootball/env/football_env_core.py` (shadow commands, get_state / set_state),
   `upstream/third_party/gfootball_engine/src/onthepitch/teamAIcontroller.cpp`,
   `manager/situation_replay.py`, `manager/gegenpress_test.py`, `manager/policy_runner.py`.
4. Compare arms only on one machine (Linux and macOS builds give different matches). Seeds
   14001-14999 (proposal). No AI attribution lines in commits.
