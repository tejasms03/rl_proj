# Compact context: strength-gap test, weak band (paste into a fresh chat first)

Repo `github.com/tejasms03/rl_proj`. Make branch `strength_low` from `origin/ppo`; run
`./build.sh`. Full brief: `docs/handoff/strength_low/brief.md`; steps: `plan.md`.

**Project.** Patched Google Research Football, 11 v 11. Both teams = the game's AI; ours also
has Bernard's keeper (`models/keeper_v3.pt`). A manager network picks our team style every 10 s
from 7 styles (`manager/style_counter.py` `STYLES`).

**Why.** Trained at equal strength, the manager always picked `compact` (gate test FAIL,
`runs/gate/summary.md`). Question: does the best style change with the strength gap?

**Job.** Run `manager/strength_test_low.py` (ready, don't edit): both teams' levels in 0.3-0.65,
5 gaps (−0.35, −0.15, 0, +0.15, +0.35), 7 styles, seeds 7001-7024 (840 matches), then sealed
re-checks on 7101-7124. Commit `summary.md` + `matches.jsonl` to `strength_low`, push.

**Pass mark (pre-registered, committed):** a gap's best style beats the overall best on sealed
seeds by > 2 SE. Sanity: GD rises with the gap.

**Oversights.**
1. Always `PYTHONPATH=upstream:.` (else the old gfootball is used silently).
2. `./build.sh` after pulling.
3. Check `"levels"` in `matches.jsonl` match the gap; GD must rise with the gap.
4. zsh doesn't split command variables: type commands out.
5. Don't edit the test, pre-registration, `ai_env.py`, `style_counter.py`; `shasum -c` must pass.
6. `caffeinate -i` on a Mac; reruns resume.
7. No AI attribution lines in commits; push `strength_low` only.
