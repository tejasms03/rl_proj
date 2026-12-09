# Context (paste as the first message of a fresh chat)

**Repo:** rl_proj (patched Google Research Football, 11 v 11). **Base branch:** `attack-run` (65d1528).
Work on a new branch `moment-policies` = `attack-run` + merge of `origin/mappo-of` (conflicts in
`outfield/env/env.py`, `outfield/env/actions.py`: keep both sides).

**Project in three lines:** the team plays the game's hard AI; a manager picks a playstyle (gegenpress,
low block + counter, default) built from engine levers; the demo opponent is one human controlling their
ball carrier.

**Why this job:** engine levers stop at engine decisions. Gegenpress pressers reach the carrier but
"won back within 10 s" moved only +0.015 ± 0.018 (40 seeds, `runs/gegenpress_test/summary.md`).
Low block's counter reaches the final third after ~10% of deep regains. Set pieces are left to the
engine (4.2 free kicks per match).

**The job (Rolando owns it, splits with Rodrigo):**
- **A (blocker):** `OutfieldEnv.set_policy_slots(slots)`: hand outfield slots AI ↔ policy mid-match;
  plus `manager/policy_runner.py` `run_match(...)`. Unlocks `tests/test_policy_contract.py::test_mid_match_handover`.
- **B:** counter-press hunter policy: trigger = they win the ball from us; our 3 nearest; ≤ 10 s; residual
  over the AI's move (`get_shadow_commands`).
- **C:** test `mappo-of:checkpoints/Aggressive_MF` as low block's carrier on replayed deep regains, ≤ 5 s.
- **D:** set pieces with one fixed taker: D1 measure free kicks in their half, D2 engine lever
  `SetPieceTaker`, D3 free-kick policy (warm start Rodrigo's `assist`), D4 corners, D5 penalty taker.

**Pass marks (proposals, freeze before counted runs):** B: won back within 10 s up > 2 SE, xG against
and team length not worse > 2 SE. C: final-third reach up > 2 SE, losses not up > 2 SE. D: our xG from
free kicks in their half up > 2 SE, their xG after them not up > 2 SE. A: inert + clean handback.

**Oversights (one-liners):**
1. Inert check after every engine/env change (`manager.marking_check --inert-trace` / `--compare`).
2. Run with `PYTHONPATH=<pinned engine>:upstream:.`; pin builds by copying the library.
3. `get_state`/`set_state` never tried under `OutfieldEnv`: prove a reload repeats exactly.
4. Train/test seeds apart; SE over matches, not situations; pass marks frozen before counted runs.
5. Free endings get learned (fouls, kick-outs, back passes): don't pay them.
6. Raw x −1..1, our goal −1; slots from `manager/slots.py`, never role labels.
7. Check handback both ways (mid-kick, mid-run).
8. Train against habit opponents (`short_passer`, `long_baller`, `dribbler`, `quick_counter`), not the plain AI.
9. Compare arms on one machine only (Linux ≠ macOS).
10. Don't touch frozen test scripts, `docs/DECISIONS.md`, or engine habit code.
11. No AI attribution lines in commits; no `runs/` data or `.pt` unless asked.

Full detail: `docs/handoff/moment-policies/brief.md`. Steps: `docs/handoff/moment-policies/plan.md`.
Contract: `docs/policies/CONTRACT.md`.
