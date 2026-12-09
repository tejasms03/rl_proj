# Checkpoints (Rolando's, from `mappo-of`)

All are MAPPO actors from `mappo/` with the same interface as the moment-policy contract
(`docs/policies/CONTRACT.md`): one 960 row per player (869 base + 91 instruction block), heads
`move 17, speed 3, ball 8, defend 5` plus kick power. `checkpoint.pt` resumes or warm-starts
(`--set run.init_from=checkpoints/<name>/checkpoint.pt`); `actor.pt` is the actor alone; `config.json`
is the full run config (preset, rewards, drill). Full history: `outfield/checkpoint_log.md`.

None of them is residual: they replace the AI's choice, they don't see `shadow`. All were trained in
small-sided drills (4 v 4 plus keepers, rivals on the game's AI), never in 11 v 11.

| Checkpoint | Preset / drill | What it does | Key numbers (greedy, 200 games unless noted) | Fits |
|---|---|---|---|---|
| `Aggressive_MF` | `Midfielder_Policy` / `ss_4v4_midfield` (smoke 1, 300 updates) | Carries the ball from the middle third into their final third by **dribbling only**. Ball head collapsed to "none": 0 passes, 0 shots | Final third 90%, in 4.4 s; their third 9.5%; 79–100% from every start depth; 92 / 84 / 84% at `ss_difficulty` 0.05 / 0.5 / 0.95 (100 games each, within noise) | **Piece C** (low block's counter carrier, ≤ 5 s, then the AI passes and shoots) |
| `Midfielder_Policy` | `B_4v4` overnight run (`runs/B_4v4/20261207_205510_s1`) | 4 v 4 attack with passing paid; the start point of the midfield line | In `ss_4v4_midfield`: final third 6%, their third 85%, 1.06 completed passes per game | Warm start only |
| `midfield_in_training` | `Midfielder_Pass`, their kick-offs off (`runs/Midfielder_Pass/20261208_150521_s5`) | Makes the first pass to an open team-mate across the final-third line; only from near the line | Near-line starts: final third 26%, their third 66%, 0.72 completed passes per game; 0% from further back than x 0.11 | Possible warm start for a free-kick taker + 2 (D3) if `assist` doesn't take; not trained for dead balls |
| `drill1_finish_close_s11` | `finish_close` / `fin_1v0` (Rodrigo's Drill 1) | One player v their keeper, finishes | 82% goals v the AI keeper at difficulty 1.0, starts 11–54 m (100 games) | Penalty taker (D5) at most; Rodrigo's `messi` / `assist` (branch `rodrigo-2v0-pases`) supersede it |

**Nothing here fits piece B (hunters).** The defend stages (`D3a_defend`, `D3b_defend`) were only
smoke-tested (2 updates; conceded 6–12%, ball won 6–12%). The nearest reusable work is the audited
reward in `docs/d_box_plan.md` (defending our third): `win_ball` paid once per game (repeatable
regains get farmed), a keeper catch not counted as a regain, fouls small and charged once. Those
findings apply to the proposed hunter reward.
