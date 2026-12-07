# Decisions

Project: Touchline (ROB-GY 6323), the goalkeeper network for the team's football RL agent.
One row per decision: design choices, settings, pass/fail marks, experiment results, and things tried and dropped.
Newest at the bottom. If a decision is overturned, the old row stays and a new row says what changed and why.

| Date | Decision | Value | Evidence |
|---|---|---|---|
| 2026-11-23 | Use the engine's auto-save for dives; the network only positions the keeper | `keeper_auto_save` on | 20 shots from 20 m: our controlled keeper conceded 20/20, the game's keeper 0/20, and 0/20 with the switch on (save tests, commit e05d55b) |
| 2026-11-23 | Mask off `keeper_rush` for our keeper | masked | Button had no effect on a controlled keeper (first experiments) |
| 2026-11-23 | Keep short, high and long pass for distribution; no throws | 3 pass buttons | Pass button tests (first experiments) |
| 2026-11-23 | KeeperNet: same input and five-part action as outfield players | 960 → 256 → 256, heads 17/3/8/5/Beta + critic | Plugs into the shared env wrapper and PPO unchanged (grf_tools/keeper.py) |
| 2026-11-25 | Goal conceded penalty sets the scale of the reward | −1 | Judgment call: all other terms sized against it (commit fce48e7) |
| 2026-11-25 | Pass rewards have both signs ("mirror" rule) | +0.6 to a teammate, −0.8 to an opponent | Not passing is a third option, so a risky pass must cost something; −0.8 checked in intercept drill (commit 4586366) |
| 2026-11-25 | Every-step bonuses stay below one goal per episode | duty +0.005, inside posts +0.001 | 0.005 × 80 steps = 0.4 < 1 (judgment call) |
| 2026-11-26 | Reward for being in position when a shot comes | +0.8, first shot step, keeper inside posts on his line | Saves aren't controllable (auto-save dives), so reward positioning instead (commit af7f513) |
| 2026-11-26 | Inside-the-posts bonus off during sweep duty (D8) | off for D8 | Otherwise it pays him to stay home when told to sweep (commit 5516295) |
| 2026-11-26 | B4 check returns None when no shot | None / True / False | Duty check should be "not applicable" without a shot (commit 5516295) |
| 2026-11-30 | Dropped: training on full 11v11 matches | dropped | Barely learned; goals depended on chaos, critic explained variance fell to 0 (first run) |
| 2026-11-30 | Train on drills instead | shots, through balls, crosses | Judgment call after the full-match run failed |
| 2026-11-30 | Shot drill attackers start 12–15 m out, not 25 m | 3 AI attackers at x ≈ −0.77 | From 25 m the AI passed backwards instead of shooting (watched runs) |
| 2026-11-30 | Cross drill launches the cross by code | vy 19–24, vz 7.5–9.5 (keeper_drills.py) | The game's AI never crossed from the wing (watched runs) |
| 2026-11-30 | Training run size | 2M steps, 8 parallel games | ~35 min at ~900–1,000 steps/s on the M4 laptop |
| 2026-11-30 | v1 trained on shot drill | 17% goals vs 42% untrained | 8-seed eval, sampled actions (commit 0e4fc63) |
| 2026-11-30 | v1 dropped: reward hacking (hid in the net) | dropped | Watched v1 standing behind the goal line; three terms had no x floor |
| 2026-11-30 | Reward fix: floor behind the goal line, B4 False if ball x ≤ −0.5 | keeper x > −1.01 | v2 eval 11% vs v1 17% (commit 223df22, 3ec13bb) |
| 2026-11-30 | Evaluate on many seeds with top choice | 100 seeds shots, 60 through, 60 crosses; `--deterministic` | 8 seeds made the game's keeper look perfect (0%); 100 seeds gave 19% (commit d7abb82) |
| 2026-11-30 | v3 trained from v2 on drill mix | 16% / 7% / 13% goals (shots/through/crosses) | vs game's keeper 19% / 2% / 6%, untrained 69% / 49% / 28% (commit 36536de, runs/keeper_mix_v3/eval.txt) |
| 2026-11-30 | Dropped: positioning measure (within 1 m of ball-goal line) as a progress metric | dropped | Fell 39% (v2) → 7% (v3) while goals also fell, so it no longer tracks performance |
| 2026-12-01 | Add reward for winning the ball (v4) | +0.5 when keeper gains it from opponent/nobody | v3 never rushed out on through balls (watched demo) (commit 2007668) |
| 2026-12-01 | v4 dropped: ball-win reward almost never fired | ball won ~0.2% of attacks | Diagnostic: with magnet off v3 owned the ball 0/30 through balls; game's keeper 30/30 (keeper_ball_check.py) |
| 2026-12-01 | Retrain with ball_magnet on (v4b) | `{"ball_magnet": true}` | With magnet on v3 owned the ball 30/30 (keeper_ball_check.py) |
| 2026-12-01 | v4b dropped: no better than v3 | 24% / 7% / 12% vs v3 22% / 6% / 11% (magnet on) | Ball wins flat at ~5% through training (runs/keeper_mix_v4b/eval.txt, models/keeper_v4b_eval.txt) |
| 2026-12-01 | Demo: only the shot-drill clip | seed 6, shot drill | Shows three dives; cross and through-ball clips show no saves (highlight finder fooled by crosses) |
| 2026-12-02 | Dropped: catch/parry reward | not added | Engine picks catch vs parry from the dive animation; network can't control it, and ball-win reward already covers it |
| 2026-12-02 | v3 is the final keeper for the report and 11v11 tests | models/keeper_v3.pt | Manager group's eval after seed fix: 41% save, 0.89 goals/match vs game's keeper 0.22 (9 matches, noisy); their trials A–F (from v3) not clearly better |
| 2026-12-02 | Report Tejas's v5–v9 as exploratory Trials A–F, not keeper versions | Trials A–F | Tejas's clarification in group chat |
| 2026-12-02 | Note that all K0 evals ran before the seed fix | caveat in report | Before the Dec 1 fix every reset replayed the same game, so per-seed results were 0% or 100% (Tejas) |
| 2026-12-02 | Push v4 and v4b checkpoints for the team pack | models/keeper_v4.pt, keeper_v4b.pt, keeper_v4b_eval.txt | Tejas asked; commit bd7bd34 on goalkeeper |
| 2026-12-05 | Outfield: try DAgger (imitation) with the hardest built-in AI as teacher; student = Rodrigo's run 2 | Rolando runs it | Group chat: full MAPPO judged too expensive (one paper needed 45+ days of compute to beat the AI); caveat: student is biased toward quick shots and no passes. Not a keeper decision |
| 2026-12-05 | Outfield order: DAgger first for playing skill, then PPO fine-tuning to teach following manager duties | DAgger → PPO (duties) | Rolando: learning manager input on a checkpoint that already plays is more feasible; smoke tests running |
| 2026-12-06 | Outfield DAgger result: no gain over the reward-trained network | best = runs/dagger/11v11_thr_s0/checkpoint.pt, level with run 2 | Rolando: later rounds added few kick labels and over-trained; AI pressing, kick timing and off-ball turns can't be learned from single-step labels |
| 2026-12-06 | Keeper drill evals ran at default difficulty (our side 1.0, attackers 0.6), so keeper-vs-keeper comparisons are fair but absolute goal rates are easier than at equal stats | caveat for report | Tejas's engine notes: difficulty scales player stats by 0.3 + 0.7 × difficulty; drill_keeper_* scenarios don't set it (checked) |
| 2026-12-06 | Rename this log to DECISIONS_keeper.md | docs/DECISIONS_keeper.md | Tejas has docs/DECISIONS.md on ppo; same path would conflict on merge |
| 2026-12-06 | Final keeper: v3 unless a larger 11v11 eval says trial C is better | v3 vs trial C, ~50–100 matches, both teams at 0.95 | 9-match result 0.89 vs 0.78 is within noise (Tejas's eval); Tejas agreed ("Sort") |
| 2026-12-06 | Note in report: keeper drills used default difficulty | attackers at 72% stats (0.3 + 0.7 × 0.6) | Tejas's engine_patches.pdf; drill scenarios don't set difficulty; all keepers faced the same setting |
| 2026-12-06 | v3 stays the final keeper: trial C not better over 100 matches | v3 0.75 vs trial C 0.68 goals/match; diff −0.07 ± 0.13 (within 2 SE); save % 44% vs 44%, diff +0.001 (95% CI −0.11 to +0.12) | 100 seeds (1001–1100), 11_vs_11_stochastic, both teams 0.95, greedy; eval_keeper + keeper_paired.py, keeper_final.log; Tejas agreed ("works") |
| 2026-12-06 | Outfield: DAgger dropped; run 7's copy used only as PPO starting point, judged by play not label accuracy | frame stacking on; no previous-action input; shadow labels for kicks only | Team finding: AI's decisions not in 4-frame history or team state (runs at formation target 17%, at marked player 3%); likely inside each player's AI controller (their guess, not measured). Not a keeper decision |

## Open (waiting on a person)

- Will the team pack add the v4/v4b numbers and word through balls as "claims don't depend on the keeper"? Tejas to decide.
- Outfield: progressive drills one after another (Rolando/Rodrigo) or one mixed drill pool with shifting odds (Tejas's idea)? Team to decide at this week's meeting.
