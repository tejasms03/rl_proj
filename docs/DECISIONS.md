# Decisions

One row per design choice, threshold, pass mark or experiment outcome, dated. Record what was
tried and dropped as well as what was kept: this file feeds the report's methodology and
results. Numbers are measured (the run folder or test is named); anything else says so.
Open questions waiting on a person are at the bottom.

| Date | Decision | Value | Evidence |
|---|---|---|---|
| 2026-11-29 | Reference PPO lives in `ppo/`; `rl/` is reserved for M1's own version | | team split of work |
| 2026-11-29 | PPO core: masked multi-head categorical actions + Beta kick power; GAE with uneven gaps (γ^Δt) | | unit checks exact; CartPole 482.7; ToyKick 0.972; ToyUneven 100% (0% with gaps hidden) |
| 2026-11-30 | Dropped: goal-only reward for the 3-attacker drill | 0.0 → 0.1 goals / 1,000 steps | 300k steps, magnet off |
| 2026-11-30 | Dropped: "ball toward goal" checkpoint reward as the fix | 0.0 → 0.0 | team ran at goal, tackled within 1.5 s, never shot |
| 2026-11-30 | New engine switch `ball_magnet`: magnet only for the ball's owner / intended receiver | on for drills and the manager | goals per 100 (AI on ball): 0 magnet off, 8 magnet on; the other six engine changes, off one at a time, changed nothing |
| 2026-11-30 | 3 attackers, one shared network, after the magnet fix | goal share 4% → 90% | 2M budget, 8 games; caveat: seeds not varied then (rerun pending) |
| 2026-12-01 | Fresh engine seed on every reset; team-processing order follows the seed | | engine replayed the identical game on every reset |
| 2026-12-02 | Check whether tactics change results (H1) with a rule-based team **before** building the manager env | | no training needed; if tactics don't matter a manager has nothing to learn |
| 2026-12-02 | Rule-based team: off the ball run to the duty check's target; game's AI plays the ball | sprint > 4 m, settle < 0.8 m, press from 6 m | `manager/scripted_team.py` |
| 2026-12-02 | Round 2: nearest zonal defender engages a carrier | within 8 m | round 1: three tactics had 5-11% possession; game's AI stood on the ball ~210 s in front of a passive zone |
| 2026-12-02 | Round 3: engage from 12 m in our half / 20 m in our third; a coverer goal-side; support to open spots | cover 6 m | most goals against came vs a set defence; our nearest player 3.5-4.8 m off their carrier vs 2.6 m (AI team); 4-5 open team-mates vs 6.2 |
| 2026-12-02 | Round 4: support never > 3 m behind the carrier in our half; striker on the last line | | ball losses in our half had risen to 13-18 per match (AI team 9) |
| 2026-12-02 | Pass mark for H1, set before the runs | ≥ 1 tactic pair differs in goal difference by > 2 SE | `manager/PLAN.md` |
| 2026-12-02 | H1 result: tactics change shape, not results | 0 of 15 pairs > 2 SE (FAIL); all within −0.19 to +0.19; AI team +1.03 ± 0.22 | `runs/tactic_check_v4_32`, 32 seeds × 7 teams |
| 2026-12-02 | Score-state split: treat the single hit as chance until confirmed | ahead: low block − possession +1.15 ± 0.57; 1 of 45 pairs | `runs/tactic_states`, seeds 1-32, no multiple-comparison correction |
| 2026-12-02 | Confirmation test pre-registered: one test only, fresh seeds | ahead: low block − possession > 2 SE, seeds 33-96, 64 matches each | `runs/tactic_states_confirm/PREREGISTERED.md` (running) |
| 2026-12-02 | Confirmation result: pre-registered test **FAIL** | ahead: low block − possession +1.00 ± 0.58 = 1.73 SE (mark 2 SE) | `runs/tactic_states_confirm`, seeds 33-96, 64 matches each |
| 2026-12-02 | Not counted as evidence: seeds 1-96 pooled (ahead +2.67 SE) | | pooling reuses the seeds the hypothesis came from |
| 2026-12-02 | New hint, not pre-registered: possession better than low block when behind | −0.82 ± 0.36 = 2.30 SE on fresh seeds; same direction in seeds 1-32 | `runs/tactic_states_confirm` |
| 2026-12-02 | PPO core needs no change for the manager's 6-way head | `head_sizes={"tactic": 6}` | read the code; ToyUneven sanity still 100% |
| 2026-12-02 | Keeper of record is v3; the manager group's keeper runs are Trials A-F (exploratory, not versions) | | agreed with the keeper group; earlier "v5-v9" labels withdrawn |
| 2026-12-02 | Trial C weights stay local, not uploaded | | keeper group's call |
| 2026-12-02 | A parry reward is learnable only through positioning; keep it ≤ the catch reward | ≤ +0.5 | engine picks dive/catch/parry itself (`keeper_auto_save`) |
| 2026-12-02 | Report pack grouped by subteam, no individual credit | | `report_memory/` |
| 2026-12-02 | El Clasico look by default on every entry point; `clasico_defaults: False` turns it off; explicit options win | FCB vs RMA, home kits, squads on 11-player sides | same seed, 300 steps, on vs off: identical positions; attribute/determinism/equivalence tests pass. On `ppo` only |
| 2026-12-02 | Manager env sets the tactic through a sampler object on `OutfieldEnv`, not by passing the instruction block | | same encoded block either way; preset targets recomputed at each switch |
| 2026-12-02 | Manager env built (plan steps 7-14): decide every 100 steps, or at a restart ≥ 20 steps after the last decision; obs 20 numbers | 39.8 s per match, 31 decisions, dt 69-100 (1 process) | `tests/test_manager_env.py` 5/5 pass; `py -m manager.env --bench` |
| 2026-12-02 | Took path (b): one more pre-registered test on the manager's real question, whole matches | rule (low block while ahead, else possession) vs fixed possession, paired by seed, PASS if > 2 SE; seeds 97-224 | `runs/rule_check/PREREGISTERED.md` |
| 2026-12-02 | Rule check result: **FAIL**, and the rule is worse, not better | rule − possession −0.117 ± 0.066 goals per match = −1.77 SE; results differ on 26 of 128 seeds | `runs/rule_check/summary.md` |
| 2026-12-02 | Per the pre-registration: do not train manager v1 on the current presets; go to Phase B (other opponent levels) | | `runs/rule_check/PREREGISTERED.md` |
| 2026-12-02 | Fix: the first decision of a match no longer pays the switch cost | | smoke test: a 0-0 match returned −0.05 |
| 2026-12-02 | Manager v1 training settings (starting values, not tuned) | γ = 0.999 per env step (0.905 per decision), 32 decisions per game per update, lr 3e-4 annealed, entropy 0.01, net 64×64 | `manager/train.py`; evaluation vs possession / rule / random paired by seed: `manager/eval.py` |

## Open (waiting on a person)

- Merge the El Clasico default to `master` (Rodrigo runs `master`; needs `./build.sh` after pulling).
- "Hold zone" duty check counts standing 5 m from a carrier who never moves as success; should a zonal duty include engaging? (duty owner)
- Two preset pairs play almost identically (possession / wing play, counter / false nine): make them genuinely different? (duty owner)
