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

| 2026-12-02 | Reward redesign direction: goals ±1 and result ±1 are the only objective; all hints potential-based (reward = change in a value, Ng et al. 1999), so they can't be farmed or change the best strategy | | current O2 reward: duty bonus ≈ 4.5-5 per player per match at the scripted team's 75-86% duty-met rate, vs ±1 per goal; pass and long-ball terms farmable (by reading the code, not measured) |
| 2026-12-02 | The value used: P(we score next) − P(they score next), fitted from our own game's matches; first an xT grid (ball position only), then a network on the full situation, kept only if it predicts goals better than the grid on held-out matches | reward per step = change in value, not the value itself | holding the ball in a good spot must pay 0 per step |
| 2026-12-02 | Built as a separate module (`value/`) next to O2's `rewards.py`, not editing it | | O2's module, O2's call to adopt |
| 2026-12-02 | Recording for the value fit: half AI team, half rule-based team on a random preset; opponent level drawn from easy / normal / hard; fresh seeds from 5000 | 600 matches planned (≈ 1,000+ goals, estimate) | `value/record.py` (written, not run yet: machine busy); now used first for the xG table |
| 2026-12-02 | No neural-network reward before manager v3; the full-situation value network is post-v3 | | your call |
| 2026-12-02 | Shot counts are not a usable manager reward in this game | tactics differ on shot difference (4 of 15 pairs > 2 SE) but low block has the worst shot diff (−2.31) and the best goal diff (+0.19) | `runs/tactic_check_v4_32`, 32 seeds |
| 2026-12-02 | Manager reward direction: xG difference per window from an xG lookup table fitted in our game (distance × angle), + λ × goal difference, − switch cost, + result; judged on real goals only | λ proposed 0.5 (your call) | the shot-count finding above |
| 2026-12-02 | Against the easy AI, tactics clearly change results | wing play +1.22 ± 0.22, counter +1.00 ± 0.16 vs high press +0.06 ± 0.06, low block +0.09 ± 0.07 per match; best vs 4 of 5 others > 2 SE | `runs/tactic_easy`, 32 seeds |
| 2026-12-02 | Phase B pass mark (easy vs normal): technically PASS, read with care | best is wing play (easy) and low block (normal), but at normal wing play is only 0.12 ± 0.28 behind: a fixed wing play is near-best at both, so switching by opponent isn't shown to pay yet | `manager.tactic_matrix`; hard level still running |
| 2026-12-02 | Hard AI: all tactics lose, no tactic clearly best | high press −0.72 ± 0.17 best; gaps to the others 0.22-0.44, none > 2 SE; the AI team 0.00 ± 0.24 | `runs/tactic_hard`, 32 seeds |
| 2026-12-02 | Phase B verdict: pass mark technically PASS (best differs: wing play / low block / high press), but a fixed wing play is within 0.13 (normal) and 0.22 (hard) of the best, both n.s.: switching by opponent is not shown to pay | wing play − high press: +1.16 ± 0.23 (easy) vs −0.22 ± 0.29 (hard), interaction 3.7 SE: the ranking does change, the gain from switching doesn't reach 2 SE | `manager.tactic_matrix` over the three runs |
| 2026-12-02 | Manager's job redefined: read the opponent's style from play and pick the counter for that style and the score; opponents = our rule-based team on the other side, switching preset mid-match at random times | | your call (option 1); a fixed-style opponent always has one best tactic (`runs/tactic_*`) |
| 2026-12-02 | The manager gets scouting statistics only, never the opponent's style label; readability check before training | proposed: a simple classifier names the style ≥ 80% of the time from 30 s of play (chance 17%) | if the statistics can't tell styles apart, the manager can't |
| 2026-12-02 | Two-team env uses GRF's own right-side support (observation and actions mirrored for right agents) | | `football_env._convert_observations` / `flip_single_action` |
| 2026-12-02 | Engine fix: mirroring a right-side command kept only (button, power) and dropped the analog direction, so code-controlled right players stood still | flip the button and negate dx, dy (and the switch flick) | two-team smoke: 4 matches 0-0, 0 shots, 100% left possession; after the fix both teams move and the ball changes hands. Left-only runs were never affected. Installed engine not rebuilt yet: two-team runs use `PYTHONPATH=upstream:.` |
| 2026-12-02 | Order changed: style table before the xG recording | recording paused at 189 / 600, resumes after (skips saved matches) | the style table decides whether the manager has a job |
| 2026-12-02 | Two-team matches: both sides' AI strength equal (0.6) | GRF default: left 1.0, right 0.6 | first style run: left side +0.65 ± 0.19 with the same preset both sides; 143 matches discarded (`runs/style_matrix_biased`) |
| 2026-12-02 | Note for all earlier one-sided runs: our team's keeper and on-ball player were the game's AI at strength 1.0 (the opponent's AI at 0.6 / scenario level) | not a bug for those comparisons (same for every tactic), but it flatters our team | `main.hpp` defaults |
| 2026-12-03 | Style table mirror check passes at 108 matches (equal AI strength) | same preset both sides −0.06 ± 0.26; GD(a,b) + GD(b,a) +0.00 ± 0.26; left GD −0.01, left possession 49% | `runs/style_matrix` (partial) |
| 2026-12-03 | Style table result: pre-registered PASS (7 of 30 best-counter pairs > 2 SE; best counter differs by style); mirror check passes (−0.01 ± 0.12; +0.02 ± 0.11) | e.g. vs wing play: low block +0.81, wing play −0.25 (mirror); vs possession: low block −0.56 | `runs/style_matrix`, 16 seeds × 36 cells |
| 2026-12-03 | Read with care: cross-validated, a per-style counter table gains only +0.05 ± 0.13 per match over the best fixed tactic; only 'low block vs attacking styles, not vs possession styles' repeats in both halves of the seeds | best fixed: high press / low block +0.14 averaged over styles | split-half check on `runs/style_matrix` |
| 2026-12-03 | Confirmation pre-registered on that one pattern, fresh seeds 17-48 | low block vs counter / wing play, high press vs possession / low block; gain over the better fixed of the two > 2 SE | `runs/style_confirm/PREREGISTERED.md` (queued after the xG recording) |
| 2026-12-03 | Style confirmation: pre-registered FAIL. Switching tactic by opponent style does not beat the best fixed tactic for this team | rule − high press (best fixed) +0.08 ± 0.11 per match (0.7 SE); rule +0.27, high press +0.20, low block +0.06; direction matches, size too small to detect at 32 seeds | `runs/style_confirm`, seeds 17-48, 256 matches |
| 2026-12-03 | xG table fitted in our game (distance × angle bins, shrunk to the overall rate); used for the manager reward | test log loss 0.606 vs 0.627 flat rate (gain 0.021 ± 0.008 per shot, 2.8 SE); Rodrigo's angle formula 0.961 (it predicts 6% per shot, real rate 32%) | `value/xg.py`, `runs/xg/table.json`; 2,990 shots, 600 matches, train 0-499 / test 500-599; 95% of goals follow a detected shot |
| 2026-12-03 | In this game xG is close to 0.35 × shots: almost every shot is from 12-22 m, central, and goes in about 35% of the time | xG diff vs goal diff r = 0.71, shot diff r = 0.70 (100 test matches) | `runs/xg/result.json` |
| 2026-12-03 | Defender / keeper positions don't clearly improve xG; keep the simple table | keeper + defenders log loss 0.602 vs table 0.606 (within noise) | `value/xg_context_check.py` |
| 2026-12-03 | Consequence: xG doesn't explain why low block beats its shot count; that comes from conversion (low block concedes 28% of shots faced vs 34-41% for most others), not shot position. Weight real goals in the manager reward more, xG only to cut noise | λ: propose 1.0 instead of 0.5 (your call) | `runs/style_matrix` conversion by tactic |
| 2026-12-03 | Next: make the six tactics play genuinely differently, then rerun the style table; then train the manager | | your call (options 1 then 2) |
| 2026-12-03 | The rule-based team was built wrong for tactics: zones were the kick-off spots (strikers on the centre spot, everyone else in our half, drift ≤ 10 m) and the dials did nothing except the back line in two presets. Earlier tactic tables measured a team whose tactics were nearly one tactic | | code reading (`manager/scripted_team.py`, wrapper formation = kick-off positions) |
| 2026-12-03 | Fix: `ScriptedTeam(dials=True)`: role shape around a back line at the line height, +15 m with the ball; width spreads wide players; press trigger sets the closing-down distance. Off by default so old runs reproduce; shared files untouched | low block outfield mean x −12.7 m vs high press +7.6 m (one seed, smoke) | `runs/tactic_shape` (pass mark: every preset pair differs on a shape stat > 2 SE) |
| 2026-12-03 | Style table rerun with the new team, pre-registered: main test = split-half cross-validated gain of a counter table over the best fixed tactic > 2 SE | old team by the same function: +0.09 ± 0.14 | `runs/style_matrix_dials/PREREGISTERED.md` |
## Open (waiting on a person)

- Readability pass mark for scouting: ≥ 80% from 30 s of play (proposed). (you)
- Manager reward λ (weight on real goals next to xG): now 1.0 proposed (xG ≈ shots here). The r ≥ 0.5 bar is met (0.71). (you)
- Merge the El Clasico default to `master` (Rodrigo runs `master`; needs `./build.sh` after pulling).
- "Hold zone" duty check counts standing 5 m from a carrier who never moves as success; should a zonal duty include engaging? (duty owner)
- Two preset pairs play almost identically (possession / wing play, counter / false nine): make them genuinely different? (duty owner)
