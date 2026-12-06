# 10: Status, open problems, next steps (for discussion and Conclusion)

## Status at 2026-12-02

| Piece | Status |
|---|---|
| Patched game engine + tests | Done, frozen physics; new switches this week (keeper auto-save, skill stats, ball magnet) |
| Duty lab (feasibility of 21 duties) | Done: 18/21 work when scripted |
| Environment wrapper, duty checks | Done (v1); instruction layout provisional |
| Shared PPO core | Done and verified (CartPole, toy tasks, empty goal, 3 attackers 4% → 90%) |
| MAPPO outfield trainer | Done and unit-tested; no real learning runs yet |
| Keeper network | Keeper group: v1 → v3 (v3 matches the game's keeper on shots; concedes more from through balls and crosses). Manager-group trials from v3 explored the full-match gap (exploratory, see 05) |
| Outfield network trained | Not started |
| Manager environment / training | Not started on purpose: go/no-go check first (tactics change shape, not results, so far) |
| Rule-based team | Built and measured (4 rounds); about level with the game's AI, AI team still +1.0 per match better. Varied opponents not started |
| Cloud compute | Not set up yet; all work so far on laptops |

## Open problems

1. **Keeper drill-to-match gap (seen in trial experiments, for the keeper group to confirm):** 0.78 vs 0.22 goals per 11v11 match against the game's keeper, despite similar drill numbers. The main known cause is that he doesn't come out to claim crosses or loose balls; two reward variants and one imitation attempt failed. Options: imitation with a cross-only trigger that protects shot-stopping; hand the keeper to the game's AI only while a cross is in the air (works, but the claim is then not learned); bigger 11v11 evaluation to pin down the cause.
2. **Rerun the 3-attacker result with varied seeds** (earlier runs replayed identical games).
3. **Sparse reward for off-ball play:** goal-only reward did not teach off-ball movement; shaping (checkpoint, duty bonus) appears necessary (relevant to H3).
4. **Instruction block layout** must be frozen before outfield and manager training.
5. **Opponent variety** for the manager: the game's AI has one style; need scripted opponents with different tactic sheets and mid-match switches, which needs our team to be playable on either side (mirroring).
6. **Compute:** steps/s on the cloud machine decides how many seeds and how long 11v11 training can be.

## Next steps (in dependency order)

1. Freeze the instruction block; write duty combination rules.
2. Outfield: MAPPO learning runs on 3v3 / 4v4 (stage A rewards, then B), then 11v11 vs the easy AI.
3. Keeper: decide on the claiming approach; test the parry bonus; joint matches with the outfield network.
4. Rule-based team (duty-lab scripts off the ball + the game's AI on it): first partner for the manager, a baseline, and a varied opponent.
5. Manager environment; manager v1 on the rule-based team; compare with the six fixed tactics (M0).
6. Evaluation ladder (B0/B1/B2, M0/M1/M2), 100+ matches each, 2-3 seeds.

## Honest limitations (state in the report)

- The manager can only use duties we define; it reacts every ~10 s; it knows the opponent only through the statistics we measure.
- Opponents are the game's rule-based AI so far; results may not transfer to human or learned opponents.
- With "the game's AI plays the ball" on, goals are partly the game AI's.
- Several evaluations are small (9 full matches for keeper 11v11 numbers).

## Draft conclusion points

- The infrastructure for the full system exists and is verified: a realistic patched game, a shared environment interface, two tested PPO trainers, duty checks, and evaluation tools.
- Scripted duties show that 18 of 21 tactical instructions are achievable in the game, so the instruction vocabulary is feasible.
- First learning results: a shared network learns 3-player combination play (4% → 90% goals), and a learned keeper (v3) matches the game's keeper on shots in drills.
- Main lesson so far: **performance in isolated drills does not transfer to full matches** (keeper), and engine details (magnet, keeper save logic, seeding) can silently make tasks unlearnable; both are measured and documented.
- Remaining work: outfield training, the manager, and the comparison ladder that answers the research question.
