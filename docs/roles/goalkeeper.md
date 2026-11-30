# Role: Goalkeeper network (1 person)

*Owner: Bernard · Updated 2026-11-24 with the latest decisions. Background for everything here: [`docs/CONTEXT.md`](../CONTEXT.md).*

---

## Your job in one paragraph

You build and train **the goalkeeper's own network**: a separate, smaller AI that plays in goal for our team. It learns where to stand, when to come off its line (sweeping) and how to restart play (distribution). The dive and the catch are done by the game itself (the `keeper_auto_save` switch), so the network's job is to be in the right place when the shot comes. It takes instructions from the manager like every other player (for example "sweep behind a high line") and plays alongside the outfield network in full 11v11 matches.

---

## Where you fit in the final system

```
Manager AI  ──instructions──►  Outfield network (10 players)  ─┐
   (every ~10 s)          └──►  Goalkeeper network (YOU)     ─┴─►  the game (11v11)  ──rewards──► back to all
```

- The **manager** sends every player, keeper included, an instruction block: its duties (for the keeper: e.g. *sweep*, *hold position*), the team's line height, and so on.
- The **outfield network** controls the 10 outfield players. **Your network** controls the keeper. Both read the same kind of observation and send the same kind of action, so they slot into one team.
- **Training order:** first you train the keeper with the game's own AI playing the outfield; then the keeper and the outfield network play full matches together; then the manager is trained on top of both (players frozen).

---

## Decisions already made that affect you

| Decision | What it means for the keeper |
|---|---|
| **11v11 only** for everything submitted (2026-11-17) | Final keeper results come from full matches. Small drills are fine for training. |
| **Separate keeper network** (2026-11-20 split) | You own it end to end. It does not share weights with the outfield network, so it needs its own training data. |
| **Same observation and action format as the outfield** | You use the outfield group's env wrapper (O2) rather than building your own. Agree any keeper-only additions with them. |
| **Action set `v4`** (2026-11-23) | `v3` + `builtin_ai`, `keeper_rush`, `pressure`, `team_pressure` and their releases. *Keeper rush* is masked off for our keeper: it only tells the game's AI keeper to come out. |
| **Our keeper saves by himself** (2026-11-23) | Your test showed a controlled keeper concedes every shot (the game's save logic is AI-only). The new engine switch **`keeper_auto_save`** fixes it: while a shot is bound for goal the game dives for him; the rest of the time your network moves him. Measured 0/20 conceded with it, 20/20 without. No handoff or shot detector needed. |
| **Magnet off** (2026-11-23) | `use_magnet: false` for all our players; `keeper_auto_save` gives the keeper the magnet only during a shot. |
| **Archetypes are randomised** | The squad has **two keeper archetypes**. Train on both, every match drawn at random, so the network handles either. |
| **Sweeping (D8) works when scripted** (duty lab) | Scripted keeper stands 11.5 m off his line behind a high line (vs 4.3 m for the game's AI) and is in position 69% of the time (vs 19%). Use it as a check and as a teacher. |
| **Shortcuts** (2026-11-18): AI plays the ball early on; clone the lab scripts first | Early on, distribution can be left to the game's AI while the keeper learns positioning and sweeping. Cloning a scripted keeper is a possible warm start. |
| **Kick wind-up trap** (lab finding) | A kick takes about 0.3 s (about 3 steps of 0.1 s). Handing the keeper to the game's AI during that time cancels the kick. Matters for goal kicks and distribution. |
| **KeeperNet prototype** (G, 2026-11-23) | PyTorch, 5 choice outputs + critic: the right shape. It reads 15 numbers for now; switch to the shared 960 (869 + 91) once O2's env wrapper exists. |
| **Possession memory** (lab finding) | The game briefly reports nobody on the ball between a dribbler's touches. Use the shared possession memory in your checks and rewards. |
| **Mirrored side** (lab finding) | When our team plays on the right, controls are mirrored. The shared wrapper handles it; don't bypass it. |
| **Rendering changes the game** | Compare rendered runs only with rendered runs. Use `--no-video` for numbers. |

---

## Your tasks, in order

### A. Find out what the keeper can do (first)

1. ~~Check what a controlled keeper can do.~~ **Done (Bernard, 2026-11-23):** he can't dive on his own, and *keeper rush* does nothing for him. Fixed with `keeper_auto_save` (see the decisions above). Next: check how much the network's positioning still matters with the switch on (save rate vs where he stands).
2. Check what the keeper sees in the observation (ball height and speed matter for shots and crosses) and agree any keeper-only features with O2.
3. Agree the keeper's part of the instruction block with M1 (manager): which duties a keeper can be given (*hold position*, *sweep* with a line height, set-piece positions) and the line-height dial.

### B. Script the keeper duties in the duty lab (next)

The lab is `grf_tools/duty_lab/` (see CONTEXT §6). Sweep is done. Add:

4. **Shot positioning:** stand on the line between the ball and the centre of the goal, a few metres off the line. Check: within 1 m of that spot when they shoot.
5. **Coming for crosses:** claim a cross into the six-yard box when he gets there first. Scored on crosses claimed vs the game's keeper.
6. **Distribution:** after a save or a goal kick, pass short to a free defender or long to a forward. Scored on passes reaching a teammate.
7. **Set-piece positions:** where to stand for corners and free kicks.
8. Run each before/after on 12 seeds like the other duties and record the results in `out/duty_lab/summary.md`.

### C. Training environments (next)

The game has **no keeper drills**, so build them from what exists, with our keeper on the **defending** side:

9. Academy drills played the other way round: `academy_run_to_score_with_keeper`, `academy_pass_and_shoot_with_keeper`, `academy_run_pass_and_shoot_with_keeper`, `academy_3_vs_1_with_keeper`, `academy_counterattack_easy/hard`, `academy_corner`: the game's AI attacks, our keeper defends.
10. Shooting drills turned around: `drill_shot`, `drill_pressure`, `drill_box` with the game's AI shooting at our keeper.
11. `high_line` lab scene for sweeping; full 11v11 (`11_vs_11_easy` → `hard`) for everything together.
12. Mix all of these into one random pool so nothing is forgotten.

### D. Reward (next)

13. Main terms: goals conceded (negative), saves (a shot on target that doesn't go in; the game makes the dive, so this rewards being in the right place when the shot comes), crosses claimed, sweeper clearances, distribution that reaches a teammate.
14. A small bonus while the keeper's duty check is true, faded to zero over training (same rule as the outfield).
15. Log every reward term separately.

### E. Training (during training)

16. Optional warm start: copy the scripted keeper (behaviour cloning).
17. Train with the PPO core (ready: branch `ppo`, `python -m ppo.examples.train_keeper`, see `ppo/README.md`), first with the game's AI as the outfield, then together with the outfield network (coordinate with O1).
18. Randomise the keeper archetype every episode.
19. Save checkpoints in the agreed format; never debug on cloud time.

### F. Evaluation (at the end)

20. Against the game's own keeper in the same scenes and seeds: goals conceded per shot faced, save rate, crosses claimed, distribution completed, sweep events.
21. Duty compliance: share of time the keeper's duty check is true.
22. A few matches against a human with a controller.

*Cloud machines and demo clips moved to M1 (manager) on 2026-11-23.*

---

## What you need from others, and what they need from you

| From | What | Needed |
|---|---|---|
| M1 | Cloud machines, hours log, speed measurement | First |
| M1 | PPO core | First |
| M1 | Keeper fields in the instruction block | First |
| O2 | Env wrapper (observation, actions, padding, mirroring, possession memory) | First |
| O1 | Joint training with the outfield network; checkpoint format | During training |
| **You → M2** | A trained keeper for the rule-based team and manager training | After training |

## Open questions to settle early

- With `keeper_auto_save` on, how much does the network's positioning still change the save rate? (Measure: same shots, keeper well placed vs off his line.)
- Does the keeper need any observation features the outfield doesn't?
- How much distribution should the keeper learn vs leave to the game's AI in the first version?
