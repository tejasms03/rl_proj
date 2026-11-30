# G: Bernard (goalkeeper)

*Updated 2026-11-29. Background: [`docs/CONTEXT.md`](../CONTEXT.md) · system diagram: https://claude.ai/artifact/Gq34MQRtGneocsFGfdQghv*

## Your job in plain words

You build and train **the goalkeeper's own AI brain**. It learns:
- where to stand;
- when to come off his line to sweep up balls behind the defence;
- where to pass or kick it after a save.

**The dive and the catch are done by the game itself** (the `keeper_auto_save` switch, built after your test showed a controlled keeper can't save). So the brain's main job is to be in the right place when the shot comes. The keeper takes instructions from the manager like every other player (e.g. "sweep behind a high line") and plays alongside the outfield brain in full 11v11 matches.

## Start here

1. Pull and rebuild, so you have `v4` and the keeper switch:
   ```bash
   git pull && ./build.sh
   ```
2. Config for everything keeper: `"action_set": "v4", "keeper_auto_save": True, "use_magnet": False`.
3. Rerun your shot test with that config. You should see 0/20 conceded for a still keeper (was 20/20).
4. Tell M1 which keeper jobs need a slot in the instruction block (e.g. stay on line, sweep, come for crosses, set-piece positions). It gets frozen at the meeting.

## Your tasks, in order

### A. First

1. ~~What can a controlled keeper do?~~ **Done (2026-11-23):** he couldn't dive, and keeper rush did nothing for him. Fixed with `keeper_auto_save`.
2. **How much does positioning still matter with the switch on?** Same shots, keeper well placed vs off his line: compare save rates. This tells us how much the brain can add.
3. **What the keeper sees:** check ball height and speed are there (they matter for shots and crosses). Agree any keeper-only inputs with O2.
4. **Keeper's part of the instruction block** with M1.

### B. Next: script the keeper jobs in the duty lab

The lab is `grf_tools/duty_lab/`. Sweep is done (scripted keeper 11.5 m off his line vs 4.3 m for the game's AI; in position 69% vs 19%). That lab script also pressed keeper rush, which does nothing for our keeper, so the result came from movement alone. Add:

5. **Shot positioning:** stand on the line between the ball and the centre of the goal, a few metres off the line. Check: within 1 m of that spot when they shoot.
6. **Coming for crosses:** claim a cross into the six-yard box when he gets there first. Scored on crosses claimed vs the game's keeper.
7. **Distribution:** after a save or goal kick, pass short to a free defender or long to a forward. Scored on passes reaching a teammate.
8. **Set-piece positions:** where to stand for corners and free kicks.
9. Run each before/after on 12 seeds like the other jobs.

### C. Next: drills

The game has no keeper drills, so turn the existing ones around (the game's AI attacks, our keeper defends):

10. `academy_run_to_score_with_keeper`, `academy_pass_and_shoot_with_keeper`, `academy_run_pass_and_shoot_with_keeper`, `academy_3_vs_1_with_keeper`, `academy_counterattack_easy/hard`, `academy_corner`.
11. `drill_shot`, `drill_pressure`, `drill_box` with the game's AI shooting, plus your `drill_keeper_*` drills. Register them like the lab scenes (`grf_tools/duty_lab/scenes.py`), not in the game's own folder, so nobody has to rebuild to use them.
12. `high_line` lab scene for sweeping; full 11v11 (`11_vs_11_easy` → `hard`).
13. Mix everything into one random pool so nothing is forgotten.

### D. Next: reward

14. Main parts:
    - goals conceded (minus);
    - saves: since the game makes the dive, this rewards being in the right place;
    - crosses claimed;
    - sweeper clearances;
    - passes that reach a teammate.
15. A small bonus while the keeper is doing his job, faded to zero over training.
16. Log every part separately.

### E. During training

17. **Your keeper brain** (PyTorch, 5 choice outputs + critic) has the right shape. It reads 15 numbers for now; switch to the shared 960 once O2's translator exists. Mask off keeper rush and the shot buttons.
18. Optional warm start: copy the scripted keeper.
19. Train with the PPO core: ready on branch `ppo`. `PYTHONPATH=. python -m ppo.examples.train_keeper --steps 2000000 --envs 8 --run-dir runs/keeper_v1` uses your KeeperNet and `keeper_reward` unchanged and logs your numbers; see `ppo/README.md`, "Training the keeper". For now the outfield presses random buttons, until O2's wrapper can hand outfield players to the game's AI. Later: together with the outfield brain (with O1).
20. Random keeper type every match (there are two).
21. Save points in the agreed format. Never debug on cloud time.

### F. At the end: testing

22. Against the game's own keeper, same scenes and seeds:
    - goals conceded per shot faced;
    - save rate;
    - crosses claimed;
    - passes completed;
    - sweeps.
23. Share of time the keeper's job check is true.
24. A few matches against a person with a controller.

## What you need and what you give

| Who | What | When |
|---|---|---|
| M1 → you | PPO core (written: branch `ppo`), cloud machines, instruction block | First |
| O2 → you | Translator | First |
| O1 ↔ you | Joint training; one save-file format | During training |
| **You → M2** | A trained keeper for the scripted team and manager training | After training |

## Decided things that affect you

- **No handoff to the game's AI for saves:** the engine switch does it, so `shot_incoming` and the handoff aren't needed.
- **Keeper rush is an outfield button:** it tells the game's AI keeper to come out. Mask it off for our keeper.
- **Action set `v4`**, **magnet off** (the switch gives the keeper the magnet only during a shot), **one step = 0.1 s**.
- **11v11 only** for reported results; drills are fine for training.
- **Kick wind-up:** a kick takes about 0.3 s. Handing the keeper to the game's AI in that time cancels it (goal kicks, distribution).

## Read first

- `docs/CONTEXT.md` §6-7
- `PLAN.md`, "v1.2 additions"
- `docs/training_plan.md` §2
