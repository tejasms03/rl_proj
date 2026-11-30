# PPO: step-by-step plan (M1 writes it; Claude explains and reviews)

How to read this:
- Every numbered line is one thing to do.
- **You should see** = what appears if it worked. If you see something else, stop there.
- **(not yet checked)** = I couldn't test it in advance; it's a target, not a fact.
- Commands go in Terminal. Your code goes in the folder `rl/` inside the project.
- Every `python` below means `~/miniconda3/envs/grf/bin/python` (the game's Python).

Two facts checked on this Mac (2026-11-24) that the steps rely on:
- The game's Python has old `gym` (0.25.2) and new `numpy` (2.2.6). `gym.make("CartPole-v1")` **crashes** unless you add `disable_env_checker=True`. With it, CartPole and Pendulum work. `step()` returns 4 values: `obs, reward, done, info`.
- The game's simple view (`representation="simple115v2"`) gives 115 numbers per player and works with action sets `v3` (22 buttons) and `v4` (29 buttons).

---

## Phase 0: set up (blocker: nothing else works without it)

1. Open Terminal and go to the project:
   ```bash
   cd ~/projects/rl_project
   ```
2. Make your code folder:
   ```bash
   mkdir -p rl
   ```
   - You should see nothing printed.
3. Install PyTorch into the game's Python:
   ```bash
   ~/miniconda3/envs/grf/bin/pip install torch
   ```
   - You should see a last line starting `Successfully installed` and naming `torch`.
   - Then fix a clash between PyTorch's own OpenMP library and the one the game uses (without this, `import torch` crashes with `OMP: Error #15`):
     ```bash
     ./fix_torch_openmp.sh
     ```
   - You should see `check: torch ... imports fine`. Rerun it after any `pip install torch`.
4. Check PyTorch loads:
   ```bash
   ~/miniconda3/envs/grf/bin/python -c "import torch; print('torch', torch.__version__)"
   ```
   - You should see `torch` and a version number.
5. Check CartPole runs:
   ```bash
   ~/miniconda3/envs/grf/bin/python -c "import gym; e=gym.make('CartPole-v1', disable_env_checker=True); e.reset(seed=0); print(len(e.step(0)), 'values per step')" 2>/dev/null
   ```
   - You should see `4 values per step`.

**Pass for phase 0:** steps 4 and 5 print what they should.

---

## Phase 1: the core loop on CartPole (blocker for everything after)

CartPole: keep a pole balanced on a cart by pushing left or right. 4 numbers in, 2 choices out, +1 reward per step, at most 500 steps.

6. Read OpenAI Spinning Up's PPO page: https://spinningup.openai.com/en/latest/algorithms/ppo.html
   - Done when you can write, in your own words, 1 line each on: what the "advantage" is, what the critic is for, what the clip does. Put those 3 lines at the top of your file.
7. Create the file `rl/ppo_cartpole.py`.
8. Write the brain: 4 numbers in; 2 outputs for the choice (left/right) and 1 output for the critic's guess.
   - Check: feed it 4 random numbers and print the output sizes.
   - You should see `2` and `1`.
9. Write the play loop: play a fixed number of steps (2048 is the usual starting value), store what the brain saw, what it chose, the probability of that choice, the reward, `done`, and the critic's guess.
   - Check: print the average episode length with the untrained brain.
   - You should see about **22** (a random player averages 22.2 steps; measured over 1,000 games).
10. Write the "better than expected" calculation (GAE), with gamma 0.99 and lambda 0.95.
    - Check with this hand example: rewards `[1, 1, 1]`, critic guesses `[0.5, 0.5, 0.5]`, the game ends after the 3rd step.
    - You should see advantages `[2.3731, 1.4653, 0.5]` and returns `[2.8731, 1.9653, 1.0]` (computed).
11. Write the update: a few passes over the stored steps in small batches, the clipped policy loss (clip 0.2 is the usual start), the critic's loss, a small entropy bonus.
    - Check: print each update's losses and the "clip fraction" (share of steps where the clip kicked in).
    - You should see finite numbers (no `nan`), and a clip fraction between 0 and about 0.3.
12. Train, printing the average episode length after every update.
    - **Pass:** it reaches **500** and stays there. (not yet checked: how many steps that takes)
13. Compare your file with CleanRL's single-file PPO: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py
    - Done when you have listed every difference and know whether each one matters.
14. Send me the file for review.

---

## Phase 2: a slider output (Pendulum)

Pendulum: swing a pendulum up and hold it there. 3 numbers in, 1 slider out (−2 to 2), always 200 steps.

15. Copy your file to `rl/ppo_pendulum.py`.
16. Change the choice output to a **Beta distribution**: the brain gives two positive numbers; the sample is between 0 and 1; stretch it to −2…2.
    - Check: draw 10,000 samples.
    - You should see every sample inside −2…2 and no `nan` in the log-probabilities. (Tip: keep samples a hair away from exactly 0 and 1.)
17. Train.
    - **Pass:** the average score climbs from about −1,200 toward −200 (the level people usually call solved). (not yet checked)

---

## Phase 3: several choices at once (the toy task)

The football player makes 4 pick-one choices and 1 slider in the same step. This toy task tests exactly that.

18. Write the task `rl/toy_mixed.py`. One step per game:
    - It shows the brain 5 numbers: which of buttons 1–3 is "right" (3 on/off numbers, only buttons 1 and 2 are ever right) + a target power `t` between 0 and 1 + a 0.
    - The brain picks a button (0 = do nothing, 1, 2, 3) and a power `p`.
    - Reward: right button → `1 − |p − t|`; button 0 → `0.1`; wrong button → `0`.
    - Check: a random player.
    - You should see an average reward of about **0.19** (computed: 0.25 × 2/3 + 0.25 × 0.1).
19. Write `rl/heads.py`: the "choice maker" that turns the brain's outputs into a button plus a power. Its log-probability = button part + power part, **but the power part only counts when the button isn't 0** (no kick means the power didn't matter).
    - Check: with button 0, changing the power must not change the log-probability.
20. Train on the toy task.
    - **Pass:** average reward above **0.9** (the best possible is 1.0). (not yet checked)

---

## Phase 4: blocked choices (masks)

21. Add a "blocked" input to the choice maker: a blocked button's score is set to a very large negative number (use −1e9, not minus infinity, which gives `nan`).
    - Check: block button 3 and draw 10,000 samples.
    - You should see button 3 picked **0** times.
22. Train the toy task with button 3 always blocked.
    - **Pass:** button 3 is never pressed during training and the average reward is still above 0.9. (not yet checked)

---

## Phase 5: many games at once

23. Run several copies of the game, **each in its own process** (the engine allows one game per process; a second game in the same process silently keeps the first one's settings).
24. Measure steps per second for 1, 2, 4 and 8 copies of `academy_empty_goal_close`.
    - You should see the number grow with the copies. (For reference, measured 2026-11-23: one full 11v11 game with all 11 players handed to the game's AI ran at 204 steps per second.)
    - Write the numbers down: they go into the cloud plan.

---

## Phase 6: football, one player

25. Create `rl/ppo_football.py` using
    ```python
    gfootball.env.create_environment("academy_empty_goal_close", representation="simple115v2", other_config_options={"action_set": "v3"})
    ```
    - You should see observations of size **115** and **22** choices (checked).
26. Train.
    - **Pass:** the share of games ending in a goal goes up and ends near all of them. (not yet checked)

---

## Phase 7: many players, one brain

27. Switch to `academy_3_vs_1_with_keeper` with `number_of_left_players_agent_controls=3`.
    - You should see observations shaped 3 × 115 (one row per player). (not yet checked)
28. One brain for all 3 players; each player's experience is its own sample; the critic gets all 3 rows joined together.
29. Train.
    - **Pass:** the goal rate rises clearly above the untrained brain's. Measure the untrained rate first. (not yet checked)

---

## Phase 8: uneven time gaps (for the manager)

30. Make a CartPole variant where each choice is held for a random 1–5 steps; the reward for one decision is the sum over those steps; store the gap `dt`.
31. Change GAE to use gamma^dt and lambda^dt per decision.
    - Check with the hand example from step 10 but gaps `[1, 3, 1]`.
    - You should see advantages `[2.3127, 1.4011, 0.5]` (computed).
32. Train.
    - **Pass:** still reaches 500. (not yet checked)

---

## After the list

**What each phase produces**
- 0: a working setup.
- 1: your core PPO (`rl/ppo_cartpole.py`), reviewed.
- 2: a slider output.
- 3: the choice maker (`rl/heads.py`), the part every football brain uses.
- 4: masks.
- 5: steps-per-second numbers for the cloud plan.
- 6–7: PPO working on our game, then with one brain for many players.
- 8: the time-gap version the manager needs.

**Where it stops early**
- If step 12 doesn't reach 500, stop and fix before anything else; every later phase builds on it.
- Phase 2 can be skipped if phase 3 passes, because the toy task also trains a slider. It's kept because Pendulum is the easier place to learn sliders.
- Phase 8 only matters for the manager. It can wait until the players are training.

**What could eat the time** (all seen in this project already)
- gym crashing without `disable_env_checker=True`.
- One game per process (phase 5): a second game in the same process silently keeps the first one's settings.
- `nan` from minus infinity in masks, or from Beta samples at exactly 0 or 1.
- Kicks take a few steps to happen: handing a player to the game's AI during that time cancels the kick (matters from phase 6 on).

**Deliberately not in it**
- The full 960-number football view and the manager's instructions: those come from O2's translator, not from PPO.
- Rewards beyond the game's own score: they belong to O2 and G.
- Tuning for speed (GPU, bigger batches): only once phase 5 has measured where time goes.
