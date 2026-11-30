# Your prep for tomorrow's meeting (manager side)

How to read this:
- Do the steps in order.
- **You should see** says what appears if the step worked. If you see something else, stop and send me what you saw.
- **YOUR CALL** marks a decision for you. Each one gives the options, what each means, and my pick. Write your answer in the space under it.
- Every command goes in Terminal. Copy the whole grey box, paste it, press Enter.

Already decided, nothing to do: **one game step = 0.1 s** (the game's default).

---

## Part 1: get set up

1. Press **Cmd + Space**, type `Terminal`, press **Enter**.
   - You should see a window with a blinking cursor.
2. Go to the project folder:
   ```bash
   cd ~/projects/rl_project
   ```
   - You should see nothing printed. That's fine.
3. Get the latest version from GitHub:
   ```bash
   git pull
   ```
   - You should see `Already up to date.` or a short list of changed files.

---

## Part 2: which buttons the players get (decide this first; the rest depends on it)

Background: the game has button lists called "action sets". Our frozen list is `v3`. The game's biggest list is `full`.

4. Print the `v3` list:
   ```bash
   ~/miniconda3/envs/grf/bin/python -c "from gfootball.env import football_action_set as f; print([a._name for a in f.get_action_set({'action_set':'v3'})])" 2>/dev/null
   ```
   - You should see 22 names, starting `'idle', 'left', ...` and ending `'curl_shot', 'chip', 'through_ball'`.
5. Look for `pressure` in that list.
   - You should see that it's **not there**. Nor is `team_pressure`, `keeper_rush` or `builtin_ai`.
6. Print the `full` list:
   ```bash
   ~/miniconda3/envs/grf/bin/python -c "from gfootball.env import football_action_set as f; print([a._name for a in f.get_action_set({'action_set':'full'})])" 2>/dev/null
   ```
   - You should see 36 names. They include `builtin_ai`, `keeper_rush`, `pressure` and `team_pressure`. They also include `switch` and 9 extra `release_...` buttons.
7. Why this matters to the manager:
   - Press, double team and shadow press all need the `pressure` button.
   - The shortcut "the game's AI plays the ball early on" needs the `builtin_ai` button.
   - Neither is in `v3`.
8. **YOUR CALL: which button list do we train with?**
   - **Option A, add buttons to `v3`:** add `pressure`, `team_pressure`, `keeper_rush` and `builtin_ai` to `v3`. Players get only the buttons we want. It needs a small code change and a retest (I can do that).
   - **Option B, use `full`:** no code change. Players also get `switch` and the extra `release_...` buttons, which are useless to them and have to be blocked (masked) in our code.
   - **My pick:** A. It's cleaner and the change is small.
   - Your answer: **A** (add the buttons to `v3`)

---

## Part 3: can our keeper save? (Bernard's finding)

9. Download Bernard's branch into a separate folder:
   ```bash
   git fetch && git worktree add ~/projects/gk_check origin/goalkeeper
   ```
   - You should see `HEAD is now at 9bd1a6e GK: keeper_rush test ...`.
10. Make his drills loadable (they aren't in the installed game yet). Paste this whole box:
    ```bash
    mkdir -p ~/projects/gk_check_hook && cat > ~/projects/gk_check_hook/sitecustomize.py <<'EOF'
    import importlib.util, os, sys
    d = os.path.expanduser("~/projects/gk_check/upstream/gfootball/scenarios")
    for n in ("drill_keeper_save", "drill_keeper_shot", "drill_keeper_pass"):
        spec = importlib.util.spec_from_file_location("gfootball.scenarios." + n, os.path.join(d, n + ".py"))
        m = importlib.util.module_from_spec(spec)
        m.__package__ = "gfootball.scenarios"
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
    EOF
    ```
    - You should see nothing printed.
11. Run his shot test (5 shots for each of 4 keepers). It takes about a minute (estimate):
    ```bash
    cd ~/projects/gk_check && PYTHONPATH=~/projects/gk_check_hook:~/projects/gk_check ~/miniconda3/envs/grf/bin/python -m grf_tools.keeper_shot_test --episodes 5 2>&1 | grep -v -i -E "gym|deprecation|warn"; cd ~/projects/rl_project
    ```
    - You should see:
      ```
      ai_keeper      0 / 5
      handoff        0 / 5
      agent_idle     5 / 5
      agent_track    5 / 5
      ```
    - What it means: when the game's AI runs the keeper, nothing goes in. When our agent runs him, everything goes in, even when he follows the ball. The game only lets its own AI dive.
12. (Optional) Watch it with your own eyes. Keep the screen awake while it runs:
    ```bash
    cd ~/projects/gk_check && PYTHONPATH=~/projects/gk_check_hook:~/projects/gk_check ~/miniconda3/envs/grf/bin/python -m grf_tools.keeper_shot_test --episodes 3 --watch --modes ai_keeper agent_idle; cd ~/projects/rl_project
    ```
    - You should see a game window: first the AI keeper saving, then our keeper standing still while the ball goes in.
13. Delete the separate folder when you're done:
    ```bash
    git worktree remove --force ~/projects/gk_check && rm -rf ~/projects/gk_check_hook
    ```
    - You should see nothing printed.
14. **YOUR CALL: how does our keeper save?**
    - **Option A, handoff:** when a shot is coming, the game's AI takes over the keeper for the save, then gives him back. It works today (0 / 5 above). The downside: during the handoff the AI also decides where he stands, so our network doesn't get credit for that part.
    - **Option B, engine change:** change the game so our own keeper dives automatically, the way FIFA keepers do. Our network does the positioning and the game does the dive. It's cleaner, but it changes the engine, which means a rebuild and rerunning the engine tests.
    - **My pick:** A now, B later if there's time.
    - Your answer: **B** (engine change: our keeper dives by himself)

---

## Part 4: the keeper rush button

15. See where the game reads this button:
    ```bash
    sed -n 162,163p upstream/third_party/gfootball_engine/src/onthepitch/player/controller/strategies/offtheball/goalie_default.cpp
    ```
    - You should see a line starting `bool applyRushOut = ...`.
    - What it means: that file is the game AI's keeper brain. The button only tells the **AI** keeper to come out. An outfield player presses it, the way you would with a controller.
16. Nothing to decide here. It follows from Part 3: `keeper_rush` goes on the **outfield** players' buttons and is blocked for our keeper. Tell the meeting.

---

## Part 5: which game settings ("switches") are on in training

17. Read what the magnet setting does:
    ```bash
    sed -n 159p PLAN.md
    ```
    - You should see a line about `use_magnet` being "default on" and steering the player "toward the ball".
18. **YOUR CALL: magnet on or off for our players?**
    - **On:** the game quietly pulls our players toward the ball. Learning may be easier, but the players don't fully control their own movement.
    - **Off:** players go exactly where the network says.
    - Nobody has tested which trains better.
    - **My pick:** off, because duties like "hold the line" need exact movement.
    - Your answer: **off**
19. Nothing to decide here. These are for human play only (checked in the code history: they were added in the commit titled "Human-play assists"), so they stay **off** in training:
    - `defend_auto_switch`
    - `switch_to_ball`
    - `jockey`
    - `auto_receive`
    - `air_ball_switch`
    - `landing_marker`
    - `selection_ring`
    - `pass_reach_assist`
    - `shot_power_floor`
    - `kick_windup_speed` (stays at 1, which is the normal game; the controller uses 2)
    - `injury_time`
    - team names and kits
20. Nothing to decide here. These stay **on**, as agreed in October:
    - `realistic_player_physics`
    - `realistic_ball_physics`
    - `ball_pace: game`
    - `kick_power_control`
    - `situational_accuracy`
    - `pass_direction_assist: 1`
    - `pass_power_assist: 0`
    - `pitch_condition: normal`
21. Bring the lists from steps 19 and 20 to the meeting and ask: "anyone object?"

---

## Part 6: the game's AI is a weak opponent on our physics

22. Read the note:
    ```bash
    sed -n 217p PLAN.md
    ```
    - You should see: "24 AI-vs-AI matches ... give 1.5 goals / 4.9 shots per match vs 2.6 / 10.3 upstream".
    - What it means for you: the manager is first trained against the game's AI. It learns from goals, so fewer goals means a weaker learning signal.
23. **YOUR CALL: live with it, or fix the AI later?**
    - **Live with it:** no work. The manager starts against a soft opponent.
    - **Put a fix on the to-do list:** tune the AI to create more chances on our physics. It's extra work, with no promise it helps.
    - **My pick:** live with it for now. The manager later trains against our own scripted team anyway.
    - Your answer: **try the fix**

---

## Part 7: the manager's message to the players (the "instruction block")

Background: every player reads 91 numbers from the manager. Two teammates are about to build code that reads them: O2 (outfield) and Bernard (keeper). So this format should be frozen at the meeting.

24. Print the format:
    ```bash
    sed -n 94,103p docs/training_plan.md
    ```
    - You should see a table with rows I1, I2, I3, I4, I5 and M, and the line `Total: 866 + 91 = 957`.
25. Check the sizes add up:
    - 14 + 21 + 29 + 6 + 15 + 6 = **91**.
26. Nothing to decide here. Screen lane was dropped from version 1, but it keeps its place in the I2 row and is always 0. The doc already says so ("Duties not yet enabled stay zero").
27. Send Bernard this message (copy it):
    > For tomorrow: the manager's instruction block has one keeper-only duty right now, D8 sweep. Which other keeper duties do you need a slot for? E.g. "stay on line", "come for crosses", set-piece positions. Bring a list.
    - You should get back a list of keeper duties.
28. **YOUR CALL at the meeting: freeze the 91 numbers?**
    - **Yes:** O2 and Bernard can start building.
    - **Add Bernard's keeper duties first:** the total changes (each new duty adds 1). Write the new total here.
    - Your answer: ______

---

## Part 8: speed and cloud (your job now)

29. Measure how fast one 11v11 game runs on your Mac. This runs for 30 seconds:
    ```bash
    ~/miniconda3/envs/grf/bin/python - <<'EOF' 2>/dev/null
    import time, warnings; warnings.filterwarnings("ignore")
    import gfootball.env as fe
    cfg = {"action_set": "full", "realistic_player_physics": True, "realistic_ball_physics": True,
           "ball_pace": "game", "situational_accuracy": True, "kick_power_control": True}
    env = fe.create_environment("11_vs_11_stochastic", representation="raw",
                                number_of_left_players_agent_controls=11, other_config_options=cfg)
    env.reset(); n = 0; t = time.time()
    while time.time() - t < 30:
        _, _, done, _ = env.step([19] * 11); n += 1
        if done: env.reset()
    print(f"{n / (time.time() - t):.0f} steps per second")
    EOF
    ```
    - You should see about `204 steps per second` (my run today on this Mac).
30. Write down: **one game copy ≈ 204 steps per second ≈ 734,000 steps per hour.**
    - How many copies can run at once on the Mac's 8 cores hasn't been measured.
31. Send this to whoever gave us the ~300 GPU hours (copy it):
    > Hi, for our project's GPU hours: which platform is it (name or link), and what's the longest one session can run before it's stopped?
    - You should get back a platform name and a time limit (for example "12 hours").
32. Write the answers here. Platform: ______ Session limit: ______
33. If no answer comes before the meeting, say so at the meeting. The cloud setup waits for it.

---

## Part 9: who writes the PPO core

34. **YOUR CALL at the meeting:** the docs give the PPO core (the learning code everyone uses) to M1, in week 1. That's the same week as the cloud setup.
    - **Keep it with you:** you do both in week 1.
    - **Give it to someone else:** you do the cloud setup, and they do PPO.
    - Your answer: ______

---

## Part 10: after the meeting

35. Fill in every "Your answer: ______" above.
36. Send me this file or the answers. I'll update the docs (`CONTEXT.md`, the role files, `PLAN.md`) and push them.
37. If Part 2 is Option A or Part 3 is Option B, tell me. Those need engine work, and I'll plan it.

**When nothing in the engine changes:** if Part 2 = B and Part 3 = A, the game code stays as it is. Everything decided goes into a settings file, and there are no tests to rerun.
