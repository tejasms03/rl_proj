"""Do the engine's reported AI commands (get_last_commands) match what players then do? (2026-12-03)

    PYTHONPATH=upstream:. python -m grf_tools.command_check --seed 1

One game-AI vs game-AI match (both 0.95, no agents). Checks:
  1. how often players make a new choice, and the mix of command types;
  2. passes/shots: after a new kick command by the player on the ball, does the ball leave him
     within 1.5 s? And is each loss of the ball by its owner (not a tackle) preceded by a kick command?
  3. movement: cosine between the commanded direction and the player's actual direction 0.3 s later,
     for x and for y with both signs (to fix the frame);
  4. commanded velocity values, to map onto walk / sprint.
"""
import argparse
import numpy as np

KICKS = {4: "short_pass", 5: "long_pass", 6: "high_pass", 8: "shot"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    import gfootball.env as football_env
    env = football_env.create_environment(
        "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
        number_of_right_players_agent_controls=0,
        other_config_options={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95,
                              "game_engine_random_seed": a.seed})
    env.reset()
    u = env.unwrapped
    cmds, obs, done = [], [], False
    while not done:
        _, _, done, _ = env.step([])
        o = u._env._observation
        obs.append({k: np.array(o[k]) for k in ("ball", "left_team", "left_team_direction",
                                               "right_team", "right_team_direction",
                                               "ball_owned_team", "ball_owned_player")})
        cmds.append(np.stack([u.get_last_commands("left"), u.get_last_commands("right")]))
    env.close()
    C = np.array(cmds)  # [T, 2, 11, 7]
    T = len(C)
    new = np.zeros(C.shape[:3], bool)
    new[1:] = C[1:, :, :, 5] > C[:-1, :, :, 5]
    print(f"steps {T}; new choices per player per step {new.mean():.2f}; external flag max {C[..., 6].max():.0f}")
    ft = C[..., 0][new].astype(int)
    names = ('none', 'movement', 'ball_control', 'trap', 'short_pass', 'long_pass', 'high_pass',
             'header', 'shot', 'deflect', 'catch', 'interfere', 'trip', 'sliding', 'special')
    counts = np.bincount(ft, minlength=len(names))
    print("new choices by type:", {names[i]: int(c) for i, c in enumerate(counts) if c})
    # 2. kicks
    owner = np.array([(int(o["ball_owned_team"]), int(o["ball_owned_player"])) for o in obs])
    hit = tot = 0
    for t in range(1, T):
        for s in (0, 1):
            for i in range(11):
                if new[t, s, i] and int(C[t, s, i, 0]) in KICKS and tuple(owner[t]) == (s, i):
                    tot += 1
                    hit += any(tuple(owner[u_]) != (s, i) for u_ in range(t, min(T, t + 15)))
    print(f"kick commands by the player on the ball: {tot}; ball left him within 1.5 s: {hit / max(tot, 1):.0%}")
    lost = pre = 0
    for t in range(1, T):
        s, i = owner[t - 1]
        if s >= 0 and owner[t][0] == -1:
            lost += 1
            k = [int(C[u_, s, i, 0]) for u_ in range(max(0, t - 15), t + 1) if new[u_, s, i]]
            pre += any(x in KICKS for x in k)
    print(f"owner released the ball (to loose) {lost} times; a kick command in the 1.5 s before: {pre / max(lost, 1):.0%}")
    # 3. direction frame
    for s, key in ((0, "left_team_direction"), (1, "right_team_direction")):
        cx, cyp, cyn = [], [], []
        for t in range(T - 3):
            for i in range(11):
                if not new[t, s, i] or C[t, s, i, 1] < 0.5 or C[t, s, i, 4] < 1.0:
                    continue
                d = C[t, s, i, 2:4]
                v = obs[t + 3][key][i][:2]
                if np.linalg.norm(d) < 1e-6 or np.linalg.norm(v) < 1e-6:
                    continue
                d, v = d / np.linalg.norm(d), v / np.linalg.norm(v)
                cyp.append(d[0] * v[0] + d[1] * v[1])
                cyn.append(d[0] * v[0] - d[1] * v[1])
        print(f"side {s}: cos(command, actual move) with y as is {np.mean(cyp):+.2f}, y flipped {np.mean(cyn):+.2f} (n={len(cyp)})")
    v = C[..., 4][new & (C[..., 0] == 1)]
    print("commanded velocity (movement) percentiles 5/25/50/75/95:", np.round(np.percentile(v, [5, 25, 50, 75, 95]), 2),
          "distinct:", np.unique(np.round(v, 1))[:12])


if __name__ == "__main__":
    main()
