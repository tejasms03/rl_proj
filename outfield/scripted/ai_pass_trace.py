"""Trace the game's AI around its passes in academy_pass_and_shoot_with_keeper. No training.

    python -m outfield.scripted.ai_pass_trace [episodes] [episodes to print step by step]

The game's AI plays our side (builtin_ai) with the v1.0 physics switches, as grf_tools.watch.
For each pass it chooses (a new command of type short / long / high pass, read with the
engine's get_last_commands), print the passer's and the receiver's commands and motion from
10 steps before to 30 after, then one summary row per pass: distance to the receiver, passer
speed, the ball's peak speed and direction off the receiver, how the receiver took it.
Results: outfield/checkpoint_log.md, "Stage B pass reward".
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import gfootball.env as football_env  # noqa: E402
from gfootball.env import football_action_set  # noqa: E402

SCENE = "academy_pass_and_shoot_with_keeper"
EPISODES = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SHOW = int(sys.argv[2]) if len(sys.argv) > 2 else 1
X_M, Y_M = 54.4, 83.6
FT = ("none", "movement", "ball_control", "trap", "short_pass", "long_pass", "high_pass", "header",
      "shot", "deflect", "catch", "interfere", "trip", "sliding", "special")
PASS_FT = {4, 5, 6}
V1 = {"realistic_player_physics": True, "realistic_ball_physics": True, "ball_pace": "game",
      "situational_accuracy": True, "pitch_condition": "normal"}
W = 10


def metres(v):
    return np.array([v[0] * X_M, v[1] * Y_M])


def ang(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def run_episode(seed):
    env = football_env.create_environment(
        SCENE, representation="raw", render=False,
        other_config_options={"action_set": "v2", "real_time": False, "game_engine_random_seed": seed, **V1})
    ai = [a._name for a in football_action_set.get_action_set({"action_set": "v2"})].index("builtin_ai")
    core = env.unwrapped
    obs = env.reset()
    rows = []
    done = False
    while not done:
        obs, rew, done, info = env.step([ai])
        raw = obs[0]
        cmd = core.get_last_commands("left")
        rows.append({"raw": raw, "cmd": cmd.copy(), "score": raw["score"]})
    env.close()
    return rows


def describe(rows, t0, passer, receiver):
    print(f"   {'t':>3} | {'passer cmd':<12} {'n':>3} {'cmdV':>5} {'spd':>4} {'run∠rcv':>7} {'cmd∠rcv':>7} "
          f"{'ball d':>6} | {'owner':>6} {'ballV':>5} | {'receiver cmd':<12} {'cmdV':>5} {'spd':>4} {'run∠ball':>8}")
    for t in range(max(0, t0 - W), min(len(rows), t0 + 3 * W + 1)):
        raw, cmd = rows[t]["raw"], rows[t]["cmd"]
        pos = [metres(p) for p in raw["left_team"]]
        vel = [metres(d) / 0.1 for d in raw["left_team_direction"]]
        ball = metres(raw["ball"][:2])
        bvel = np.hypot(raw["ball_direction"][0] * X_M, raw["ball_direction"][1] * Y_M) / 0.1
        to_rcv = pos[receiver] - pos[passer]
        p_ft, p_n, p_v = FT[int(cmd[passer, 0])], int(cmd[passer, 5]), cmd[passer, 4]
        p_dir = cmd[passer, 2:4] * np.array([1, -1])  # engine y is down: flip to match raw
        r_ft, r_v = FT[int(cmd[receiver, 0])], cmd[receiver, 4]
        owner = {(0, passer): "passer", (0, receiver): "rcv"}.get(
            (int(raw["ball_owned_team"]), int(raw["ball_owned_player"])),
            {-1: "loose", 1: "THEM", 0: "ours"}[int(raw["ball_owned_team"])])
        mark = ">>" if t == t0 else "  "
        print(f"{mark}{t - t0:+4d} | {p_ft:<12} {p_n:>3} {p_v:5.1f} {np.linalg.norm(vel[passer]):4.1f} "
              f"{ang(vel[passer], to_rcv):7.0f} {ang(p_dir, to_rcv):7.0f} {np.linalg.norm(ball - pos[passer]):6.1f} | "
              f"{owner:>6} {bvel:5.1f} | {r_ft:<12} {r_v:5.1f} {np.linalg.norm(vel[receiver]):4.1f} "
              f"{ang(vel[receiver], ball - pos[receiver]):8.0f}")


def main():
    summary = []
    shown = 0
    for ep in range(EPISODES):
        rows = run_episode(1000 + ep)
        goal = rows[-1]["score"][0] > 0
        for t in range(1, len(rows)):
            prev, now = rows[t - 1]["cmd"], rows[t]["cmd"]
            for i in (1, 2):
                if now[i, 5] > prev[i, 5] and int(now[i, 0]) in PASS_FT and int(prev[i, 0]) not in PASS_FT:
                    j = 3 - i
                    raw = rows[t]["raw"]
                    # outcome: who owns the ball next after it leaves the passer
                    nxt = "none"
                    for u in range(t, min(len(rows), t + 40)):
                        r = rows[u]["raw"]
                        o = (int(r["ball_owned_team"]), int(r["ball_owned_player"]))
                        if o[0] == 1 or (o[0] == 0 and o[1] == j):
                            nxt = "receiver" if o[0] == 0 else "them"
                            break
                    pos = [metres(p) for p in raw["left_team"]]
                    vel = [metres(d) / 0.1 for d in raw["left_team_direction"]]
                    pdir = now[i, 2:4] * np.array([1, -1])
                    # ball speed peak in the next 10 steps
                    bmax = max(np.hypot(rows[u]["raw"]["ball_direction"][0] * X_M,
                                        rows[u]["raw"]["ball_direction"][1] * Y_M) / 0.1
                               for u in range(t, min(len(rows), t + 10)))
                    summary.append(dict(ep=ep, t=t, kind=FT[int(now[i, 0])], dist=np.linalg.norm(pos[j] - pos[i]),
                                        spd=np.linalg.norm(vel[i]), aim=ang(pdir, pos[j] - pos[i]),
                                        ball_d=np.linalg.norm(metres(raw["ball"][:2]) - pos[i]),
                                        bmax=bmax, rspd=np.linalg.norm(vel[j]), out=nxt, goal=goal))
                    # ball direction once struck vs the receiver, and the receiver's next ball command
                    rel = next((u for u in range(t, min(len(rows), t + 10))
                                if np.hypot(rows[u]["raw"]["ball_direction"][0], rows[u]["raw"]["ball_direction"][1]) > 0.02), None)
                    bdir = None if rel is None else ang(metres(rows[rel]["raw"]["ball_direction"][:2]),
                                                       metres(rows[rel]["raw"]["left_team"][j]) - metres(rows[rel]["raw"]["ball"][:2]))
                    racts = [FT[int(rows[u]["cmd"][j, 0])] for u in range(t, min(len(rows), t + 40))
                             if rows[u]["cmd"][j, 5] > rows[u - 1]["cmd"][j, 5] and int(rows[u]["cmd"][j, 0]) not in (0, 1)]
                    summary[-1].update(bdir=bdir, rnext=",".join(dict.fromkeys(racts)) or "-", rel=None if rel is None else rel - t)
                    if shown < SHOW:
                        print(f"\n=== episode {ep} (seed {1000 + ep}), pass by player {i} to player {j} at step {t}, "
                              f"{FT[int(now[i, 0])]}, episode {'GOAL' if goal else 'no goal'}")
                        describe(rows, t, i, j)
                        shown += 1
        summary.append(dict(ep=ep, end=True, goal=goal, steps=len(rows)))
    passes = [s for s in summary if "kind" in s]
    eps = [s for s in summary if s.get("end")]
    print(f"\n=== {len(eps)} episodes: goals {sum(e['goal'] for e in eps)}, passes chosen {len(passes)}, "
          f"episodes with a pass {len({p['ep'] for p in passes})}")
    print(f"{'ep':>3} {'t':>4} {'kind':<11} {'to rcv m':>8} {'passer m/s':>10} {'ball d m':>8} "
          f"{'ball peak m/s':>13} {'ball∠rcv':>8} {'rcv m/s':>7} {'next owner':>10} {'goal':>5}  receiver's next ball commands")
    for p in passes:
        print(f"{p['ep']:>3} {p['t']:>4} {p['kind']:<11} {p['dist']:8.1f} {p['spd']:10.1f} "
              f"{p['ball_d']:8.1f} {p['bmax']:13.1f} {p['bdir']:8.0f} {p['rspd']:7.1f} {p['out']:>10} {str(p['goal']):>5}  {p['rnext']}")


if __name__ == "__main__":
    main()
