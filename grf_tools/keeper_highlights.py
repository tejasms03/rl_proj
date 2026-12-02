"""Find demo-worthy moments: attacks where a shot was heading for goal and it did NOT go in.

Plays the first few attacks of many seeds exactly the way keeper_env_test does
(same random numbers, same rendering), so a moment found here replays the same
way when you record it with:

    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_env_test --scenario <drill> \\
        --seed <seed> --checkpoint models/keeper_v3.pt --deterministic --steps <end step> --watch

Rendering changes the game, so this renders too (a window flashes per seed).

    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_highlights --scenario drill_keeper_shots
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

MODES_HELP = "drill_keeper_shots | drill_keeper_through | drill_keeper_cross"


def scan_seed(scenario: str, seed: int, checkpoint: str, attacks: int, others: str, config: str) -> list[dict]:
    import numpy as np
    import torch

    from grf_tools.keeper import KeeperNet, check_shot_position, shot_incoming
    from grf_tools.keeper_drills import launch_cross, needs_launch
    from grf_tools.keeper_env_test import HEADS, keeper_choice
    from outfield.env import OutfieldEnv, random_actions

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = KeeperNet()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    env = OutfieldEnv(scenario, seed=seed, keeper="agent", render=True,
                      keeper_check=check_shot_position, config=json.loads(config))
    found, start, on_target = [], 1, False
    try:
        obs = env.reset()
        if needs_launch(scenario):
            launch_cross(env, rng)
        step = 0
        while len(found) < attacks and step < 600:
            step += 1
            actions = random_actions(obs["masks"], rng)
            if others == "idle":
                for head in actions:
                    actions[head][1:] = 0
            choice, _ = keeper_choice(net, obs, True)
            for name in HEADS:
                actions[name][0] = choice[name]
            actions["power"][0] = choice["power"]
            obs, _, terminated, truncated, info = env.step(actions)
            on_target = on_target or shot_incoming(info["raw"][0])
            if terminated or truncated:
                found.append({"attack": len(found) + 1, "steps": f"{start}-{step}", "end_step": step,
                              "shot_on_target": bool(on_target), "outcome": info["outcome"]})
                start, on_target = step + 1, False
                obs = env.reset()
                if needs_launch(scenario):
                    launch_cross(env, rng)
    finally:
        env.close()
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="drill_keeper_shots", help=MODES_HELP)
    p.add_argument("--checkpoint", default="models/keeper_v3.pt")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    p.add_argument("--attacks", type=int, default=3, help="attacks to check per seed")
    p.add_argument("--others", choices=["random", "idle"], default="idle")
    p.add_argument("--config", default="{}")
    p.add_argument("--child", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.child is not None:
        print(json.dumps(scan_seed(args.scenario, args.child, args.checkpoint, args.attacks, args.others, args.config)))
        return

    print(f"{args.scenario}: attacks with a shot heading for goal that did NOT go in (keeper {args.checkpoint})")
    for seed in args.seeds:
        cmd = [sys.executable, "-m", "grf_tools.keeper_highlights", "--child", str(seed),
               "--scenario", args.scenario, "--checkpoint", args.checkpoint, "--attacks", str(args.attacks),
               "--others", args.others, "--config", args.config]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        lines = [l for l in out.stdout.splitlines() if l.startswith("[")]
        if not lines:
            print(f"  seed {seed}: failed")
            continue
        for a in json.loads(lines[-1]):
            if a["shot_on_target"] and a["outcome"] != "goal_against":
                print(f"  seed {seed:3d}  attack {a['attack']}  steps {a['steps']:>9s}  ended: {a['outcome']:12s}"
                      f"  -> record with --seed {seed} --steps {a['end_step'] + 10}")


if __name__ == "__main__":
    main()
