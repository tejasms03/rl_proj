"""Diagnostic: in a drill, does our keeper ever get the ball, and how close does he get?

Plays N attacks and reports, per keeper: outcomes, attacks in which the keeper
owned the ball at least once, and the median closest keeper-to-ball distance.

    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_ball_check --checkpoint models/keeper_v3.pt
    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_ball_check --checkpoint models/keeper_v3.pt --config '{"ball_magnet": true}'
    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_ball_check --builtin
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import torch

from grf_tools.keeper import KeeperNet, check_shot_position
from grf_tools.keeper_drills import launch_cross, needs_launch
from grf_tools.keeper_env_test import HEADS, keeper_choice
from outfield.env import OutfieldEnv, random_actions

M = np.array([54.4, 83.6])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="drill_keeper_through")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--checkpoint", default=None, help="KeeperNet weights; none = untrained")
    p.add_argument("--builtin", action="store_true", help="the game's own keeper instead")
    p.add_argument("--config", default="{}")
    p.add_argument("--seed", type=int, default=500)
    args = p.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = None
    if not args.builtin:
        net = KeeperNet()
        if args.checkpoint:
            net.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    env = OutfieldEnv(args.scenario, seed=args.seed, keeper="builtin" if args.builtin else "agent",
                      keeper_check=check_shot_position, config=json.loads(args.config))
    outcomes, owned, closest = Counter(), 0, []
    try:
        obs = env.reset()
        if needs_launch(args.scenario):
            launch_cross(env, rng)
        had, best = False, 1e9
        while sum(outcomes.values()) < args.episodes:
            actions = random_actions(obs["masks"], rng)
            for head in actions:
                actions[head][1:] = 0  # our other players stand still
            if net is not None:
                choice, _ = keeper_choice(net, obs, True)
                for name in HEADS:
                    actions[name][0] = choice[name]
                actions["power"][0] = choice["power"]
            obs, _, terminated, truncated, info = env.step(actions)
            raw = info["raw"][0]
            if raw["ball_owned_team"] == 0 and raw["ball_owned_player"] == 0:
                had = True
            d = np.linalg.norm((np.array(raw["left_team"][0][:2]) - np.array(raw["ball"][:2])) * M)
            best = min(best, d)
            if terminated or truncated:
                outcomes[info["outcome"]] += 1
                owned += had
                closest.append(best)
                had, best = False, 1e9
                obs = env.reset()
                if needs_launch(args.scenario):
                    launch_cross(env, rng)
    finally:
        env.close()
    who = "built-in keeper" if args.builtin else (args.checkpoint or "untrained")
    print(f"\n{who}, {args.scenario}, config {args.config}, {args.episodes} attacks")
    print(f"  keeper owned the ball in {owned} attacks; median closest distance to the ball {np.median(closest):.1f} m")
    print(f"  outcomes: {dict(outcomes)}")


if __name__ == "__main__":
    main()
