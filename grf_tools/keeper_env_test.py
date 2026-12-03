"""Smoke test: our keeper (KeeperNet, untrained) plugged into O2's env wrapper.

The 10 outfield players press random allowed buttons; the keeper (slot 0) is
driven by KeeperNet, with O2's masks applied to its scores before it picks.
Every step prints the keeper's choices and keeper_reward. Goal: no crash, the
keeper only ever picks allowed buttons, and the reward numbers look sensible.

    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_env_test
    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_env_test --steps 300 --watch
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from grf_tools.keeper import KeeperNet, check_shot_position, keeper_reward
from grf_tools.keeper_drills import launch_cross, needs_launch
from outfield.env import OutfieldEnv, random_actions
from outfield.env.duties import DUTY_CODES

HEADS = ("move", "speed", "ball", "defend")  # the wrapper's names for heads A-D


def keeper_choice(net: KeeperNet, obs: dict, deterministic: bool = False) -> tuple[dict, float]:
    """KeeperNet's pick for slot 0: mask the scores, then sample each head
    (deterministic=True: take each head's top choice and the Beta's peak instead)."""
    x = torch.as_tensor(obs["actor"][0], dtype=torch.float32)  # the keeper's 960 numbers
    with torch.no_grad():
        heads, value = net(x)
    *scores, power = heads  # move, speed, ball, defend scores; then the 2 Beta numbers
    choice = {}
    for name, s in zip(HEADS, scores):
        allowed = torch.as_tensor(obs["masks"][name][0])
        s = s.masked_fill(~allowed, float("-inf"))  # a blocked button can never be picked
        choice[name] = int(s.argmax()) if deterministic else int(torch.distributions.Categorical(logits=s).sample())
    a, b = power[0], power[1]
    choice["power"] = float((a - 1) / (a + b - 2)) if deterministic else float(torch.distributions.Beta(a, b).sample())
    return choice, float(value)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--scenario", default="11_vs_11_easy_stochastic")
    p.add_argument("--watch", action="store_true", help="show the game window")
    p.add_argument("--config", default="{}",
                   help='engine switches as JSON, e.g. \'{"ball_magnet": true}\'')
    p.add_argument("--deterministic", action="store_true", help="keeper takes his top choice (for demo clips)")
    p.add_argument("--others", choices=["random", "idle"], default="random",
                   help="our other players: random allowed buttons, or stand still")
    p.add_argument("--seed", type=int, default=1, help="game engine seed (the drill plays differently per seed)")
    p.add_argument("--checkpoint", default=None, help="trained KeeperNet weights, e.g. models/keeper_v1.pt")
    args = p.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = KeeperNet()
    if args.checkpoint:
        net.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    env = OutfieldEnv(args.scenario, seed=args.seed, keeper="agent", render=args.watch,
                      keeper_check=check_shot_position, config=json.loads(args.config))  # B4 feeds duty_ok while his duty is D0
    blocked_picks = 0
    total = 0.0
    try:
        obs = env.reset()
        if needs_launch(args.scenario):
            launch_cross(env, rng)
        memory = {"pass_in_air": False}
        for step in range(1, args.steps + 1):
            actions = random_actions(obs["masks"], rng)  # all 11 players: random allowed buttons
            if args.others == "idle":  # our other players stand still
                for head in actions:
                    actions[head][1:] = 0
            choice, value = keeper_choice(net, obs, args.deterministic)
            for name in HEADS:  # check the mask really held, then overwrite slot 0
                blocked_picks += not obs["masks"][name][0, choice[name]]
                actions[name][0] = choice[name]
            actions["power"][0] = choice["power"]

            prev_raw = env.raw_list[0]  # the photo before the step (our team = left)
            obs, rewards, terminated, truncated, info = env.step(actions)
            k = int(info["duty_active"][0])  # which duty was judged: index into DUTY_CODES, -1 none
            duty = DUTY_CODES[k] if k >= 0 else None  # e.g. "D1", "D8"; -1 would wrongly pick the last code
            reward = keeper_reward(prev_raw, info["raw"][0], info["duty_ok"][0] == 1, memory, duty=duty)
            total += reward
            print(f"{step:4d}  move {choice['move']:2d}  speed {choice['speed']}  "
                  f"ball {choice['ball']}  defend {choice['defend']}  power {choice['power']:.2f}  "
                  f"value {value:+.3f}  duty {duty or '-':8s} ok {info['duty_ok'][0]:.0f}  reward {reward:+.3f}"
                  + ("  (overridden)" if info["overridden"][0] else ""))
            if args.watch:
                time.sleep(0.1)  # real speed: one step = 0.1 s of game time
            if terminated or truncated:
                print("episode ended:", info["outcome"])
                obs = env.reset()
                if needs_launch(args.scenario):
                    launch_cross(env, rng)
                memory = {"pass_in_air": False}
    finally:
        env.close()

    print(f"\n{args.steps} steps, no crash. Keeper picks of a blocked button: {blocked_picks} "
          f"(should be 0). Total keeper reward: {total:+.3f}")


if __name__ == "__main__":
    main()
