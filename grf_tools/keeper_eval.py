"""Evaluate keepers on the same drill: how many attacks end in a goal?

Each mode plays the same number of attacks on the same seed:
    builtin   the game's own keeper (keeper="builtin"): the baseline
    trained   KeeperNet loaded from a checkpoint (samples its choices, as in training)
    untrained a fresh KeeperNet (random-ish): the starting point

    PYTHONPATH=. $GRF_ENV_PREFIX/bin/python -m grf_tools.keeper_eval \\
        --checkpoint runs/keeper_drill_v1/checkpoints/keeper_latest.pt --episodes 50

Each mode runs in its own process (the engine allows one game per process).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter

MODES = ["builtin", "untrained", "trained"]


def run_mode(mode: str, scenario: str, episodes: int, checkpoint: str | None, seed: int,
             deterministic: bool = False, others: str = "random", config: str = "{}") -> dict:
    import numpy as np
    import torch

    from grf_tools.keeper import KeeperNet, check_shot_position
    from grf_tools.keeper_drills import launch_cross, needs_launch
    from grf_tools.keeper_env_test import HEADS, keeper_choice
    from outfield.env import OutfieldEnv, random_actions

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = None
    if mode != "builtin":
        net = KeeperNet()
        if mode == "trained":
            net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        net.eval()
    env = OutfieldEnv(scenario, seed=seed, keeper="builtin" if mode == "builtin" else "agent",
                      keeper_check=check_shot_position, config=json.loads(config))
    outcomes = Counter()
    b4 = []
    lengths, steps = [], 0
    duties = Counter()  # keeper's judged duty, counted every step
    try:
        obs = env.reset()
        if needs_launch(scenario):
            launch_cross(env, rng)
        while sum(outcomes.values()) < episodes:
            actions = random_actions(obs["masks"], rng)
            if others == "idle":  # our other players stand still
                for head in actions:
                    actions[head][1:] = 0
            if net is not None:
                choice, _ = keeper_choice(net, obs, deterministic)
                for name in HEADS:
                    actions[name][0] = choice[name]
                actions["power"][0] = choice["power"]
            obs, _, terminated, truncated, info = env.step(actions)
            steps += 1
            k = int(info["duty_active"][0])
            from outfield.env.duties import DUTY_CODES as _C
            duties[_C[k] if k >= 0 else "none"] += 1
            if not np.isnan(info["duty_ok"][0]) and info["duty_active"][0] >= 0:
                from outfield.env.duties import DUTY_CODES
                if DUTY_CODES[int(info["duty_active"][0])] == "GK_check":
                    b4.append(float(info["duty_ok"][0]))
            if terminated or truncated:
                outcomes[info["outcome"]] += 1
                lengths.append(steps)
                steps = 0
                obs = env.reset()
                if needs_launch(scenario):
                    launch_cross(env, rng)
    finally:
        env.close()
    return {"outcomes": dict(outcomes), "b4_ok": (sum(b4) / len(b4)) if b4 else None,
            "mean_len": sum(lengths) / len(lengths), "duties": dict(duties.most_common())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="drill_keeper_shots")
    p.add_argument("--episodes", type=int, default=50, help="attacks per keeper per seed")
    p.add_argument("--checkpoint", default="runs/keeper_drill_v1/checkpoints/keeper_latest.pt")
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--config", default="{}",
                   help='engine switches as JSON, e.g. \'{"ball_magnet": true}\'')
    p.add_argument("--others", choices=["random", "idle"], default="random",
                   help="our other players: random allowed buttons, or stand still")
    p.add_argument("--deterministic", action="store_true",
                   help="trained/untrained keeper takes its top choice instead of sampling")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 124)),
                   help="one game engine per seed; the drill plays very differently per seed, so average several")
    p.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)  # child only
    p.add_argument("--child", choices=MODES, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.child:  # one mode, one seed, in this process
        print(json.dumps(run_mode(args.child, args.scenario, args.episodes, args.checkpoint, args.seed,
                                  args.deterministic, args.others, args.config)))
        return

    results = {m: {"outcomes": Counter(), "b4": [], "lens": [], "per_seed": []} for m in args.modes}
    for mode in args.modes:
        for seed in args.seeds:
            print(f"running {mode}, seed {seed} ...", flush=True)
            cmd = [sys.executable, "-m", "grf_tools.keeper_eval", "--child", mode,
                   "--scenario", args.scenario, "--episodes", str(args.episodes),
                   "--checkpoint", args.checkpoint, "--seed", str(seed)]
            cmd += ["--deterministic"] if args.deterministic else []
            cmd += ["--others", args.others, "--config", args.config]
            out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
            lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
            if not lines:
                print(out.stdout[-2000:])
                sys.exit(f"{mode} seed {seed} failed (see the error above)")
            r = json.loads(lines[-1])
            agg = results[mode]
            agg["outcomes"].update(r["outcomes"])
            agg["lens"].append(r["mean_len"])
            if r["b4_ok"] is not None:
                agg["b4"].append(r["b4_ok"])
            n = sum(r["outcomes"].values())
            agg["per_seed"].append(round(100 * r["outcomes"].get("goal_against", 0) / n))

    how = "top choice" if args.deterministic else "sampled choices"
    print(f"\n{args.scenario}: {args.episodes} attacks x {len(args.seeds)} seeds ({args.seeds[0]}-{args.seeds[-1]}) per keeper, {how}")
    print(f"  {'keeper':10s} {'goals against':>14s} {'B4 ok':>7s} {'attack len':>10s}   goals % per seed")
    for mode, r in results.items():
        o = r["outcomes"]
        n = sum(o.values())
        goals = o.get("goal_against", 0)
        b4 = "-" if not r["b4"] else f"{100 * sum(r['b4']) / len(r['b4']):.0f}%"
        ln = sum(r["lens"]) / len(r["lens"])
        print(f"  {mode:10s} {goals:5d} ({100 * goals / n:3.0f}%) {b4:>7s} {ln:10.1f}   {r['per_seed']}")
        print(f"  {'':10s} all outcomes: {dict(o)}")


if __name__ == "__main__":
    main()
