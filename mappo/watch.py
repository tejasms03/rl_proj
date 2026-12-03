"""Watch a trained policy play, live in a game window (or a random one).

    python -m mappo.watch --checkpoint runs/3v3_attack/<run>/checkpoint.pt
    python -m mappo.watch --checkpoint ... --episodes 5 --seed 1000 --greedy --fast

Rendered games play differently from headless ones (CONTEXT §7.5): use this to
look at behaviour, never to compare numbers with mappo.evaluate.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from outfield.config import STEP_S


def main() -> None:
    import torch

    from mappo import config as C
    from mappo import presets
    from mappo.evaluate import random_policy
    from mappo.runner import FrameStack, Policy, Runner, alive_of
    from outfield.env.vec import VecEnv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="3v3_attack")
    p.add_argument("--checkpoint")
    p.add_argument("--baseline", choices=("random",))
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=None, help="first game seed (default: run.eval_seed)")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--fast", action="store_true", help="don't slow to real time")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()

    if a.checkpoint:
        cfg = C.from_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["config"])
    else:
        cfg = presets.get(a.preset)
    cfg = C.apply_overrides(cfg, a.set)
    seed0 = cfg.run.eval_seed if a.seed is None else a.seed

    if a.baseline == "random":
        policy = random_policy(np.random.default_rng(seed0))
    else:
        runner = Runner(cfg)
        if a.checkpoint:
            runner.load(a.checkpoint, restore_env=False)
        policy = Policy(runner.actor, runner.critic, runner.vn, runner.device)

    engine = {**cfg.env.config}
    if cfg.env.scenario.startswith("ss_"):
        engine.setdefault("ss_difficulty", cfg.env.difficulty)
    envs = VecEnv(1, scenario=cfg.env.scenario, seeds=[seed0], ai_on_ball=cfg.env.ai_on_ball,
                  fetch_first_touch=cfg.env.fetch_first_touch, keeper=cfg.env.keeper,
                  sampler="default" if cfg.env.sampler else None, config=engine, render=True)
    try:
        for ep in range(a.episodes):
            obs = envs.reset(seeds=[seed0 + ep])
            stack = FrameStack(max(1, cfg.model.stack_frames), obs["actor"])
            t, nxt = 0, time.perf_counter()
            while True:
                present = obs["present"]
                alive = alive_of(obs["actor"], present)
                acts, _, _ = policy.act(stack.view(), obs["state"], obs["masks"], present, alive,
                                        greedy=a.greedy)
                obs2, _, term, trunc, infos = envs.step(acts)
                t += 1
                if term[0] or trunc[0]:
                    print(f"episode {ep + 1} (seed {seed0 + ep}): {infos[0].get('outcome')} after {t * STEP_S:.1f} s")
                    break
                stack.push(obs2["actor"], term | trunc)
                obs = obs2
                if not a.fast:
                    nxt += STEP_S
                    time.sleep(max(0.0, nxt - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        envs.close()


if __name__ == "__main__":
    main()
