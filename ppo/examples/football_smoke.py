"""Football smoke tests: attackers learn to score (PLAN.md test T8, and plan check 7).

    PYTHONPATH=. python -m ppo.examples.football_smoke --steps 50000 --envs 8
    PYTHONPATH=. python -m ppo.examples.football_smoke --scenario academy_3_vs_1_with_keeper \
        --slots 1 2 3 --state-critic --steps 300000 [--checkpoints]

The second one: three attackers share one brain, and the critic sees the whole
scene (obs["state"], 2016 numbers) next to each player's own 960.

Scene: academy_empty_goal_close (our keeper, left to the game's AI, plus one
striker with the ball 1.6 m in front of him, facing an empty goal 13 m away).
Our brain drives the striker (slot 1) through O2's env wrapper, with
ai_on_ball=False so the game's AI never shoots for us. Reward: +1 for a goal
(--checkpoints adds up to +1 more for carrying the ball toward goal, ppo/rewards.py).
Pass: goals per 1,000 steps at least 3 times higher at the end than in the first 3 updates.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from ppo import PPO, PPOConfig, MLPActorCritic
from ppo.rewards import CheckpointHook
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SubprocVecEnv, make_outfield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--scenario", default="academy_empty_goal_close")
    p.add_argument("--run-dir", default="runs/football_smoke")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--slots", type=int, nargs="+", default=[1], help="slots our brain drives")
    p.add_argument("--state-critic", action="store_true", help="critic also sees the whole match")
    p.add_argument("--ai-on-ball", action="store_true",
                   help="the game's AI plays our player on the ball (as in real training)")
    p.add_argument("--config", default="{}", help='engine switches, e.g. \'{"ball_magnet": true}\'')
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal", action="store_true", help="shrink the learning rate to 0 over the run")
    p.add_argument("--checkpoints", action="store_true",
                   help="add the ball-toward-goal reward (ppo/rewards.py CheckpointHook)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    hooks = [CheckpointHook()] if args.checkpoints else []
    make = partial(make_outfield, args.scenario, ai_on_ball=args.ai_on_ball, sampler=None,
                   hooks=hooks, config=json.loads(args.config))
    venv = SubprocVecEnv([partial(make, seed=args.seed * 1000 + k) for k in range(args.envs)])
    state_dim = 2016 if args.state_critic else 0
    policy = MLPActorCritic(960, critic_dim=state_dim, hidden=(256, 256))
    group = Group("striker", policy, slots=args.slots, rewards={"score": 1.0, **({"checkpoints": 1.0} if args.checkpoints else {})},
                  critic="state" if args.state_critic else None)
    runner = Runner(venv, [group], steps=64)
    updates = -(-args.steps // (runner.T * runner.E))
    cfg = PPOConfig(lr=args.lr, ent_coef=0.01, gamma=0.99, clip_value=True, target_kl=None,
                    anneal_lr_updates=updates if args.anneal else None)
    run_dir = Path(args.run_dir)
    if (run_dir / "log.jsonl").exists():
        (run_dir / "log.jsonl").unlink()
    trainer = Trainer(runner, {"striker": PPO(policy, cfg)}, run_dir=run_dir, save_every=25)
    try:
        trainer.train(args.steps, print_every=5)
    finally:
        venv.close()

    rows = [json.loads(l) for l in (run_dir / "log.jsonl").open()]
    # Goals per 1,000 steps: the share of episodes that end in a goal saturates fast in
    # this easy drill, but how often (and how quickly) the striker scores keeps showing it.
    per_update = runner.T * runner.E

    def goal_rate(part):
        return 1000 * sum(r.get("outcome/goal_for", 0) for r in part) / (per_update * len(part))

    first, last = goal_rate(rows[:3]), goal_rate(rows[-max(1, len(rows) // 5):])
    print(f"goals per 1,000 steps: first 3 updates {first:.1f}, last fifth of training {last:.1f}")
    print("PASS" if last >= 3 * max(first, 1.0) else "FAIL", "(pass: at least 3 times higher)")


if __name__ == "__main__":
    main()
