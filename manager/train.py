"""Train manager v1 (plan step 19): pick one of six tactics every ~10 s for the rule-based team.

    PYTHONPATH=. python -m manager.train --decisions 50000 --envs 8 --run-dir runs/manager_v1

"Steps" here are manager decisions (about 31 per match), summed over all games. Each game is a
ManagerEnv in its own process (one engine per process). --scenario takes several opponents;
game k plays scenario[k % len] for the whole run (an engine can't switch scenario).

gamma is per env step, because the PPO core discounts by gamma ** dt with dt in env steps:
0.999 ** 100 = 0.905 per decision (looks ~10 decisions = ~100 s ahead). A starting value.
"""

from __future__ import annotations

import argparse
from functools import partial

import torch

from manager.env import N_TACTICS, OBS_SIZE, ManagerEnv
from ppo import PPO, PPOConfig, MLPActorCritic
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SubprocVecEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", type=int, default=50_000, help="manager decisions, all games")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--scenario", nargs="+", default=["11_vs_11_stochastic"])
    p.add_argument("--run-dir", default="runs/manager_v1")
    p.add_argument("--rollout", type=int, default=32, help="decisions per game per update (~1 match)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999, help="per env step")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    games = [partial(ManagerEnv, args.scenario[k % len(args.scenario)], seed=args.seed * 1000 + k + 1)
             for k in range(args.envs)]
    print("games:", [args.scenario[k % len(args.scenario)] for k in range(args.envs)], flush=True)
    venv = SubprocVecEnv(games)
    policy = MLPActorCritic(OBS_SIZE, {"tactic": N_TACTICS}, power=False, hidden=(64, 64))
    group = Group("manager", policy, slots=[0], power=False)
    runner = Runner(venv, [group], steps=args.rollout, seed=args.seed)
    updates = args.decisions // (args.rollout * args.envs)
    cfg = PPOConfig(lr=args.lr, gamma=args.gamma, ent_coef=args.ent_coef, clip_value=True,
                    anneal_lr_updates=updates)
    trainer = Trainer(runner, {"manager": PPO(policy, cfg)}, run_dir=args.run_dir,
                      save_every=args.save_every)
    if args.resume:
        trainer.resume(args.resume)
    try:
        trainer.train(args.decisions)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
