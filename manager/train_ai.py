"""Train the manager on the game AI team (frozen 3-day plan, step 4, 2026-12-07).

    PYTHONPATH=upstream:. python -m manager.train_ai --decisions 500000 --envs 8 --run-dir runs/manager_ai

One decision = one of 7 styles for the AI team (manager.ai_env.AIManagerEnv: keeper v3 in goal,
opponent style per match from the seed). Settings as manager.train (DECISIONS 2026-12-02,
starting values): gamma 0.999 per env step, 32 decisions per game per update, lr 3e-4 annealed,
entropy 0.01, net 64x64. Training seeds are drawn per game from seed*1000+k+1 (random 31-bit
match seeds), apart from the gate seeds (1-128) and the evaluation seeds (manager.eval_ai).
"""

from __future__ import annotations

import argparse
from functools import partial

import torch

from manager.ai_env import N_STYLES, OBS_SIZE, AIManagerEnv
from ppo import PPO, PPOConfig, MLPActorCritic
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SubprocVecEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", type=int, default=500_000, help="manager decisions, all games")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--run-dir", default="runs/manager_ai")
    p.add_argument("--rollout", type=int, default=32, help="decisions per game per update (~1 match)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999, help="per env step")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument("--magnet", action="store_true", help="ball_magnet on (our keeper collects loose balls)")
    p.add_argument("--marking", action="store_true",
                   help="add the marking head and per-opponent inputs (manager.marking_env)")
    p.add_argument("--init-from", default=None,
                   help="with --marking: start from a 7-style checkpoint (Trainer .pt), widened "
                        "(manager.marking_env.widen_state_dict); fresh optimizer, update count 0")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if args.marking:
        from manager import marking_env as me
        env_cls, obs_size, heads = me.MarkingManagerEnv, me.OBS_SIZE, me.HEADS
    else:
        env_cls, obs_size, heads = AIManagerEnv, OBS_SIZE, {"tactic": N_STYLES}
    games = [partial(env_cls, seed=args.seed * 1000 + k + 1, magnet=args.magnet) for k in range(args.envs)]
    venv = SubprocVecEnv(games)
    policy = MLPActorCritic(obs_size, heads, power=False, hidden=(64, 64))
    if args.init_from:
        assert args.marking and not args.resume, "--init-from goes with --marking, not --resume"
        old = torch.load(args.init_from, map_location="cpu", weights_only=False)["policies"]["manager"]
        policy.load_state_dict(me.widen_state_dict(old, policy))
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
