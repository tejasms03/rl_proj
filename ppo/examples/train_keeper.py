"""Train Bernard's KeeperNet with PPO in full matches.

    PYTHONPATH=. python -m ppo.examples.train_keeper --steps 2000000 --envs 8 \\
        --run-dir runs/keeper_v1 [--wandb-project rl_proj_keeper] [--resume runs/keeper_v1/checkpoints/000100.pt]

Setup (G's spec, 2026-11-26):
- OutfieldEnv(keeper="agent", keeper_check=check_shot_position): our network drives slot 0.
- Reward: grf_tools.keeper.keeper_reward, run inside each game (ppo/keeper.py).
- Steps where info["overridden"][0] is True are left out of the policy loss.
- Logged per update: keeper/episode_return (average keeper reward per game), keeper/reward_keeper
  (per step), keeper/goals_against_count, keeper/b4_ok, keeper/passes_completed_count,
  keeper/passes_lost_count, outcome counts.
- Checkpoints: run_dir/checkpoints/<update>.pt (resume) and keeper_latest.pt (KeeperNet
  weights only: KeeperNet().load_state_dict(torch.load(...))).

The outfield (--outfield): "ai" (default) leaves slots 1-10 to the game's AI
(OutfieldEnv ai_slots), so the keeper plays behind a team that defends and receives
passes; "random" presses random allowed buttons; --outfield-checkpoint plays a frozen
outfield brain.
"""

from __future__ import annotations

import argparse
from functools import partial

import torch

from ppo import PPO, PPOConfig, MLPActorCritic, TupleNet
from ppo.keeper import KeeperRewardHook
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SubprocVecEnv, make_outfield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000, help="env steps (all games together)")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--scenario", default="11_vs_11_easy_stochastic")
    p.add_argument("--run-dir", default="runs/keeper")
    p.add_argument("--rollout", type=int, default=128, help="steps per game per update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.993)
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--init", default=None,
                   help="start from saved KeeperNet weights (e.g. Bernard's models/keeper_v2.pt)")
    p.add_argument("--outfield", choices=["ai", "random"], default="ai",
                   help="who plays slots 1-10 when no --outfield-checkpoint is given")
    p.add_argument("--outfield-checkpoint", default=None,
                   help="frozen outfield brain (MLPActorCritic state dict) instead of random buttons")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from grf_tools.keeper import KeeperNet, check_shot_position
    torch.manual_seed(args.seed)
    ai_slots = range(1, 11) if args.outfield == "ai" and not args.outfield_checkpoint else ()
    make = partial(make_outfield, args.scenario, keeper="agent", keeper_check=check_shot_position,
                   hooks=[KeeperRewardHook()], ai_slots=tuple(ai_slots))
    venv = SubprocVecEnv([partial(make, seed=args.seed * 1000 + k) for k in range(args.envs)])

    net = KeeperNet()
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu"))
    keeper = Group("keeper", TupleNet(net), slots=[0], rewards={"keeper": 1.0})
    groups, others = [keeper], ("idle" if ai_slots else "random")
    if args.outfield_checkpoint:
        outfield = MLPActorCritic(960)
        outfield.load_state_dict(torch.load(args.outfield_checkpoint, map_location="cpu"))
        groups.append(Group("outfield", outfield, slots=list(range(1, 11)), trainable=False))
        others = "idle"

    runner = Runner(venv, groups, steps=args.rollout, others=others, seed=args.seed)
    cfg = PPOConfig(lr=args.lr, gamma=args.gamma, ent_coef=0.01, clip_value=True)
    trainer = Trainer(runner, {"keeper": PPO(keeper.policy, cfg)}, run_dir=args.run_dir,
                      save_every=args.save_every, wandb_project=args.wandb_project,
                      wandb_config=vars(args))
    if args.resume:
        trainer.resume(args.resume)
    try:
        trainer.train(args.steps)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
