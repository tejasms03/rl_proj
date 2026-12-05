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

The outfield (--others): "ai" (default) leaves slots 1-10 to the game's AI
(OutfieldEnv ai_slots), so the keeper plays behind a team that defends and receives
passes; "random" presses random allowed buttons; "idle" stands still; --outfield-checkpoint plays a frozen
outfield brain.
"""

from __future__ import annotations

import argparse
import json
from functools import partial

import torch

from ppo import PPO, PPOConfig, MLPActorCritic, TupleNet
from ppo.keeper import AngleBonusHook, ApproachBonusHook, KeeperRewardHook, SaveBonusHook
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SubprocVecEnv, make_outfield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000, help="env steps (all games together)")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--scenario", nargs="+", default=["11_vs_11_easy_stochastic"],
                   help="one or more scenes; the games are dealt out in this order, round robin. Repeat a name to give it more games, e.g. shots shots through cross cross")
    p.add_argument("--run-dir", default="runs/keeper")
    p.add_argument("--rollout", type=int, default=128, help="steps per game per update")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.993)
    p.add_argument("--save-every", type=int, default=20, help="updates between checkpoints")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--config", default="{}",
                   help='engine switches, e.g. \'{"ball_magnet": true}\' (lets our keeper claim loose balls)')
    p.add_argument("--save-bonus", type=float, default=0.0,
                   help="extra reward for a save he doesn't hold (parry/punch/tip); 0 = off")
    p.add_argument("--angle-bonus", type=float, default=0.0,
                   help="extra reward when a shot starts and he is on the line from ball to goal centre "
                        "(Bernard's B4 test); 0 = off")
    p.add_argument("--approach-bonus", type=float, default=0.0,
                   help="reward per 10 m he closes on where he can meet the opponent's loose ball in our "
                        "third (crosses); potential-based; 0 = off")
    p.add_argument("--init-weights", default=None,
                   help="start KeeperNet from these weights (e.g. models/keeper_v2.pt) instead of from scratch")
    p.add_argument("--others", choices=["ai", "random", "idle"], default="ai",
                   help="our other players (no outfield brain): the game's AI in full matches and standing "
                        "still in drills (as the drills expect), "
                        "random allowed buttons, or stand still")
    p.add_argument("--outfield-checkpoint", default=None,
                   help="frozen outfield brain (MLPActorCritic state dict) instead of random buttons")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from grf_tools.keeper import KeeperNet, check_shot_position
    from grf_tools.keeper_drills import CrossLaunchHook, needs_launch
    torch.manual_seed(args.seed)
    from outfield.env.scenarios import is_full_match
    use_ai = args.others == "ai" and not args.outfield_checkpoint

    def ai_slots_for(scenario):
        # The game's AI plays our outfield only in full matches. Bernard's drills want our
        # defenders standing still, so the keeper is the only one of ours who moves.
        return tuple(range(1, 11)) if use_ai and is_full_match(scenario) else ()

    def make_game(k):
        scenario = args.scenario[k % len(args.scenario)]
        hooks = [KeeperRewardHook()] + ([SaveBonusHook(args.save_bonus)] if args.save_bonus else []) + ([AngleBonusHook(args.angle_bonus)] if args.angle_bonus else []) + ([ApproachBonusHook(args.approach_bonus, args.gamma)] if args.approach_bonus else []) + ([CrossLaunchHook()] if needs_launch(scenario) else [])
        return partial(make_outfield, scenario, seed=args.seed * 1000 + k, keeper="agent",
                       keeper_check=check_shot_position, hooks=hooks, ai_slots=ai_slots_for(scenario),
                       config=json.loads(args.config))

    games = [make_game(k) for k in range(args.envs)]
    print("games:", [args.scenario[k % len(args.scenario)] for k in range(args.envs)], flush=True)
    venv = SubprocVecEnv(games)

    net = KeeperNet()
    if args.init_weights:
        net.load_state_dict(torch.load(args.init_weights, map_location="cpu"))
        print("starting from", args.init_weights, flush=True)
    rewards = {"keeper": 1.0, **({"keeper_save": 1.0} if args.save_bonus else {}),
               **({"keeper_angle": 1.0} if args.angle_bonus else {}),
               **({"keeper_approach": 1.0} if args.approach_bonus else {})}
    keeper = Group("keeper", TupleNet(net), slots=[0], rewards=rewards)
    groups, others = [keeper], ("idle" if use_ai else args.others)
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
