"""The plan's learning checks on small tasks (no football), each with a pass mark.

    PYTHONPATH=. python -m ppo.examples.sanity cartpole   # pass: average return >= 475 (max 500)
    PYTHONPATH=. python -m ppo.examples.sanity kick       # pass: average reward >= 0.85 (max 1), no blocked button sent
    PYTHONPATH=. python -m ppo.examples.sanity uneven     # pass: picks the option that is best under gamma ** dt
    PYTHONPATH=. python -m ppo.examples.sanity all
"""

from __future__ import annotations

import argparse
import tempfile
from functools import partial

import numpy as np
import torch

from ppo import PPO, PPOConfig, MLPActorCritic
from ppo.envs import GymDiscrete, ToyKick, ToyUneven
from ppo.runner import Group, Runner
from ppo.train import Trainer
from ppo.vec import SyncVecEnv


def _run(venv, policy, cfg, steps, total, rewards=None, power=True):
    group = Group("agent", policy, slots=[0], rewards=rewards or {"score": 1.0}, power=power)
    runner = Runner(venv, [group], steps=steps)
    with tempfile.TemporaryDirectory() as d:
        trainer = Trainer(runner, {"agent": PPO(policy, cfg)}, run_dir=d, save_every=0)
        trainer.train(total, print_every=0)
    return runner


def _evaluate(venv, policy, steps):
    """Average reward per step and per episode with the trained policy (sampling)."""
    from ppo.policy import act
    obs = venv.reset()
    rewards, returns, ep, infos_seen = [], [], np.zeros(venv.n), []
    for _ in range(steps):
        a, _, _ = act(policy, obs["actor"][:, 0], None, {k: v[:, 0] for k, v in obs["masks"].items()})
        a = {k: v[:, None] for k, v in a.items()}
        obs, r, term, trunc, infos = venv.step(a)
        rewards.append(r["score"][:, 0])
        ep += r["score"][:, 0]
        infos_seen += infos
        for k in np.flatnonzero(term | trunc):
            returns.append(ep[k])
            ep[k] = 0
    return np.mean(rewards), (np.mean(returns) if returns else float("nan")), infos_seen


def cartpole(seed=0) -> bool:
    torch.manual_seed(seed)
    venv = SyncVecEnv([partial(GymDiscrete, "CartPole-v1", seed=seed + k) for k in range(8)])
    policy = MLPActorCritic(4, {"move": 2}, power=False, hidden=(64, 64))
    updates = 490  # 500k steps, as in CleanRL's CartPole reference run
    cfg = PPOConfig(lr=2.5e-4, ent_coef=0.01, clip_value=True, epochs=4, minibatches=4,
                    target_kl=None, anneal_lr_updates=updates)  # CleanRL's CartPole settings
    _run(venv, policy, cfg, steps=128, total=updates * 128 * 8, power=False)
    _, ret, _ = _evaluate(venv, policy, 2000)
    venv.close()
    ok = ret >= 475
    print(f"cartpole: average return {ret:.1f} (pass >= 475): {'PASS' if ok else 'FAIL'}")
    return ok


def kick(seed=0) -> bool:
    torch.manual_seed(seed)
    venv = SyncVecEnv([partial(ToyKick, seed=seed + k) for k in range(8)])
    policy = MLPActorCritic(9, {"ball": 8}, power=True, hidden=(64, 64))
    cfg = PPOConfig(lr=1e-3, ent_coef=0.003, gamma=0.0, gae_lambda=0.0, target_kl=None)
    _run(venv, policy, cfg, steps=64, total=200_000)
    per_step, _, infos = _evaluate(venv, policy, 500)
    venv.close()
    blocked = sum(bool(i.get("blocked_sent")) for i in infos)
    ok = per_step >= 0.85 and blocked == 0
    print(f"kick: average reward {per_step:.3f} (pass >= 0.85), blocked buttons sent {blocked} "
          f"(pass 0): {'PASS' if ok else 'FAIL'}")
    return ok


def uneven(seed=0, report_gaps=True) -> bool:
    torch.manual_seed(seed)
    venv = SyncVecEnv([partial(ToyUneven, seed=seed + k, report_gaps=report_gaps) for k in range(8)])
    policy = MLPActorCritic(1, {"move": 2}, power=False, hidden=(16,))
    cfg = PPOConfig(lr=1e-3, gamma=0.9, gae_lambda=0.95, ent_coef=0.0, target_kl=None)
    _run(venv, policy, cfg, steps=64, total=60_000, power=False)
    from ppo.policy import act
    a, _, _ = act(policy, np.ones((1000, 1), np.float32))
    share = float((a["move"] == 1).mean())
    venv.close()
    if not report_gaps:  # the control run: without the gaps the slow option should win
        print(f"uneven (gaps hidden, control): picks the quick option {share:.0%} of the time")
        return share <= 0.1
    ok = share >= 0.9
    print(f"uneven: picks the quick option {share:.0%} of the time (pass >= 90%): "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["cartpole", "kick", "uneven", "uneven_control", "all"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    checks = {"cartpole": cartpole, "kick": kick, "uneven": uneven,
              "uneven_control": lambda s: uneven(s, report_gaps=False)}
    names = list(checks) if args.check == "all" else [args.check]
    results = [checks[n](args.seed) for n in names]
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
