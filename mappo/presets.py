"""Starting points (docs/mappo_plan.md §7). Env counts are for the Mac;
on the many-core machine raise them with --set env.n_envs=32."""

from __future__ import annotations

from mappo.config import Config, EnvCfg, ModelCfg, PPOCfg, RewardCfg, RunCfg


def mock() -> Config:
    """The fast learnable stand-in (mock_env.py): checks the PPO core in minutes."""
    return Config(
        preset="mock",
        env=EnvCfg(scenario="mock", n_envs=16, mock=True, mock_agents=3),
        model=ModelCfg(own_hidden=64, set_hidden=32, trunk=128, critic_hidden=128),
        ppo=PPOCfg(rollout=32, epochs=10, minibatches=2, lr_actor=1e-3, lr_critic=1e-3),
        reward=RewardCfg(keys=["mock"]),
        run=RunCfg(updates=150, eval_every=0, checkpoint_minutes=1e9, tensorboard=False))


def attack_3v3() -> Config:
    return Config(
        preset="3v3_attack",
        env=EnvCfg(scenario="ss_3v3_attack", n_envs=8, ai_on_ball=False, sampler=False, difficulty=0.05),
        ppo=PPOCfg(rollout=200, epochs=15, minibatches=2, clip=0.2, gamma=0.99, lam=0.95),
        reward=RewardCfg(stage="A"),
        run=RunCfg(updates=2000, eval_every=50, eval_episodes=50))


def match_4v4() -> Config:
    return Config(
        preset="4v4_match",
        env=EnvCfg(scenario="ss_4v4_match", n_envs=8, ai_on_ball=False, sampler=False, difficulty=0.05),
        ppo=PPOCfg(rollout=400, epochs=10, minibatches=2, clip=0.2, gamma=0.99, lam=0.95),
        reward=RewardCfg(stage="B"),
        run=RunCfg(updates=3000, eval_every=50, eval_episodes=50))


def full_11v11() -> Config:
    return Config(
        preset="11v11",
        env=EnvCfg(scenario="11_vs_11_easy_stochastic", n_envs=8, ai_on_ball=True, sampler=True),
        ppo=PPOCfg(rollout=400, epochs=10, minibatches=2, clip=0.1, gamma=0.995, lam=0.95, lr_decay=True),
        reward=RewardCfg(stage="C"),
        run=RunCfg(updates=5000, eval_every=100, eval_episodes=20))


PRESETS = {"mock": mock, "3v3_attack": attack_3v3, "4v4_match": match_4v4, "11v11": full_11v11}


def get(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]()
