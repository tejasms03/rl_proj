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


def attack_3v2() -> Config:
    """Policy initialisation for attacking: 3 v 2 (+ keepers), one attack per episode, each
    starting at a random depth between halfway and ~16 m from their goal.
    Rewards: goal + advance (reward per metre rising linearly toward their goal, at most the
    goal's +1) + chase (potential-based pull toward a loose ball, for our nearest player).
    Entropy 0.01 (0.03 kept movement near-random for 2000 updates). Half the episodes walk
    our nearest player to the ball for the first touch; in the other half chase rewards the
    policy's own approach (without the fetch, a 100-update probe still reached the ball in
    only ~26% of episodes, so advance and goals vanished). Warm-start later stages from it with
    --set run.init_from=runs/3v2_attack/<run>/checkpoint.pt"""
    return Config(
        preset="3v2_attack",
        env=EnvCfg(scenario="ss_3v2_attack", n_envs=8, ai_on_ball=False, fetch_first_touch=0.5,
                   sampler=False, difficulty=0.05, config={"ss_start_x": [0.0, 0.7]}),
        ppo=PPOCfg(rollout=200, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                   lr_actor=3e-4, lr_decay=True, entropy=0.01),
        reward=RewardCfg(keys=["goal", "advance", "chase"]),
        run=RunCfg(updates=2000, eval_every=50, eval_episodes=200))


def pass_3v2() -> Config:
    """3v2_attack plus passing. Its run 2 checkpoint never passed (0 attempts in 50 games; 97%
    "none" where a kick was allowed), so: pass (+0.3 per completed pass, first two per
    episode; -0.3 per failed one) and loose (up to -0.03 a step while nobody has the ball,
    paused while one of our passes is in flight; at most -1 per episode), with an exploration bonus on the ball head
    where a kick is allowed (entropy_ball). Everything else as 3v2_attack. Warm start:
    --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt"""
    cfg = attack_3v2()
    cfg.preset = "3v2_pass"
    cfg.ppo.entropy_ball = 0.05
    cfg.reward.keys = ["goal", "advance", "chase", "pass", "loose"]
    return cfg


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


PRESETS = {"mock": mock, "3v2_attack": attack_3v2, "3v2_pass": pass_3v2, "3v3_attack": attack_3v3, "4v4_match": match_4v4, "11v11": full_11v11}


def get(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]()
