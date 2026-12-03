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


def stage_a_1v0() -> Config:
    """Fresh-start curriculum, stage A (2026-12-03): one attacker v their keeper, trained
    from scratch. Learn to carry the ball to goal and score before adding anyone else.
    Rewards: goal + approach (potential-based pull of the ball toward their goal, ~0.018
    per metre; ending an episode is never free, a loop nets zero). Each episode starts at a
    random spot in their half (ball x 0-0.85, 8-54 m from their goal line; y within +-0.3,
    +-25 m), the attacker ~1 m behind the ball. No scripted first touch: the policy reaches
    the ball itself (approach pays nothing until the ball moves). power_per_kick on
    from the start so later stages (passes) warm-start without reshaping the model.
    Warm-start the next stage with --set run.init_from=runs/A_1v0/<run>/checkpoint.pt"""
    return Config(
        preset="A_1v0",
        env=EnvCfg(scenario="ss_1v0_attack", n_envs=8, ai_on_ball=False, fetch_first_touch=0.0,
                   sampler=False, difficulty=0.05,
                   config={"ss_start_x": [0.0, 0.85], "ss_start_y": [-0.3, 0.3]}),
        model=ModelCfg(power_per_kick=True),
        ppo=PPOCfg(rollout=200, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                   lr_actor=3e-4, lr_decay=True, entropy=0.01),
        reward=RewardCfg(stage="A"),
        run=RunCfg(updates=500, eval_every=50, eval_episodes=200))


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
    """3v2_attack plus passing rewards. Its run 2 checkpoint never passed (0 attempts in 50
    games; on the ball, short pass had ~0% probability):
    - pass: +0.3 per completed pass (first two per episode); no pass_fail penalty yet (while
      passing is being learned most tries fail, and punishing them teaches "never pass" again)
    - loose: up to -0.03 a step while nobody has the ball, paused while one of our passes is in
      flight, at most -1 per episode
    Exploration tried and dropped (kept in code, off here): an entropy bonus on the ball head
    (0.02 did nothing; a mis-normalised 0.05 made every kick random, goals 20% -> 1%) and mixing
    a short pass into 5% of on-ball steps (~9 in 10 failed: aimed wherever he was running).
    Everything else as 3v2_attack. Warm start:
    --set run.init_from=runs/3v2_attack/20261201_215850_s1/checkpoint.pt"""
    cfg = attack_3v2()
    cfg.preset = "3v2_pass"
    cfg.reward.keys = ["goal", "advance", "chase", "pass", "loose"]
    return cfg


def nodribble_3v2() -> Config:
    """3v2_pass with no dribbling: our player on the ball stands still unless he kicks, so
    passing (or shooting) is the only way forward and his move choice only aims the kick. His
    move choice isn't trained on those steps, so a warm start keeps run 2's dribbling for when
    the drill is switched off.
    The first probe (no hold term, difficulty 0.05) stalled: ~65% time-outs, 0 goals, the
    carrier standing on the ball while the easy defenders left him alone. So: + hold (up to
    -0.03 a step after 1.5 s on the ball without kicking, at most -1 per episode) and
    difficulty 0.5 (defenders that press). Warm start as 3v2_pass."""
    cfg = pass_3v2()
    cfg.preset = "3v2_nodribble"
    cfg.env.no_dribble = True
    cfg.env.difficulty = 0.5
    cfg.reward.keys = cfg.reward.keys + ["hold"]
    return cfg


def support_3v2() -> Config:
    """3v2_pass (dribbling allowed) with a close, open receiver and a small failed-pass cost.
    Why not 3v2_nodribble: in GRF a touch knocks the ball ~5 m on and a stopped player doesn't
    trap it, so "stand on the ball" was really ~3 steps to kick, then a loose ball; run 4
    learned to kick it away (77% out of play, 0 goals). Here:
    - ss_support [0.03, 0.11]: one wide attacker (random side) starts ~9.5 m from the ball,
      1.6 m ahead of it and wider than the defenders (vs ~17 m and slightly behind)
    - pass_fail at -0.1 (weight 1/3 of the logged -0.3): a pass to nobody now costs something,
      so kicking the ball away is no longer a free way to end the episode
    - pass +0.3 (first two), loose as 3v2_pass; no hold (it charges for keeping the ball)
    Difficulty 0.05. Warm start as 3v2_pass (run 2)."""
    cfg = pass_3v2()
    cfg.preset = "3v2_support"
    cfg.env.config["ss_support"] = [0.03, 0.11]
    cfg.reward.keys = cfg.reward.keys + ["pass_fail"]
    cfg.reward.weights = {"pass_fail": 1 / 3}
    return cfg


def pass_power_3v2() -> Config:
    """3v2_support with one kick power per kick type, and the on-ball choice re-opened.
    Why: the actor had ONE Beta power for every kick. Passing never started, so only shots trained
    it, and run 5's power sits at ~0.98 everywhere: a short pass is sent 3 + 32 x 0.98 = 34.5 m at
    ~25 m/s. Scripted Test 1a (outfield/scripted/pass_power_check.py, 40 seeds, receiver ~9.6 m
    away): at power 0.1-0.2 every struck pass arrived and the receiver kept it; at 0.5 every one
    arrived but he lost 17 of 19 to a heavy first touch; at run 5's power 2 of 19 arrived.
    - model.power_per_kick: 7 Beta pairs; pass types start at a ~9.4 m short pass (mean 0.2,
      alpha + beta 6; high / long at the lowest that shape allows), shot types take run 5's pair
      when warm-started from it
    - run.reinit ball_head: run 5's ball head is ~deterministic where a kick is allowed (entropy
      0.02-0.06 vs ln 8 = 2.08) and never presses pass; re-initialised it starts near uniform
    - run.reinit power_pass: the pass pairs keep their fresh init after the warm start
    A 100-update probe by default; raise run.updates for a full run. Warm start from run 5:
    --set run.init_from=runs/3v2_support/20261203_104758_s1/checkpoint.pt"""
    cfg = support_3v2()
    cfg.preset = "3v2_pass_power"
    cfg.model.power_per_kick = True
    cfg.run.reinit = ["ball_head", "power_pass"]
    cfg.run.updates = 100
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


PRESETS = {"mock": mock, "A_1v0": stage_a_1v0, "3v2_attack": attack_3v2, "3v2_pass": pass_3v2, "3v2_nodribble": nodribble_3v2, "3v2_support": support_3v2, "3v2_pass_power": pass_power_3v2, "3v3_attack": attack_3v3, "4v4_match": match_4v4, "11v11": full_11v11}


def get(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]()
