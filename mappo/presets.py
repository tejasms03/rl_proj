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


def finish_1v0() -> Config:
    """Finishing drill: one outfield player against their keeper (scene fin_1v0), the ball
    starting at a random spot in their half every episode.
    Rewards, fixed for the whole run (no fade): goal +1, on_target +0.1 (a shot that goes in,
    reaches their keeper or is saved behind; first one per episode), out -0.05 (the episode
    ends with the ball out of play). Nothing pays for reaching the ball, so half the episodes
    walk the player to it for the first touch, as 3v2_attack. PPO settings as 3v2_attack."""
    return Config(
        preset="finish_1v0",
        env=EnvCfg(scenario="fin_1v0", n_envs=8, ai_on_ball=False, fetch_first_touch=0.5,
                   sampler=False, difficulty=0.05,
                   config={"fin_x": [0.0, 0.8], "fin_y": [-0.3, 0.3], "fin_difficulty": 0.05}),
        ppo=PPOCfg(rollout=200, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                   lr_actor=3e-4, lr_decay=True, entropy=0.01),
        reward=RewardCfg(keys=["goal", "on_target", "out"], fade_steps=0),
        run=RunCfg(updates=1000, eval_every=50, eval_episodes=200))


def finish_near() -> Config:
    """finish_1v0 with two changes, after its first runs (1.6M steps, 2 seeds) stalled at
    14-21% goals: the policy shot as soon as it had the ball (episodes of ~3.5 s) and their
    keeper took 68-83% of the attacks, because a weak shot from anywhere that reaches the
    keeper earned the full on_target.
    on_target now pays by where the shot is taken (env.config.on_target_range_m = 27.2, the
    last quarter of the pitch: 0 from there or further, rising linearly to +0.1 at the goal),
    and advance (weight 0.2, so at most 0.2 per attack) pays for carrying the ball closer.
    Without a goal an attack earns at most 0.1 + 0.2 = 0.3. Everything else as finish_1v0."""
    cfg = finish_1v0()
    cfg.preset = "finish_near"
    cfg.env.config = {**cfg.env.config, "on_target_range_m": 27.2}
    cfg.reward.keys = ["goal", "on_target", "out", "advance"]
    cfg.reward.weights = {"advance": 0.2}
    return cfg


def finish_v3() -> Config:
    """finish_near with Ro's additions (2026-12-03), all in one run; switch any of them off
    with --set reward.weights.<term>=0 to see what it does:
    on_target doubled (weight 2: up to +0.2 at the goal, 0 from 27.2 m or further),
    hurry (a time cost, at most -0.2 per attack, decaying exponentially; tau 10 s),
    lost at weight 0.5 (-0.15 when their keeper ends up with the ball; a save of a shot on
    target is not charged) and chase (potential-based pull toward a loose ball), both against
    the ball getting away. Without a goal an attack earns at most 0.2 + 0.2 = 0.4."""
    cfg = finish_near()
    cfg.preset = "finish_v3"
    cfg.reward.keys = ["goal", "on_target", "out", "advance", "hurry", "lost", "chase"]
    cfg.reward.weights = {"advance": 0.2, "on_target": 2.0, "lost": 0.5}
    return cfg


def finish_close() -> Config:
    """finish_v3 as it ended up after the 2026-12-04 stages, plus the long-range rule.
    The staged runs reached 88% goals against the keeper at difficulty 1.0, but from far
    starts the goals were shots from 30 m or more (93%, against 64% from close starts): the
    game's keeper does not stop them at any difficulty, so nothing else was worth learning.
    Rewards: goal, on_target (up to +0.2 inside 27.2 m), out, advance x0.2, lost (-0.3),
    chase, loose x0.3, and far_goal (-0.7 on a goal shot from beyond 27.2 m: it nets +0.3).
    Their keeper at difficulty 1.0. Start it from a finish_v3 checkpoint (run.init_from)."""
    cfg = finish_v3()
    cfg.preset = "finish_close"
    cfg.env.config = {**cfg.env.config, "fin_difficulty": 1.0}
    cfg.reward.keys = ["goal", "on_target", "out", "advance", "lost", "chase", "loose", "far_goal"]
    cfg.reward.weights = {"advance": 0.2, "on_target": 2.0, "lost": 1.0, "loose": 0.3}
    return cfg


def pass_2v1() -> Config:
    """Drill 2, passing: 2 attackers against 1 defender and their keeper (ss_2v1_attack), the
    attack starting at a random depth between halfway and ~16 m from their goal.
    Rewards, fixed for the whole run (no fade): drill 1's (goal +1, on_target +0.1, out -0.05)
    plus pass_first (+0.1 the first pass reaches the teammate, -0.1 it goes to an opponent),
    lost (-0.3 they take the ball; not a save of our shot) and advance at weight 0.3 (at most
    0.3 per attack). Without a goal an attack earns at most 0.1 + 0.1 + 0.3 = 0.5.
    Exploration bonus on the ball head as 3v2_pass (its policy never passed). Start it from
    drill 1: --set run.init_from=runs/finish_1v0/<run>/checkpoint.pt"""
    return Config(
        preset="pass_2v1",
        env=EnvCfg(scenario="ss_2v1_attack", n_envs=8, ai_on_ball=False, fetch_first_touch=0.5,
                   sampler=False, difficulty=0.05, config={"ss_start_x": [0.0, 0.7]}),
        ppo=PPOCfg(rollout=200, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                   lr_actor=3e-4, lr_decay=True, entropy=0.01, entropy_ball=0.05),
        reward=RewardCfg(keys=["goal", "on_target", "out", "pass_first", "lost", "advance"],
                         weights={"advance": 0.3}, fade_steps=0),
        run=RunCfg(updates=2000, eval_every=50, eval_episodes=200))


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


RUN7 = "runs/dagger/11v11_thr_s0/checkpoint.pt"   # DAgger run 7: the copy the fine-tune starts from


def finetune_11v11() -> Config:
    """PPO fine-tune of the DAgger copy (run 7) in full matches against the game's AI, with the
    zero-sum reward (outfield/env/rewards.py; plan 2026-12-06). Our side at 0.95 like the copy's
    data; their level is the ladder setting (env.config.right_team_difficulty). Fresh critic
    trained alone first, actor anchored to the copy by kl_ref; set pieces to the AI."""
    return Config(
        preset="11v11_ft",
        env=EnvCfg(scenario="11_vs_11_stochastic", n_envs=8, ai_on_ball=False, sampler=False,
                   keeper="builtin", set_pieces_ai=True, strict_kick_mask=True,
                   mask_rules=["shot_zone", "slide_near", "touchline"],   # rule check 2026-12-06
                   config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95,
                           "shaping_gamma": 0.995}),
        ppo=PPOCfg(rollout=400, epochs=5, minibatches=4, clip=0.1, gamma=0.995, lam=0.95,
                   lr_actor=1e-4, lr_critic=5e-4, lr_decay=False, entropy=0.003, entropy_ball=0.02,
                   critic_warmup=50, kl_ref=0.1),
        reward=RewardCfg(keys=["goal", "holding", "pass_goal", "grouping", "out_of_bounds", "chase_zs"],
                         fade_steps=0),
        run=RunCfg(updates=1500, eval_every=0, save_every=100, init_from=RUN7, init_parts=["actor"]))


FT_A = "runs/11v11_ft/ft_A/checkpoint_u3000.pt"   # run A's last checkpoint (2026-12-07)
DEFEND_PRIOR = [0.7, 0.12, 0.08, 0.08, 0.02]       # none, pressure, team pressure, sliding, keeper rush


def finetune_11v11_b() -> Config:
    """Run A's fixes (diagnosis 2026-12-07: the team never wins the ball; run 7's defend head
    was stuck on "none"; the actor barely moved): the defend head re-initialised to
    DEFEND_PRIOR and left out of kl_ref, the zero-sum `recovery` reward (+0.05 win the ball,
    -0.05 lose it), lr_actor 3e-4 and kl_ref 0.03. Starts from run A's last checkpoint with its
    critic and value norm; a short critic warm-up for the new reward term."""
    cfg = finetune_11v11()
    cfg.preset = "11v11_ft_b"
    cfg.reward.keys = cfg.reward.keys + ["recovery"]
    cfg.ppo.lr_actor, cfg.ppo.kl_ref = 3e-4, 0.03
    cfg.ppo.kl_ref_heads = ["move", "speed", "ball"]
    cfg.ppo.critic_warmup = 20
    cfg.run.head_priors = {"defend": list(DEFEND_PRIOR)}
    cfg.run.init_from, cfg.run.init_parts = FT_A, ["actor", "critic", "value_norm"]
    cfg.run.updates = 300
    return cfg


DEFEND_PRIOR_C = [0.85, 0.10, 0.01, 0.03, 0.01]    # team pressure / keeper rush are masked anyway
FT_C_KEYS = ["goal", "holding", "pass_goal", "grouping", "out_of_bounds", "chase_zs", "recovery",
             "territory_zs", "press_zs"]


def finetune_11v11_c() -> Config:
    """The run B smoke's failure fixed (plan 2026-12-07): pressing only for the 2 players nearest
    the ball and never team pressure / keeper rush (press_near), dense zero-sum potentials for
    territory and closing down the carrier, a gentler defend prior, lr_actor back to 1e-4 and
    kl_ref 0.1 on move / speed / ball. From run A's last checkpoint with its critic."""
    cfg = finetune_11v11_b()
    cfg.preset = "11v11_ft_c"
    cfg.env.mask_rules = ["shot_zone", "slide_near", "touchline", "press_near"]
    cfg.reward.keys = list(FT_C_KEYS)
    cfg.ppo.lr_actor, cfg.ppo.kl_ref = 1e-4, 0.1
    cfg.ppo.critic_warmup = 30
    cfg.run.head_priors = {"defend": list(DEFEND_PRIOR_C)}
    return cfg


DRILL_GAMES = 6    # of 8: def_11v11 drills; the rest full matches


def defence_11v11() -> Config:
    """11v11_ft_c with 6 of the 8 games the defence drill def_11v11 (outfield/env/defence.py):
    dense, short-horizon reward for winning the ball (def_outcome +1, a goal against -1), and
    2 full matches so match play stays in the data. Rollout 800 (bigger batch)."""
    cfg = finetune_11v11_c()
    cfg.preset = "11v11_def"
    cfg.env.scenarios = ["def_11v11"] * DRILL_GAMES + ["11_vs_11_stochastic"] * (cfg.env.n_envs - DRILL_GAMES)
    cfg.reward.keys = list(FT_C_KEYS) + ["def_outcome"]
    cfg.ppo.rollout = 800
    cfg.run.updates = 150
    return cfg


DEFEND_PRIOR_X = [0.65, 0.30, 0.01, 0.03, 0.01]    # pressers try pressure ~30% of steps


def defence_11v11_explore() -> Config:
    """11v11_def with the actor let move (the C / D smokes: kl_ref stayed ~0.02, nothing changed;
    2026-12-07): lr_actor 3e-4, kl_ref 0.03, a stronger pressure prior for the 2 pressers and an
    extra entropy bonus on the defend head only where a defend choice is legal."""
    cfg = defence_11v11()
    cfg.preset = "11v11_def_x"
    cfg.ppo.lr_actor, cfg.ppo.kl_ref = 3e-4, 0.03
    cfg.ppo.entropy_defend = 0.01
    cfg.run.head_priors = {"defend": list(DEFEND_PRIOR_X)}
    return cfg


PRESETS = {"mock": mock, "finish_1v0": finish_1v0, "finish_near": finish_near, "finish_v3": finish_v3, "finish_close": finish_close, "pass_2v1": pass_2v1, "3v2_attack": attack_3v2, "3v2_pass": pass_3v2, "3v3_attack": attack_3v3, "4v4_match": match_4v4, "11v11": full_11v11, "11v11_ft": finetune_11v11, "11v11_ft_b": finetune_11v11_b, "11v11_ft_c": finetune_11v11_c, "11v11_def": defence_11v11, "11v11_def_x": defence_11v11_explore}


def get(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]()
