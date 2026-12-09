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
    plus pass_first (+0.1 the first pass reaches the teammate, -0.1 it goes to an opponent:
    the curriculum indicator at weight 0.1),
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
                         weights={"advance": 0.3, "pass_first": 0.1}, fade_steps=0),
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


# --- curriculum (2026-12-03): one preset per stage, each warm-started from the one before ------
# Reward keys are indicators (outfield/env/rewards.py); the weights below carry size and sign.
# Nothing fades (reward.fade_steps = 0). Rule behind the weights: no ending may cost less than
# trying, except scoring (the free-exit traps of runs 4-6).

STAGE2_SCENES = ["academy_pass_and_shoot_with_keeper", "academy_run_pass_and_shoot_with_keeper", "ss_2v1_attack"]
PASS_AND_SHOOT = STAGE2_SCENES[:2]
SHOOT = {"goal": 1.0, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3, "timeout": -0.3}
PASS = {**SHOOT, "pass_first": 0.1, "lose_ball": -0.3, "advance": 0.2}
DEFEND = {"goal": 1.0, "win_ball": 0.3, "foul": -0.3}
MATCH = {"goal": 1.0, "result": 1.0, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3,
         "pass_first": 0.1, "lose_ball": -0.3, "advance_attack": 0.2, "win_ball": 0.3, "foul": -0.3,
         "duty_pot": 1.0}


def _stage(name: str, scenario: str, weights: dict, gate: list, updates: int, *, scene: dict | None = None,
           sampler: bool = False, mix: dict | None = None, by_scene: dict | None = None, **run) -> Config:
    """A curriculum stage: PPO as A_1v0, one kick power per kick type, no fade, 8 games (Mac).
    mix: {scene: weight} to train on several scenes at once (env.scenario_mix); by_scene:
    {scene: weights} for the mixed-in scenes that keep their own drill's reward set."""
    return Config(
        preset=name,
        env=EnvCfg(scenario=scenario, n_envs=8, ai_on_ball=False, fetch_first_touch=0.0,
                   sampler=sampler, difficulty=0.05, config=dict(scene or {}), scenario_mix=dict(mix or {})),
        model=ModelCfg(power_per_kick=True),
        ppo=PPOCfg(rollout=200, epochs=5, minibatches=4, clip=0.2, gamma=0.99, lam=0.95,
                   lr_actor=3e-4, lr_decay=True, entropy=0.01),
        reward=RewardCfg(keys=list(weights), weights=dict(weights), fade_steps=0,
                         by_scene={k: dict(v) for k, v in (by_scene or {}).items()}),
        run=RunCfg(**{"updates": updates, "eval_every": 50, "eval_episodes": 200, "gate": gate, **run}))


def _with_stage2(share: float) -> dict:
    """{scene: weight} giving stage 2's three scenes `share` of the workers, equally."""
    return {scene: share / len(STAGE2_SCENES) for scene in STAGE2_SCENES}


def d1a_shoot() -> Config:
    """Stage 1a, shoot from close: one attacker v their keeper (ss_1v0_attack), the ball starting
    8-22 m from their goal (ss_start_x 0.6-0.85). From scratch.
    Why: the simplest drill with a goal in it; the policy only has to reach the ball, face the
    goal and strike a shot. Rewards: goal 1, shot_on_target +0.1 (the attack's first struck shot
    scores, is saved or is turned behind), shot_wide -0.05, out_off_us -0.3 (kicked out, not by
    a shot), timeout -0.3. A save costs nothing (their keeper on the ball after our shot is not
    a lost ball), so shooting is never worse than stalling or kicking it away.
    Gate: goals >= 70% on a 500-episode greedy evaluation.
    Budget 2-5 M env steps (1250 updates of 8 x 200 = 2 M here)."""
    return _stage("D1a_shoot", "ss_1v0_attack", SHOOT, [{"name": "goals", "metric": "goal_rate", "min": 0.70}],
                  1250, scene={"ss_start_x": [0.6, 0.85]})


def d1b_shoot() -> Config:
    """Stage 1b, shoot from anywhere in their half: as D1a with the ball starting 8-54 m out
    (ss_start_x 0.0-0.85), so the attacker must carry it before shooting.
    Why: carrying comes after shooting, so that "get close, then shoot" is learned on top of a
    shot that already scores. Watch the median shot distance (evaluation: shots.median_dist_m):
    a long shot ends the attack for -0.05 at worst; past 25 m, long wide shots should cost -0.3.
    Gate: goals >= 60% (500 greedy episodes). Budget 3-5 M (1875 updates = 3 M here).
    Warm start: --set run.init_from=runs/D1a_shoot/<run>/checkpoint.pt"""
    return _stage("D1b_shoot", "ss_1v0_attack", SHOOT, [{"name": "goals", "metric": "goal_rate", "min": 0.60}],
                  1875, scene={"ss_start_x": [0.0, 0.85]})


def d2_pass() -> Config:
    """Stage 2, 2 v 1 passing: two attackers v a defender and their keeper, on three scenes in
    equal shares (env.scenario_mix): academy_pass_and_shoot_with_keeper (their defender starts
    beside the ball carrier, our second player open in the centre),
    academy_run_pass_and_shoot_with_keeper (the defender central, ~17 m off) and ss_2v1_attack
    (from the halfway line; move it with env.scene_config.ss_2v1_attack.ss_start_x).
    Why: the first drill where a pass beats a dribble. Rewards: D1's, plus pass_first +-0.1 (the
    attack's first struck pass: +1 a teammate is next on it, -1 an opponent), lose_ball -0.3 (not
    after our shot) and advance 0.2. Sum check: at most 0.4 without a goal, 1.4 with one; the
    worst attack (first pass intercepted) is -0.4; time-out and kicking it out cost the same
    -0.3 as losing it, so neither is an exit.
    Gate: goals >= 60%, and a completed pass in >= 25% of the pass-and-shoot (academy) attacks
    (500 greedy episodes). Budget 10-25 M (6250 updates = 10 M here).
    Warm start: --set run.init_from=runs/D1b_shoot/<run>/checkpoint.pt"""
    gate = [{"name": "goals", "metric": "goal_rate", "min": 0.60},
            {"name": "completed pass in pass-and-shoot attacks", "metric": "pass_share", "min": 0.25,
             "scenes": PASS_AND_SHOOT}]
    return _stage("D2_pass", "academy_pass_and_shoot_with_keeper", PASS, gate, 6250, mix=_with_stage2(1.0))


def _defend_gate(scene: str) -> list:
    return [{"name": "conceded", "metric": "conceded_share", "max": 0.40, "scenes": [scene]},
            {"name": "ball won", "metric": "ball_won_share", "min": 0.30, "scenes": [scene]},
            {"name": "stage-2 goals", "metric": "goal_rate", "ref": "stage2_goals", "within": 0.05,
             "scenes": STAGE2_SCENES}]


def d3a_defend() -> Config:
    """Stage 3a, 1 v 1 defending: one defender (and our keeper) against one attacker played by
    the game's AI, who starts on the ball 15-35 m from our goal (ss_1v1_defend).
    Half the workers play it; the other half play stage 2's three scenes with stage 2's own
    rewards (env.scenario_mix, reward.by_scene), so attacking isn't forgotten.
    Why: first defending, in its smallest form. Rewards: goal (-1 when they score), win_ball +0.3
    (we take the ball in open play, once per their attack), foul -0.3. Clearing it out of play is
    free (0) on purpose: it ends their attack. Watch the foul rate (evaluation: fouls_per_game):
    past 20% of their attacks, foul should go to -0.5 (a foul costs 0.3, conceding 1).
    Gate: conceded <= 40% and ball won >= 30% in the defend drill; stage 2's goal rate within 5
    points of its own gate evaluation (--set run.gate_refs.stage2_goals=<that rate>); 500 greedy
    episodes. Budget 5-15 M (3125 updates = 5 M here).
    Warm start: --set run.init_from=runs/D2_pass/<run>/checkpoint.pt"""
    return _stage("D3a_defend", "ss_1v1_defend", DEFEND, _defend_gate("ss_1v1_defend"), 3125,
                  mix={"ss_1v1_defend": 0.5, **_with_stage2(0.5)}, by_scene={s: PASS for s in STAGE2_SCENES},
                  gate_refs={"stage2_goals": None})


def d3b_defend() -> Config:
    """Stage 3b, 2 v 2 defending with the duty pull (ss_2v2_defend; mix as D3a).
    Why: with two defenders someone has to press and someone has to mark. The wrapper's duty
    sampler is on (env.sampler), so each player is told a duty, and duty_pot (weight 1) pulls a
    player told to press (D2) or mark (D5) toward his duty target: potential-based, -0.002 per
    metre, so it can't be farmed and no ending is free. This is the first stage whose
    observations carry instructions (zeros until now).
    Rewards and gate as D3a, on ss_2v2_defend. Budget 10-20 M (6250 updates = 10 M here).
    Warm start: --set run.init_from=runs/D3a_defend/<run>/checkpoint.pt"""
    return _stage("D3b_defend", "ss_2v2_defend", {**DEFEND, "duty_pot": 1.0}, _defend_gate("ss_2v2_defend"), 6250,
                  mix={"ss_2v2_defend": 0.5, **_with_stage2(0.5)}, by_scene={s: PASS for s in STAGE2_SCENES},
                  sampler=True, gate_refs={"stage2_goals": None})


def d4a_match() -> Config:
    """Stage 4a, 3 v 3 match against the game's AI (ss_3v3_match, 120 s, kick-offs and restarts).
    70% of the workers play it; 30% play the earlier drills with their own rewards (stage 2's
    three scenes 5% each, ss_1v1_defend 5%, ss_2v2_defend 10%). With few workers the small
    shares get none (the run says so at the start): meant for >= 20 games at once.
    Why: attack and defence in one game. Rewards: every term of drills 2 and 3 plus result
    (win +1, draw 0, loss -1) and duty_pot (duty sampler on); no timeout (a match has a final
    whistle). The once-per-attack terms start afresh at every change of possession; advance is
    its per-attack form, advance_attack (advance's once-per-episode best runs out in a match's
    first minute).
    Gate: win rate >= 50% over 200 greedy matches. Evaluated every 250 updates on 70 episodes
    (49 matches of 1200 steps, the rest drills); run the 200 with
    python -m mappo.evaluate --checkpoint ... --scene ss_3v3_match --episodes 200 --greedy
    Budget 30-60 M (18750 updates = 30 M here).
    Warm start: --set run.init_from=runs/D3b_defend/<run>/checkpoint.pt"""
    return _stage("D4a_match", "ss_3v3_match", MATCH,
                  [{"name": "win rate", "metric": "win_rate", "min": 0.50, "scenes": ["ss_3v3_match"]}], 18750,
                  mix={"ss_3v3_match": 0.70, **_with_stage2(0.15), "ss_1v1_defend": 0.05, "ss_2v2_defend": 0.10},
                  by_scene={**{s: PASS for s in STAGE2_SCENES}, "ss_1v1_defend": DEFEND,
                            "ss_2v2_defend": {**DEFEND, "duty_pot": 1.0}},
                  sampler=True, eval_every=250, eval_episodes=70, gate_episodes=200)


# --- Stage B (2026-12-07): 4 v 4 attack that pays for passing --------------------------------

STAGE_B = {"goal": 1.0, "pass_done": 0.35, "pass_bonus": 0.1, "no_shot": -0.3, "far_goal": 1.0, "chase": 1.0}
STAGE_B_PASS_SCENES = ["academy_pass_and_shoot_with_keeper", "academy_run_pass_and_shoot_with_keeper"]


def stage_b_4v4() -> Config:
    """Stage B, 4 v 4 attack with passing paid: four attackers v four defenders and their keeper
    (ss_4v4_attack), the ball at a random spot in their half every episode (ss_start_x 0-0.85,
    10-53 m from their goal line; ss_start_y -0.3 to 0.3; the attackers keep their shape around
    it), 45 s (ss_duration 450). Ends on a goal, the ball out of play, them winning it (a keeper
    save included) or the 45 s. 70% of the games; the other 30% play the two academy pass scenes
    (15% each) with the same reward, where a pass is the obvious play.
    Rewards (weights): goal 1; pass_done 0.35 per completed pass, first 2 per episode (first-time
    passes and receptions count; checkpoint log "Stage B pass reward"), paid only once the attack
    then gets a shot from within 27.2 m or scores (the first full run, 2026-12-08: two passes
    and then losing the ball, +0.4, beat shooting, so it passed and stopped shooting); pass_bonus 0.1 per
    completed pass beyond those 2, paid on a goal (at most 5); no_shot -0.3 when the episode ends
    with no goal and no struck shot from within 27.2 m; far_goal (-0.7: a goal shot from beyond
    27.2 m nets +0.3); chase (potential-based pull of our nearest outfield player toward a loose
    ball, ~0.005 per metre closed, at gamma = ppo.gamma via env.config.shaping_gamma, so it can't
    be farmed). Sum check without chase: at most 0.7 without a goal, 2.2 with one; worst -0.3.
    First touch: in half the episodes a script walks our player nearest the ball to it
    (env.fetch_first_touch 0.5, as runs 2-5). Added with chase after the first smoke (2026-12-07):
    the re-opened ball head kicked the loose opening ball at once (~1 first-time kick per game),
    we had the ball in only ~30% of games, and in the academy scenes nobody went back to it.
    Why these sizes: with -1 for losing the ball before a shot a pass only pays above ~74%
    completion (0.35 p = 1 - p); with -0.3, above ~46%. Raise no_shot toward -1 in a later stage.
    Episode length: at gamma 0.995 (a ~20 s horizon) the end of a 120 s episode is invisible
    from its start, so holding the ball would look free; attacks so far lasted 4-15 s.
    Model: one power per kick type, passes starting at 16 m (model.pass_init_m: the carrier's
    teammates start 6-18 m from him, median 16 m, 30 seeds). The ball head is re-initialised with
    "none" at 0.9 (run.reinit ball_head_none): drill 1 never pressed pass.
    Gate (provisional): goals >= 40% and a completed pass in >= 25% of attacks, 500 greedy
    episodes. Budget 10 M (6250 updates of 8 x 200).
    Warm start from drill 1 (shared power: its pair goes to the shot types, the pass types start
    fresh): --set run.init_from=checkpoints/drill1_finish_close_s11/checkpoint.pt"""
    gate = [{"name": "goals", "metric": "goal_rate", "min": 0.40},
            {"name": "completed pass", "metric": "pass_done_share", "min": 0.25}]
    cfg = _stage("B_4v4", "ss_4v4_attack", STAGE_B, gate, 6250,
                 scene={"ss_start_x": [0.0, 0.85], "ss_start_y": [-0.3, 0.3], "ss_duration": 450,
                        "shaping_gamma": 0.995},
                 mix={"ss_4v4_attack": 0.7, **{scene: 0.15 for scene in STAGE_B_PASS_SCENES}},
                 reinit=["ball_head_none"])
    cfg.model.pass_init_m = 16.0
    cfg.ppo.gamma = 0.995
    cfg.env.fetch_first_touch = 0.5
    return cfg


MIDFIELDER = {"final_third": 1.0, "their_third": -1.0, "possession": 0.001, "chase": 1.0,
              "goal": 1.0, "pass_done": 0.35, "pass_bonus": 0.1, "no_shot": -0.3, "far_goal": 1.0}
MIDFIELDER_INIT = "checkpoints/Midfielder_Policy/checkpoint.pt"


def midfielder_policy() -> Config:
    """Midfielder_Policy (2026-12-08): the B_4v4 overnight run (runs/B_4v4/20261207_205510_s1,
    copied to checkpoints/Midfielder_Policy) trained to carry the ball out of midfield. Six B_4v4
    smoke tests could not get it from midfield into shooting range (2% goals from x 0.3-0.6).
    Drill ss_4v4_midfield: four of ours v four of theirs plus keepers, one of ours on the ball
    anywhere in the middle third (ss_start_x -1/3 to 1/3, ss_start_y -0.3 to 0.3), 45 s. Both
    teams play on: no end on a lost ball or the ball going out (play restarts). Ends when one of
    ours is on the ball in their final third (x >= 1/3; dribble, received pass or a kick we reach
    first), one of theirs is on it in ours (x <= -1/3), a goal, or the 45 s.
    Rewards (weights): final_third +1 (counts as a goal: releases pass_done, pays pass_bonus, no
    no_shot); their_third -1 (the mirror); possession +-0.001 per step ours / theirs (at most
    +-0.45 a game); chase, goal, pass_done 0.35, pass_bonus 0.1, no_shot -0.3, far_goal as B_4v4.
    Audit (checkpoint log, "Midfielder_Policy"): best ending without a reach +0.15 (hold the ball
    to the time-out) vs >= +1 for a reach; the risk is stalling with the ball, so watch the
    time-out share. Gate: final third reached in >= 40% of greedy games."""
    gate = [{"name": "final third", "metric": "final_third_rate", "min": 0.40}]
    cfg = _stage("Midfielder_Policy", "ss_4v4_midfield", MIDFIELDER, gate, 6250,
                 scene={"ss_start_x": [-1 / 3, 1 / 3], "ss_start_y": [-0.3, 0.3], "ss_duration": 450,
                        "shaping_gamma": 0.995},
                 init_from=MIDFIELDER_INIT, reinit=[])
    cfg.model.pass_init_m = 16.0
    cfg.ppo.gamma = 0.995
    cfg.env.fetch_first_touch = 0.5
    return cfg


def midfielder_pass() -> Config:
    """Midfielder_Pass (2026-12-08): Midfielder_Policy with passing required and possession
    randomised, from the same start (checkpoints/Midfielder_Policy; not Aggressive_MF).
    Its first smoke test (checkpoints/Aggressive_MF) reached the final third in 90% of games by
    dribbling only, its ball head collapsed to "none": no passes. Here final_third pays (and ends
    the game) only after a completed pass in the same attack (since the ball last went to them;
    a pass received in the final third counts); a dribble in alone plays on
    (env.config.final_third_needs_pass). Half the games start with one of theirs on the ball in
    the middle third (env.config.ss_their_ball 0.5, the layout mirrored), so the ball has to be
    won first. Weights as Midfielder_Policy."""
    cfg = midfielder_policy()
    cfg.preset = "Midfielder_Pass"
    cfg.env.config = {**cfg.env.config, "final_third_needs_pass": True, "ss_their_ball": 0.5}
    return cfg


CARRIER = {"final_third": 1.0, "lost": -0.3, "xg": 1.0, "overrule": -0.005}
CARRIER_POOLS = {"pool": "runs/pools/deep_regain_lowblock_train.pkl",      # seeds 14500-14599
                 "eval_pool": "runs/pools/deep_regain_lowblock_eval.pkl"}  # seeds 14600-14619


def c2_carrier() -> Config:
    """C2 (2026-12-08): a residual carrier for low block's counter, trained on real deep regains.
    Piece C showed the AI carrier loses the ball within 10 s after 83% of our deep regains and
    reaches the final third after 19% (runs/carrier_test, docs/policies/REPORT.md).
    Episodes (outfield/env/moment.py, task "carrier"): one deep regain from the training pool
    (11 v 11, hard AI both sides, our side low block, theirs one habit per match in rotation);
    the carrier is ours until he loses it, a team-mate has it, it is loose > 5 m from him, play
    stops or 5 s; then the AI plays on to 10 s from the regain and the outcome is paid.
    Defer head: 1 = the AI's own action this step (the residual default), starts at 0.95.
    Rewards (weights; audit in docs/policies/REPORT.md, C2): final_third +1 (one of ours on the
    ball in their final third within 10 s), lost -0.3 (theirs on it within 10 s), xg +1 x our
    shots' xG within 10 s, overrule -0.005 per step he doesn't defer (at most -0.25 a window).
    Warm start: Midfielder_Policy (passes and dribbles; Aggressive_MF's ball head collapsed).
    Gate: final third in >= 25% of greedy evaluation moments (the AI carrier: 19%)."""
    cfg = _stage("C2_carrier", "11_vs_11_stochastic", CARRIER,
                 [{"name": "final third", "metric": "final_third_rate", "min": 0.25}], 1000,
                 init_from=MIDFIELDER_INIT, reinit=[], eval_every=25, eval_envs=8)
    cfg.env.moment = {**CARRIER_POOLS, "task": "carrier"}
    cfg.model.pass_init_m = 16.0
    cfg.model.defer_head = True
    cfg.model.defer_init = 0.95
    cfg.ppo.gamma = 0.99
    cfg.ppo.lr_decay = False
    return cfg


HUNTER = {"won_back": 1.0, "foul_ours": -1.0, "our_third": -0.5, "overrule": -0.003}
HUNTER_POOLS = {"pool": "runs/pools/lost_ball_gegen_train.pkl",      # seeds 13500-13599
                "eval_pool": "runs/pools/lost_ball_gegen_eval.pkl"}  # seeds 13600-13619


def b_hunters() -> Config:
    """B (2026-12-08): residual counter-press hunters for gegenpress, trained on real lost balls.
    Engine baseline (runs/hunters/train, 40 matches, Linux): won back within 10 s 0.79, by a
    hunter 0.57, foul of ours 0.02, not won in 10 s 0.08; in the windows not won a hunter gets
    within 0.7 m of the ball (median), so the room is tackle timing and fouls, not reach.
    Episodes (outfield/env/moment.py, task "hunter"): one lost ball from the training pool (11 v 11,
    hard AI both sides, our side gegenpress, theirs one habit per match in rotation); our 3
    outfield players nearest their carrier are ours until one of ours has the ball, a foul, play
    stops or 10 s. Nothing is played on after the window.
    Defer head: 1 = the AI's own action this step (the residual default), starts at 0.95.
    Rewards (weights; audit in docs/policies/REPORT.md, B): won_back +1 (one of our outfield
    players on the ball; our keeper's catch pays 0), foul_ours -1, our_third -0.5 (theirs on the
    ball in our third during the window, when the moment started outside it), overrule -0.003 per
    step a hunter doesn't defer (at most -0.3 a window). Their foul, play stopped, time-out: 0.
    Warm start: Midfielder_Policy, as C2 (it tackles in its drills: ball won 24% in 1 v 1).
    Gate (provisional): won back in >= 82% of greedy evaluation moments (the engine on the
    evaluation pool: 80.4%, manager/hunter_pool_check.py).
    Run 1 (20261208_230620_s1, unpaired reward, entropy 0.01, 8 games): won back 0.74 over its 12
    greedy evaluations against the engine's 0.80, flat from update 25; time-outs 0.12 vs 0.08;
    overruled steps grew through the run. Since then: paired reward (each term minus the engine's
    on the same moment, so deferring pays exactly 0), entropy 0.001 (0.01 on a 2-way head at
    P(defer) 0.95 pushes toward overruling), 16 games."""
    cfg = _stage("B_hunters", "11_vs_11_stochastic", HUNTER,
                 [{"name": "won back", "metric": "won_back_rate", "min": 0.82}], 1000,
                 init_from=MIDFIELDER_INIT, reinit=[], eval_every=25, eval_envs=8)
    cfg.env.moment = {**HUNTER_POOLS, "task": "hunter", "paired": True}
    cfg.env.n_envs = 16
    cfg.ppo.entropy = 0.001
    cfg.model.pass_init_m = 16.0
    cfg.model.defer_head = True
    cfg.model.defer_init = 0.95
    cfg.ppo.gamma = 0.99
    cfg.ppo.lr_decay = False
    return cfg


PRESETS = {"mock": mock, "B_hunters": b_hunters, "C2_carrier": c2_carrier, "D1a_shoot": d1a_shoot, "D1b_shoot": d1b_shoot, "D2_pass": d2_pass,
           "D3a_defend": d3a_defend, "D3b_defend": d3b_defend, "D4a_match": d4a_match, "A_1v0": stage_a_1v0,
           "B_4v4": stage_b_4v4,
           "Midfielder_Policy": midfielder_policy,
           "Midfielder_Pass": midfielder_pass,
           "finish_1v0": finish_1v0, "finish_near": finish_near, "finish_v3": finish_v3, "finish_close": finish_close, "pass_2v1": pass_2v1, "3v2_attack": attack_3v2, "3v2_pass": pass_3v2, "3v2_nodribble": nodribble_3v2, "3v2_support": support_3v2, "3v2_pass_power": pass_power_3v2, "3v3_attack": attack_3v3, "4v4_match": match_4v4, "11v11": full_11v11}


def get(name: str) -> Config:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; presets: {sorted(PRESETS)}")
    return PRESETS[name]()
