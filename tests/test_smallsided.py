"""Small-sided scenes (outfield/env/smallsided.py) through the wrapper, and a
2-update MAPPO smoke run on real games."""

import hashlib

import numpy as np
import pytest

from outfield.env import OutfieldEnv, random_actions, smallsided
from outfield.env.env import _defend_outcome
from outfield.env.scenarios import counts, is_defend_drill, is_full_match, is_midfield_drill


def test_every_name_registers_with_its_counts():
    for mode in smallsided.MODES:
        ours, theirs = smallsided.sizes(mode)
        for n in ours:
            for m in theirs:
                name = smallsided.name(n, m, mode)
                assert counts(name) == (n + 1, m + 1), name
                assert is_full_match(name) == (mode == "match")
    assert smallsided.parse("ss_6v2_match") is None and smallsided.parse("outfield_3v3") is None
    assert smallsided.parse("ss_1v0_attack") == (1, 0, "attack")
    assert smallsided.parse("ss_1v0_match") is None and smallsided.parse("ss_2v1_match") is None
    assert smallsided.parse("ss_1v1_defend") == (1, 1, "defend") and smallsided.parse("ss_2v0_defend") is None
    assert is_defend_drill("ss_2v2_defend") and not is_defend_drill("ss_2v2_attack")
    assert not is_defend_drill("academy_pass_and_shoot_with_keeper")


def test_attack_mode_also_has_one_defender():
    for n in smallsided.SIZES:
        assert counts(smallsided.name(n, 1, "attack")) == (n + 1, 2)
    assert smallsided.parse("ss_2v1_attack") == (2, 1, "attack")
    assert smallsided.parse("ss_2v1_match") is None and smallsided.parse("ss_0v2_attack") is None


def _play(env, seed, steps, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    obs = env.reset(seed=seed)
    h = hashlib.blake2b(digest_size=8)
    for k in range(steps):
        obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
        h.update(obs["actor"].tobytes())
        if term or trunc:
            return k + 1, term, trunc, info, rewards, h.hexdigest()
    return steps, False, False, info, rewards, h.hexdigest()


def test_attack_mode_ends_and_replays():
    env = OutfieldEnv("ss_2v3_attack", seed=1, ai_on_ball=False)
    try:
        obs = env.reset()
        assert obs["present"].sum() == 3 and obs["actor"].shape == (11, 960)
        for seed in (1, 2, 3):
            steps, term, trunc, info, rewards, _ = _play(env, seed, 400)
            assert term or trunc
            assert trunc == (info["outcome"] == "time"), "the 30 s limit is a truncation"
            failed = info["outcome"] in ("lost_ball", "out_of_play")
            assert (rewards["attack_fail"][1] == -0.1) == failed and not rewards["attack_fail"][3:].any()
            assert steps <= 301
            assert set(info["executed"]) == {"move", "speed", "ball", "defend", "power"}
            assert not info["executed"]["move"][3:].any(), "absent slots never execute"
        assert _play(env, 7, 120)[-1] == _play(env, 7, 120)[-1], "same seed replays"
    finally:
        env.close()


def test_match_mode_whistle_is_terminal_and_pays_the_result():
    env = OutfieldEnv("ss_3v3_match", seed=1, ai_on_ball=False, config={"ss_duration": 80})
    try:
        steps, term, trunc, info, rewards, _ = _play(env, 4, 200)
        assert term and not trunc and info["outcome"] in ("time", "goal_for", "goal_against")
        assert steps == pytest.approx(81, abs=1)
        diff = int(info["raw"][0]["score"][0]) - int(info["raw"][0]["score"][1])
        assert rewards["result"][1] == np.sign(diff)
        assert not rewards["attack_fail"].any(), "never in a match"
    finally:
        env.close()


def test_mappo_smoke_on_real_games(tmp_path):
    from mappo import config as C
    from mappo import presets
    from mappo.runner import Runner
    cfg = C.apply_overrides(presets.get("3v3_attack"), [
        "env.n_envs=2", "ppo.rollout=32", "ppo.epochs=2", "run.eval_every=2", "run.eval_episodes=2",
        "run.eval_envs=1", f"run.out_dir='{tmp_path}'", "run.debug=True", "run.tensorboard=False"])
    r = Runner(cfg)
    try:
        rows = r.train(2)
    finally:
        r.close()
    assert len(rows) == 2 and rows[0]["first_kl"] < 1e-6
    assert np.isfinite(rows[-1]["actor_loss"]) and np.isfinite(rows[-1]["critic_loss"])
    assert "eval" in rows[-1] and rows[-1]["eval"]["greedy"]["episodes"] == 2
    assert (r.folder / "checkpoint.pt").exists() and (r.folder / "actor.pt").exists()
    # a 3v3 actor runs on any team size: load it and act on an 11v11-shaped batch
    from mappo.runner import load_actor
    actor = load_actor(r.folder / "actor.pt")
    import torch
    x = torch.zeros(11, 960)
    logits, a, b = actor(x)
    assert logits["move"].shape == (11, 17)


def test_attack_start_depth_and_ai_until_first_touch():
    assert smallsided._squeeze(smallsided.BALL_X)(0.45) == pytest.approx(0.45), "default: unchanged"
    fit = smallsided._squeeze(0.6)
    assert fit(smallsided.BALL_X) == pytest.approx(0.6) and 0.6 < fit(0.45) < 1.0 and fit(-0.10) < 0.6
    env = OutfieldEnv("ss_3v2_attack", seed=1, ai_on_ball=False, fetch_first_touch=1.0,
                      config={"ss_start_x": [0.3, 0.6]})
    try:
        rng = np.random.default_rng(0)
        for seed in (1, 2, 3):
            obs = env.reset(seed=seed)
            raw = env.raw_list[0]
            assert 0.3 <= raw["ball"][0] <= 0.6
            assert (raw["left_team"][1:, 0] <= raw["ball"][0] + 0.03).all(), "attackers behind the ball"
            assert (raw["right_team"][1:, 0] > raw["ball"][0]).all(), "defenders goal-side"
            touched = False
            for _ in range(60):
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                if not touched:
                    assert info["overridden"][1:].sum() == 1, "one fetcher until the first touch"
                touched |= info["raw"][0]["ball_owned_team"] == 0
                if term or trunc:
                    break
            assert touched
    finally:
        env.close()


def test_attack_start_y_moves_the_ball_and_attackers_one_v_keeper():
    env = OutfieldEnv("ss_1v0_attack", seed=1, ai_on_ball=False,
                      config={"ss_start_x": [0.0, 0.85], "ss_start_y": [-0.3, 0.3]})
    try:
        ys = []
        for seed in (1, 2, 3, 4):
            env.reset(seed=seed)
            raw = env.raw_list[0]
            assert len(raw["left_team"]) == 2 and len(raw["right_team"]) == 1, "attacker v keeper"
            assert 0.0 <= raw["ball"][0] <= 0.85 and -0.3 <= raw["ball"][1] <= 0.3
            assert raw["left_team"][1, 1] == pytest.approx(raw["ball"][1], abs=0.01), "starter on the ball's line"
            assert raw["left_team"][1, 0] < raw["ball"][0], "starter behind the ball"
            ys.append(raw["ball"][1])
        assert np.ptp(ys) > 0.05, "y varies per episode"
    finally:
        env.close()
    with pytest.raises(ValueError):
        OutfieldEnv("ss_1v0_attack", seed=1, config={"ss_start_y": 0.5}).reset(seed=1)


def test_attack_support_player_starts_close_and_open():
    M = np.array([54.4, 83.6])
    env = OutfieldEnv("ss_3v2_attack", seed=1, ai_on_ball=False,
                      config={"ss_start_x": [0.0, 0.7], "ss_support": [0.03, 0.11]})
    try:
        sides = set()
        for seed in range(1, 9):
            env.reset(seed=seed)
            raw = env.raw_list[0]
            ball, us = raw["ball"][:2], raw["left_team"][:, :2]
            near = [i for i in (2, 3) if np.hypot(*((us[i] - ball) * M)) < 10.5]
            assert len(near) == 1, "exactly one wide player is brought in"
            s = near[0]
            assert us[s, 0] == pytest.approx(ball[0] + 0.03, abs=0.01) and abs(us[s, 1]) == pytest.approx(0.11, abs=0.01)
            assert abs(us[s, 1]) > np.abs(raw["right_team"][1:, 1]).max(), "wider than the defenders"
            sides.add(s)
        assert sides == {2, 3}, "either wide player, at random"
    finally:
        env.close()


def test_fetch_share_and_ball_stats():
    for p, expect in ((0.0, (0, 6)), (1.0, (6, 0))):
        env = OutfieldEnv("ss_3v2_attack", seed=1, ai_on_ball=False, fetch_first_touch=p)
        try:
            rng = np.random.default_rng(0)
            fetched = 0
            for k in range(6):
                obs = env.reset(seed=50 + k)
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                fetched += int(info["overridden"][1:].any())
                bs = info["ball_stats"]
                assert set(bs) == {"touched", "loose", "heading", "passes", "passes_done"} and {"chase", "pass", "loose"} <= set(rewards)
            assert (fetched, 6 - fetched) == expect
        finally:
            env.close()
    env = OutfieldEnv("ss_3v2_attack", seed=1, ai_on_ball=False, fetch_first_touch=0.5)
    try:
        draws = []
        for k in range(20):
            env.reset(seed=None if k else 7)
            draws.append(env.adapter.fetch_first_touch)
        assert 0 < sum(draws) < 20, "p = 0.5 mixes fetched and free episodes"
    finally:
        env.close()


M = np.array([54.4, 83.6])


def test_attack_2v1_layout_over_the_whole_half():
    env = OutfieldEnv("ss_2v1_attack", seed=1, ai_on_ball=False,
                      config={"ss_start_x": [0.0, 0.85], "ss_start_y": [-0.3, 0.3]})
    try:
        xs = []
        for seed in range(1, 9):
            obs = env.reset(seed=seed)
            raw = env.raw_list[0]
            ball, us, them = raw["ball"][:2], raw["left_team"][:, :2], raw["right_team"][:, :2]
            assert obs["present"].sum() == 3 and len(us) == 3 and len(them) == 2
            assert 0.0 <= ball[0] <= 0.85 and -0.3 <= ball[1] <= 0.3
            assert 0.5 < np.hypot(*((us[1] - ball) * M)) < 1.6 and us[1, 0] < ball[0], "starter ~1 m behind the ball"
            assert us[2, 0] <= ball[0] + 0.03 and abs(us[2, 1]) <= 0.42, "second attacker behind the ball, on the pitch"
            assert np.hypot(*((us[2] - ball) * M)) > 5.0, "and not on top of the starter"
            assert ball[0] < them[1, 0] < 1.0 and abs(them[1, 1]) < 0.15, "defender goal-side and central"
            xs.append(ball[0])
        assert np.ptp(xs) > 0.2, "the start depth varies per episode"
    finally:
        env.close()


@pytest.mark.parametrize("scene", ["ss_1v1_defend", "ss_2v2_defend", "ss_3v2_defend"])
def test_defend_layout(scene):
    n, m, _ = smallsided.parse(scene)
    assert counts(scene) == (n + 1, m + 1)
    env = OutfieldEnv(scene, seed=1, ai_on_ball=False)
    try:
        depths = []
        for seed in range(1, 9):
            obs = env.reset(seed=seed)
            raw = env.raw_list[0]
            ball, us, them = raw["ball"][:2], raw["left_team"][:, :2], raw["right_team"][:, :2]
            assert obs["present"].sum() == n + 1 and obs["present"][:n + 1].all()
            assert len(us) == n + 1 and len(them) == m + 1
            d_goal = (ball[0] + 1.0) * 54.4
            assert 15.0 <= d_goal <= 35.0, "the ball starts 15-35 m from our goal line"
            assert them[0, 0] > 0.9 and us[0, 0] < -0.9, "keepers in their goals"
            gap = (them[1] - ball) * M
            assert 0.5 < np.hypot(*gap) < 1.6 and gap[0] > 0, "their first attacker on the ball, on the far side from our goal"
            assert (them[1:, 0] < 0).all(), "every attacker in our half"
            assert (them[2:, 0] >= ball[0] - 0.03).all(), "the others level with or behind the ball"
            assert (us[1:, 0] < ball[0] - 0.03).all() and (us[1:, 0] > -1.0).all(), "our defenders goal-side"
            depths.append(d_goal)
        assert np.ptp(depths) > 4.0, "the start depth varies per episode"
    finally:
        env.close()
    with pytest.raises(ValueError):
        OutfieldEnv(scene, seed=1, config={"ss_start_x": 0.3}).reset(seed=1)


def _defend_policy(kind):
    """idle: our defenders stand still; slide: they sprint at the ball and slide when close."""
    from outfield.env import actions as act

    def policy(raw, obs, rng):
        a = random_actions(obs["masks"], rng)
        ball = np.asarray(raw["ball"][:2]) * act.METRES
        for i in range(1, len(raw["left_team"])):
            d = ball - np.asarray(raw["left_team"][i][:2]) * act.METRES
            a["ball"][i] = a["defend"][i] = a["move"][i] = 0
            if kind == "slide":
                a["move"][i], a["speed"][i] = act.direction_index(d[0], d[1]), 1
                a["defend"][i] = 3 if obs["masks"]["defend"][i, 3] and np.hypot(*d) < 3.0 else 0
        return a
    return policy


def test_defend_endings_outcomes_and_flags():
    """Every ending of a defend drill, each with its outcome and terminated / truncated."""
    seen = {}
    for kind in ("idle", "slide"):
        env = OutfieldEnv("ss_1v1_defend", seed=1, ai_on_ball=False)
        policy, rng = _defend_policy(kind), np.random.default_rng(0)
        try:
            for seed in range(1, 41):
                obs = env.reset(seed=seed)
                for step in range(1, 400):
                    obs, rewards, term, trunc, info = env.step(policy(env.raw_list[0], obs, rng))
                    if term or trunc:
                        break
                raw, outcome = info["raw"][0], info["outcome"]
                assert term != trunc and step <= 301
                assert outcome in ("goal_against", "won_ball", "foul", "out_of_play", "time"), outcome
                assert trunc == (outcome == "time"), "only the 30 s limit truncates"
                assert not rewards["attack_fail"].any(), "attack_fail is for attack drills"
                if outcome == "goal_against":
                    assert rewards["goal"][1] == -1.0 and not rewards["goal"][2:].any()
                elif outcome == "won_ball":
                    assert raw["ball_owned_team"] == 0 and raw["game_mode"] == 0
                elif outcome == "foul":
                    assert raw["game_mode"] in (3, 6)
                elif outcome == "out_of_play":
                    assert raw["game_mode"] != 0
                else:
                    assert raw["steps_left"] <= 0 and step == 301
                seen[outcome] = seen.get(outcome, 0) + 1
                done_kind = {"idle": {"goal_against", "out_of_play", "time"}, "slide": {"won_ball", "foul"}}[kind]
                if done_kind <= set(seen):
                    break
        finally:
            env.close()
    assert set(seen) == {"goal_against", "won_ball", "foul", "out_of_play", "time"}, seen


def test_defend_outcome_rules():
    def raw(mode=0, owner=-1, left=100):
        return {"game_mode": mode, "ball_owned_team": owner, "steps_left": left}
    assert _defend_outcome(raw(), -1, 1, 1) == "goal_against"
    assert _defend_outcome(raw(left=0), 0, 1, 1) == "time"
    assert _defend_outcome(raw(owner=0), 0, 0, 1) == "won_ball"
    assert _defend_outcome(raw(mode=3), 0, 1, 1) == "foul" and _defend_outcome(raw(mode=6), 0, -1, 1) == "foul"
    assert _defend_outcome(raw(mode=3), 0, 0, 0) == "out_of_play", "a free kick to us is just a stoppage"
    for mode in (2, 4, 5):
        assert _defend_outcome(raw(mode=mode), 0, 1, 1) == "out_of_play"


def test_defend_replays_the_same_seed():
    env = OutfieldEnv("ss_2v2_defend", seed=1, ai_on_ball=False)
    try:
        a, b = _play(env, 5, 120), _play(env, 5, 120)
        assert a[0] == b[0] and a[-1] == b[-1], "same seed, same game"
        assert _play(env, 6, 120)[-1] != a[-1]
    finally:
        env.close()


@pytest.mark.parametrize("scene", ["academy_pass_and_shoot_with_keeper", "academy_run_pass_and_shoot_with_keeper"])
def test_academy_pass_and_shoot_scenes_run_through_the_wrapper(scene):
    assert counts(scene) == (3, 2) and not is_full_match(scene) and not is_defend_drill(scene)
    env = OutfieldEnv(scene, seed=1, ai_on_ball=False)
    try:
        outcomes = set()
        for seed in (1, 2, 3, 4):
            obs = env.reset(seed=seed)
            raw = env.raw_list[0]
            assert obs["present"].sum() == 3 and obs["present"][:3].all() and obs["actor"].shape == (11, 960)
            assert len(raw["left_team"]) == 3 and len(raw["right_team"]) == 2
            assert raw["ball"][0] == pytest.approx(0.7, abs=0.01), "the ball starts by our wide player"
            assert not obs["masks"]["move"][3:, 1:].any(), "absent slots can only idle"
            steps, term, trunc, info, rewards, _ = _play(env, seed, 450, rng_seed=seed)
            assert (term or trunc) and steps <= 401
            assert info["overridden"][0], "our keeper is left to the game's AI"
            assert info["outcome"] in ("goal_for", "goal_against", "lost_ball", "won_ball", "out_of_play", "time")
            assert trunc == (info["outcome"] == "time"), "the 40 s limit is a truncation"
            assert not rewards["goal"][3:].any(), "absent slots get nothing"
            outcomes.add(info["outcome"])
        assert _play(env, 9, 80)[-1] == _play(env, 9, 80)[-1], "same seed replays"
    finally:
        env.close()


def test_mixed_scenes_one_per_worker_single_threaded_and_metrics_per_scene(tmp_path):
    import os

    from mappo import config as C
    from mappo import presets
    from mappo.evaluate import by_scene, check_gate
    from mappo.runner import Runner
    scenes = ["ss_1v0_attack", "ss_1v1_defend"]
    before = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    cfg = C.apply_overrides(presets.get("D1a_shoot"), [
        "env.scenario_mix={'ss_1v0_attack': 2, 'ss_1v1_defend': 1}", "env.n_envs=3", "env.config={}",
        "env.scene_config={'ss_1v0_attack': {'ss_start_x': [0.6, 0.85]}}",
        "reward.by_scene={'ss_1v1_defend': {'goal': 1.0, 'win_ball': 0.3, 'foul': -0.3}}",
        "ppo.rollout=200", "ppo.epochs=2", "run.eval_every=2", "run.eval_episodes=6", "run.eval_envs=1",
        f"run.out_dir='{tmp_path}'", "run.debug=True", "run.tensorboard=False", "run.torch_threads=2"])
    r = Runner(cfg)
    try:
        rows = r.train(2)
        assert r.scenes == ["ss_1v0_attack", "ss_1v1_defend", "ss_1v0_attack"], "weighted round-robin"
        assert r.envs.scenarios == r.scenes and r.eval_envs.scenarios == scenes, "evaluation: one env per scene"
        raw = r.envs.threads()
        assert raw["OMP_NUM_THREADS"] == raw["MKL_NUM_THREADS"] == "1" and raw["torch"] in (None, 1), "workers: one thread"
        assert {v: os.environ.get(v) for v in before} == before, "the learner's own environment is untouched"
    finally:
        r.close()
    first, last = rows[0], rows[-1]
    assert first["threads"]["learner"] == 2 and first["threads"]["worker"]["OMP_NUM_THREADS"] == "1"
    assert first["scene_workers"] == {"ss_1v0_attack": 2, "ss_1v1_defend": 1}
    assert set(first["scene_reward_keys"]["ss_1v1_defend"]) == {"goal", "win_ball", "foul"}
    assert last["scenario"] == "mix" and set(last["scenes"]) == set(scenes)
    played = sum(row["scenes"][s]["episodes"] for row in rows for s in scenes)
    assert played == sum(row["episodes"] for row in rows) and played >= 3, "400 steps: every game hit its 30 s limit at least"
    for mode in ("stochastic", "greedy"):
        ev = last["eval"][mode]
        assert set(ev["scenes"]) == set(scenes) and ev["scenario"] == "mix"
        assert ev["scenes"]["ss_1v0_attack"]["episodes"] == 4 and ev["scenes"]["ss_1v1_defend"]["episodes"] == 2
        assert ev["episodes"] == 6
        for s in scenes:
            assert ev["scenes"][s]["scenario"] == s and {"goal_rate", "shots", "ball_won_share", "outcomes"} <= set(ev["scenes"][s])
        assert set(ev["scenes"]["ss_1v1_defend"]["outcomes"]) <= {"goal_against", "won_ball", "foul", "out_of_play", "time"}
    assert set(by_scene(last["eval"]["greedy"])) == set(scenes)
    assert last["eval"]["gate"]["line"].startswith(("GATE PASS D1a_shoot", "GATE FAIL D1a_shoot"))
    assert check_gate(cfg, by_scene(last["eval"]["greedy"]))[1] == last["eval"]["gate"]["line"]


def test_attack_duration_option():
    from gfootball.env import config as gfootball_config
    def duration(**opts):
        return gfootball_config.Config({"level": "ss_4v4_attack", **opts}).ScenarioConfig().game_duration
    assert duration() == smallsided.ATTACK_STEPS
    assert duration(ss_duration=1200) == 1200


def test_attack_drills_end_on_their_possession_even_before_we_ever_had_it():
    from outfield.env.scenarios import ends_on_possession_change
    assert ends_on_possession_change("ss_4v4_attack") and ends_on_possession_change("academy_pass_and_shoot_with_keeper")
    assert not ends_on_possession_change("ss_3v3_match")
    from outfield.env.env import OutfieldEnv
    env = OutfieldEnv("ss_4v4_attack", seed=2, ai_on_ball=False, sampler=None)
    try:
        assert env.attack_drill and not env.defend_drill
    finally:
        env.close()


def test_each_episode_of_an_engine_gets_a_new_engine_seed_and_a_reseed_replays():
    from outfield.env.env import OutfieldEnv
    env = OutfieldEnv("academy_pass_and_shoot_with_keeper", seed=1002, ai_on_ball=False, sampler=None)
    try:
        env.reset(seed=1002)
        seeds = [env._env.unwrapped._config["game_engine_random_seed"]]
        for _ in range(2):
            env.reset()
            seeds.append(env._env.unwrapped._config["game_engine_random_seed"])
        assert seeds[0] == 1002 and len(set(seeds)) == 3
        env.reset(seed=1002)
        again = [env._env.unwrapped._config["game_engine_random_seed"]]
        for _ in range(2):
            env.reset()
            again.append(env._env.unwrapped._config["game_engine_random_seed"])
        assert again == seeds, "a reseed replays the same seed sequence"
        env.reset(seed=1002)
        assert env._env.unwrapped._config["game_engine_random_seed"] == 1002, "a reseed starts over"
    finally:
        env.close()


def test_start_bands_pick_by_weight():
    import random
    rng = random.Random(0)
    bands = [[0.6, 0.85, 0.7], [0.3, 0.6, 0.3]]
    xs = [smallsided._draw(bands, rng) for _ in range(4000)]
    near = sum(x >= 0.6 for x in xs) / len(xs)
    assert all(0.3 <= x <= 0.85 for x in xs) and 0.67 < near < 0.73
    assert smallsided._draw([0.3, 0.6], rng) <= 0.6 and smallsided._draw(0.4, rng) == 0.4
    with pytest.raises(ValueError):
        smallsided._draw([[0.3, 0.6, 0.0]], rng)
    env = OutfieldEnv("ss_4v4_attack", seed=1, config={"ss_start_x": [[0.6, 0.85, 1.0], [0.3, 0.4, 0.0]]})
    try:
        for seed in (1, 2, 3):
            env.reset(seed=seed)
            assert 0.6 <= env.raw_list[0]["ball"][0] <= 0.85, "the bands reach the engine"
    finally:
        env.close()


def test_midfield_drill_plays_on_and_ends_at_the_thirds():
    from gfootball.env import config as gfootball_config
    sc = gfootball_config.Config({"level": "ss_4v4_midfield"}).ScenarioConfig()
    assert not sc.end_episode_on_possession_change and not sc.end_episode_on_out_of_play
    assert sc.end_episode_on_score and sc.game_duration == smallsided.MIDFIELD_STEPS
    assert is_midfield_drill("ss_4v4_midfield") and not is_midfield_drill("ss_4v4_attack")
    assert not is_full_match("ss_4v4_midfield")
    env = OutfieldEnv("ss_4v4_midfield", seed=1, fetch_first_touch=0.0)
    try:
        rng = np.random.default_rng(0)
        seen = {}
        for seed in range(1, 9):
            obs = env.reset(seed=seed)
            assert -1 / 3 - 0.01 <= env.raw_list[0]["ball"][0] <= 1 / 3 + 0.01, "starts in the middle third"
            theirs_played_on = False
            while True:
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                raw = info["raw"][0]
                theirs_played_on |= raw["ball_owned_team"] == 1 and not (term or trunc)
                if term or trunc:
                    break
            out = info["outcome"]
            seen[out] = seen.get(out, 0) + 1
            if out == "final_third":
                assert raw["ball"][0] >= 1 / 3 and rewards["final_third"][0] == 1.0
            elif out == "their_third":
                assert raw["ball"][0] <= -1 / 3 and raw["ball_owned_team"] == 1 and rewards["their_third"][0] == 1.0
            else:
                assert out in ("time", "goal_for", "goal_against"), out
        assert seen, seen
    finally:
        env.close()


def test_midfield_their_ball_and_final_third_needs_pass():
    env = OutfieldEnv("ss_4v4_midfield", seed=1, fetch_first_touch=1.0,
                      config={"ss_their_ball": 1.0, "final_third_needs_pass": True})
    try:
        rng = np.random.default_rng(0)
        for seed in (1, 2, 3):
            obs = env.reset(seed=seed)
            raw = env.raw_list[0]
            assert -1 / 3 - 0.05 <= raw["ball"][0] <= 1 / 3 + 0.05
            for _ in range(12):   # their carrier starts ~1 m off the ball, as ours does
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                if info["raw"][0]["ball_owned_team"] != -1:
                    break
            assert info["raw"][0]["ball_owned_team"] == 1, "their carrier takes the ball first"
            obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
            assert not info["overridden"][1:].any(), "no fetching once they have had it"
            assert (raw["right_team"][1:, 0] < raw["ball"][0] + 0.05).any(), "their attackers behind the ball"
            assert (raw["left_team"][1:, 0] < raw["ball"][0]).all(), "our defenders goal-side"
        for seed in range(4, 10):
            obs = env.reset(seed=seed)
            while True:
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                if term or trunc:
                    break
            if info["outcome"] == "final_third":
                assert env.reward_terms.att_completed >= 1, "a reach needs a completed pass"
    finally:
        env.close()


def test_their_start_x_gives_their_kickoffs_their_own_start():
    env = OutfieldEnv("ss_4v4_midfield", seed=1, config={
        "ss_their_ball": 0.5, "ss_start_x": [[0.15, 0.3333, 1.0]], "ss_their_start_x": [-0.05, 0.05]})
    try:
        xs = []
        for seed in range(1, 21):
            env.reset(seed=seed)
            xs.append(float(env.raw_list[0]["ball"][0]))
        ours = [x for x in xs if x >= 0.1]
        theirs = [x for x in xs if x < 0.1]
        assert ours and theirs and all(0.15 - 0.01 <= x <= 0.34 for x in ours)
        assert all(-0.06 <= x <= 0.06 for x in theirs), "their kick-offs use ss_their_start_x"
    finally:
        env.close()
