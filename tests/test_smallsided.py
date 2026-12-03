"""Small-sided scenes (outfield/env/smallsided.py) through the wrapper, and a
2-update MAPPO smoke run on real games."""

import hashlib

import numpy as np
import pytest

from outfield.env import OutfieldEnv, random_actions, smallsided
from outfield.env.scenarios import counts, is_full_match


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
                assert set(bs) == {"touched", "loose", "heading", "passes"} and {"chase", "pass", "loose"} <= set(rewards)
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
