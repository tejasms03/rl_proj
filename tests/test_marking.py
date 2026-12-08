"""Per-player marking orders (engine patch 2026-12-07, FootballEnvCore.set_marking).

Every player is the game's AI here (no agent). The oracle (get_oracle) shows whom each player
marks: 'marked_x/y' of our player = 'pos_x/y' (engine coordinates) of the opponent he marks.
"""

import numpy as np
import pytest

import gfootball.env as football_env
from gfootball.env.football_env_core import FootballEnvCore

C = {n: i for i, n in enumerate(FootballEnvCore.ORACLE_COLUMNS)}
MARKER, TARGET = 4, 2      # left CB -> right CF in 11_vs_11_stochastic


def _env(seed=1):
    env = football_env.create_environment(
        "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
        number_of_right_players_agent_controls=0,
        other_config_options={"game_engine_random_seed": seed,
                              "left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    env.reset()
    return env


def _marks(u, player, opponent):
    us, them = u.get_oracle("left"), u.get_oracle("right")
    return bool(us[player, C["marking"]]) and np.allclose(
        us[player, [C["marked_x"], C["marked_y"]]], them[opponent, [C["pos_x"], C["pos_y"]]])


def _share_marking(env, steps):
    u = env.unwrapped
    hits = n = 0
    for _ in range(steps):
        env.step([])
        if int(u._env._observation["game_mode"]) == 0:
            n += 1
            hits += _marks(u, MARKER, TARGET)
    return hits / max(n, 1)


def test_order_holds_and_clear_and_reset_remove_it():
    env = _env()
    try:
        u = env.unwrapped
        base = _share_marking(env, 300)
        u.set_marking("left", MARKER, TARGET)
        assert _marks(u, MARKER, TARGET)              # applied at once
        forced = _share_marking(env, 300)
        u.clear_marking("left")
        cleared = _share_marking(env, 300)
        env.reset()
        after_reset = _share_marking(env, 300)
    finally:
        env.close()
    # Team pressure may switch him onto the ball carrier until the next recompute (<= 400 ms).
    assert forced > 0.8, forced
    assert base < 0.5 and cleared < 0.5 and after_reset < 0.5, (base, cleared, after_reset)


def test_swap_keeps_the_opponent_covered_once():
    env = _env()
    try:
        u = env.unwrapped
        for _ in range(100):
            env.step([])
        u.set_marking("left", MARKER, TARGET)
        us = u.get_oracle("left")
        them = u.get_oracle("right")
        tx, ty = them[TARGET, C["pos_x"]], them[TARGET, C["pos_y"]]
        on_target = [i for i in range(11) if us[i, C["marking"]] and
                     np.allclose(us[i, [C["marked_x"], C["marked_y"]]], [tx, ty])]
        assert on_target == [MARKER]
    finally:
        env.close()


def test_bad_indices_are_refused():
    env = _env()
    try:
        u = env.unwrapped
        with pytest.raises(ValueError):
            u.set_marking("left", 11, 2)
        with pytest.raises(ValueError):
            u.set_marking("left", 4, 11)
        u.set_marking("left", 4, -1)                  # removing a missing order is fine
        u.clear_marking("right")
    finally:
        env.close()
