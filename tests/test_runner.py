"""Named attacking runner (engine patch 2026-12-08, FootballEnvCore.set_runner).

Every player is the game's AI (no agent). The oracle column 'attacking_run' flags the team's
current runner."""

import pytest

import gfootball.env as football_env
from gfootball.env.football_env_core import FootballEnvCore

RUN = FootballEnvCore.ORACLE_COLUMNS.index("attacking_run")
HOLDER = FootballEnvCore.ORACLE_COLUMNS.index("team_designated")
RUNNER = 10


def _env(seed=3):
    env = football_env.create_environment(
        "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
        number_of_right_players_agent_controls=0,
        other_config_options={"game_engine_random_seed": seed,
                              "left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    env.reset()
    return env


def _runners(env, steps, starts=None):
    """Runner slot at every step with a run on; `starts` gets (runner, named player was the
    team's ball holder at this or the previous step) for each run started."""
    u, seen, last, held_before = env.unwrapped, [], -1, False
    for _ in range(steps):
        env.step([])
        o = u.get_oracle("left")
        on = [i for i in range(11) if o[i, RUN] > 0]
        seen += on
        held = bool(o[RUNNER, HOLDER])
        who = on[0] if on else -1
        if starts is not None and who >= 0 and who != last:
            starts.append((who, held or held_before))
        last, held_before = who, held
    return seen


def test_named_runner_makes_every_run_and_reset_clears():
    env = _env()
    try:
        env.unwrapped.set_runner("left", RUNNER)
        starts = []
        named = _runners(env, 1500, starts)
        env.reset()
        after_reset = _runners(env, 1500)
    finally:
        env.close()
    assert named and named.count(RUNNER) > 0.5 * len(named), (named.count(RUNNER), len(named))
    # the AI picks someone else only while the named player is the one on the ball
    assert all(held for who, held in starts if who != RUNNER), starts
    assert set(after_reset) - {RUNNER}, set(after_reset)   # the AI picks others again


def test_bad_index_refused_and_minus_one_clears():
    env = _env()
    try:
        with pytest.raises(ValueError):
            env.unwrapped.set_runner("left", 11)
        env.unwrapped.set_runner("left", RUNNER)
        env.unwrapped.set_runner("left", -1)
        assert set(_runners(env, 1500)) - {RUNNER}
    finally:
        env.close()
