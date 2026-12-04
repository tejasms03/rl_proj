"""The finishing drill fin_1v0 (outfield/env/finishing.py) through the wrapper."""

import numpy as np
import pytest

from outfield.env import OutfieldEnv, finishing, random_actions
from outfield.env import rewards as rw
from outfield.env.scenarios import counts, is_full_match


def test_registers_one_outfield_player_against_a_keeper():
    assert counts(finishing.NAME) == (2, 1)
    assert not is_full_match(finishing.NAME)


def test_starts_are_random_inside_the_box_and_replay_with_the_seed():
    env = OutfieldEnv(finishing.NAME, seed=1, ai_on_ball=False, sampler=None)
    try:
        starts = []
        for _ in range(8):
            obs = env.reset()
            raw = env.raw_list[0]
            ball, me = np.asarray(raw["ball"][:2]), np.asarray(raw["left_team"])[1, :2]
            assert obs["present"].sum() == 2 and len(raw["right_team"]) == 1
            assert finishing.START_X[0] - 1e-3 <= ball[0] <= finishing.START_X[1] + 1e-3
            assert finishing.START_Y[0] - 1e-3 <= ball[1] <= finishing.START_Y[1] + 1e-3
            assert ball[0] - me[0] == pytest.approx(finishing.GAP, abs=1e-2)
            assert me[1] == pytest.approx(ball[1], abs=1e-2)
            starts.append(tuple(np.round(ball, 4)))
        assert len(set(starts)) > 4, "a new spot every episode"
        env.reset(seed=1)
        again = tuple(np.round(env.raw_list[0]["ball"][:2], 4))
        assert again == starts[0], "the seed replays the first start"
    finally:
        env.close()


def test_fixed_start_and_episode_end():
    env = OutfieldEnv(finishing.NAME, seed=2, ai_on_ball=False, sampler=None,
                      config={"fin_x": 0.8, "fin_y": 0.0, "fin_duration": 60})
    try:
        obs = env.reset()
        assert tuple(np.round(env.raw_list[0]["ball"][:2], 2)) == (0.8, 0.0)
        rng = np.random.default_rng(0)
        for k in range(61):
            obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
            assert set(rewards) == {"score", *rw.KEYS}
            if term or trunc:
                break
        assert term or trunc, "ends by the time limit at the latest"
        assert info["outcome"] in ("goal_for", "out_of_play", "lost_ball", "time")
        assert (rewards["out"][1] != 0.0) == (info["outcome"] == "out_of_play" and term
                                             and rewards["on_target"][1] == 0.0)
    finally:
        env.close()
