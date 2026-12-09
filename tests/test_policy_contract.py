"""Moment-policy contract (docs/policies/CONTRACT.md). Run on both sides before building on it:
    PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py -q
"""
import numpy as np
import pytest

from manager.policy_contract import OBS_SIZE, FollowAI, check_actions
from outfield.env import HEADS, OutfieldEnv


def test_heads_and_obs_size():
    assert HEADS == {"move": 17, "speed": 3, "ball": 8, "defend": 5}
    env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, ai_slots=range(1, 11),
                      config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    obs = env.reset(seed=1)
    assert obs["actor"].shape == (11, OBS_SIZE)
    env.close()


def test_shadow_commands_available():
    env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, ai_slots=range(1, 11),
                      config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95,
                              "shadow_commands": 1})
    obs = env.reset(seed=1)
    u = env._env.unwrapped
    a = {h: np.zeros(11, int) for h in obs["masks"]}
    a["power"] = np.zeros(11)
    for _ in range(5):
        env.step(a)
    sh = u._env.get_shadow_commands(True)
    assert sh.shape[1] == 9 and sh.shape[0] >= 11
    env.close()


def test_reference_policy_output_passes_check():
    slots = [5, 6, 7]
    out = FollowAI().act({}, slots, np.zeros((11, 9), np.float32))
    check_actions(out, slots)
    bad = dict(out, move=np.array([0, 17, 0]))
    with pytest.raises(AssertionError):
        check_actions(bad, slots)


@pytest.mark.xfail(reason="NOT BUILT: OutfieldEnv ai_slots is fixed at construction "
                          "(outfield/env/env.py); a mid-match handover AI <-> policy is needed",
                   strict=True)
def test_mid_match_handover():
    env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, ai_slots=range(1, 11))
    env.reset(seed=1)
    assert hasattr(env, "set_policy_slots")
    env.close()
