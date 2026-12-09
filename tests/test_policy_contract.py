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


def test_mid_match_handover():
    """Piece A (tests/test_moment_handover.py has the full checks): slots move AI <-> policy
    mid-game, handing nothing over changes nothing, a deferring policy plays as the AI, and the
    AI picks a handed-back player up within 1 s."""
    from manager.policy_contract import DeferAI, to_env_actions
    cfg = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    envs = [OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, ai_slots=range(1, 11),
                        ai_on_ball=False, config=dict(cfg)) for _ in range(3)]
    obs = [e.reset(seed=1) for e in envs]
    idle = {h: np.zeros(11, int) for h in HEADS}
    idle["power"] = np.zeros(11)
    slots = [5, 6, 7]
    rows = [[], [], []]
    for t in range(200):
        envs[0].step(idle)                                   # pure AI
        envs[1].set_policy_slots(())                         # handing nothing over
        envs[1].step(idle)
        envs[2].set_policy_slots(slots if t % 20 < 10 else ())   # a deferring policy, switched on and off
        out = DeferAI().act(obs[2], slots, np.zeros((11, 9), np.float32))
        check_actions(out, slots, envs[2].masks)
        obs[2] = envs[2].step(to_env_actions(out, slots))[0]
        for k, e in enumerate(envs):
            r = e.raw_list[0]
            rows[k].append(np.concatenate([np.ravel(r["left_team"]), np.ravel(r["ball"])]))
    assert np.array_equal(rows[0], rows[1]) and np.array_equal(rows[0], rows[2])
    e = envs[2]
    e.set_policy_slots([6])
    for _ in range(20):
        e.step(dict(idle, move=np.full(11, 1)))
    assert e._env.unwrapped._env.get_last_commands(True)[6][6] == 1   # ours
    e.set_policy_slots(())
    for _ in range(10):
        e.step(idle)
    assert e._env.unwrapped._env.get_last_commands(True)[6][6] == 0   # the AI's again
    for x in envs:
        x.close()
