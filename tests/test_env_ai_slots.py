"""OutfieldEnv(ai_slots=...): chosen outfield players are played by the game's AI."""

import numpy as np
from outfield.env import OutfieldEnv
from outfield.env.actions import ACTION, TOGGLES, Adapter


def test_adapter_hands_ai_slots_to_the_game():
    ad = Adapter(ai_on_ball=False, keeper_agent=True, ai_slots=(2, 5))
    assert ad.ai_slots == {2, 5}
    assert Adapter(keeper_agent=False, ai_slots=(3,)).ai_slots == {0, 3}


def test_env_ai_slots_overridden_and_engine_gets_builtin_ai():
    env = OutfieldEnv("11_vs_11_easy_stochastic", seed=1, keeper="agent",
                      ai_slots=range(1, 11), sampler=None)
    obs = env.reset()
    for name, m in obs["masks"].items():
        assert not m[1:, 1:].any(), name                  # outfield: nothing to choose
    assert obs["masks"]["move"][0, 1:].any()              # the keeper still chooses
    rng = np.random.default_rng(0)
    for _ in range(30):
        a = {h: rng.integers(0, m.shape[1], 11) for h, m in obs["masks"].items()}
        a["power"] = rng.random(11)
        cmds, over, _, _ = env.adapter.commands(env.raw_list, a, env.masks, env.present, env.steps)
        ai_ok = {ACTION["builtin_ai"], ACTION["release_direction"]} | {ACTION[f"release_{t}"] for t in TOGGLES}
        for i in range(1, 11):
            assert isinstance(cmds[i], int) and cmds[i] in ai_ok, (i, cmds[i])
        assert over[1:].all()
        obs, _, term, trunc, info = env.step(a)
        assert info["overridden"][1:].all()
        if term or trunc:
            break
    env.close()
