"""Shadow-AI engine patch (DAgger labels): asking the AI never changes the game (2026-12-05)."""
import numpy as np

from grf_tools.shadow_check import run


def test_shadow_off_by_default():
    _, sh, _ = run(3, 150, None, agents=False)
    assert not sh.any()


def test_shadow_on_ai_players_changes_nothing_and_copies_the_ai():
    pos0, _, _ = run(3, 150, 0, agents=False)
    pos2, sh2, _ = run(3, 150, 2, agents=False)
    assert np.array_equal(pos0, pos2)
    checks, agree = sh2[-1, :, :, 7].sum(), sh2[-1, :, :, 8].sum()
    assert checks > 0 and agree == checks


def test_shadow_on_agent_players_changes_nothing_and_answers():
    pos0, _, _ = run(3, 150, 0, agents=True)
    pos1, sh1, _ = run(3, 150, 1, agents=True)
    assert np.array_equal(pos0, pos1)
    assert (sh1[-1, 0, 1:, 5] > 0).all() and (sh1[-1, 0, 1:, 6] == 1).all()
    assert not sh1[-1, 1, :, 5].any()          # the right team (all AI) is not asked in mode 1
