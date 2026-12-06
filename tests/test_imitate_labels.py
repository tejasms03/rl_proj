"""mappo.imitate_labels: engine commands -> head labels, and DAgger burst bookkeeping."""

import numpy as np
import pytest

from mappo import imitate_labels as il
from outfield.env.actions import BALL, DEFEND, SPEED

N = 11
FT = il.FT


def _cmds(ft="movement", dx=1.0, dy=0.0, v=5.0, n=0, ext=0, use_move=1):
    c = np.zeros((N, 7), np.float32)
    c[:] = [FT[ft], use_move, dx, dy, v, n, ext]
    return c


def test_function_types_match_the_engine():
    from gfootball.env.football_env_core import FootballEnvCore
    assert il.FUNCTION_TYPES == FootballEnvCore.FUNCTION_TYPES
    assert il.COMMAND_COLUMNS == FootballEnvCore.COMMAND_COLUMNS


@pytest.mark.parametrize("dx,dy,k", [(1, 0, 1), (0, 1, 5), (-1, 0, 9), (0, -1, 13)])
def test_direction(dx, dy, k):
    assert (il.heads_from_commands(_cmds(), _cmds(dx=dx, dy=dy))["move"] == k).all()


def test_speed_and_idle():
    h = il.heads_from_commands(_cmds(), _cmds(v=8.0))
    assert (h["speed"] == SPEED.index("sprint")).all()
    h = il.heads_from_commands(_cmds(), _cmds(v=3.5))
    assert (h["speed"] == SPEED.index("close_control")).all()
    h = il.heads_from_commands(_cmds(), _cmds(v=5.0))
    assert (h["speed"] == SPEED.index("walk")).all()
    h = il.heads_from_commands(_cmds(), _cmds(v=0.0))
    assert (h["move"] == 0).all()


def test_kick_only_on_a_new_choice():
    h = il.heads_from_commands(_cmds(n=3), _cmds(ft="short_pass", n=4))
    assert (h["ball"] == BALL.index("short_pass")).all() and h["kick"].all() and h["new"].all()
    h = il.heads_from_commands(_cmds(ft="short_pass", n=4), _cmds(ft="short_pass", n=4))
    assert (h["ball"] == 0).all() and not h["kick"].any()
    h = il.heads_from_commands(_cmds(n=0), _cmds(ft="shot", n=1))
    assert (h["ball"] == BALL.index("shot")).all()


def test_sliding_and_unlabelled_ball_types():
    h = il.heads_from_commands(_cmds(n=0), _cmds(ft="sliding", n=1))
    assert (h["defend"] == DEFEND.index("sliding")).all()
    h = il.heads_from_commands(_cmds(n=0), _cmds(ft="header", n=1))
    assert (h["ball"] == 0).all() and not h["use"]["ball"].any() and h["use"]["move"].all()


def test_speed_unused_without_movement():
    h = il.heads_from_commands(_cmds(), _cmds(use_move=0))
    assert not h["use"]["speed"].any() and h["use"]["move"].all()


def test_external_is_an_error():
    with pytest.raises(AssertionError):
        il.heads_from_commands(_cmds(), _cmds(ext=1))
    rows = np.zeros(N, bool)
    rows[2] = True
    now = _cmds(ext=1)
    now[2, il.EXT_COL] = 0
    h = il.heads_from_commands(_cmds(), now, ai_rows=rows)      # only AI rows are checked
    assert h["use"]["move"].tolist() == rows.tolist()


# --- BurstTracker -------------------------------------------------------------------------

PRESENT = np.zeros((1, N), bool)
PRESENT[0, :4] = True


class Game:
    """One fake game: slot 2 is the student under test; others stay with the student."""

    def __init__(self):
        self.n = np.zeros(N)
        self.tr = il.BurstTracker(1)

    def step(self, requested=False, handed=False, choice=None, owner=(0, 1), done=False):
        req = np.zeros(N, bool)
        hand = np.zeros(N, bool)
        req[2], hand[2] = requested, handed
        c = _cmds()
        c[:, il.EXT_COL] = 1
        c[0, il.EXT_COL] = 0                                # keeper: the AI
        c[2, il.EXT_COL] = 0 if handed else 1
        if choice is not None:
            self.n[2] += 1
            c[2, il.FT_COL] = FT[choice]
        c[:, il.N_COL] = self.n
        info = {"teacher_requested": req, "teacher_handed": hand, "commands": c,
                "owner_before": owner, "owner": owner}
        return self.tr.update(PRESENT, [info], np.array([done]))


def test_no_label_before_the_first_fresh_choice_or_when_not_handed():
    g = Game()
    g.step()                                              # first step: no previous commands
    out = g.step(requested=True, handed=False)            # releasing a button
    assert not out["row"][0, 2]
    out = g.step(requested=True, handed=True)             # handed, but the command is old
    assert not out["row"][0, 2]
    out = g.step(requested=True, handed=True, choice="movement")
    assert out["row"][0, 2] and out["fresh_now"][0, 2] and out["burst_step"][0, 2] == 2
    out = g.step(requested=True, handed=True)             # same burst, no new choice: movement ok
    assert out["valid"]["move"][0, 2] and out["labels"]["ball"][0, 2] == 0
    out = g.step()                                        # burst over
    assert not out["row"][0, 2]
    rec = g.tr.pop_finished()
    assert rec == [{"steps": 4, "handoff_delay": 1, "fresh_delay": 1, "owned_at_request": False,
                    "first_label_step": 2, "first_label_owned": False,
                    "first_label_ball": "none"}]


def test_a_new_burst_needs_its_own_fresh_choice():
    g = Game()
    g.step()
    g.step(requested=True, handed=True, choice="movement")
    g.step()
    out = g.step(requested=True, handed=True)
    assert not out["row"][0, 2]


def test_ball_head_skipped_after_a_kick_across_bursts():
    g = Game()
    g.step()
    out = g.step(requested=True, handed=True, choice="short_pass", owner=(0, 2))
    assert out["valid"]["ball"][0, 2] and out["labels"]["ball"][0, 2] == BALL.index("short_pass")
    g.step()                                               # burst ends
    g.step(requested=True, handed=True, choice="movement")
    for _ in range(il.KICK_SKIP - 2):                      # steps 3..10 after the kick
        out = g.step(requested=True, handed=True)
        assert out["valid"]["move"][0, 2] and not out["valid"]["ball"][0, 2]
    out = g.step(requested=True, handed=True)              # 11 steps after the kick
    assert out["valid"]["ball"][0, 2]
    rec = g.tr.pop_finished()
    assert rec[0]["owned_at_request"] and rec[0]["first_label_owned"]
    assert rec[0]["first_label_ball"] == "short_pass"


def test_episode_end_clears_everything():
    g = Game()
    g.step()
    g.step(requested=True, handed=True, choice="short_pass")
    g.step(requested=True, handed=True, done=True)
    assert len(g.tr.pop_finished()) == 1
    out = g.step(requested=True, handed=True, choice="movement")   # new game's first step
    assert not out["row"][0, 2]
    assert g.tr.since_kick[0, 2] > il.KICK_SKIP           # the kick doesn't carry over
    assert g.tr.burst_step[0, 2] == 0                      # a new burst, opened this step


def test_broken_guarantee_aborts():
    g = Game()
    g.step()
    req = np.zeros(N, bool)
    req[2] = True
    c = _cmds()
    c[:, il.EXT_COL] = 1
    c[0, il.EXT_COL] = 0                                   # slot 2 handed but external = 1
    info = {"teacher_requested": req, "teacher_handed": req.copy(), "commands": c,
            "owner_before": (0, 1), "owner": (0, 1)}
    with pytest.raises(AssertionError, match="guarantee"):
        g.tr.update(PRESENT, [info], np.array([False]))
