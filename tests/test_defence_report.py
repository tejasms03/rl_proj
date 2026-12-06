"""mappo.defence_report: geometry, possession bookkeeping, and the paired_eval step hook."""

import os
from pathlib import Path

import numpy as np
import pytest

from mappo import defence_report as dr
from mappo import imitate_labels as il
from outfield.env import observation as ob

N = 11
CKPT = str(Path(__file__).resolve().parents[1] / "runs/3v2_attack/20261201_215850_s1/checkpoint.pt")


def test_lane_blocked_only_between_carrier_and_goal():
    car = np.array([0.0, 0.0])                            # goal centre at (-54.4, 0)
    assert dr.lane_blocked(np.array([[-20.0, 2.0]]), car)          # in the lane, 2 m off it
    assert not dr.lane_blocked(np.array([[-20.0, 5.0]]), car)      # 5 m off it
    assert not dr.lane_blocked(np.array([[10.0, 0.0]]), car)       # behind the carrier
    assert not dr.lane_blocked(np.zeros((0, 2)), car)


def test_defending_features():
    us = np.array([[-50.0, 0.0], [-45.0, 10.0], [-40.0, -10.0], [-30.0, 0.0], [-5.0, 1.0]])
    v = np.zeros_like(us)
    v[0] = [6.0, 0.0]                                    # one of five sprinting
    f = dr.defending_features(us, v, car_m=np.array([-4.0, 0.0]), ball_m=np.array([-4.0, 0.0]))
    assert f["nearest_m"] == pytest.approx(np.hypot(1, 1)) and f["within2"] == 1.0
    assert f["players_within10"] == 1 and f["goal_side"] == 5
    assert f["lane_blocked"] == 1.0                       # (-30, 0) sits on the lane
    assert f["back_line_m"] == pytest.approx(np.mean([-50, -45, -40, -30]) + 54.4)
    assert f["length_m"] == 45 and f["width_m"] == 20 and f["sprint_share"] == 0.2


def _raw(team, player=0, mode=0, score=(0, 0), ball=(0.0, 0.0, 0.1)):
    left = np.zeros((N, 2))
    left[:, 0] = np.linspace(-0.9, -0.1, N)              # behind the ball...
    left[10, 0] = 0.2                                    # ...but one ahead of it, running back
    direction = np.zeros((N, 2))
    direction[10, 0] = -0.002                            # -1.09 m/s
    right = np.zeros((N, 2))
    right[:, 0] = 0.05
    return {"game_mode": mode, "ball_owned_team": team, "ball_owned_player": player,
            "score": list(score), "ball": list(ball), "left_team": left.tolist(),
            "left_team_direction": direction.tolist(), "right_team": right.tolist()}


def _info(raw, sliding_new=()):
    cmd = np.zeros((N, 7), np.float32)
    for i in sliding_new:
        cmd[i, il.FT_COL] = il.FT["sliding"]
        cmd[i, il.N_COL] = 1
    return {"pitch": raw, "commands": cmd, "overridden": np.zeros(N, bool)}


def test_possessions_transition_goal_and_sliding():
    hook = dr.DefenceHook()
    e = {"seed": 1, "goals_against": 1, "goals_for": 0}
    present = np.ones(N, bool)
    steps = ([_info(_raw(0, 3))]                             # ours
             + [_info(_raw(1, 2))] * 3                       # theirs: from us, so transition
             + [_info(_raw(-1, -1))]                         # loose: still their possession
             + [_info(_raw(1, 2), sliding_new=(4,))]         # the AI slides (new choice)
             + [_info(_raw(0, 5))]                           # we win it back
             + [_info(_raw(1, 2))] * 2                       # theirs again
             + [_info(_raw(-1, -1, mode=1, score=(0, 1)))])  # goal against, kick-off
    for info in steps:
        hook(e, info, present, None)
    hook.finish([e])
    d = e["defence"]
    assert d["possessions"] == 2 and d["won"] == 1 and d["goal_against"] == 1 and d["match_end"] == 0
    assert d["defend_steps"] == 6 and d["open_steps"] == 9
    assert d["ai_sliding"] == 1
    assert d["goals_seen"] == 1 and d["pre_goal_steps"] == 6   # every defending step of the last 10 s
    m = dr.episode_metrics(e)
    assert m["ends_won"] == 0.5 and m["goal_side"] == 9 and m["transition_back_share"] == 1.0
    assert d["trans_ahead"] == 6                           # both possessions began by winning it from us


def test_student_defend_choices_count_only_when_they_reach_the_engine():
    hook = dr.DefenceHook()
    e = {"seed": 2, "goals_against": 0, "goals_for": 0}
    acts = {"defend": np.array([0, 1, 1, 3, 2, 0, 0, 0, 0, 0, 0])}
    info = _info(_raw(1, 2))
    info["overridden"][2] = True                              # slot 2's pressure didn't reach it
    hook(e, info, np.ones(N, bool), acts)
    d = e["defence"]
    assert (d["student_pressure"], d["student_sliding"], d["student_team_pressure"]) == (1, 1, 1)


def test_summarise_pairs_students_with_the_ai():
    def ep(seed, ga):
        e = {"seed": seed, "goals_against": ga, "goals_for": 0, "defence": dr.DefenceHook._zero()}
        return e
    s = dr.summarise({"ai": [ep(0, 1), ep(1, 0)], "copy": [ep(0, 3), ep(1, 2)]})
    assert s["minus_ai"]["copy"]["goals_against"]["mean"] == 2.0
    assert s["teams"]["ai"]["nearest_m"]["mean"] is None        # no defending steps: NaN, dropped


def test_distance_bins_and_owner_columns():
    assert dr._dist_bin(np.array([0.0, 5.0, 5.1, 15.0, 29.0, 31.0])).tolist() == [0, 0, 1, 1, 2, 3]
    assert dr.BALL_OWNER_COLS.stop - dr.BALL_OWNER_COLS.start == 3
    assert ob.ACTOR_LAYOUT["ball"].start <= dr.BALL_DIST_COL < ob.ACTOR_LAYOUT["ball"].stop


def test_step_hook_runs_once_per_live_step_and_changes_nothing():
    if not os.path.exists(CKPT):
        pytest.skip("student checkpoint not on this machine")
    from mappo import dagger_eval as de
    cfg, policy = de.load_student(CKPT)
    seeds = de.seed_list("gate", 3)
    calls = []
    with_hook = de.paired_eval(cfg, seeds, policy, n_envs=2,
                               step_hook=lambda e, info, present, acts: calls.append(
                                   (e["seed"], acts is None, "pitch" in info)))
    plain = de.paired_eval(cfg, seeds, policy, n_envs=2)
    assert with_hook == plain
    assert len(calls) == sum(e["steps"] for e in plain)
    assert all(not teacher and has_raw for _, teacher, has_raw in calls)
    teacher_calls = []
    de.paired_eval(cfg, seeds[:2], None, n_envs=2,
                   step_hook=lambda e, info, present, acts: teacher_calls.append(acts))
    assert teacher_calls and all(a is None for a in teacher_calls)
