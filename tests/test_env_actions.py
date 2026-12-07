"""outfield.env actions: analog movement, sticky toggles, masks, wind-up, AI hand-off."""

import math

import numpy as np
import pytest

from outfield.env import OutfieldEnv
from outfield.env import actions as act
from outfield.env import observation as ob


def _idle():
    z = np.zeros(11, dtype=int)
    return {"move": z.copy(), "speed": z.copy(), "ball": z.copy(), "defend": z.copy(),
            "power": np.zeros(11, np.float32)}


def test_direction_round_trip():
    for k in range(17):
        assert act.direction_index(*act.move_vector(k)) == k


@pytest.fixture(scope="module")
def env():
    e = OutfieldEnv("outfield_3v3", seed=1, ai_on_ball=False)
    yield e
    e.close()


def _pos(env, i):
    return np.asarray(env.raw_list[0]["left_team"][i][:2]) * ob.METRES


@pytest.mark.parametrize("k", [1, 3, 5, 7, 9, 11, 13, 15])
def test_analog_moves_where_asked(env, k):
    # Player 3 (right wing, away from the ball) walks 1 s in direction k.
    env.reset()
    start = _pos(env, 3)
    a = _idle()
    a["move"][3] = k
    for _ in range(10):
        env.step(a)
    moved = _pos(env, 3) - start
    heading = math.degrees(math.atan2(moved[1], moved[0]))
    target = (k - 1) * 22.5
    assert np.linalg.norm(moved) > 1.5
    assert abs((heading - target + 180) % 360 - 180) <= 12


def test_sprint_and_pressure_are_toggled(env):
    env.reset()
    a = _idle()
    a["speed"][3] = 1  # sprint
    env.step(a)
    held = dict(zip(act.STICKY, env.raw_list[3]["sticky_actions"]))
    assert held["sprint"] == 1
    a["speed"][3] = 0
    env.step(a)
    held = dict(zip(act.STICKY, env.raw_list[3]["sticky_actions"]))
    assert held["sprint"] == 0


def test_masks():
    e = OutfieldEnv("outfield_3v3", seed=2)
    try:
        obs = e.reset()
        m = obs["masks"]
        # Keeper left to the AI: nothing to choose for slot 0.
        for name in m:
            assert m[name][0, 0] and not m[name][0, 1:].any(), name
        # Wingers are far from the ball: no kicks. We have it: no defending.
        assert not m["ball"][2, 1:].any() and not m["ball"][3, 1:].any()
        assert not m["defend"][1:4, 1:].any()
    finally:
        e.close()
    k = OutfieldEnv("outfield_3v3", seed=2, keeper="agent")
    try:
        obs = k.reset()
        m = obs["masks"]
        assert m["move"][0].all()
        # The keeper's set (agreed with G): walk / sprint, passes only, no defensive actions.
        assert m["speed"][0].tolist() == [True, True, False]
        assert not m["ball"][0, 4:].any(), "no shot, curl shot, chip or through ball"
        assert m["defend"][0].tolist() == [True, False, False, False, False]
        # Even while they have the ball and it is at his feet.
        raw =dict(k.raw_list[0], ball=np.asarray(k.raw_list[0]["left_team"][0]).tolist() + [0.1],
                   ball_owned_team=1, ball_owned_player=1)
        m2 = act.masks(raw, 1, k.present, keeper_agent=True, strict_kick_mask=False)
        assert m2["ball"][0, 1:4].all() and not m2["ball"][0, 4:].any()
        assert m2["defend"][0].tolist() == [True, False, False, False, False]
        assert m2["defend"][1].all(), "outfield players keep every defensive action"
        # Strict kick mask (default): not while they have it; passes once it is his own.
        assert not act.masks(raw, 1, k.present, keeper_agent=True)["ball"][0, 1:].any()
        own = dict(raw, ball_owned_team=0, ball_owned_player=0)
        m3 = act.masks(own, 0, k.present, keeper_agent=True)
        assert m3["ball"][0, 1:4].all() and not m3["ball"][0, 4:].any()
    finally:
        k.close()


def _raw_two_near_ball(team, player):
    """Players 1 and 2 both 1 m from a still ball; the others far away."""
    left = np.full((11, 2), -0.9)
    left[1], left[2] = [0.0, 0.0], [0.0, 1.0 / 83.6 * 2]   # 2 m apart, ball between them
    return {"left_team": left.tolist(), "ball": [0.0, 1.0 / 83.6, 0.1],
            "ball_direction": [0.0, 0.0, 0.0], "ball_owned_team": team, "ball_owned_player": player}


def test_strict_kick_mask_needs_own_or_loose_ball():
    present = np.ones(11, bool)
    loose = act.ball_kickable(_raw_two_near_ball(-1, -1), present)
    assert loose[1] and loose[2] and not loose[3:].any(), "a loose ball: anyone within reach"
    mine = act.ball_kickable(_raw_two_near_ball(0, 1), present)
    assert mine[1] and not mine[2], "a teammate's ball is not mine to kick"
    assert not act.ball_kickable(_raw_two_near_ball(1, 4), present).any(), "theirs: no kicks"
    # The earlier mask allowed all three (any ball within reach).
    for team, player in ((-1, -1), (0, 1), (1, 4)):
        assert act.ball_reachable(_raw_two_near_ball(team, player), present)[[1, 2]].all()
        m = act.masks(_raw_two_near_ball(team, player), max(team, 0), present, False,
                      strict_kick_mask=False)
        assert m["ball"][[1, 2], 1:].all()


def test_kick_waits_for_the_wind_up(env):
    # Our midfielder walks onto the ball, then the policy presses a short pass:
    # he stays on our control until the ball has left his foot.
    env.reset()
    a = _idle()
    a["move"][1] = 1  # toward their goal, onto the ball
    for _ in range(30):
        _, _, term, trunc, info = env.step(a)
        if env.raw_list[0]["ball_owned_team"] == 0 and env.raw_list[0]["ball_owned_player"] == 1:
            break
    else:
        pytest.fail("midfielder never reached the ball")
    a["ball"][1] = act.BALL.index("short_pass")
    a["power"][1] = 0.4
    _, _, _, _, info = env.step(a)
    assert any(e["event"] == "pressed" and e["slot"] == 1 for e in info["kicks"])
    a["ball"][1] = 0
    events, held = [], 0
    for _ in range(15):
        _, _, term, trunc, info = env.step(a)
        events += info["kicks"]
        held += int(info["overridden"][1])
        if term or trunc:
            break
    assert any(e["event"] == "left_foot" and e["slot"] == 1 for e in events)
    assert held >= 1, "the policy's next choices were held back during the wind-up"


def test_ai_plays_the_ball():
    e = OutfieldEnv("outfield_3v3", seed=1, ai_on_ball=True)
    try:
        # Only a player who *has* the ball is handed over: loose balls stay the
        # policy's job, so the midfielder walks onto it himself.
        e.reset()
        a = _idle()
        a["move"][1] = 1
        seen = 0
        for _ in range(60):
            raw = e.raw_list[0]  # the state the command is computed from
            carrier = int(raw["ball_owned_player"]) if raw["ball_owned_team"] == 0 else None
            _, _, term, trunc, info = e.step(a)
            if carrier:
                assert info["overridden"][carrier]
                seen += 1
            assert info["overridden"][0]  # keeper is the game's AI
            if term or trunc:
                break
        assert seen > 0
    finally:
        e.close()


# --- rule masks borrowed from OpenRL (plan F1b, 2026-12-06) -------------------------------------

def _rule_raw(ball=(0.0, 0.0), owner=(1, 5), mode=0, ours=None):
    left = np.array([[-1.0, 0.0]] + [[-0.6 + 0.1 * i, 0.0] for i in range(10)]) if ours is None else ours
    return {"left_team": np.asarray(left, float), "ball": np.array([*ball, 0.1]),
            "ball_direction": np.zeros(3), "ball_owned_team": owner[0], "ball_owned_player": owner[1],
            "game_mode": mode}


def _m(raw, rules, possession=1):
    counts = {}
    m = act.masks(raw, possession, np.ones(11, bool), False, rules=rules, rule_counts=counts)
    return m, counts


def test_no_rules_gives_todays_masks_and_unknown_rules_fail():
    raw = _rule_raw()
    plain = act.masks(raw, 1, np.ones(11, bool), False)
    same, counts = _m(raw, ())
    assert all((plain[h] == same[h]).all() for h in plain) and counts == {}
    with pytest.raises(ValueError):
        _m(raw, ("nope",))


def test_shot_zone_only_near_their_goal():
    ours = np.array([[-1.0, 0.0]] + [[0.0, 0.0]] * 10)
    ours[1] = [0.5, 0.0]                                   # in the zone, on the ball
    ours[2] = [0.2, 0.0]                                   # too far out, near a loose ball
    raw_in = _rule_raw(ball=(0.5, 0.0), owner=(0, 1), ours=ours)
    m, c = _m(raw_in, ("shot_zone",), possession=0)
    assert m["ball"][1, 4:7].all() and c.get("shot_zone", 0) == 0
    raw_out = _rule_raw(ball=(0.2, 0.0), owner=(-1, -1), ours=ours)
    m, c = _m(raw_out, ("shot_zone",), possession=0)
    assert not m["ball"][2, 4:7].any() and m["ball"][2, 1:4].all() and c["shot_zone"] >= 1


def test_slide_only_close_to_the_ball():
    ours = np.array([[-1.0, 0.0]] + [[-0.6 + 0.1 * i, 0.0] for i in range(10)])
    ours[3] = [0.02, 0.0]                                  # 1.1 m from the ball
    m, _ = _m(_rule_raw(ball=(0.0, 0.0), owner=(1, 5), ours=ours), ("slide_near",))
    assert m["defend"][3, 3] and not m["defend"][1, 3] and m["defend"][1, 1]


def test_recover_forces_a_sprint_back_for_a_beaten_last_defender():
    ours = np.array([[-1.0, 0.0]] + [[0.3, 0.1 * i - 0.4] for i in range(10)])
    ours[1] = [0.1, 0.0]                                   # deepest outfield player, ahead of the ball
    ours[2] = [0.2, 0.1]                                   # second deepest: 1 deeper than him
    raw = _rule_raw(ball=(-0.3, 0.0), owner=(1, 5), ours=ours)
    m, c = _m(raw, ("recover",))
    back = np.zeros(17, bool)
    back[[7, 8, 9, 10, 11]] = True                         # 180° ± 45°: toward our goal
    assert (m["move"][1] == back).all() and (m["move"][2] == back).all()
    assert m["speed"][1].tolist() == [False, True, False]
    assert m["move"][3].all(), "a third player with 2 deeper is free"
    assert c["recover"] == 2
    m, _ = _m(_rule_raw(ball=(-0.3, 0.0), owner=(0, 4), ours=ours), ("recover",), possession=0)
    assert m["move"][1].all(), "not when we have the ball"
    m, _ = _m(_rule_raw(ball=(-0.3, 0.0), owner=(1, 5), mode=3, ours=ours), ("recover",))
    assert m["move"][1].all(), "not in a set piece"


def test_leash_pulls_a_far_player_toward_the_ball():
    ours = np.array([[-1.0, 0.0]] + [[0.0, 0.0]] * 10)
    ours[4] = [-0.9, 0.0]                                  # 0.9 raw behind the ball
    m, c = _m(_rule_raw(ball=(0.0, 0.0), owner=(1, 5), ours=ours), ("leash",))
    toward = np.zeros(17, bool)
    toward[[16, 15, 1, 2, 3]] = True                       # 0° ± 45°: toward their goal = the ball
    assert (m["move"][4] == toward).all() and m["speed"][4].tolist() == [False, True, False]
    assert c["leash"] == 1


def test_touchline_never_lets_a_player_leave_the_pitch():
    ours = np.array([[-1.0, 0.0]] + [[0.0, 0.0]] * 10)
    ours[5] = [0.2, 0.41]                                  # raw y +0.41: the bottom line (team frame y < 0)
    ours[6] = [0.98, -0.1]                                 # by their goal line
    m, c = _m(_rule_raw(ball=(0.0, 0.0), owner=(1, 5), ours=ours), ("touchline",))
    for i, (dx_sign, dy_sign) in ((5, (0, -1)), (6, (1, 0))):
        allowed = np.flatnonzero(m["move"][i])
        for k in allowed:
            vx, vy = act.move_vector(int(k))
            assert vx * dx_sign <= 1e-9 and vy * dy_sign <= 1e-9
        assert m["move"][i, 0], "standing still stays allowed"
    assert c["touchline"] == 2


def test_press_near_lets_only_the_two_nearest_press_and_nobody_call_the_keeper():
    ours = np.array([[-1.0, 0.0]] + [[-0.6 + 0.1 * i, 0.3] for i in range(10)])
    ours[7] = [0.01, 0.0]                                  # nearest the ball
    ours[2] = [-0.05, 0.02]                                # second nearest, 3.2 m away
    m, c = _m(_rule_raw(ball=(0.0, 0.0), owner=(1, 5), ours=ours), ("press_near", "slide_near"))
    for i in range(1, 11):
        assert not m["defend"][i, 2] and not m["defend"][i, 4], "team pressure / keeper rush"
        assert m["defend"][i, 1] == (i in (2, 7)), i
    assert m["defend"][7, 3] and not m["defend"][2, 3], "sliding: nearest two and within 2.7 m"
    assert c["press_near"] == 10
    m, c = _m(_rule_raw(ball=(0.0, 0.0), owner=(0, 7), ours=ours), ("press_near",), possession=0)
    assert c.get("press_near", 0) == 0, "with our ball defend has only 'none' anyway"


def test_every_row_keeps_a_legal_choice_with_all_rules():
    rng = np.random.default_rng(0)
    for _ in range(200):
        ours = np.column_stack([rng.uniform(-1.05, 1.05, 11), rng.uniform(-0.45, 0.45, 11)])
        owner = [(-1, -1), (0, int(rng.integers(1, 11))), (1, 3)][int(rng.integers(3))]
        raw = _rule_raw(ball=tuple(rng.uniform(-1, 1, 2) * [1, 0.42]), owner=owner, ours=ours)
        m, _ = _m(raw, act.RULES, possession=max(owner[0], 0))
        for h in m:
            assert m[h].any(axis=1).all(), h
