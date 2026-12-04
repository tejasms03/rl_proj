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
        m2 = act.masks(raw, 1, k.present, keeper_agent=True)
        assert m2["ball"][0, 1:4].all() and not m2["ball"][0, 4:].any()
        assert m2["defend"][0].tolist() == [True, False, False, False, False]
        assert m2["defend"][1].all(), "outfield players keep every defensive action"
    finally:
        k.close()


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


def test_no_dribble_holds_the_player_on_the_ball_but_lets_him_pass():
    e = OutfieldEnv("ss_3v2_attack", seed=1, ai_on_ball=False, fetch_first_touch=1.0, no_dribble=True)
    try:
        e.reset(seed=7)
        a = _idle()
        a["move"][1:4] = 1                                   # everyone asks to run at their goal
        carrier, steps_m, start = None, [], None
        for _ in range(60):
            raw = e.raw_list[0]                              # the state the command is made from
            before = np.asarray(raw["left_team"])[:, :2].copy()
            on = int(raw["ball_owned_player"]) if raw["ball_owned_team"] == 0 else None
            _, _, term, trunc, info = e.step(a)
            assert not (term or trunc)
            if on is None:
                continue
            carrier = on if carrier is None else carrier
            start = before if start is None else start
            assert on == carrier
            assert not info["executed"]["move"][on], "his move choice isn't executed while he holds it"
            steps_m.append(np.hypot(*((np.asarray(e.raw_list[0]["left_team"])[on, :2] - before[on]) * (54.4, 83.6))))
            # Players can't stop dead: he slows over ~4 steps (0.5 -> 0 m a step), then stands.
            if len(steps_m) >= 6 and max(steps_m[-3:]) < 0.05 and e.raw_list[0]["ball_owned_team"] == 0:
                break
        else:
            pytest.fail(f"he never stood still on the ball (metres per step: {np.round(steps_m, 2)})")
        others = [i for i in (1, 2, 3) if i != carrier]
        assert info["executed"]["move"][others].all()
        moved = np.hypot(*((np.asarray(e.raw_list[0]["left_team"])[:, :2] - start) * (54.4, 83.6)).T)
        assert (moved[others] > 1.0).all(), moved
        # A pass is still his to make, aimed by the move head.
        a["move"][carrier] = 5                               # 90°: up the screen
        a["ball"][carrier] = act.BALL.index("short_pass")
        a["power"][carrier] = 0.5
        _, _, _, _, info = e.step(a)
        assert info["executed"]["move"][carrier] and info["executed"]["ball"][carrier]
        a["ball"][carrier] = 0
        events = []
        for _ in range(15):
            _, _, term, trunc, info = e.step(a)
            events += info["kicks"]
            if term or trunc:
                break
        assert any(ev["event"] == "left_foot" and ev["slot"] == carrier for ev in events)
    finally:
        e.close()


# --- strike or miss: left_foot only for a real strike (KICK_STRIKE_REL_MS) ---------------------

_TO_UNITS = np.array([54.4, -83.6]) / 0.1          # m/s <- pitch units per step


def _hand_raw(owner, ball_mps=(0.0, 0.0), player_mps=(0.0, 0.0), n=4):
    """A hand-built raw view: our slot 1 at the ball, moving at player_mps, ball at ball_mps."""
    lt = np.zeros((n, 2))
    lt[1] = [0.2, 0.0]
    ltd = np.zeros((n, 2))
    ltd[1] = np.asarray(player_mps) / _TO_UNITS
    return {"ball_owned_team": owner[0], "ball_owned_player": owner[1], "left_team": lt,
            "left_team_direction": ltd, "ball": np.array([0.21, 0.0, 0.11]),
            "ball_direction": np.array([*(np.asarray(ball_mps) / _TO_UNITS), 0.0]),
            "sticky_actions": np.zeros(len(act.STICKY), int)}


def _press_then(ball_mps, player_mps=(0.0, 0.0), button="short_pass"):
    ad = act.Adapter(ai_on_ball=False)
    ad.reset()
    present = np.zeros(11, bool)
    present[:4] = True
    mask = {h: np.ones((11, k), bool) for h, k in act.HEADS.items()}
    a = _idle()
    a["ball"][1], a["move"][1], a["power"][1] = act.BALL.index(button), 5, 0.2
    on = _hand_raw((0, 1), (4.0, 0.0), player_mps)
    _, _, _, events = ad.commands([on] * 4, a, mask, present, 0)
    assert [e["event"] for e in events] == ["pressed"]
    a["ball"][1] = 0
    off = _hand_raw((-1, -1), ball_mps, player_mps)
    _, overridden, _, events = ad.commands([off] * 4, a, mask, present, 1)
    assert 1 not in ad.kicks and not overridden[1], "either way the kick is over"
    return [e for e in events if e["slot"] == 1]


@pytest.mark.parametrize("ball_mps, player_mps, want", [
    ((10.0, 3.0), (0.0, 0.0), "left_foot"),     # struck: 10.4 m/s away from a standing player
    ((3.7, 0.0), (0.0, 0.0), "missed"),         # a dribble touch rolling off (Test 1a-bis: 2.3-4.2)
    ((9.0, 0.0), (6.0, 0.0), "missed"),         # fast ball, but he runs with it: 3 m/s relative
    ((2.0, 6.0), (0.0, 0.0), "left_foot"),      # struck sideways: relative 6.3 >= 5.5
])
def test_ball_leaving_counts_as_a_kick_only_when_struck(ball_mps, player_mps, want):
    events = _press_then(ball_mps, player_mps)
    assert [e["event"] for e in events] == [want]
    rel = float(np.hypot(*(np.asarray(ball_mps) - np.asarray(player_mps))))
    assert events[0]["rel_speed"] == pytest.approx(rel, abs=1e-6)
    assert (rel >= act.KICK_STRIKE_REL_MS) == (want == "left_foot")
    assert events[0]["press_speed"] == pytest.approx(float(np.hypot(*player_mps)), abs=1e-6)


def _first_time(press_owner=(-1, -1), press_ball_mps=(1.0, 0.0), press_gap_m=0.54, strike_owner=(-1, -1),
                strike_ball_mps=(14.0, 2.0), steps=12):
    """Slot 1 presses shot at a loose ball (not his: the engine names no owner), which is then
    moving at strike_ball_mps on the next step. Returns the events per step after the press."""
    ad = act.Adapter(ai_on_ball=False)
    ad.reset()
    present = np.zeros(11, bool)
    present[:4] = True
    mask = {h: np.ones((11, k), bool) for h, k in act.HEADS.items()}
    a = _idle()
    a["ball"][1], a["move"][1], a["power"][1] = act.BALL.index("shot"), 1, 0.8
    before = _hand_raw(press_owner, press_ball_mps)
    before["ball"] = np.array([0.2 + press_gap_m / 54.4, 0.0, 0.11])
    _, _, _, events = ad.commands([before] * 4, a, mask, present, 0)
    assert [e["event"] for e in events] == ["pressed"]
    a["ball"][1] = 0
    out = []
    for step in range(1, steps + 1):
        after = _hand_raw(strike_owner, strike_ball_mps)
        after["ball"] = np.array([0.2 + (press_gap_m + step * 1.4) / 54.4, 0.0, 0.3])
        _, overridden, _, events = ad.commands([after] * 4, a, mask, present, step)
        out.append([e["event"] for e in events if e["slot"] == 1])
    return out


def test_first_time_strike_gets_its_own_event_and_changes_nothing_else():
    # Struck first time: he never "had" the ball, so no left_foot; one first_time event, and
    # the wind-up runs on to "expired" at 1 s exactly as it did before the event existed.
    out = _first_time()
    assert out[0] == ["first_time"] and out[1:9] == [[]] * 8 and out[9] == ["expired"]
    # Not a strike: a ball already flying past him, a ball out of reach when he pressed, their
    # ball, or a slow roll.
    for kw in (dict(press_ball_mps=(12.0, 0.0)), dict(press_gap_m=3.0), dict(strike_owner=(1, 0)),
               dict(strike_ball_mps=(3.0, 0.0))):
        assert "first_time" not in sum(_first_time(**kw), []), kw
    # He had the ball when he pressed: the ordinary path (left_foot / missed), never first_time.
    assert _first_time(press_owner=(0, 1))[0] == ["left_foot"]


def test_real_engine_first_time_shot_at_the_starting_ball():
    # ss_1v0: the ball starts loose ~1 m ahead of the attacker. Shot pressed at once: the engine
    # strikes it without ever naming him the owner.
    e = OutfieldEnv("ss_1v0_attack", seed=900_000, ai_on_ball=False, sampler=None, config={"ss_start_x": [0.6, 0.85]})
    try:
        seen = 0
        for seed in range(900_000, 900_006):
            obs = e.reset(seed=seed)
            events, owned_before, total = [], False, {}
            for _ in range(40):
                a = _idle()
                a["ball"][1], a["move"][1], a["power"][1] = (4 if obs["masks"]["ball"][1, 4] else 0), 1, 0.8
                owned_before |= e.raw_list[0]["ball_owned_team"] == 0 and not events
                obs, rewards, term, trunc, info = e.step(a)
                events += [ev for ev in info["kicks"] if ev["event"] in ("first_time", "left_foot")]
                for k in ("shot_on_target", "shot_wide", "out_off_us", "goal"):
                    total[k] = total.get(k, 0.0) + float(rewards[k][1])
                if term or trunc:
                    break
            if events and events[0]["event"] == "first_time" and not owned_before:
                seen += 1
                assert events[0]["button"] == "shot" and 5.0 < events[0]["dist_m"] < 25.0
                if info["outcome"] == "goal_for":
                    assert total["shot_on_target"] == 1.0 and total["goal"] == 1.0
                if info["outcome"] == "out_of_play":
                    assert total["shot_on_target"] + total["shot_wide"] == 1.0 and total["out_off_us"] == 0.0
        assert seen >= 3, "first-time shots are the usual way this drill starts"
    finally:
        e.close()


def test_rewards_ignore_a_missed_kick():
    from outfield.env import rewards as rw
    p = np.zeros(11, bool)
    p[:4] = True
    nan = np.full(11, np.nan, np.float32)
    view = {"ball": np.array([0.3, 0.0, 0.1]), "ball_owned_team": -1, "ball_owned_player": -1,
            "game_mode": 0, "score": [0, 0], "left_team": np.array([[-1.0, 0.0], [0.29, 0.0]])}
    for button in ("short_pass", "shot"):
        t = rw.RewardTerms()
        t.reset(dict(view, ball_owned_team=0, ball_owned_player=1))
        missed = [{"slot": 1, "button": button, "event": "missed"}]
        r = t(view, 0, p, 0, False, missed, nan)
        r_end = t(dict(view, ball_owned_team=1, ball_owned_player=1), 1, p, 0, False, [], nan, terminal=True)
        assert t.passes == {"attempted": 0, "completed": 0, "failed": 0}
        assert r["shot_quality"][1] == 0.0 and r["pass_fail"][1] == 0.0 and r_end["pass_fail"][1] == 0.0


def _support_env():
    return OutfieldEnv("ss_3v2_attack", seed=900_000, ai_on_ball=False, fetch_first_touch=1.0, sampler=None,
                       config={"ss_start_x": [0.0, 0.7], "ss_support": [0.03, 0.11], "ss_difficulty": 0.05})


@pytest.mark.parametrize("seed, want", [(900_000, "missed"), (900_001, "left_foot")])
def test_real_engine_strike_and_pre_strike_loss(seed, want):
    # Test 1a-bis: a short pass (power 0.2) pressed on the first step the fetched player has the
    # ball. Seed 900000: he is running 3.4 m/s, the ball rolls off as he turns to aim, never struck.
    # Seed 900001: struck at ~12 m/s and completed.
    e = _support_env()
    try:
        e.reset(seed=seed)
        events, pressed = [], False
        for _ in range(60):
            raw = e.raw_list[0]
            a = _idle()
            if not pressed and raw["ball_owned_team"] == 0:
                i = int(raw["ball_owned_player"])
                gap = (np.asarray(raw["left_team"][2]) - np.asarray(raw["left_team"][i]))[:2] * (54.4, -83.6)
                a["ball"][i], a["move"][i], a["power"][i] = 1, act.direction_index(*gap), 0.2
                pressed = True
            _, _, term, trunc, info = e.step(a)
            events += [ev["event"] for ev in info["kicks"] if ev["event"] != "pressed"]
            if events or term or trunc:
                break
        assert events == [want]
        attempted = e.reward_terms.passes["attempted"]
        assert attempted == (1 if want == "left_foot" else 0)
    finally:
        e.close()
