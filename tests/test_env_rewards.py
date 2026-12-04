"""outfield.env reward terms (rewards.py) on hand-built views, and through the wrapper."""

import numpy as np
import pytest

from outfield.env import rewards as rw

N = 11


def raw(ball=(0.0, 0.0), owner=0, mode=0, score=(0, 0), ours=((-1.0, 0.0), (0.0, 0.0)), player=1):
    return {"ball": np.array([*ball, 0.1]), "ball_owned_team": owner, "ball_owned_player": player,
            "game_mode": mode,
            "score": list(score), "left_team": np.array(ours, float)}


def present(n):
    p = np.zeros(N, bool)
    p[:n] = True
    return p


NAN = np.full(N, np.nan, np.float32)


def test_goal_is_the_same_per_agent_in_3v3_and_11v11_and_zero_for_absent():
    for n in (4, 11):
        r = rw.RewardTerms()(raw(), 0, present(n), +1, False, [], NAN)
        assert (r["goal"][:n] == 1.0).all() and not r["goal"][n:].any()
        assert set(r) == set(rw.KEYS)
        assert all(np.isfinite(v).all() and v.dtype == np.float32 for v in r.values())


def test_checkpoints_pay_once_per_episode_and_a_goal_pays_the_rest():
    t = rw.RewardTerms()
    p = present(4)
    total = 0.0
    for x in np.linspace(-0.5, 0.6, 30):  # our player carries the ball up the pitch
        total += t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1]
    got = total
    assert 0.0 < got < 1.0
    for x in np.linspace(0.6, -0.5, 10):  # carrying it back pays nothing more
        assert t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1] == 0.0
    assert t(raw((0.7, 0.0), owner=1), 1, p, 0, False, [], NAN)["checkpoint"][1] == 0.0, "their ball"
    rest = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["checkpoint"][1]
    assert got + rest == pytest.approx(1.0)
    t.reset()
    assert t(raw((0.6, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1] > 0, "reset: bands again"


def test_advance_rises_linearly_per_metre_pays_once_and_never_beats_a_goal():
    t = rw.RewardTerms()
    p = present(4)
    xs = np.linspace(-0.2, 0.95, 47)  # our player carries it from our half to near their goal
    paid = [t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] for x in xs]
    assert paid[0] == 0.0 and sum(paid[:5]) == 0.0, "nothing behind the centre spot"
    gains = np.array(paid[9:])  # equal steps past halfway: each pays more than the last, linearly
    assert (np.diff(gains) > 0).all()
    np.testing.assert_allclose(np.diff(gains), np.diff(gains)[0], rtol=1e-3)
    total = sum(paid)
    assert total == pytest.approx(0.95 ** 2, rel=1e-4) and total < 1.0
    for x in np.linspace(0.95, 0.0, 10):  # going back pays nothing, nor does their ball
        assert t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0
    assert t(raw((0.99, 0.0), owner=1), 1, p, 0, False, [], NAN)["advance"][1] == 0.0
    rest = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["advance"][1]
    assert total + rest == pytest.approx(rw.ADVANCE_TOTAL) and rw.ADVANCE_TOTAL <= 1.0
    t.reset()
    assert t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == pytest.approx(0.25)
    t.reset(raw((0.5, 0.0), owner=-1))  # a drill that starts deep: measured from the start
    assert t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0
    assert t(raw((0.6, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == pytest.approx(0.36 - 0.25)
    assert t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["advance"][1] == pytest.approx(1 - 0.36)
    assert t(raw((0.5, 0.3), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0, "wide is farther"


def test_progression_follows_the_possession_memory_and_resets_on_a_change():
    t = rw.RewardTerms()
    p = present(4)
    t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)
    # 5.44 m forward while the dribbler is between touches (raw owner -1, memory still ours):
    # held back, then paid on his next touch
    r = t(raw((0.1, 0.0), owner=-1), 0, p, 0, False, [], NAN)
    assert r["progression"][1] == 0.0
    r = t(raw((0.1, 0.0), owner=0), 0, p, 0, False, [], NAN)
    assert r["progression"][1] == pytest.approx(0.002 * 5.44, rel=1e-3)
    r = t(raw((0.3, 0.0), owner=1), 1, p, 0, False, [], NAN)  # they win it
    assert r["progression"][1] == 0.0
    r = t(raw((0.2, 0.0), owner=0), 0, p, 0, False, [], NAN)  # ours again: new baseline
    assert r["progression"][1] == 0.0
    r = t(raw((0.25, 0.0), owner=0), 0, p, 0, False, [], NAN)
    assert r["progression"][1] > 0


def test_progression_pays_a_completed_pass_but_not_a_punt():
    p = present(4)
    for end, paid in ((raw((0.4, 0.0), owner=0), True),            # a teammate receives it
                      (raw((0.4, 0.0), owner=1), False),           # they win it
                      (raw((0.4, 0.0), owner=-1, mode=4), False)):  # it goes out
        t = rw.RewardTerms()
        t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)
        flight = sum(t(raw((x, 0.0), owner=-1), 0, p, 0, False, [], NAN)["progression"][1]
                     for x in (0.1, 0.2, 0.3))
        assert flight == 0.0
        r = t(end, 1 if end["ball_owned_team"] == 1 else 0, p, 0, False, [], NAN)["progression"][1]
        assert r == (pytest.approx(0.002 * 0.4 * rw.X_M, rel=1e-3) if paid else 0.0)
        if not paid:  # nothing carried over into the next possession
            t(raw((0.4, 0.0), owner=0), 0, p, 0, False, [], NAN)
            assert t(raw((0.4, 0.0), owner=0), 0, p, 0, False, [], NAN)["progression"][1] == 0.0


def test_attack_fail_only_when_flagged():
    t = rw.RewardTerms()
    p = present(4)
    r = t(raw(), 0, p, 0, False, [], NAN, attack_failed=True)["attack_fail"]
    assert (r[:4] == rw.ATTACK_FAIL_PENALTY).all() and not r[4:].any()
    assert not t(raw(), 0, p, 0, False, [], NAN)["attack_fail"].any()


def test_turnover_only_in_our_third():
    t = rw.RewardTerms()
    p = present(4)
    t(raw((-0.5, 0.0)), 0, p, 0, False, [], NAN)
    assert t(raw((-0.5, 0.0), owner=1), 1, p, 0, False, [], NAN)["turnover"][1] == pytest.approx(-0.03)
    t.reset()
    t(raw((0.2, 0.0)), 0, p, 0, False, [], NAN)
    assert t(raw((0.2, 0.0), owner=1), 1, p, 0, False, [], NAN)["turnover"][1] == 0.0


def test_shot_quality_on_left_foot_only_and_xg_shape():
    t = rw.RewardTerms()
    p = present(4)
    pressed = [{"slot": 1, "button": "shot", "event": "pressed"}]
    left = [{"slot": 1, "button": "shot", "event": "left_foot"}]
    passed = [{"slot": 1, "button": "short_pass", "event": "left_foot"}]
    assert t(raw((0.8, 0.0)), 0, p, 0, False, pressed, NAN)["shot_quality"][1] == 0.0
    assert t(raw((0.8, 0.0)), 0, p, 0, False, passed, NAN)["shot_quality"][1] == 0.0
    near = t(raw((0.8, 0.0)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    far = t(raw((0.3, 0.0)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    wide = t(raw((0.8, 0.3)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    assert near > far > 0 and near > wide > 0
    assert rw.xg(43.4, 0.0) == pytest.approx(0.22, abs=0.03)  # 11 m, central


def test_result_at_the_whistle_and_duty_is_nan_safe():
    t = rw.RewardTerms()
    p = present(4)
    assert t(raw(score=(2, 1)), 0, p, 0, True, [], NAN)["result"][1] == 1.0
    assert t(raw(score=(1, 1)), 0, p, 0, True, [], NAN)["result"][1] == 0.0
    assert t(raw(score=(0, 1)), 0, p, 0, False, [], NAN)["result"][1] == 0.0, "only at the whistle"
    duty = np.array([np.nan, 1.0, 0.0, np.nan] + [1.0] * 7, np.float32)
    r = t(raw(), 0, p, 0, False, [], duty)["duty"]
    assert r[1] == rw.DUTY_BONUS and r[0] == r[2] == r[3] == 0.0 and not r[4:].any()


def test_chase_is_potential_based_toward_a_loose_ball():
    t = rw.RewardTerms()
    p = present(4)
    call = lambda r, terminal=False: t(r, 0, p, 0, False, [], NAN, terminal=terminal)["chase"][1]
    gk = (-1.0, 0.0)
    t.reset(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))       # loose, 10.88 m away
    assert t.phi == pytest.approx(-rw.CHASE_PER_M * 0.2 * rw.X_M)
    closer = call(raw((0.2, 0.0), owner=-1, ours=(gk, (0.1, 0.0))))  # 5.44 m nearer
    assert closer == pytest.approx(rw.CHASE_GAMMA * -rw.CHASE_PER_M * 0.1 * rw.X_M
                                   + rw.CHASE_PER_M * 0.2 * rw.X_M) and closer > 0.02
    away = call(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))    # and back again
    assert away < 0 and closer + away == pytest.approx(0.0, abs=1e-3), "a loop nets (almost) zero"
    call(raw((0.2, 0.0), owner=-1, ours=((0.2, 0.0), (0.0, 0.0))))  # keeper on the ball
    assert t.phi == pytest.approx(-rw.CHASE_PER_M * 0.2 * rw.X_M), "the keeper doesn't count"
    got = call(raw((0.2, 0.0), owner=0, ours=(gk, (0.19, 0.0))))     # we have it: phi = 0
    assert got > 0 and t.phi == 0.0
    assert call(raw((0.2, 0.0), owner=0, ours=(gk, (0.19, 0.0)))) == 0.0, "nothing while we hold it"
    assert call(raw((0.2, 0.0), owner=-1, mode=4, ours=(gk, (0.0, 0.0)))) == 0.0, "stoppage: phi = 0"
    t.reset(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))
    end = call(raw((0.5, 0.0), owner=-1, ours=(gk, (0.0, 0.0))), terminal=True)
    assert end == pytest.approx(rw.CHASE_PER_M * 0.2 * rw.X_M), "terminal: phi' = 0"


# --- pass and loose ---------------------------------------------------------------------------

PASS = [{"slot": 1, "button": "short_pass", "event": "left_foot"}]


def _pass_then(t, landing, flight=3, terminal=False, delta=0):
    """Slot 1 passes; the ball is loose for `flight` steps, then `landing` (a raw view)."""
    p = present(4)
    parts = [t(raw(owner=-1, player=-1), -1, p, 0, False, PASS, NAN)]
    parts += [t(raw(owner=-1, player=-1), -1, p, 0, False, [], NAN) for _ in range(flight - 1)]
    parts.append(t(landing, 0, p, delta, False, [], NAN, terminal=terminal))
    return parts


def test_pass_completed_failed_neutral_and_capped():
    t = rw.RewardTerms(); t.reset(raw(player=1))
    done = _pass_then(t, raw(owner=0, player=2))
    assert done[-1]["pass"][1] == pytest.approx(rw.PASS_COMPLETED)
    assert sum(r["pass"][1] for r in done[:-1]) == 0.0           # nothing until it lands
    assert t.passes == {"attempted": 1, "completed": 1, "failed": 0}
    for want in (rw.PASS_COMPLETED, 0.0):                         # the 2nd pays, the 3rd doesn't
        assert _pass_then(t, raw(owner=0, player=3))[-1]["pass"][1] == pytest.approx(want)
    assert t.passes["completed"] == 3
    # Failed: intercepted, out of play, or still in flight when the episode ends.
    for landing, terminal in ((raw(owner=1, player=1), True), (raw(owner=-1, player=-1, mode=4), True),
                              (raw(owner=-1, player=-1), True)):
        t = rw.RewardTerms(); t.reset(raw(player=1))
        assert _pass_then(t, landing, terminal=terminal)[-1]["pass"][1] == pytest.approx(rw.PASS_FAILED)
        assert t.passes["failed"] == 1
    # Neutral: the passer takes it back, or the pass ends in a goal.
    for landing, delta in ((raw(owner=0, player=1), 0), (raw(owner=-1, player=-1, score=(1, 0)), 1)):
        t = rw.RewardTerms(); t.reset(raw(player=1))
        assert _pass_then(t, landing, delta=delta, terminal=bool(delta))[-1]["pass"][1] == 0.0
        assert t.passes["completed"] == t.passes["failed"] == 0


def test_loose_ramps_to_its_cap_and_resets_on_possession_and_stoppages():
    p = present(4)
    t = rw.RewardTerms(); t.reset(raw(player=1))
    ramp = int(round(rw.LOOSE_RAMP_S / rw.STEP_S))
    pens = [t(raw(owner=-1, player=-1), -1, p, 0, False, [], NAN)["loose"][1] for _ in range(ramp + 5)]
    assert pens[0] == pytest.approx(rw.LOOSE_MAX / ramp)
    assert pens[ramp // 2 - 1] == pytest.approx(rw.LOOSE_MAX / 2)
    assert all(x == pytest.approx(rw.LOOSE_MAX) for x in pens[ramp - 1:])
    assert all(a > b for a, b in zip(pens[:ramp - 1], pens[1:ramp]))  # strictly more each step
    assert t(raw(owner=0, player=2), 0, p, 0, False, [], NAN)["loose"][1] == 0.0
    assert t(raw(owner=-1, player=-1), 0, p, 0, False, [], NAN)["loose"][1] == pytest.approx(pens[0])
    assert t(raw(owner=-1, player=-1, mode=3), 0, p, 0, False, [], NAN)["loose"][1] == 0.0
    assert t(raw(owner=-1, player=-1), 0, p, 0, False, [], NAN)["loose"][1] == pytest.approx(pens[0])


def test_loose_waits_for_our_first_touch_and_pauses_for_a_pass_in_flight():
    p = present(4)
    t = rw.RewardTerms(); t.reset(raw(owner=-1, player=-1))   # drill start: nobody has it
    assert all(t(raw(owner=-1, player=-1), -1, p, 0, False, [], NAN)["loose"][1] == 0.0 for _ in range(10))
    t(raw(owner=0, player=1), 0, p, 0, False, [], NAN)
    assert t(raw(owner=-1, player=-1), 0, p, 0, False, [], NAN)["loose"][1] < 0.0
    # A pass in flight is free for up to PASS_FLIGHT_S; after that the clock runs from zero.
    t = rw.RewardTerms(); t.reset(raw(player=1))
    flight = int(round(rw.PASS_FLIGHT_S / rw.STEP_S))
    parts = _pass_then(t, raw(owner=-1, player=-1), flight=flight + 3)
    assert all(r["loose"][1] == 0.0 for r in parts[:flight])
    assert parts[flight]["loose"][1] == pytest.approx(rw.LOOSE_MAX / (rw.LOOSE_RAMP_S / rw.STEP_S))


def test_loose_stops_at_a_goals_worth_per_episode():
    p = present(4)
    t = rw.RewardTerms(); t.reset(raw(player=1))
    pens = [t(raw(owner=-1, player=-1), -1, p, 0, False, [], NAN)["loose"][1] for _ in range(300)]
    assert sum(pens) == pytest.approx(rw.LOOSE_EPISODE_MAX)
    assert pens[-1] == 0.0 and min(pens) >= rw.LOOSE_MAX - 1e-9
    t.reset(raw(player=1))                                      # a new episode starts fresh
    assert t(raw(owner=-1, player=-1), -1, p, 0, False, [], NAN)["loose"][1] < 0.0


SHOT = [{"slot": 1, "button": "shot", "event": "left_foot"}]


def _on_target_run(steps):
    """steps: (raw view, kicks, delta, terminal) in order; returns the on_target and out paid per step."""
    t = rw.RewardTerms()
    t.reset(raw((0.6, 0.0), owner=0))
    p = present(2)
    got = [t(r, 0, p, delta, False, kicks, NAN, terminal=terminal) for r, kicks, delta, terminal in steps]
    return [g["on_target"][1] for g in got], [g["out"][1] for g in got], t


def test_on_target_pays_a_goal_a_keeper_save_and_a_save_behind():
    flight = (raw((0.8, 0.0), owner=-1), [], 0, False)
    kick = (raw((0.7, 0.0), owner=-1), SHOT, 0, False)
    on, out, t = _on_target_run([kick, flight, (raw((1.0, 0.0), owner=-1), [], +1, True)])
    assert on == [0.0, 0.0, rw.ON_TARGET] and not any(out), "a goal: on target, never out"
    assert t.shots == {"attempted": 1, "on_target": 1}
    on, out, _ = _on_target_run([kick, flight, (raw((0.98, 0.0), owner=1, player=0), [], 0, True)])
    assert on == [0.0, 0.0, rw.ON_TARGET] and not any(out), "their keeper has it"
    on, out, _ = _on_target_run([kick, flight, (raw((1.0, 0.1), owner=-1, mode=4), [], 0, True)])
    assert on == [0.0, 0.0, rw.ON_TARGET] and not any(out), "saved behind for a corner: not 'out'"


def test_on_target_needs_a_shot_and_pays_once_per_episode():
    p = present(2)
    t = rw.RewardTerms()
    t.reset(raw((0.6, 0.0), owner=0))
    caught = raw((0.98, 0.0), owner=1, player=0)
    assert t(caught, 1, p, 0, False, [], NAN, terminal=True)["on_target"][1] == 0.0, "no shot: a lost ball"
    t.reset(raw((0.6, 0.0), owner=0))
    lobbed = [{"slot": 1, "button": "high_pass", "event": "left_foot"}]
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, lobbed, NAN)
    assert t(caught, 1, p, 0, False, [], NAN, terminal=True)["on_target"][1] == 0.0, "a pass is not a shot"
    t.reset(raw((0.6, 0.0), owner=0))
    pressed = [{"slot": 1, "button": "shot", "event": "pressed"}]
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, pressed, NAN)
    assert t(caught, 1, p, 0, False, [], NAN, terminal=True)["on_target"][1] == 0.0, "pressed, never left the foot"
    t.reset(raw((0.6, 0.0), owner=0))
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    assert t(caught, 1, p, 0, False, [], NAN)["on_target"][1] == rw.ON_TARGET
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)          # a second shot on target
    assert t(caught, 1, p, 0, False, [], NAN)["on_target"][1] == 0.0, "only the first is paid"
    assert t.shots == {"attempted": 2, "on_target": 2}
    t.reset(raw((0.6, 0.0), owner=0))
    assert t.shots == {"attempted": 0, "on_target": 0}
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    assert t(caught, 1, p, 0, False, [], NAN)["on_target"][1] == rw.ON_TARGET, "reset: paid again"


def test_a_shot_stops_counting_when_we_have_the_ball_again_or_it_was_long_ago():
    p = present(2)
    caught = raw((0.98, 0.0), owner=1, player=0)
    t = rw.RewardTerms()
    t.reset(raw((0.6, 0.0), owner=0))
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    t(raw((0.75, 0.0), owner=0), 0, p, 0, False, [], NAN)            # a scuffed shot, ours again
    assert t(caught, 1, p, 0, False, [], NAN)["on_target"][1] == 0.0
    t.reset(raw((0.6, 0.0), owner=0))
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    for _ in range(int(rw.SHOT_FLIGHT_S / rw.STEP_S) + 1):
        t(raw((0.8, 0.0), owner=-1), 0, p, 0, False, [], NAN)
    assert t(caught, 1, p, 0, False, [], NAN)["on_target"][1] == 0.0, "the keeper picks up a dead ball"
    t.reset(raw((0.6, 0.0), owner=0))
    t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    assert t(raw((0.9, 0.0), owner=1, player=2), 1, p, 0, False, [], NAN)["on_target"][1] == 0.0, "a defender's block"


def test_out_only_when_a_drill_ends_with_the_ball_out_of_play():
    p = present(2)
    call = lambda r, delta=0, whistle=False, terminal=True, kicks=(): rw.RewardTerms()(
        r, 0, p, delta, whistle, list(kicks), NAN, terminal=terminal)["out"][1]
    assert call(raw((1.0, 0.3), owner=-1, mode=2)) == pytest.approx(rw.OUT_PENALTY), "wide: a goal kick"
    assert call(raw((0.5, 0.42), owner=-1, mode=5)) == pytest.approx(rw.OUT_PENALTY), "a throw-in"
    assert call(raw((1.0, 0.3), owner=-1, mode=4)) == pytest.approx(rw.OUT_PENALTY), "a corner without a shot"
    assert call(raw((1.0, 0.0), owner=-1, mode=1), delta=+1) == 0.0, "a goal is not 'out'"
    assert call(raw((0.98, 0.0), owner=1, player=0)) == 0.0, "the keeper took it in open play"
    assert call(raw((1.0, 0.3), owner=-1, mode=2), terminal=False) == 0.0, "matches play on"
    assert call(raw((1.0, 0.3), owner=-1, mode=2), whistle=True) == 0.0, "a final whistle during a stoppage"
    on, out, _ = _on_target_run([(raw((0.7, 0.0), owner=-1), SHOT, 0, False),
                                 (raw((1.0, 0.3), owner=-1, mode=2), [], 0, True)])
    assert not any(on) and out == [0.0, pytest.approx(rw.OUT_PENALTY)], "a shot wide: out, not on target"


PASS = [{"slot": 1, "button": "short_pass", "event": "left_foot"}]


def test_pass_first_pays_the_first_pass_only_and_charges_one_to_an_opponent():
    p = present(3)
    t = rw.RewardTerms()
    t.reset(raw((0.3, 0.0), owner=0))
    step = lambda r, kicks=(), terminal=False: t(r, 0, p, 0, False, list(kicks), NAN, terminal=terminal)["pass_first"][1]
    assert step(raw((0.3, 0.0), owner=-1), PASS) == 0.0, "in flight"
    assert step(raw((0.4, 0.1), owner=0, player=2)) == pytest.approx(rw.PASS_FIRST_COMPLETED)
    assert step(raw((0.4, 0.1), owner=-1), [{**PASS[0], "slot": 2}]) == 0.0
    assert step(raw((0.5, 0.0), owner=0, player=1)) == 0.0, "the second pass pays nothing"
    t.reset(raw((0.3, 0.0), owner=0))
    step(raw((0.3, 0.0), owner=-1), PASS)
    assert step(raw((0.5, 0.0), owner=1, player=1), terminal=True) == pytest.approx(rw.PASS_FIRST_TO_THEM)
    t.reset(raw((0.3, 0.0), owner=0))
    step(raw((0.3, 0.0), owner=-1), PASS)
    assert step(raw((0.5, 0.42), owner=-1, mode=5), terminal=True) == 0.0, "out of play is `out`, not this"
    t.reset(raw((0.3, 0.0), owner=0))
    step(raw((0.3, 0.0), owner=-1), PASS)
    assert step(raw((0.35, 0.0), owner=0, player=1)) == 0.0, "he took it back himself: neutral"
    step(raw((0.35, 0.0), owner=-1), PASS)
    assert step(raw((0.5, 0.1), owner=0, player=2)) == pytest.approx(rw.PASS_FIRST_COMPLETED), "still the first"


def test_lost_when_they_take_the_ball_but_not_for_a_save_or_the_ball_going_out():
    p = present(3)
    def last(r, kicks_before=(), failed=True):
        t = rw.RewardTerms()
        t.reset(raw((0.6, 0.0), owner=0))
        if kicks_before:
            t(raw((0.7, 0.0), owner=-1), 0, p, 0, False, list(kicks_before), NAN)
        return t(r, 1, p, 0, False, [], NAN, attack_failed=failed, terminal=True)
    tackled = last(raw((0.7, 0.0), owner=1, player=1))
    assert tackled["lost"][1] == pytest.approx(rw.LOST_PENALTY) and tackled["out"][1] == 0.0
    caught = last(raw((0.98, 0.0), owner=1, player=0))
    assert caught["lost"][1] == pytest.approx(rw.LOST_PENALTY), "the keeper collects a loose ball"
    saved = last(raw((0.98, 0.0), owner=1, player=0), SHOT)
    assert saved["lost"][1] == 0.0 and saved["on_target"][1] == rw.ON_TARGET, "a save is not a lost ball"
    blocked = last(raw((0.8, 0.0), owner=1, player=1), SHOT)
    assert blocked["lost"][1] == pytest.approx(rw.LOST_PENALTY) and blocked["on_target"][1] == 0.0
    wide = last(raw((1.0, 0.3), owner=-1, mode=2), SHOT)
    assert wide["lost"][1] == 0.0 and wide["out"][1] == pytest.approx(rw.OUT_PENALTY)
    assert last(raw((0.7, 0.0), owner=1, player=1), failed=False)["lost"][1] == 0.0, "matches play on"
    picked = last(raw((0.5, 0.0), owner=1, player=1), PASS)
    assert picked["lost"][1] + picked["pass_first"][1] == pytest.approx(rw.LOST_PENALTY + rw.PASS_FIRST_TO_THEM)


def test_drill_2_extras_stay_under_a_goal():
    most = rw.ON_TARGET * rw.ON_TARGET_PAID_MAX + rw.PASS_FIRST_COMPLETED + 0.3 * rw.ADVANCE_TOTAL
    assert most == pytest.approx(0.5) and most < 1.0


def test_on_target_range_scales_the_payment_by_shot_distance():
    p = present(2)
    caught = raw((0.98, 0.0), owner=1, player=0)

    def paid(ball, range_m):
        t = rw.RewardTerms(range_m)
        t.reset(raw((0.0, 0.0), owner=0))
        t(raw(ball, owner=-1), 0, p, 0, False, SHOT, NAN)
        return t(caught, 1, p, 0, False, [], NAN, terminal=True)["on_target"][1]

    assert paid((0.0, 0.0), None) == rw.ON_TARGET, "no range: full payment from anywhere"
    assert paid((0.0, 0.0), 27.2) == 0.0 and paid((0.5, 0.0), 27.2) == pytest.approx(0.0, abs=1e-6)
    assert paid((0.75, 0.0), 27.2) == pytest.approx(rw.ON_TARGET * 0.5), "13.6 m out: half"
    near, wide = paid((0.9, 0.0), 27.2), paid((0.9, 0.2), 27.2)
    assert near == pytest.approx(rw.ON_TARGET * 0.8) and 0.0 < wide < near, "wide of the goal counts as further"
    assert paid((0.75, 0.0), 16.5) == pytest.approx(rw.ON_TARGET * (1 - 13.6 / 16.5))
    assert paid((0.6, 0.0), 16.5) == 0.0, "21.8 m: outside a 16.5 m range"
    with pytest.raises(ValueError):
        rw.RewardTerms(0.0)
    t = rw.RewardTerms(27.2)                       # a goal from far still pays the goal; on_target scales
    t.reset(raw((0.0, 0.0), owner=0))
    t(raw((0.2, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    r = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN, terminal=True)
    assert r["goal"][1] == 1.0 and r["on_target"][1] == 0.0 and t.shots["on_target"] == 1


def test_hurry_decays_per_step_and_never_takes_more_than_its_total():
    p = present(2)
    t = rw.RewardTerms()
    t.reset(raw((0.5, 0.0), owner=0))
    paid = [t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["hurry"][1] for _ in range(200)]
    assert all(v < 0 for v in paid) and all(a < b for a, b in zip(paid, paid[1:])), "each step costs less"
    tau = rw.HURRY_TAU_S / rw.STEP_S
    for steps in (30, 100, 200):
        assert sum(paid[:steps]) == pytest.approx(rw.HURRY_TOTAL * (1 - np.exp(-steps / tau)), rel=1e-4)
    assert sum(paid[:30]) == pytest.approx(-0.052, abs=1e-3) and sum(paid) == pytest.approx(-0.173, abs=1e-3)
    assert rw.HURRY_TOTAL < sum(paid) < 0
    t.reset(raw((0.5, 0.0), owner=0))
    assert t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["hurry"][1] == pytest.approx(paid[0]), "reset restarts the clock"
    fast = rw.RewardTerms(None, 2.0)
    fast.reset(raw((0.5, 0.0), owner=0))
    quick = [fast(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["hurry"][1] for _ in range(30)]
    assert sum(quick) < sum(paid[:30]), "a shorter tau charges sooner"
    with pytest.raises(ValueError):
        rw.RewardTerms(None, 0.0)


def test_far_goal_cuts_a_goal_shot_from_outside_the_range():
    p = present(2)

    def goal_after_shot_from(ball, range_m=None, shoot=True):
        t = rw.RewardTerms(range_m)
        t.reset(raw((0.0, 0.0), owner=0))
        t(raw(ball, owner=-1), 0, p, 0, False, SHOT if shoot else [], NAN)
        for _ in range(40):                                   # a long flight: 4 s, past SHOT_FLIGHT_S
            t(raw((0.9, 0.0), owner=-1), 0, p, 0, False, [], NAN)
        r = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN, terminal=True)
        return r["goal"][1], r["far_goal"][1]

    assert goal_after_shot_from((0.3, 0.0)) == (1.0, pytest.approx(rw.FAR_GOAL)), "38 m: nets 0.3"
    assert goal_after_shot_from((0.8, 0.0)) == (1.0, 0.0), "10.9 m: a full goal"
    assert goal_after_shot_from((0.3, 0.0), shoot=False) == (1.0, 0.0), "no shot of ours: untouched"
    assert goal_after_shot_from((0.6, 0.0), 16.5)[1] == pytest.approx(rw.FAR_GOAL), "21.8 m is far for a 16.5 m range"
    assert goal_after_shot_from((0.6, 0.0), 27.2)[1] == 0.0
    t = rw.RewardTerms()                                       # no goal: nothing, however far the shot
    t.reset(raw((0.0, 0.0), owner=0))
    t(raw((0.2, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    assert t(raw((0.98, 0.0), owner=1, player=0), 1, p, 0, False, [], NAN, terminal=True)["far_goal"][1] == 0.0
    t.reset(raw((0.0, 0.0), owner=0))                          # the last shot decides, and reset clears it
    t(raw((0.2, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    t(raw((0.85, 0.0), owner=-1), 0, p, 0, False, SHOT, NAN)
    assert t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN, terminal=True)["far_goal"][1] == 0.0
    t.reset(raw((0.0, 0.0), owner=0))
    assert t.shot_dist is None
    assert 1.0 + rw.FAR_GOAL == pytest.approx(0.3)
