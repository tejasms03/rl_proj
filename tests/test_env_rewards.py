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


def test_approach_is_potential_based_toward_their_goal_and_ending_is_not_free():
    t = rw.RewardTerms()
    p = present(2)
    call = lambda r, delta=0, terminal=False: t(r, 0, p, delta, False, [], NAN,
                                                terminal=terminal)["approach"][1]
    phi = lambda x: rw.APPROACH_TOTAL * max(0.0, x)  # on the centre line, p = x (0 behind halfway)
    t.reset(raw((0.5, 0.0), owner=0))
    assert t.approach_phi == pytest.approx(phi(0.5))
    fwd = call(raw((0.6, 0.0), owner=0))                                 # 5.44 m nearer
    assert fwd == pytest.approx(rw.APPROACH_GAMMA * phi(0.6) - phi(0.5)) and fwd > 0.09
    back = call(raw((0.5, 0.0), owner=-1))                               # whoever has it
    assert back < 0 and fwd + back == pytest.approx((rw.APPROACH_GAMMA - 1) * (phi(0.5) + phi(0.6))), \
        "a loop nets only the discount (gamma - 1) x (phi + phi')"
    assert call(raw((-0.3, 0.0), owner=1)) == pytest.approx(-phi(0.5)), "behind halfway: p = 0"
    t.reset(raw((0.5, 0.0), owner=0))
    end = call(raw((0.7, 0.0), owner=1), terminal=True)                  # lost it 16 m out
    assert end == pytest.approx(rw.APPROACH_GAMMA * phi(0.7) - phi(0.5)), "phi' stays real"
    t.reset(raw((0.5, 0.0), owner=0))
    goal = call(raw((0.0, 0.0), owner=-1), delta=+1, terminal=True)      # kick-off spot after it
    assert goal == pytest.approx(rw.APPROACH_GAMMA * rw.APPROACH_TOTAL - phi(0.5)), "a goal is p = 1"
    assert rw.RewardTerms()(raw((0.5, 0.0)), 0, p, 0, False, [], NAN)["approach"][1] == 0.0, \
        "no reset view: the first step only sets phi"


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
    assert done[-1]["pass"][1] == pytest.approx(rw.PASS_COMPLETED) and done[-1]["pass_fail"][1] == 0.0
    assert sum(r["pass"][1] for r in done[:-1]) == 0.0           # nothing until it lands
    assert t.passes == {"attempted": 1, "completed": 1, "failed": 0}
    for want in (rw.PASS_COMPLETED, 0.0):                         # the 2nd pays, the 3rd doesn't
        assert _pass_then(t, raw(owner=0, player=3))[-1]["pass"][1] == pytest.approx(want)
    assert t.passes["completed"] == 3
    # Failed: intercepted, out of play, or still in flight when the episode ends.
    for landing, terminal in ((raw(owner=1, player=1), True), (raw(owner=-1, player=-1, mode=4), True),
                              (raw(owner=-1, player=-1), True)):
        t = rw.RewardTerms(); t.reset(raw(player=1))
        last = _pass_then(t, landing, terminal=terminal)[-1]
        assert last["pass_fail"][1] == pytest.approx(rw.PASS_FAILED) and last["pass"][1] == 0.0
        assert t.passes["failed"] == 1
    # Neutral: the passer takes it back, or the pass ends in a goal.
    for landing, delta in ((raw(owner=0, player=1), 0), (raw(owner=-1, player=-1, score=(1, 0)), 1)):
        t = rw.RewardTerms(); t.reset(raw(player=1))
        last = _pass_then(t, landing, delta=delta, terminal=bool(delta))[-1]
        assert last["pass"][1] == 0.0 and last["pass_fail"][1] == 0.0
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


def test_hold_starts_after_its_free_time_ramps_caps_and_resets_on_a_kick():
    p = present(4)
    t = rw.RewardTerms(); t.reset(raw(player=1))
    on = raw(ball=(0.0, 0.0), owner=0, player=1, ours=((-1.0, 0.0), (0.0, 0.0)))
    free = int(round(rw.HOLD_FREE_S / rw.STEP_S))
    ramp = int(round(rw.HOLD_RAMP_S / rw.STEP_S))
    pens = [t(on, 0, p, 0, False, [], NAN)["hold"][1] for _ in range(free + ramp + 5)]
    assert all(x == 0.0 for x in pens[:free])
    assert pens[free] == pytest.approx(rw.HOLD_MAX / ramp)
    assert all(x == pytest.approx(rw.HOLD_MAX) for x in pens[free + ramp - 1:])
    # A touch gap (owner nobody, ball at his feet) keeps the clock; a kick resets it.
    gap = raw(ball=(0.005, 0.0), owner=-1, player=-1, ours=((-1.0, 0.0), (0.0, 0.0)))
    assert t(gap, 0, p, 0, False, [], NAN)["hold"][1] == 0.0       # no penalty while loose...
    assert t(on, 0, p, 0, False, [], NAN)["hold"][1] == pytest.approx(rw.HOLD_MAX)  # ...clock kept
    t(gap, 0, p, 0, False, PASS, NAN)                               # the pass leaves his foot
    assert t(on, 0, p, 0, False, [], NAN)["hold"][1] == 0.0
    # Capped at a goal's worth per episode.
    t = rw.RewardTerms(); t.reset(raw(player=1))
    total = sum(t(on, 0, p, 0, False, [], NAN)["hold"][1] for _ in range(300))
    assert total == pytest.approx(rw.HOLD_EPISODE_MAX)
