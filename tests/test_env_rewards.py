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


# --- curriculum keys (2026-12-03): indicators, once per attack -----------------------------------

NEW = ("shot_on_target", "shot_wide", "out_off_us", "timeout", "pass_first", "lose_ball", "win_ball", "foul")
SHOT_K = [dict(slot=1, button="shot", event="left_foot")]
PASS_K = [dict(slot=1, button="short_pass", event="left_foot")]
P4 = present(4)
OURS = raw(ball=(0.5, 0.0), owner=0, player=1)                 # slot 1 on the ball, 27 m out
LOOSE = raw(ball=(0.6, 0.0), owner=-1, player=-1)
THEIRS = raw(ball=(0.6, 0.0), owner=1, player=2)               # one of their outfield players
KEEPER = raw(ball=(0.95, 0.0), owner=1, player=0)              # their keeper
GOAL_KICK = raw(ball=(0.93, 0.0), owner=-1, player=-1, mode=rw.GOAL_KICK)
THROW_THEIRS = raw(ball=(0.6, 0.43), owner=1, player=1, mode=rw.THROW_IN)
CORNER_OURS = raw(ball=(1.0, 0.42), owner=-1, player=-1, mode=rw.CORNER)


def run(steps, t=None):
    """steps: (raw view, kick events[, keyword args]) per step, the episode starting with
    slot 1 on the ball; returns (the new keys' values for slot 1 per step, the terms)."""
    if t is None:
        t = rw.RewardTerms()
        t.reset(OURS)
    out = []
    for view, kicks, *kw in steps:
        r = t(view, view["ball_owned_team"], P4, (kw[0] if kw else {}).get("delta", 0), False, kicks, NAN,
              **{k: v for k, v in (kw[0] if kw else {}).items() if k != "delta"})
        for k in NEW:
            assert not r[k][4:].any() and (r[k][:4] == r[k][1]).all(), f"{k}: a team term, zero for absent slots"
        out.append({k: float(r[k][1]) for k in NEW})
    return out, t


def fired(rows):
    """{key: [(step, value), ...]} for every non-zero value."""
    return {k: [(i, r[k]) for i, r in enumerate(rows) if r[k]] for k in NEW if any(r[k] for r in rows)}


def test_new_keys_are_silent_in_plain_play():
    rows, _ = run([(OURS, []), (LOOSE, []), (OURS, []), (LOOSE, []), (OURS, [])])
    assert fired(rows) == {}


def test_shot_on_target_goal_save_or_turned_behind_first_shot_of_the_attack_only():
    scored = raw(ball=(1.0, 0.0), owner=-1, player=-1, score=(1, 0))
    assert fired(run([(OURS, []), (LOOSE, SHOT_K), (LOOSE, []), (scored, [], {"delta": 1})])[0]) == {"shot_on_target": [(3, 1.0)]}
    # Saved: their keeper is next on it. On target, and not a lost ball.
    assert fired(run([(LOOSE, SHOT_K), (LOOSE, []), (KEEPER, []), (KEEPER, [])])[0]) == {"shot_on_target": [(2, 1.0)]}
    # Turned behind for a corner to us: on target, not wide.
    assert fired(run([(LOOSE, SHOT_K), (CORNER_OURS, [])])[0]) == {"shot_on_target": [(1, 1.0)]}
    # Blocked by an outfield player: nothing (not on target, not a lost ball).
    assert fired(run([(LOOSE, SHOT_K), (THEIRS, [])])[0]) == {}
    # A goal without a struck shot pays nothing; nor does the attack's second shot.
    assert fired(run([(OURS, []), (scored, [], {"delta": 1})])[0]) == {}
    post = raw(ball=(0.9, 0.0), owner=0, player=2)                       # off the post, to our other player
    assert fired(run([(LOOSE, SHOT_K), (post, []), (LOOSE, [dict(slot=2, button="shot", event="left_foot")]),
                      (scored, [], {"delta": 1})])[0]) == {}


def test_shot_wide_is_not_out_off_us_and_fires_on_the_stoppage_step_only():
    for stop in (GOAL_KICK, THROW_THEIRS, raw(ball=(-1.0, 0.42), owner=-1, player=-1, mode=rw.CORNER)):
        rows, _ = run([(OURS, []), (LOOSE, SHOT_K), (LOOSE, []), (stop, []), (stop, [])])
        assert fired(rows) == {"shot_wide": [(3, 1.0)]}
    # The shooter still "on" the ball for a moment after striking it doesn't cancel the shot.
    assert fired(run([(OURS, SHOT_K), (OURS, []), (LOOSE, []), (GOAL_KICK, [])])[0]) == {"shot_wide": [(3, 1.0)]}
    # A second shot of the attack that goes out is wide too.
    post = raw(ball=(0.9, 0.0), owner=0, player=2)
    assert fired(run([(LOOSE, SHOT_K), (post, []), (LOOSE, SHOT_K), (GOAL_KICK, [])])[0]) == {"shot_wide": [(3, 1.0)]}


def test_out_off_us_goal_kick_or_throw_in_to_them_after_our_touch_not_a_shot():
    for stop in (GOAL_KICK, THROW_THEIRS):
        assert fired(run([(OURS, []), (LOOSE, []), (stop, []), (stop, [])])[0]) == {"out_off_us": [(2, 1.0)]}
    # Against a keeper alone the engine hands our own kick-out back to us: still out off us.
    alone = dict(raw(ball=(0.6, 0.43), owner=0, player=1, mode=rw.THROW_IN), right_team=np.zeros((1, 2)))
    assert fired(run([(OURS, []), (LOOSE, []), (alone, [])])[0]) == {"out_off_us": [(2, 1.0)]}
    # With outfield opponents, a throw-in the engine gives us came off them: nothing.
    ours_to_take = dict(alone, right_team=np.zeros((2, 2)))
    assert fired(run([(OURS, []), (LOOSE, []), (ours_to_take, [])])[0]) == {}
    # Not ours last: nothing. A corner or a goal kick at our own end: nothing.
    assert fired(run([(THEIRS, []), (LOOSE, []), (THROW_THEIRS, [])])[0]) == {"lose_ball": [(0, 1.0)]}
    for stop in (CORNER_OURS, raw(ball=(-0.93, 0.0), owner=-1, player=-1, mode=rw.GOAL_KICK)):
        assert fired(run([(OURS, []), (LOOSE, []), (stop, [])])[0]) == {}
    # They pick the ball up for the restart and play on: the attack ended at the stoppage, so no lose_ball.
    rows, _ = run([(OURS, []), (LOOSE, []), (THROW_THEIRS, []), (THROW_THEIRS, []), (THEIRS, []), (THEIRS, [])])
    assert fired(rows) == {"out_off_us": [(2, 1.0)]}
    rows, _ = run([(OURS, []), (LOOSE, []), (GOAL_KICK, []), (GOAL_KICK, []), (LOOSE, []), (THEIRS, [])])
    assert fired(rows) == {"out_off_us": [(2, 1.0)]}


def test_timeout_only_when_flagged():
    rows, _ = run([(OURS, []), (OURS, [], {"timeout": True})])
    assert fired(rows) == {"timeout": [(1, 1.0)]}


def test_missed_and_pressed_kicks_count_for_nothing():
    for event in ("missed", "pressed", "expired"):
        shot = [dict(slot=1, button="shot", event=event)]
        pas = [dict(slot=1, button="short_pass", event=event)]
        # A "shot" that was never struck, then their keeper has it: a lost ball, not a save.
        assert fired(run([(LOOSE, shot), (KEEPER, [])])[0]) == {"lose_ball": [(1, 1.0)]}
        # ...and out of play after it: out off us, not a wide shot.
        assert fired(run([(LOOSE, shot), (GOAL_KICK, [])])[0]) == {"out_off_us": [(1, 1.0)]}
        # A "pass" that was never struck: no first-pass credit when a teammate picks the ball up.
        assert fired(run([(LOOSE, pas), (raw(owner=0, player=2), [])])[0]) == {}


def test_first_time_kicks_are_struck_kicks_and_our_touch_unless_it_is_a_clearance():
    def start(view):
        t = rw.RewardTerms(); t.reset(view)
        return t
    shot = [dict(slot=1, button="shot", event="first_time")]
    pas = [dict(slot=1, button="short_pass", event="first_time")]
    mate = raw(ball=(0.6, 0.1), owner=0, player=2)
    # Nobody has had the ball (a drill's starting ball): the kick is ours.
    assert fired(run([(LOOSE, shot), (LOOSE, []), (GOAL_KICK, [])], start(LOOSE))[0]) == {"shot_wide": [(2, 1.0)]}
    assert fired(run([(LOOSE, shot), (KEEPER, [])], start(LOOSE))[0]) == {"shot_on_target": [(1, 1.0)]}
    assert fired(run([(LOOSE, pas), (THROW_THEIRS, [])], start(LOOSE))[0]) == {"out_off_us": [(1, 1.0)]}
    assert fired(run([(LOOSE, pas), (GOAL_KICK, [])], start(LOOSE))[0]) == {"out_off_us": [(1, 1.0)]}
    assert fired(run([(LOOSE, pas), (mate, [])], start(LOOSE))[0]) == {"pass_first": [(1, 1.0)]}
    assert fired(run([(LOOSE, pas), (THEIRS, [])], start(LOOSE))[0]) == {"pass_first": [(1, -1.0)], "lose_ball": [(1, 1.0)]}
    # They were the last team on it: a clearance. Free wherever it goes, and no win_ball.
    for kicks in (shot, pas):
        for after in (GOAL_KICK, THROW_THEIRS, THEIRS, KEEPER):
            assert fired(run([(THEIRS, []), (LOOSE, kicks), (after, [])], start(THEIRS))[0]) == {}


def test_pass_first_plus_or_minus_one_once_per_attack():
    mate = raw(ball=(0.6, 0.1), owner=0, player=2)
    rows, t = run([(LOOSE, PASS_K), (LOOSE, []), (mate, []), (mate, [])])
    assert fired(rows) == {"pass_first": [(2, 1.0)]}
    back = [dict(slot=2, button="short_pass", event="left_foot")]
    assert fired(run([(LOOSE, back), (OURS, [])], t)[0]) == {}, "the attack's second pass pays nothing"
    # Intercepted: -1, and the ball is lost.
    assert fired(run([(LOOSE, PASS_K), (THEIRS, [])])[0]) == {"pass_first": [(1, -1.0)], "lose_ball": [(1, 1.0)]}
    # The passer takes it back himself: 0, and it was still the attack's first pass.
    rows, t = run([(LOOSE, PASS_K), (OURS, [])])
    assert fired(rows) == {} and fired(run([(LOOSE, PASS_K), (mate, [])], t)[0]) == {}
    # Out of play, or a goal, with it in flight: 0 for the pass.
    assert fired(run([(LOOSE, PASS_K), (THROW_THEIRS, [])])[0]) == {"out_off_us": [(1, 1.0)]}
    scored = raw(ball=(1.0, 0.0), owner=-1, player=-1, score=(1, 0))
    assert fired(run([(LOOSE, PASS_K), (scored, [], {"delta": 1})])[0]) == {}


def test_lose_ball_in_open_play_but_never_after_our_struck_shot():
    assert fired(run([(OURS, []), (LOOSE, []), (THEIRS, []), (THEIRS, [])])[0]) == {"lose_ball": [(2, 1.0)]}
    assert fired(run([(OURS, []), (KEEPER, [])])[0]) == {"lose_ball": [(1, 1.0)]}, "dribbled into the keeper"
    for taker in (KEEPER, THEIRS):   # saved, or blocked
        assert "lose_ball" not in fired(run([(OURS, []), (LOOSE, SHOT_K), (LOOSE, []), (taker, [])])[0])
    # The shot came back to us and we then lost it: a lost ball again.
    post = raw(ball=(0.9, 0.0), owner=0, player=2)
    assert fired(run([(LOOSE, SHOT_K), (post, []), (THEIRS, [])])[0]) == {"lose_ball": [(2, 1.0)]}
    # They had it from the start: nothing to lose.
    t = rw.RewardTerms(); t.reset(THEIRS)
    assert fired(run([(THEIRS, []), (LOOSE, []), (THEIRS, [])], t)[0]) == {}


def test_win_ball_once_per_their_attack_in_open_play():
    t = rw.RewardTerms(); t.reset(LOOSE)
    rows, t = run([(THEIRS, []), (LOOSE, []), (THEIRS, []), (OURS, []), (OURS, []), (LOOSE, []), (OURS, [])], t)
    assert fired(rows) == {"win_ball": [(3, 1.0)]}
    keeper_catch = raw(ball=(-0.95, 0.0), owner=0, player=0)
    t = rw.RewardTerms(); t.reset(THEIRS)
    assert fired(run([(THEIRS, []), (LOOSE, []), (keeper_catch, [])], t)[0]) == {"win_ball": [(2, 1.0)]}
    # We got there before they ever had it: nothing was won.
    t = rw.RewardTerms(); t.reset(LOOSE)
    assert fired(run([(LOOSE, []), (OURS, [])], t)[0]) == {}
    # They put it out and we take the throw-in: their attack ended at the stoppage.
    throw_ours = dict(raw(ball=(0.0, 0.43), owner=0, player=1, mode=rw.THROW_IN), right_team=np.zeros((3, 2)))
    t = rw.RewardTerms(); t.reset(THEIRS)
    assert fired(run([(THEIRS, []), (LOOSE, []), (throw_ours, []), (throw_ours, []), (OURS, [])], t)[0]) == {}


def test_foul_free_kick_or_penalty_against_us_or_a_card_once_per_stoppage():
    for mode in (rw.FREE_KICK, rw.PENALTY):
        stop = raw(ball=(-0.5, 0.0), owner=-1, player=-1, mode=mode)
        t = rw.RewardTerms(); t.reset(THEIRS)
        assert fired(run([(THEIRS, []), (LOOSE, []), (stop, []), (stop, [])], t)[0]) == {"foul": [(2, 1.0)]}
    stop = raw(ball=(0.5, 0.0), owner=-1, player=-1, mode=rw.FREE_KICK)
    assert fired(run([(OURS, []), (LOOSE, []), (stop, [])])[0]) == {}, "we had the ball: we were the ones fouled"
    # A card of ours counts by itself (advantage played, or we had the ball)...
    card = dict(LOOSE, left_team_yellow_card=np.array([0, 1, 0, 0]))
    assert fired(run([(OURS, []), (card, []), (card, [])])[0]) == {"foul": [(1, 1.0)]}
    off = dict(LOOSE, left_team_active=np.array([True, True, False, True]))
    assert fired(run([(OURS, []), (off, []), (off, [])])[0]) == {"foul": [(1, 1.0)]}
    # ...but not on top of the free kick it came with, even when it shows a step later.
    booked = dict(stop, left_team_yellow_card=np.array([0, 1, 0, 0]))
    t = rw.RewardTerms(); t.reset(THEIRS)
    assert fired(run([(THEIRS, []), (stop, []), (booked, []), (booked, [])], t)[0]) == {"foul": [(1, 1.0)]}


def test_a_possession_change_starts_the_once_per_attack_keys_afresh():
    mate = raw(ball=(0.6, 0.1), owner=0, player=2)
    scored = raw(ball=(1.0, 0.0), owner=-1, player=-1, score=(1, 0))
    rows, _ = run([
        (LOOSE, PASS_K), (mate, []),                    # 1: first pass completed
        (LOOSE, [dict(slot=2, button="shot", event="left_foot")]), (KEEPER, []),   # 3: first shot, saved
        (THEIRS, []), (OURS, []),                       # 5: we win it back: a new attack
        (LOOSE, PASS_K), (mate, []),                    # 7: its first pass
        (LOOSE, [dict(slot=2, button="shot", event="left_foot")]), (scored, [], {"delta": 1}),   # 9: its first shot
    ])
    assert fired(rows) == {"pass_first": [(1, 1.0), (7, 1.0)], "shot_on_target": [(3, 1.0), (9, 1.0)],
                           "win_ball": [(5, 1.0)]}


def test_advance_attack_matches_advance_in_one_attack_and_restarts_after_a_change():
    t = rw.RewardTerms(); t.reset(raw((0.2, 0.0), owner=-1))
    for x in np.linspace(0.2, 0.9, 15):
        r = t(raw((x, 0.0), owner=0), 0, P4, 0, False, [], NAN)
        assert r["advance_attack"][1] == pytest.approx(r["advance"][1]) and not r["advance_attack"][4:].any()
    t(raw((0.9, 0.0), owner=1), 1, P4, 0, False, [], NAN)                # they take it...
    r = t(raw((0.5, 0.0), owner=0), 0, P4, 0, False, [], NAN)            # ...we win it back at 0.5
    assert r["advance_attack"][1] == 0.0, "measured from where the new attack starts"
    r = t(raw((0.7, 0.0), owner=0), 0, P4, 0, False, [], NAN)
    assert r["advance_attack"][1] == pytest.approx(0.49 - 0.25) and r["advance"][1] == 0.0
    r = t(raw((1.0, 0.0), owner=-1, score=(1, 0)), 0, P4, 1, False, [], NAN)
    assert r["advance_attack"][1] == pytest.approx(1.0 - 0.49), "a goal pays the rest of this attack"


def test_duty_pot_is_potential_based_for_press_and_mark_and_ending_is_not_free():
    from outfield.env import duties as du
    assert rw.DUTY_POT_DUTIES == (du.CODE["D2"], du.CODE["D5"])

    def view(x1):   # slot 1 at x1 (pitch units), slot 2 at the centre spot
        return raw(owner=1, ours=((-1.0, 0.0), (x1, 0.0), (0.0, 0.0), (0.0, 0.2)))

    active = np.full(N, -1)
    active[1], active[2], active[3] = du.CODE["D2"], du.CODE["D1"], du.CODE["D5"]
    target = np.full((N, 2), np.nan, np.float32)
    target[1], target[2] = (-10.0, 0.0), (5.0, 5.0)          # metres, team frame; slot 3's is unknown (NaN)
    t = rw.RewardTerms(); t.reset(view(-0.5))
    kw = dict(duty_active=active, duty_target=target)
    first = t(view(-0.5), 1, P4, 0, False, [], NAN, **kw)["duty_pot"]
    assert not first.any(), "the first call only sets the potential"
    d0, d1 = 0.5 * 54.4 - 10.0, 0.4 * 54.4 - 10.0             # 17.2 m, then 11.76 m from the target
    r = t(view(-0.4), 1, P4, 0, False, [], NAN, **kw)["duty_pot"]
    assert r[1] == pytest.approx(-rw.DUTY_POT_PER_M * (rw.DUTY_POT_GAMMA * d1 - d0)) and r[1] > 0
    assert not r[[0, 2, 3]].any() and not r[4:].any(), "only press / mark with a target; zero for absent slots"
    away = t(view(-0.5), 1, P4, 0, False, [], NAN, **kw)["duty_pot"][1]
    loop = (1 - rw.DUTY_POT_GAMMA) * rw.DUTY_POT_PER_M * (d0 + d1)   # the discount on a negative potential
    assert away < 0 and away + r[1] == pytest.approx(loop, abs=1e-7) and loop < 0.06 * r[1], "there and back nets only the discount"
    # The last step pays on the real distance: ending far from the target is not free.
    end = t(view(-0.6), 1, P4, 0, False, [], NAN, terminal=True, timeout=True, **kw)["duty_pot"][1]
    assert end == pytest.approx(-rw.DUTY_POT_PER_M * (rw.DUTY_POT_GAMMA * (0.6 * 54.4 - 10.0) - d0))
    # No duty judged (or no duty info at all): the potential is 0.
    none = t(view(-0.6), 1, P4, 0, False, [], NAN)["duty_pot"]
    assert none[1] == pytest.approx(rw.DUTY_POT_PER_M * (0.6 * 54.4 - 10.0)) and not none[2:].any()
    assert not t(view(-0.2), 1, P4, 0, False, [], NAN)["duty_pot"].any()


def test_new_keys_through_the_wrapper():
    from outfield.env import OutfieldEnv, random_actions
    env = OutfieldEnv("ss_1v0_attack", seed=1, ai_on_ball=False, sampler=None, config={"ss_start_x": [0.6, 0.85]})
    try:
        rng = np.random.default_rng(0)
        outs = 0
        for seed in range(1, 13):
            obs = env.reset(seed=seed)
            total = {k: 0.0 for k in NEW}
            struck, last = False, -1          # last: the last team to touch the ball, as the keys see it
            for _ in range(400):
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                assert set(rewards) == set(rw.KEYS) | {"score"}
                for k in NEW + ("advance_attack", "duty_pot"):
                    assert not rewards[k][2:].any(), "absent slots"
                    total[k] = total.get(k, 0.0) + float(rewards[k][1])
                for e in info["kicks"]:
                    if e["event"] in rw.STRUCK:
                        last = 0 if (e["event"] == "left_foot" or last != 1) else last
                        if e["button"] in rw.SHOT_BUTTONS:
                            struck = True
                            assert 0.0 < e["dist_m"] < 60.0
                raw_ = info["raw"][0]
                if not (term or trunc) or raw_["game_mode"] == 0:
                    last = int(raw_["ball_owned_team"]) if raw_["ball_owned_team"] != -1 else last
                if term or trunc:
                    break
            outcome = info["outcome"]
            assert total["timeout"] == (1.0 if trunc else 0.0) and trunc == (outcome == "time")
            assert total["shot_wide"] + total["out_off_us"] <= (outcome == "out_of_play")
            assert total["shot_on_target"] <= struck and total["shot_wide"] <= struck
            assert total["duty_pot"] == 0.0, "no duties without the sampler"
            if outcome == "out_of_play" and raw_["game_mode"] in (rw.GOAL_KICK, rw.THROW_IN) and last == 0:
                outs += 1
                assert total["shot_wide"] + total["out_off_us"] == 1.0, "kicking it out is never free"
        assert outs >= 1
    finally:
        env.close()


def test_duty_pot_through_the_wrapper_needs_the_duty_sampler():
    from outfield.env import OutfieldEnv, random_actions
    from outfield.env import duties as du
    env = OutfieldEnv("ss_2v2_defend", seed=1, ai_on_ball=False)     # the default sampler: random duties
    try:
        rng = np.random.default_rng(0)
        paid, judged = [], 0
        for seed in range(1, 7):
            obs = env.reset(seed=seed)
            for _ in range(300):
                obs, rewards, term, trunc, info = env.step(random_actions(obs["masks"], rng))
                r = rewards["duty_pot"]
                assert np.isfinite(r).all() and not r[3:].any() and np.abs(r).max() < 0.2
                judged += int(np.isin(info["duty_active"][1:3], (du.CODE["D2"], du.CODE["D5"])).sum())
                paid.append(r[1:3].copy())
                if term or trunc:
                    break
        assert judged > 0 and np.abs(np.array(paid)).sum() > 0, "press / mark duties were judged and paid"
    finally:
        env.close()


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
    assert picked["lost"][1] == pytest.approx(rw.LOST_PENALTY) and picked["pass_first"][1] == -1.0


def test_drill_2_extras_stay_under_a_goal():
    most = rw.ON_TARGET * rw.ON_TARGET_PAID_MAX + 0.1 * 1.0 + 0.3 * rw.ADVANCE_TOTAL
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
    assert t.last_shot_m is None
    assert 1.0 + rw.FAR_GOAL == pytest.approx(0.3)


# --- Stage B passing keys (pass_done, pass_bonus) ---------------------------------------------

FT_PASS = [{"slot": 2, "button": "short_pass", "event": "first_time"}]


def _pd_run(steps, start=None):
    """steps: (raw view, kicks, delta) in order; returns per-step (pass_done, pass_bonus) for slot 1 and the terms."""
    t = rw.RewardTerms()
    t.reset(start if start is not None else raw((0.7, -0.28), owner=-1))
    p = present(3)
    out = []
    for r, kicks, delta in steps:
        g = t(r, 0, p, delta, False, kicks, NAN, terminal=delta != 0)
        out.append((float(g["pass_done"][1]), float(g["pass_bonus"][1])))
    return out, t


def test_pass_done_first_time_pass_first_time_shot_and_goal():
    """The game's AI in academy_pass_and_shoot: neither player ever owns the ball."""
    loose = raw((0.72, -0.2), owner=-1)
    shot = [{"slot": 1, "button": "shot", "event": "first_time"}]
    got, t = _pd_run([(loose, FT_PASS, 0), (raw((0.72, -0.05), owner=-1), [], 0),
                      (raw((0.73, 0.0), owner=-1), shot, 0), (raw((1.0, 0.0), owner=-1), [], 1)])
    assert [g[0] for g in got] == [0.0, 0.0, 1.0, 0.0], "paid when the receiver strikes it"
    assert t.pd == {"attempted": 1, "completed": 1, "failed": 0, "first_time_received": 1}
    assert got[-1][1] == 0.0, "no bonus for the first two passes"


def test_pass_done_trap_counts_and_old_pass_term_does_not():
    loose = raw((0.72, -0.2), owner=-1)
    shot = [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": 15.0}]
    got, t = _pd_run([(loose, FT_PASS, 0), (raw((0.72, -0.02), owner=0, player=1), [], 0),
                      (raw((0.75, 0.0), owner=-1), shot, 0)])
    assert t.pd["completed"] == 1 and [g[0] for g in got] == [0.0, 0.0, 1.0], "held, then paid at the shot"
    assert t.passes["completed"] == 0, "the old `pass` term never sees a first-time pass"


def test_pass_done_pays_only_after_a_shot_in_range_or_a_goal():
    loose = raw((0.72, -0.2), owner=-1)
    rcv = (raw((0.72, -0.02), owner=0, player=1), [], 0)
    far = [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": 35.0}]
    got, t = _pd_run([(loose, FT_PASS, 0), rcv, (raw((0.7, 0.0), owner=1, player=1), [], 0)])
    assert sum(g[0] for g in got) == 0.0 and t.pd["completed"] == 1, "passed, then lost it: nothing"
    got, _ = _pd_run([(loose, FT_PASS, 0), rcv, (raw((0.75, 0.0), owner=-1), far, 0)])
    assert sum(g[0] for g in got) == 0.0, "a long shot doesn't release it"
    got, _ = _pd_run([(loose, FT_PASS, 0), rcv, (raw((1.0, 0.0), owner=-1), [], 1)])
    assert got[-1][0] == 1.0, "a goal releases it (carried in)"


def test_pass_done_fails_on_them_a_stoppage_or_a_long_flight_and_is_neutral_when_taken_back():
    loose = raw((0.72, -0.2), owner=-1)
    _, t = _pd_run([(loose, FT_PASS, 0), (raw((0.72, -0.1), owner=1, player=1), [], 0)])
    assert t.pd["failed"] == 1 and t.pd["completed"] == 0
    _, t = _pd_run([(loose, FT_PASS, 0), (raw((0.72, 0.42), owner=-1, mode=5), [], 0)])
    assert t.pd["failed"] == 1, "out of play"
    steps = [(loose, FT_PASS, 0)] + [(loose, [], 0)] * int(rw.PASS_DONE_FLIGHT_S / rw.STEP_S + 1)
    _, t = _pd_run(steps)
    assert t.pd["failed"] == 1, "loose too long"
    _, t = _pd_run([(loose, FT_PASS, 0), (raw((0.72, -0.2), owner=0, player=2), [], 0)])
    assert t.pd == {"attempted": 1, "completed": 0, "failed": 0, "first_time_received": 0}
    got, t = _pd_run([(loose, FT_PASS, 0), (raw((1.0, 0.0), owner=-1), [], 1)])
    assert got[1] == (0.0, 0.0) and t.pd["completed"] == 0, "the pass itself went in: neutral"


def test_pass_done_caps_at_two_and_the_rest_pay_at_a_goal_only():
    def pass_from(a, b):
        return [(raw((0.6, 0.0), owner=-1), [{"slot": a, "button": "short_pass", "event": "left_foot"}], 0),
                (raw((0.6, 0.1), owner=0, player=b), [], 0)]
    steps = pass_from(1, 2) + pass_from(2, 1) + pass_from(1, 2) + pass_from(2, 1)
    got, t = _pd_run(steps + [(raw((1.0, 0.0), owner=-1), [], 1)], start=raw((0.6, 0.0), owner=0, player=1))
    assert sum(g[0] for g in got) == rw.PASS_DONE_PAID_MAX and t.pd["completed"] == 4
    assert got[-1][1] == 2.0, "passes 3 and 4, paid on the goal"
    got, _ = _pd_run(steps * 4 + [(raw((1.0, 0.0), owner=-1), [], 1)], start=raw((0.6, 0.0), owner=0, player=1))
    assert got[-1][1] == rw.PASS_BONUS_MAX
    got, _ = _pd_run(steps + [(raw((0.6, 0.1), owner=1, player=1), [], 0)], start=raw((0.6, 0.0), owner=0, player=1))
    assert all(g[1] == 0.0 for g in got), "no goal, no bonus"


def test_no_shot_on_a_goalless_end_without_a_struck_shot_only():
    p = present(3)
    shot = [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": 15.0}]
    far = [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": 35.0}]
    missed = [{"slot": 1, "button": "shot", "event": "missed"}]

    def end(kicks_before, **last):
        t = rw.RewardTerms()
        t.reset(raw((0.5, 0.0), owner=0))
        t(raw((0.6, 0.0), owner=-1), 0, p, 0, False, kicks_before, NAN)
        return t(raw((0.7, 0.0), owner=1), 1, p, last.pop("delta", 0), False, [], NAN, **last)["no_shot"][1]

    assert end([], terminal=True) == 1.0, "lost it without a shot"
    assert end([], timeout=True) == 1.0, "ran out the clock"
    assert end(missed, terminal=True) == 1.0, "a press that never struck the ball is no shot"
    assert end(shot, terminal=True) == 0.0, "a saved or wide shot from inside the range is a shot"
    assert end(far, terminal=True) == 1.0, "a shot from beyond FAR_SHOT_M doesn't count"
    assert end([], terminal=True, delta=1) == 0.0, "a goal is never charged"
    assert end([]) == 0.0, "only on the last step"


def test_no_shot_range_m_needs_a_close_shot_or_one_on_target():
    p = present(3)

    def shot(d):
        return [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": d}]

    def end(kicks, keeper_gets_it=False, range_m=20.0):
        t = rw.RewardTerms(no_shot_range_m=range_m)
        t.reset(raw((0.5, 0.0), owner=0))
        t(raw((0.6, 0.0), owner=-1), 0, p, 0, False, kicks, NAN)
        last = raw((0.98, 0.0), owner=1, player=0 if keeper_gets_it else 1)
        return t(last, 1, p, 0, False, [], NAN, terminal=True)["no_shot"][1]

    assert end(shot(15.0)) == 0.0, "inside 20 m"
    assert end(shot(25.0)) == 1.0, "a junk shot inside 27.2 m but outside 20 m no longer counts"
    assert end(shot(25.0), keeper_gets_it=True) == 0.0, "on target (their keeper has it): counts"
    assert end(shot(26.0), keeper_gets_it=True) == 0.0, "on target within 27.2 m counts"
    assert end(shot(35.0), keeper_gets_it=True) == 1.0, "a long shot at their keeper doesn't"
    assert end(shot(25.0), range_m=None) == 0.0, "unset: the old 27.2 m rule"
    with pytest.raises(ValueError):
        rw.RewardTerms(no_shot_range_m=0.0)


def test_on_target_box_m_is_flat_in_the_box_and_falls_to_the_range():
    p = present(3)

    def paid(d, event="left_foot", box=16.5):
        t = rw.RewardTerms(on_target_box_m=box)
        t.reset(raw((0.5, 0.0), owner=0))
        t(raw((0.7, 0.0), owner=-1), 0, p, 0, False,
          [{"slot": 1, "button": "shot", "event": event, "dist_m": d}], NAN)
        return t(raw((0.98, 0.0), owner=1, player=0), 1, p, 0, False, [], NAN, terminal=True)["on_target"][1]

    assert paid(5.0) == pytest.approx(rw.ON_TARGET)
    assert paid(16.5) == pytest.approx(rw.ON_TARGET), "flat to the edge of the box"
    mid = (16.5 + rw.FAR_SHOT_M) / 2
    assert paid(mid) == pytest.approx(rw.ON_TARGET / 2), "half way to the range: half"
    assert paid(rw.FAR_SHOT_M) == 0.0 and paid(35.0) == 0.0
    assert paid(10.0, event="first_time") == pytest.approx(rw.ON_TARGET), "first-time shots count"
    assert paid(10.0, event="first_time", box=None) == 0.0, "unset: first-time shots untracked, as before"
    with pytest.raises(ValueError):
        rw.RewardTerms(on_target_box_m=30.0)


def test_no_shot_range_m_also_gates_pass_done():
    p = present(3)
    loose = raw((0.72, -0.2), owner=-1)
    for d, paid in ((25.0, 0.0), (15.0, 1.0)):
        t = rw.RewardTerms(no_shot_range_m=20.0)
        t.reset(loose)
        t(loose, 0, p, 0, False, FT_PASS, NAN)
        t(raw((0.72, -0.02), owner=0, player=1), 0, p, 0, False, [], NAN)
        g = t(raw((0.75, 0.0), owner=-1), 0, p, 0, False,
              [{"slot": 1, "button": "shot", "event": "left_foot", "dist_m": d}], NAN)
        assert g["pass_done"][1] == paid, d


def test_shaping_gamma_replaces_the_potential_terms_gamma():
    p = present(3)
    loose_far, loose_far2 = raw((0.5, 0.0), owner=-1), raw((0.5, 0.0), owner=-1)
    for g in (None, 0.995):
        t = rw.RewardTerms(shaping_gamma=g)
        t.reset(loose_far)
        phi = rw.chase_potential(loose_far)
        got = t(loose_far2, -1, p, 0, False, [], NAN)["chase"][1]
        assert got == pytest.approx(((rw.CHASE_GAMMA if g is None else g) - 1.0) * phi, abs=1e-7)
    with pytest.raises(ValueError):
        rw.RewardTerms(shaping_gamma=1.5)


# --- Midfield keys (final_third, their_third, possession) ------------------------------------------

def test_possession_is_plus_ours_minus_theirs_zero_loose_or_stopped():
    t, p = rw.RewardTerms(), present(3)
    t.reset(raw((0.0, 0.0), owner=0))
    assert t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)["possession"][0] == 1.0
    assert t(raw((0.0, 0.0), owner=1), 1, p, 0, False, [], NAN)["possession"][0] == -1.0
    assert t(raw((0.0, 0.0), owner=-1), 1, p, 0, False, [], NAN)["possession"][0] == 0.0
    assert t(raw((0.0, 0.42), owner=0, mode=4), 0, p, 0, False, [], NAN)["possession"][0] == 0.0


def test_final_third_counts_as_a_goal_for_pass_done_bonus_and_no_shot():
    p = present(3)

    def run(third, passes=1):
        t = rw.RewardTerms()
        t.reset(raw((0.0, 0.0), owner=0, player=1))
        out = []
        for k in range(passes):
            a, b = (1, 2) if k % 2 == 0 else (2, 1)
            t(raw((0.1, 0.0), owner=-1), 0, p, 0, False, [{"slot": a, "button": "short_pass", "event": "left_foot"}], NAN)
            out.append(t(raw((0.2, 0.1), owner=0, player=b), 0, p, 0, False, [], NAN))
        last = raw((0.4, 0.0), owner=0 if third > 0 else 1, player=1)
        out.append(t(last, 0, p, 0, False, [], NAN, terminal=True, third=third))
        return out

    r = run(+1)
    assert r[-1]["final_third"][0] == 1.0 and r[-1]["their_third"][0] == 0.0
    assert sum(g["pass_done"][0] for g in r) == 1.0, "the held pass is paid on the reach"
    assert r[-1]["no_shot"][0] == 0.0, "a reach is never charged no_shot"
    assert run(+1, passes=4)[-1]["pass_bonus"][0] == 2.0, "passes beyond 2 pay on a reach"
    r = run(-1)
    assert r[-1]["their_third"][0] == 1.0 and r[-1]["final_third"][0] == 0.0
    assert sum(g["pass_done"][0] for g in r) == 0.0 and r[-1]["no_shot"][0] == 1.0
    assert run(0)[-1]["final_third"][0] == 0.0


def test_attack_has_pass_counts_this_attack_only_and_a_pass_completing_now():
    p = present(3)
    t = rw.RewardTerms()
    t.reset(raw((0.0, 0.0), owner=0, player=1))
    assert not t.attack_has_pass(raw((0.1, 0.0), owner=0, player=1), [])
    t(raw((0.1, 0.0), owner=-1), 0, p, 0, False, [{"slot": 1, "button": "short_pass", "event": "left_foot"}], NAN)
    assert t.attack_has_pass(raw((0.4, 0.1), owner=0, player=2), []), "received on this step"
    assert not t.attack_has_pass(raw((0.4, 0.1), owner=0, player=1), []), "the passer took it back"
    assert t.attack_has_pass(raw((0.4, 0.1), owner=-1), [{"slot": 2, "button": "shot", "event": "first_time"}])
    t(raw((0.2, 0.1), owner=0, player=2), 0, p, 0, False, [], NAN)
    assert t.att_completed == 1 and t.attack_has_pass(raw((0.4, 0.1), owner=0, player=2), [])
    t(raw((0.2, 0.1), owner=1, player=2), 1, p, 0, False, [], NAN)
    assert t.att_completed == 0, "they won it: a new attack needs a new pass"
