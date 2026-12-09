"""Mid-match handover AI <-> policy (docs/policies/CONTRACT.md §4, brief piece A).

    PYTHONPATH=upstream:. python -m pytest tests/test_moment_handover.py -q
"""
import pickle

import numpy as np

from outfield.env import HEADS, OutfieldEnv

CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}


def _env(seed=14001, ai_slots=range(1, 11), **kw):
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=ai_slots,
                      ai_on_ball=False, config=dict(CFG), **kw)
    return env, env.reset(seed=seed)


def _idle(**over):
    a = {h: np.zeros(11, int) for h in HEADS}
    a["power"] = np.zeros(11)
    a.update(over)
    return a


def _row(env):
    r = env.raw_list[0]
    return np.concatenate([np.ravel(r["left_team"]), np.ravel(r["right_team"]), np.ravel(r["ball"]),
                           np.ravel(r["score"])])


def _random(obs, rng):
    a = {h: np.array([rng.choice(np.flatnonzero(m[i])) for i in range(11)]) for h, m in obs["masks"].items()}
    a["power"] = rng.random(11)
    return a


def _last(env, slot):
    """(external, n_choices) of our player's last command: external 0 = the game's AI chose."""
    c = env._env.unwrapped._env.get_last_commands(True)[slot]
    return int(c[6]), int(c[5])


def test_set_policy_slots_moves_slots_and_masks():
    env, _ = _env()
    try:
        assert env.policy_slots == ()
        m = env.set_policy_slots([5, 6, 7])
        assert env.policy_slots == (5, 6, 7) and env.ai_slots == (1, 2, 3, 4, 8, 9, 10)
        assert env.adapter.ai_slots == {0, 1, 2, 3, 4, 8, 9, 10}
        assert m["move"][[5, 6, 7], 1:].any() and not m["move"][[1, 8], 1:].any()
        env.set_policy_slots(())
        assert env.policy_slots == () and not env.masks["move"][1:, 1:].any()
    finally:
        env.close()


def test_inert_handing_nothing_over_changes_nothing():
    a, _ = _env()
    b, _ = _env()
    try:
        ra, rb = [], []
        for _ in range(400):
            a.step(_idle())
            b.set_policy_slots(())
            b.step(_idle())
            ra.append(_row(a))
            rb.append(_row(b))
        assert np.array_equal(np.array(ra), np.array(rb))
    finally:
        a.close()
        b.close()


def test_defer_on_every_step_plays_exactly_as_the_ai():
    a, _ = _env()
    b, _ = _env(ai_slots=())
    try:
        ra, rb = [], []
        for _ in range(400):
            a.step(_idle())
            info = b.step(_idle(defer=np.ones(11, bool)))[4]
            assert info["deferred"][1:].all()
            ra.append(_row(a))
            rb.append(_row(b))
        assert np.array_equal(np.array(ra), np.array(rb))
    finally:
        a.close()
        b.close()


def test_snapshot_replays_exactly_in_this_env_and_after_pickling_in_a_fresh_one():
    a, obs = _env(seed=14003, ai_slots=())
    rng = np.random.default_rng(3)
    try:
        for _ in range(250):
            obs = a.step(_random(obs, rng))[0]
        snap = pickle.loads(pickle.dumps(a.get_state()))
        seq = [_random(obs, rng) for _ in range(100)]
        runs = []
        for env in (a, a, None):
            if env is None:
                env, _ = _env(seed=14999, ai_slots=())
            o = env.set_state(snap)
            assert np.array_equal(o["actor"], obs["actor"])
            rows, actors = [], []
            for act in seq:
                o = env.step(act)[0]
                rows.append(_row(env))
                actors.append(o["actor"])
            runs.append((np.array(rows), np.array(actors)))
            if env is not a:
                env.close()
        for rows, actors in runs[1:]:
            assert np.array_equal(rows, runs[0][0]) and np.array_equal(actors, runs[0][1])
    finally:
        a.close()


def test_handback_mid_run_the_ai_takes_him_within_1_s():
    env, obs = _env(seed=14004)
    try:
        for _ in range(100):
            obs = env.step(_idle())[0]
        s = 6
        env.set_policy_slots([s])
        for _ in range(30):                        # sprint straight up-pitch
            env.step(_idle(move=np.full(11, 1), speed=np.full(11, 1)))
        assert _last(env, s)[0] == 1               # ours chose
        assert env.raw_list[s]["sticky_actions"].any()
        env.set_policy_slots(())
        pos = np.asarray(env.raw_list[0]["left_team"][s][:2]).copy()
        _, n0 = _last(env, s)
        for k in range(10):
            env.step(_idle())
            ext, n = _last(env, s)
            if ext == 0 and n > n0:
                break
        assert ext == 0 and n > n0, "the AI chose for him within 1 s of the handback"
        assert not env.raw_list[s]["sticky_actions"].any(), "our held buttons were released"
        for _ in range(10):
            env.step(_idle())
        assert np.hypot(*(np.asarray(env.raw_list[0]["left_team"][s][:2]) - pos)) > 0.005, "he moves"
    finally:
        env.close()


def test_handback_mid_kick_finishes_the_kick_first():
    env, obs = _env(seed=14005)
    try:
        carrier = -1
        for _ in range(3000):                      # wait for one of ours on the ball in open play
            obs = env.step(_idle())[0]
            r = env.raw_list[0]
            if int(r["game_mode"]) == 0 and int(r["ball_owned_team"]) == 0 and int(r["ball_owned_player"]) > 0:
                carrier = int(r["ball_owned_player"])
                break
        assert carrier > 0
        env.set_policy_slots([carrier])
        info = env.step(_idle(ball=np.full(11, 1), power=np.full(11, 0.5)))[4]   # short pass
        assert any(e["slot"] == carrier and e["event"] == "pressed" for e in info["kicks"])
        env.set_policy_slots(())
        ended = None
        for k in range(12):
            info = env.step(_idle())[4]
            if carrier not in env.adapter.kicks:
                ended = [e for e in info["kicks"] if e["slot"] == carrier and e["event"] != "pressed"]
                break
            assert info["overridden"][carrier]
        assert ended, "the kick ended (struck, missed or expired) within the 1 s wind-up"
        for _ in range(10):
            env.step(_idle())
        assert _last(env, carrier)[0] == 0, "then the AI plays him"
    finally:
        env.close()


def test_switching_every_2_s_runs_without_stalling():
    env, obs = _env(seed=14006)
    rng = np.random.default_rng(6)
    try:
        for t in range(600):
            if t % 20 == 0:
                env.set_policy_slots(rng.choice(np.arange(1, 11), 3, replace=False) if t % 40 else ())
                obs["masks"] = env.masks
            obs, _, term, trunc, _ = env.step(_random(obs, rng))
            if term or trunc:
                break
        assert env.steps >= 600 or term or trunc
    finally:
        env.close()


def test_window_measures_on_a_made_up_trace():
    from manager.policy_runner import END_REASONS, window_measures
    R = END_REASONS.index
    ot = np.full(400, -1)
    ot[150:] = 1                                   # after the foul window they take the free kick
    w = np.array([[10, 15, 5, 6, 7, R("won_back"), 6],       # a hunter, 0.5 s
                  [30, 50, 5, 6, 7, R("won_back"), 2],       # someone else, 2 s
                  [60, 160, 5, 6, 7, R("time"), -1],
                  [140, 145, 2, 3, 4, R("foul"), -1],        # ours: they are next on the ball
                  [390, 399, 5, 6, 7, R("match_end"), -1]])  # left out
    m = window_measures({"windows": w, "owned_team": ot})
    assert m["windows"] == 4 and m["won_back"] == 0.5 and m["won_by_hunter"] == 0.25
    assert m["median_s_to_win"] == 1.25 and m["foul"] == 0.25 and m["foul_ours"] == 0.25
