"""MomentEnv and the defer head (outfield/env/moment.py, mappo; docs/policies/CONTRACT.md).

    PYTHONPATH=upstream:. python -m pytest tests/test_moment_env.py -q
"""
import pickle

import numpy as np
import pytest
import torch

from mappo import config as C
from mappo.distributions import ActionDist, head_weights
from mappo.model import Actor, load_actor_state


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    from manager.moment_pool import harvest
    from manager.policy_runner import match_config
    snaps = harvest(("deep_regain", "lowblock", 14501, 4))
    assert len(snaps) == 4
    path = tmp_path_factory.mktemp("pool") / "pool.pkl"
    meta = {"trigger": "deep_regain", "ours": "lowblock", "scenario": "11_vs_11_stochastic",
            "config": match_config("lowblock", shadow=False)}
    path.write_bytes(pickle.dumps({"meta": meta, "snaps": snaps}))
    return str(path), snaps


def _idle(defer):
    from outfield.env import HEADS
    a = {h: np.zeros(11, int) for h in HEADS}
    a["power"] = np.zeros(11)
    a["defer"] = np.full(11, defer, int)
    return a


def test_reset_hands_over_the_moments_slots_and_only_they_may_defer(pool):
    from outfield.env.moment import MomentEnv
    path, snaps = pool
    env = MomentEnv(seed=3, moment={"pool": path, "task": "carrier"})
    try:
        for _ in range(3):
            obs = env.reset()
            slots = env.snap["slots"]
            assert env.policy_slots == tuple(slots)
            d = obs["masks"]["defer"]
            assert d[:, 0].all() and d[:, 1].sum() == len(slots) and d[list(slots), 1].all()
            assert obs["masks"]["move"][list(slots), 1:].any()
    finally:
        env.close()


def test_deferring_every_step_reproduces_the_ai_carrier_exactly(pool):
    """The same moment: MomentEnv with a policy that always defers vs manager.carrier_test's
    `ai` arm (the AI keeps the carrier) -> the same outcome; overrule never paid."""
    from manager import carrier_test as ct
    from outfield.env.moment import MomentEnv, snapshot_state
    path, snaps = pool
    env = MomentEnv(seed=5, moment={"pool": path, "task": "carrier"})
    ref_env, levers = ct._make_env(14501, ct.habit_of(14501))
    try:
        for i, snap in enumerate(snaps):
            ref = ct.replay(ref_env, levers, snapshot_state(snap), snap["slots"][0], None)
            env._rng = np.random.default_rng(0)
            env.snaps = [snap]
            env.reset()
            total_over, steps = 0.0, 0
            while True:
                obs, r, term, trunc, info = env.step(_idle(1))
                total_over += float(r["overrule"].sum())
                steps += 1
                if term or trunc:
                    break
            m = info["moment"]
            assert (m["final_third"], m["lost"]) == (ref["final_third"], ref["lost"]), (i, m, ref)
            assert abs(m["xg"] - ref["xg"]) < 1e-9 and total_over == 0.0
            assert r["final_third"][1] == ref["final_third"] and r["lost"][1] == ref["lost"]
    finally:
        env.close()
        ref_env.close()


def test_playing_without_defer_pays_overrule_on_the_policy_rows_only(pool):
    from outfield.env.moment import MomentEnv
    path, _ = pool
    env = MomentEnv(seed=7, moment={"pool": path, "task": "carrier"})
    try:
        env.reset()
        s = env.snap["slots"][0]
        obs, r, term, trunc, info = env.step(_idle(0))
        if not term:
            assert r["overrule"][s] == 1.0 and r["overrule"].sum() == 1.0
            assert not info["overridden"][s] and not info["deferred"][s]
    finally:
        env.close()


def test_defer_head_is_opt_in_and_old_checkpoints_load():
    base = C.ModelCfg()
    a0 = Actor(base)
    assert "defer" not in a0.heads
    cfg = C.ModelCfg(defer_head=True, defer_init=0.9)
    a1 = Actor(cfg)
    log = load_actor_state(a1, a0.state_dict())
    assert any("defer head" in line for line in log)
    x = torch.zeros(4, 960)
    logits, al, be = a1(x)
    assert set(logits) == {"move", "speed", "ball", "defend", "defer"}
    masks = {h: torch.ones(4, n, dtype=torch.bool) for h, n in
             (("move", 17), ("speed", 3), ("ball", 8), ("defend", 5), ("defer", 2))}
    dist = ActionDist(logits, masks, al, be)
    p_defer = dist.logp["defer"].exp()[:, 1]
    assert torch.allclose(p_defer, torch.full((4,), 0.9), atol=0.02)
    acts = dist.sample()
    assert dist.head_log_probs(acts).shape == (4, 6) and dist.head_entropies(acts["ball"]).shape == (4, 6)
    w = head_weights(acts["ball"], None, 6)
    assert w.shape == (4, 6)
    masks["defer"][:, 1] = False                       # an ordinary drill: defer never allowed
    d2 = ActionDist(logits, masks, al, be)
    assert torch.allclose(d2.head_log_probs(d2.sample())[:, 4], torch.zeros(4))


# --- B: hunters ------------------------------------------------------------------------------------

def _raw(team=1, player=3, mode=0, ball=(0.2, 0.0), left=None, right=None):
    left = np.zeros((11, 2)) if left is None else left
    right = np.ones((11, 2)) if right is None else right
    return {"ball_owned_team": team, "ball_owned_player": player, "game_mode": mode,
            "ball": [ball[0], ball[1], 0.0], "left_team": left, "right_team": right}


def test_hunter_task_endings_and_what_they_pay():
    from outfield.env.moment import HunterTask

    def run(raws):
        t = HunterTask(window_steps=5)
        t.reset(None, {"slots": (2, 3, 4)})
        for k, raw in enumerate(raws, 1):
            t.observe(raw)
            if t.window_end(raw, k):
                break
        return t.outcome()

    assert run([_raw(), _raw(team=0, player=7)]) == ({"won_back": 1.0, "foul_ours": 0.0, "our_third": 0.0}, "won_back")
    assert run([_raw(team=0, player=0)])[1] == "keeper" and run([_raw(team=0, player=0)])[0]["won_back"] == 0.0
    assert run([_raw()] * 5)[1] == "time"
    assert run([_raw(mode=5)])[1] == "play_stopped"
    near_theirs = np.ones((11, 2)); near_theirs[4] = (0.21, 0.0)
    r, name = run([_raw(), _raw(mode=3, right=near_theirs)])
    assert name == "foul_ours" and r["foul_ours"] == 1.0 and r["won_back"] == 0.0
    near_ours = np.zeros((11, 2)); near_ours[5] = (0.21, 0.0)
    assert run([_raw(), _raw(mode=3, left=near_ours)])[1] == "foul_theirs"
    # they carry it into our third, then we win it: both paid; a start inside our third: not counted
    r, name = run([_raw(ball=(0.0, 0.0)), _raw(ball=(-0.4, 0.0)), _raw(team=0, player=2, ball=(-0.4, 0.0))])
    assert name == "won_back" and r == {"won_back": 1.0, "foul_ours": 0.0, "our_third": 1.0}
    assert run([_raw(ball=(-0.5, 0.0))] * 5)[0]["our_third"] == 0.0
    # paired: minus the engine's outcome on the same moment; the ending keeps its name
    t = HunterTask(window_steps=5, paired=True)
    t.reset(None, {"slots": (2, 3, 4), "engine": {"won_back": 1.0, "foul_ours": 0.0, "our_third": 0.0}})
    for k in range(1, 6):
        t.observe(_raw())
        t.window_end(_raw(), k)
    assert t.outcome() == ({"won_back": -1.0, "foul_ours": 0.0, "our_third": 0.0}, "time")


def test_hunter_moments_run_to_a_named_end_and_deferring_costs_nothing():
    from manager.moment_pool import harvest
    from manager.policy_runner import match_config
    from outfield.env.moment import HunterTask, MomentEnv
    import tempfile, os
    snaps = harvest(("lost_ball", "gegen", 13001, 3))
    assert len(snaps) == 3 and all(len(s["slots"]) == 3 for s in snaps)
    meta = {"trigger": "lost_ball", "ours": "gegen", "scenario": "11_vs_11_stochastic",
            "config": match_config("gegen", shadow=False)}
    path = os.path.join(tempfile.mkdtemp(), "pool.pkl")
    with open(path, "wb") as f:
        pickle.dump({"meta": meta, "snaps": snaps}, f)
    env = MomentEnv(seed=1, moment={"pool": path, "task": "hunter"})
    try:
        for snap in snaps:
            env.snaps = [snap]
            obs = env.reset()
            assert obs["masks"]["defer"][:, 1].sum() == 3
            over, steps = 0.0, 0
            while True:
                obs, r, term, trunc, info = env.step(_idle(1))
                over += float(r["overrule"].sum())
                steps += 1
                if term or trunc:
                    break
            m = info["moment"]
            assert info["outcome"] in HunterTask.ENDS and steps == m["window_steps"] <= 100
            assert over == 0.0 and r["won_back"][snap["slots"][0]] == float(info["outcome"] == "won_back")
            snap["engine"] = {k: float(m[k]) for k in ("won_back", "foul_ours", "our_third")}
    finally:
        env.close()
    # paired reward: deferring again on the same moments pays exactly 0 on every term
    with open(path, "wb") as f:
        pickle.dump({"meta": meta, "snaps": snaps}, f)
    env = MomentEnv(seed=1, moment={"pool": path, "task": "hunter", "paired": True})
    try:
        for snap in env.snaps:
            env.snaps = [snap]
            env.reset()
            while True:
                obs, r, term, trunc, info = env.step(_idle(1))
                if term or trunc:
                    break
            assert all(float(np.abs(r[k]).sum()) == 0.0 for k in ("won_back", "foul_ours", "our_third", "overrule"))
    finally:
        env.close()
