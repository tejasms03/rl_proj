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
