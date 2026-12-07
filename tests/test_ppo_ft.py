"""PPO fine-tune (plan 2026-12-06): the zero-sum reward terms, set pieces handed to the AI in
the env, and the trainer options (init_parts, critic_warmup, kl_ref, save_every)."""

import numpy as np
import pytest
import torch

from mappo import config as C
from mappo import presets
from mappo.distributions import NEG, ActionDist, kl_heads
from mappo.rewards_mix import RewardMixer
from mappo.runner import Runner
from outfield.env import rewards as rw

N = 11
NAN = np.full(N, np.nan, np.float32)


def raw(owner=-1, player=-1, mode=0, ours=None, theirs=None):
    ours = np.array([[-1.0, 0.0]] + [[-0.5 + 0.1 * i, 0.0] for i in range(10)]) if ours is None else ours
    theirs = np.array([[1.0, 0.0]] + [[0.5 - 0.1 * i, 0.2] for i in range(10)]) if theirs is None else theirs
    return {"ball": np.array([0.0, 0.0, 0.1]), "ball_owned_team": owner, "ball_owned_player": player,
            "game_mode": mode, "score": [0, 0], "left_team": np.asarray(ours, float),
            "right_team": np.asarray(theirs, float)}


P = np.ones(N, bool)


def run(terms, seq):
    """seq: [(raw, delta)] -> list of reward dicts."""
    return [terms(r, 0, P, d, False, [], NAN) for r, d in seq]


# --- rewards --------------------------------------------------------------------------------

def test_holding_is_zero_sum_by_owner():
    t = rw.RewardTerms()
    ours, theirs, loose = run(t, [(raw(0, 3), 0), (raw(1, 4), 0), (raw(-1), 0)])
    assert ours["holding"][1] == pytest.approx(rw.HOLDING) and theirs["holding"][1] == pytest.approx(-rw.HOLDING)
    assert loose["holding"][1] == 0.0
    assert t.zero_sum["holding_us"] == 1 and t.zero_sum["holding_them"] == 1


def test_three_passes_then_our_goal_pays_point_15():
    t = rw.RewardTerms()
    seq = [(raw(0, 2), 0), (raw(-1), 0), (raw(0, 5), 0), (raw(0, 5), 0), (raw(-1), 0),
           (raw(0, 7), 0), (raw(0, 9), 0), (raw(-1), +1)]
    out = run(t, seq)
    assert sum(o["pass_goal"][1] for o in out) == pytest.approx(3 * rw.PASS_GOAL)
    assert all(o["pass_goal"][1] == 0 for o in out[:-1]), "paid only at the goal"
    assert t.zero_sum["passes_us"] == 3 and t.zero_sum["goal_passes_us"] == 3


def test_an_interception_or_a_kickoff_starts_a_new_possession():
    t = rw.RewardTerms()
    seq = [(raw(0, 2), 0), (raw(0, 5), 0),       # one pass...
           (raw(1, 3), 0),                         # ...intercepted
           (raw(0, 6), 0), (raw(0, 8), 0),       # won back, one pass
           (raw(-1), +1)]
    assert sum(o["pass_goal"][1] for o in run(t, seq)) == pytest.approx(rw.PASS_GOAL)
    t = rw.RewardTerms()
    seq = [(raw(0, 2), 0), (raw(0, 5), 0), (raw(0, 5, mode=rw.MODE_KICKOFF), 0), (raw(-1), +1)]
    assert sum(o["pass_goal"][1] for o in run(t, seq)) == 0.0


def test_their_goal_after_two_passes_costs_point_10_and_ours_dont_count():
    t = rw.RewardTerms()
    seq = [(raw(0, 2), 0), (raw(0, 5), 0), (raw(1, 3), 0), (raw(1, 4), 0), (raw(-1), 0),
           (raw(1, 9), 0), (raw(-1), -1)]
    out = run(t, seq)
    assert sum(o["pass_goal"][1] for o in out) == pytest.approx(-2 * rw.PASS_GOAL)
    assert out[-1]["goal"][1] == -1.0


def test_grouping_and_out_of_bounds_per_player_minus_their_mean_and_zero_sum():
    ours = np.array([[-1.0, 0.0]] + [[-0.5 + 0.1 * i, 0.0] for i in range(10)])
    ours[2] = ours[1] + [0.02, 0.0]          # slots 1 and 2: 1.1 m apart -> both grouped
    ours[10] = [1.05, 0.0]                   # slot 10 off the pitch
    theirs = np.array([[1.0, 0.0]] + [[0.5 - 0.1 * i, 0.2] for i in range(10)])
    theirs[4] = theirs[3] + [0.0, 0.01]      # two of theirs grouped (0.8 m)
    theirs[5:8] = [0.0, 0.45]                # three of theirs off the pitch, also grouped together
    r = rw.RewardTerms()(raw(ours=ours, theirs=theirs), 0, P, 0, False, [], NAN)
    g, o = r["grouping"].astype(float), r["out_of_bounds"].astype(float)
    their_g, their_o = rw.GROUPING * 5, rw.OUT_OF_BOUNDS * 3
    assert g[1] == pytest.approx(rw.GROUPING - their_g / 10) and g[3] == pytest.approx(-their_g / 10)
    assert o[10] == pytest.approx(rw.OUT_OF_BOUNDS - their_o / 10) and o[1] == pytest.approx(-their_o / 10)
    assert g[0] == 0.0 and o[0] == 0.0, "the keeper gets nothing"
    # zero-sum: our outfield total = our penalties - their penalties
    assert g[1:].sum() == pytest.approx(2 * rw.GROUPING - their_g)
    assert o[1:].sum() == pytest.approx(rw.OUT_OF_BOUNDS - their_o)


def test_grouped_and_off_pitch_helpers():
    assert rw.grouped(np.array([[0.0, 0.0], [0.06, 0.0], [0.5, 0.0]])).tolist() == [False, False, False]  # 3.3 m
    assert rw.grouped(np.array([[0.0, 0.0], [0.02, 0.0]])).tolist() == [True, True]
    assert rw.off_pitch(np.array([[1.01, 0.0], [0.0, -0.43], [0.99, 0.41]])).tolist() == [True, True, False]


def test_new_keys_are_returned_and_mixable():
    r = rw.RewardTerms()(raw(0, 1), 0, P, 0, False, [], NAN)
    assert set(r) == set(rw.KEYS)
    cfg = presets.get("11v11_ft")
    mix = RewardMixer(cfg.reward, cfg.env.scenario)
    assert mix.keys == ("goal", "holding", "pass_goal", "grouping", "out_of_bounds", "chase_zs")
    assert mix.beta(10**9) == 1.0
    total, _ = mix(r, 0)
    assert np.isfinite(total).all()


# --- KL anchor ------------------------------------------------------------------------------

def test_kl_heads_is_zero_at_the_reference_and_matches_a_direct_sum():
    torch.manual_seed(0)
    sizes = {"move": 17, "speed": 3, "ball": 8, "defend": 5}
    masks = {h: torch.rand(6, n) > 0.3 for h, n in sizes.items()}
    a = {h: torch.randn(6, n) for h, n in sizes.items()}
    b = {h: torch.randn(6, n) for h, n in sizes.items()}
    one = torch.ones(6)
    da, db = ActionDist(a, masks, one, one), ActionDist(b, masks, one, one)
    assert kl_heads(da, da).abs().max() < 1e-6
    kl = kl_heads(da, db)
    assert (kl >= -1e-6).all() and kl.sum() > 0
    h = "ball"
    legal = da.logp[h] > NEG / 2
    direct = (da.logp[h].exp() * (da.logp[h] - db.logp[h]) * legal).sum(-1)
    torch.testing.assert_close(kl[:, 2], direct)


# --- trainer on the mock env ----------------------------------------------------------------

def _mock_cfg(tmp_path, *over):
    cfg = presets.get("mock")
    cfg.env.n_envs = 4
    cfg.ppo.rollout = 30
    cfg.run.out_dir = str(tmp_path)
    cfg.run.tensorboard = False
    return C.apply_overrides(cfg, list(over))


def test_init_parts_actor_only_leaves_a_fresh_critic(tmp_path):
    a = Runner(_mock_cfg(tmp_path, "run.name=a"))
    try:
        a.train(2, final=False)
        a.save(tmp_path / "ck.pt")
    finally:
        a.close()
    fresh = Runner(_mock_cfg(tmp_path, "run.name=fresh"))
    b = Runner(_mock_cfg(tmp_path, "run.name=b", f"run.init_from='{tmp_path / 'ck.pt'}'",
                         "run.init_parts=['actor']"))
    for pa, pb in zip(a.actor.parameters(), b.actor.parameters()):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)
    for pf, pb in zip(fresh.critic.parameters(), b.critic.parameters()):
        torch.testing.assert_close(pf, pb, rtol=0, atol=0)
    assert any((pa - pb).abs().max() > 0 for pa, pb in zip(a.critic.parameters(), b.critic.parameters()))
    with pytest.raises(ValueError):
        Runner(_mock_cfg(tmp_path, "run.name=c", f"run.init_from='{tmp_path / 'ck.pt'}'",
                         "run.init_parts=['actr']"))


def test_critic_warmup_freezes_the_actor_then_releases_it(tmp_path):
    r = Runner(_mock_cfg(tmp_path, "ppo.critic_warmup=2", "ppo.kl_ref=0.1"))
    try:
        actor0 = [p.detach().clone() for p in r.actor.parameters()]
        critic0 = [p.detach().clone() for p in r.critic.parameters()]
        rows = r.train(2, final=False)
        for p0, p in zip(actor0, r.actor.parameters()):
            torch.testing.assert_close(p0, p, rtol=0, atol=0)
        assert any((p0 - p).abs().max() > 0 for p0, p in zip(critic0, r.critic.parameters()))
        assert all(row["warmup"] for row in rows) and all(row["kl_ref_value"] < 1e-6 for row in rows)
        rows += r.train(5, final=False)
    finally:
        r.close()
    assert not rows[-1]["warmup"]
    assert any((p0 - p).abs().max() > 0 for p0, p in zip(actor0, r.actor.parameters()))
    assert rows[-1]["kl_ref_value"] > 0, "the actor has moved from the reference"
    for p0, p in zip(actor0, r.ppo.ref_actor.parameters()):
        torch.testing.assert_close(p0, p, rtol=0, atol=0)


def test_kl_ref_keeps_the_actor_closer_to_the_copy(tmp_path):
    def drift(kl):
        r = Runner(_mock_cfg(tmp_path, f"run.name=k{kl}", "ppo.kl_ref=" + str(kl), "ppo.lr_actor=0.005"))
        try:
            return r.train(6, final=False)[-1]["kl_ref_value"]
        finally:
            r.close()
    free = drift(1e-9)
    held = drift(50.0)
    assert held < free


def test_save_every_keeps_numbered_checkpoints(tmp_path):
    r = Runner(_mock_cfg(tmp_path, "run.name=s", "run.save_every=2"))
    try:
        r.train(5, final=False)
    finally:
        r.close()
    assert sorted(p.name for p in (tmp_path / "mock" / "s").glob("checkpoint_u*.pt")) == \
        ["checkpoint_u2.pt", "checkpoint_u4.pt"]


def test_finetune_preset():
    cfg = presets.get("11v11_ft")
    assert cfg.env.scenario == "11_vs_11_stochastic" and cfg.env.set_pieces_ai and not cfg.env.ai_on_ball
    assert {k: cfg.env.config[k] for k in ("left_team_difficulty", "right_team_difficulty")} == \
        {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    assert cfg.env.mask_rules == ["shot_zone", "slide_near", "touchline"]
    assert cfg.env.config["shaping_gamma"] == cfg.ppo.gamma == 0.995
    assert cfg.run.init_from == presets.RUN7 and cfg.run.init_parts == ["actor"]
    assert cfg.ppo.critic_warmup == 50 and cfg.ppo.kl_ref == 0.1 and not cfg.ppo.lr_decay
    assert cfg.run.eval_every == 0 and cfg.run.save_every == 100


def test_recovery_pays_open_play_ball_winning_both_ways():
    t = rw.RewardTerms()
    seq = [(raw(0, 2), 0), (raw(-1), 0), (raw(1, 4), 0),     # they win it (after a loose step)
           (raw(1, 5), 0), (raw(0, 3), 0),                    # their pass; we win it back
           (raw(-1), 0), (raw(-1, mode=3), 0), (raw(1, 6), 0),  # out; their restart: not counted
           (raw(0, 8), 0)]                                    # we win it in open play
    r = [o["recovery"][1] for o in run(t, seq)]
    assert r == pytest.approx([0, 0, -rw.RECOVERY, 0, rw.RECOVERY, 0, 0, 0, rw.RECOVERY])
    assert t.zero_sum["won_us"] == 2 and t.zero_sum["won_them"] == 1
    t = rw.RewardTerms()                                       # a kick-off starts afresh
    seq = [(raw(1, 4), 0), (raw(-1), -1), (raw(0, 9, mode=rw.MODE_KICKOFF), 0), (raw(0, 7), 0)]
    assert sum(o["recovery"][1] for o in run(t, seq)) == 0.0
    t = rw.RewardTerms()                                       # mirrored: their team's version is minus ours
    seq = [(raw(0, 2), 0), (raw(1, 4), 0), (raw(0, 3), 0)]
    mir = [(raw(1, 2), 0), (raw(0, 4), 0), (raw(1, 3), 0)]
    a = [o["recovery"][1] for o in run(t, seq)]
    b = [o["recovery"][1] for o in run(rw.RewardTerms(), mir)]
    assert a == pytest.approx([-x for x in b])


def test_head_priors_reset_a_head_to_the_prior_and_kl_ref_heads_skip_it(tmp_path):
    prior = [0.7, 0.12, 0.08, 0.08, 0.02]
    r = Runner(_mock_cfg(tmp_path, "run.name=hp", f"run.head_priors={{'defend': {prior}}}",
                         "ppo.kl_ref=0.1", "ppo.kl_ref_heads=['move','speed','ball']"))
    try:
        x = torch.randn(64, r.actor.heads["defend"].in_features)
        p = torch.softmax(r.actor.heads["defend"](x), -1)
        torch.testing.assert_close(p.mean(0), torch.tensor(prior), atol=0.02, rtol=0)
        # the reference was taken after the reset
        torch.testing.assert_close(r.ppo.ref_actor.heads["defend"].bias, r.actor.heads["defend"].bias)
        rows = r.train(3, final=False)
        assert rows[-1]["kl_ref_value"] >= 0
    finally:
        r.close()
    with pytest.raises(ValueError):
        Runner(_mock_cfg(tmp_path, "run.name=hq", "run.head_priors={'defend': [0.5, 0.5]}"))


def test_kl_ref_heads_exclude_a_head_from_the_anchor(tmp_path):
    """Only the defend head moves (others' logits pinned): with defend excluded, kl_ref is 0."""
    from mappo.distributions import ActionDist as AD
    torch.manual_seed(0)
    masks = {h: torch.ones(4, n, dtype=torch.bool) for h, n in (("move", 17), ("speed", 3), ("ball", 8), ("defend", 5))}
    base = {h: torch.randn(4, m.shape[1]) for h, m in masks.items()}
    moved = {**base, "defend": base["defend"] + torch.randn(4, 5)}
    one = torch.ones(4)
    kl = kl_heads(AD(base, masks, one, one), AD(moved, masks, one, one))
    hm = torch.tensor([1.0, 1.0, 1.0, 0.0])
    assert (kl * hm).sum() == pytest.approx(0.0, abs=1e-6) and kl[:, 3].sum() > 0


def test_finetune_b_preset():
    cfg = presets.get("11v11_ft_b")
    assert "recovery" in cfg.reward.keys and cfg.ppo.kl_ref_heads == ["move", "speed", "ball"]
    assert cfg.run.head_priors == {"defend": presets.DEFEND_PRIOR}
    assert cfg.ppo.lr_actor == 3e-4 and cfg.ppo.kl_ref == 0.03
    assert cfg.run.init_from == presets.FT_A and cfg.run.init_parts == ["actor", "critic", "value_norm"]
    assert cfg.env.config["shaping_gamma"] == cfg.ppo.gamma


# --- set pieces in the real engine ----------------------------------------------------------

def test_set_pieces_are_handed_to_the_ai_and_open_play_is_not():
    """The AI plays our team until the first set piece; then our idle team: with the flag,
    set-piece steps come back overridden for every outfield slot and open-play steps don't."""
    from outfield.env import OutfieldEnv

    idle = {h: np.zeros(N, int) for h in ("move", "speed", "ball", "defend")}
    idle["power"] = np.zeros(N, np.float32)
    seen = {}
    for flag in (True, False):
        env = OutfieldEnv("11_vs_11_stochastic", seed=7, ai_on_ball=False, sampler=None,
                          set_pieces_ai=flag, config={"left_team_difficulty": 0.95,
                                                      "right_team_difficulty": 0.95})
        try:
            env.reset()
            everyone = env.present.copy()
            everyone[0] = False
            for _ in range(3000):
                if int(env.raw_list[0]["game_mode"]) != 0:
                    break
                env.step(idle, teacher=everyone)
            assert int(env.raw_list[0]["game_mode"]) != 0, "no set piece in a whole match"
            rows = []
            for _ in range(150):
                mode = int(env.raw_list[0]["game_mode"])
                _, rewards, term, trunc, info = env.step(idle)
                rows.append((mode, info["overridden"].copy()))
                assert "zero_sum" in info["ball_stats"] and "holding" in rewards
                if term or trunc:
                    break
        finally:
            env.close()
        seen[flag] = rows
    set_piece = [o for m, o in seen[True] if m != 0]
    open_play = [o for m, o in seen[True] if m == 0]
    assert set_piece and open_play, "a set piece, then open play"
    assert all(o[1:].all() for o in set_piece)
    assert not any(o[1:].any() for o in open_play)
    assert not any(o[1:].any() for _, o in seen[False]), "flag off: nothing handed"


def test_mask_rules_run_in_the_engine_and_are_counted():
    from outfield.env import OutfieldEnv
    from outfield.env import actions as act

    env = OutfieldEnv("11_vs_11_stochastic", seed=3, ai_on_ball=False, sampler=None, set_pieces_ai=True,
                      mask_rules=act.RULES, config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    try:
        obs = env.reset()
        rng = np.random.default_rng(0)
        for _ in range(200):
            acts = {h: np.array([rng.choice(np.flatnonzero(r)) for r in obs["masks"][h]])
                    for h in ("move", "speed", "ball", "defend")}
            acts["power"] = np.full(N, 0.5, np.float32)
            obs, _, term, trunc, info = env.step(acts)
            assert all(obs["masks"][h].any(axis=1).all() for h in obs["masks"])
        assert set(info["ball_stats"]["rules"]) == set(act.RULES)
    finally:
        env.close()
    with pytest.raises(ValueError):
        OutfieldEnv("11_vs_11_stochastic", mask_rules=("nope",))


# --- mappo.compare_ft ----------------------------------------------------------------------

def test_compare_summary_is_paired_against_the_first_player():
    from mappo import compare_ft as cf
    zs = {k: 0 for k in ("holding_us", "holding_them", "passes_us", "passes_them", "goal_passes_us",
                         "goal_passes_them", "grouped_us", "grouped_them", "off_pitch_us", "off_pitch_them")}

    def ep(gd, ga, hold_us):
        return {"gd": gd, "goals_for": gd + ga, "goals_against": ga, "zs": {**zs, "holding_us": hold_us}}
    s = cf.summarise({"a": [ep(-3, 3, 0), ep(-1, 1, 10)], "b": [ep(-1, 2, 100), ep(0, 1, 200)]})
    assert s["b"]["minus_first"]["gd"][0] == pytest.approx(1.5)
    assert s["a"]["mean"]["holding"][0] == pytest.approx(5 * rw.HOLDING)
    assert "minus_first" not in s["a"]
    assert cf.zero_sum_totals({**zs, "grouped_us": 10, "grouped_them": 4})["grouping"] == pytest.approx(6 * rw.GROUPING)


# --- chase_zs: zero-sum chase -----------------------------------------------------------------

def _mirror(r):
    """The same state from their side: teams swapped, coordinates and owner team flipped."""
    flip = {-1: -1, 0: 1, 1: 0}
    return {**r, "left_team": -np.asarray(r["right_team"]), "right_team": -np.asarray(r["left_team"]),
            "ball": np.array([-r["ball"][0], -r["ball"][1], r["ball"][2]]),
            "ball_owned_team": flip[int(r["ball_owned_team"])]}


def _loose(ball_x, ours_x, theirs_x, owner=-1, mode=0):
    r = raw(owner, 3 if owner != -1 else -1, mode)
    r["ball"] = np.array([ball_x, 0.0, 0.1])
    r["left_team"] = np.tile([-0.9, 0.4], (11, 1)).astype(float)     # everyone else far away
    r["right_team"] = np.tile([0.9, -0.4], (11, 1)).astype(float)
    r["left_team"][1] = [ours_x, 0.0]
    r["right_team"][1] = [theirs_x, 0.0]
    return r


def test_chase_zs_potential_is_their_distance_minus_ours_and_mirrors_to_minus():
    r = _loose(0.0, -0.1, 0.2)   # ours 5.44 m, theirs 10.88 m from the ball
    assert rw.chase_zs_potential(r) == pytest.approx(rw.CHASE_PER_M * 0.1 * rw.X_M, rel=1e-6)
    assert rw.chase_zs_potential(_mirror(r)) == pytest.approx(-rw.chase_zs_potential(r))
    assert rw.chase_zs_potential(_loose(0.0, -0.1, 0.2, owner=0)) == 0.0, "someone has it"
    assert rw.chase_zs_potential(_loose(0.0, -0.1, 0.2, mode=3)) == 0.0, "a set piece"


def test_chase_zs_is_zero_sum_step_by_step_and_a_loop_nets_zero():
    states = [_loose(0.0, x, 0.25 - 0.05 * k, owner=(-1 if k < 5 else 1))
              for k, x in enumerate((-0.3, -0.2, -0.1, -0.05, -0.2, -0.2))]
    us, them = rw.RewardTerms(shaping_gamma=0.995), rw.RewardTerms(shaping_gamma=0.995)
    us.reset(states[0])
    them.reset(_mirror(states[0]))
    for st in states[1:]:
        a = us(st, 0, P, 0, False, [], NAN)["chase_zs"][1]
        b = them(_mirror(st), 0, P, 0, False, [], NAN)["chase_zs"][1]
        assert a == pytest.approx(-b, abs=1e-7)
    loop = rw.RewardTerms(shaping_gamma=1.0)
    path = [_loose(0.0, -0.3, 0.2), _loose(0.0, -0.1, 0.25), _loose(0.0, -0.2, 0.1), _loose(0.0, -0.3, 0.2)]
    loop.reset(path[0])
    assert sum(loop(st, 0, P, 0, False, [], NAN)["chase_zs"][1] for st in path[1:]) == pytest.approx(0.0, abs=1e-7)
    g = rw.RewardTerms(shaping_gamma=0.995)
    g.reset(path[0])
    paid = g(path[1], 0, P, 0, False, [], NAN)["chase_zs"][1]
    assert paid == pytest.approx(0.995 * rw.chase_zs_potential(path[1]) - rw.chase_zs_potential(path[0]))


def test_potential_terms_need_shaping_gamma_equal_to_ppo_gamma(tmp_path):
    cfg = presets.get("11v11_ft")
    cfg.run.out_dir = str(tmp_path)
    cfg.run.init_from = ""
    cfg.ppo.gamma = 0.99
    with pytest.raises(ValueError, match="shaping_gamma"):
        Runner(cfg)
    cfg.ppo.gamma = 0.995
    Runner(cfg)


def test_warmup_ev_gate_holds_the_actor_until_the_cap_and_never_refreezes(tmp_path):
    r = Runner(_mock_cfg(tmp_path, "run.name=g", "ppo.critic_warmup=1", "ppo.critic_warmup_ev=2.0",
                         "ppo.critic_warmup_max=4"))
    try:
        rows = r.train(6, final=False)
        r.save(tmp_path / "g.pt")
    finally:
        r.close()
    assert [row["warmup"] for row in rows] == [True, True, True, True, False, False]
    b = Runner(_mock_cfg(tmp_path, "run.name=h", "ppo.critic_warmup=1", "ppo.critic_warmup_ev=2.0",
                         "ppo.critic_warmup_max=4"))
    b.load(tmp_path / "g.pt", restore_env=False)
    assert b.actor_released and not b._actor_frozen()


# --- run C / D: press potentials, territory, defence counters, the drill (2026-12-07) --------

def _carried(owner, ball_x, ours_x, theirs_x, mode=0):
    """Player 3 of `owner` on the ball at ball_x; one chaser of the other side at *_x."""
    r = _loose(ball_x, ours_x, theirs_x, owner=owner, mode=mode)
    carriers = "left_team" if owner == 0 else "right_team"
    r[carriers][3] = [ball_x, 0.0]
    return r


def test_press_and_territory_potentials_mirror_to_minus():
    r = _carried(1, 0.0, -0.1, 0.3)                  # their carrier, our chaser 5.44 m away
    assert rw.press_potential(r) == pytest.approx(-rw.PRESS_PER_M * 0.1 * rw.X_M, rel=1e-6)
    assert rw.press_potential(_mirror(r)) == pytest.approx(-rw.press_potential(r))
    r0 = _carried(0, 0.2, -0.5, 0.25)               # our carrier, their chaser 2.72 m away
    assert rw.press_potential(r0) == pytest.approx(rw.PRESS_PER_M * 0.05 * rw.X_M, rel=1e-6)
    assert rw.press_potential(_carried(1, 0.0, -0.1, 0.3, mode=3)) == 0.0
    assert rw.press_potential(_loose(0.0, -0.1, 0.3)) == 0.0, "loose: chase_zs's job"
    assert rw.territory_potential(r0) == pytest.approx(rw.TERRITORY * 0.2)
    assert rw.territory_potential(_mirror(r0)) == pytest.approx(-rw.territory_potential(r0))


def test_press_and_territory_are_zero_sum_per_step_and_loops_net_zero():
    path = [_carried(1, 0.0, -0.3, 0.3), _carried(1, -0.1, -0.2, 0.3), _carried(1, -0.3, -0.31, 0.3),
            _loose(-0.3, -0.31, 0.3), _carried(0, -0.3, -0.5, 0.0), _carried(1, 0.0, -0.3, 0.3)]
    for key in ("press_zs", "territory_zs"):
        us, them = rw.RewardTerms(shaping_gamma=0.995), rw.RewardTerms(shaping_gamma=0.995)
        us.reset(path[0])
        them.reset(_mirror(path[0]))
        for st in path[1:]:
            a = us(st, 0, P, 0, False, [], NAN)[key][1]
            b = them(_mirror(st), 0, P, 0, False, [], NAN)[key][1]
            assert a == pytest.approx(-b, abs=1e-7), key
        loop = rw.RewardTerms(shaping_gamma=1.0)
        loop.reset(path[0])
        assert sum(loop(st, 0, P, 0, False, [], NAN)[key][1] for st in path[1:]) == pytest.approx(0.0, abs=1e-7)


def test_defence_counters_and_def_outcome():
    t = rw.RewardTerms()
    seq = [_carried(1, 0.0, -0.05, 0.3), _carried(1, 0.0, -0.5, 0.3), _carried(0, 0.0, -0.5, 0.3)]
    out = [t(r, 0, P, 0, False, [], NAN) for r in seq[:2]]
    last = t(seq[2], 0, P, 0, False, [], NAN, terminal=True, outcome="won_ball")
    z = t.zero_sum
    assert z["their_possessions"] == 1 and z["their_carrier_steps"] == 2 and z["pressed_steps"] == 1
    assert z["won_us"] == 1
    assert all(o["def_outcome"][1] == 0 for o in out) and last["def_outcome"][1] == rw.DEF_WON


def test_potential_keys_all_need_the_gamma_check(tmp_path):
    cfg = presets.get("11v11_ft_c")
    cfg.run.out_dir, cfg.run.init_from = str(tmp_path), ""
    cfg.reward.keys = ["goal", "territory_zs"]
    cfg.ppo.gamma = 0.99
    with pytest.raises(ValueError, match="territory_zs"):
        Runner(cfg)


def test_run_c_and_drill_presets():
    c = presets.get("11v11_ft_c")
    assert "press_near" in c.env.mask_rules and {"territory_zs", "press_zs", "recovery"} <= set(c.reward.keys)
    assert c.ppo.lr_actor == 1e-4 and c.ppo.kl_ref == 0.1 and c.ppo.kl_ref_heads == ["move", "speed", "ball"]
    assert c.run.head_priors == {"defend": presets.DEFEND_PRIOR_C}
    d = presets.get("11v11_def")
    assert d.env.scenarios.count("def_11v11") == presets.DRILL_GAMES and len(d.env.scenarios) == d.env.n_envs
    assert "def_outcome" in d.reward.keys and d.ppo.rollout == 800


def test_entropy_defend_raises_the_defend_heads_entropy(tmp_path, monkeypatch):
    from mappo import mock_env
    obs = mock_env.MockVecEnv._obs

    def obs_with_pressure(self, k):     # the mock allows no defend choice; open "pressure"
        o = obs(self, k)
        o["masks"]["defend"][o["present"], 1] = True
        return o
    monkeypatch.setattr(mock_env.MockVecEnv, "_obs", obs_with_pressure)

    def ent(coef):
        torch.manual_seed(0)
        np.random.seed(0)
        r = Runner(_mock_cfg(tmp_path, f"run.name=e{coef}", f"ppo.entropy_defend={coef}",
                             "ppo.lr_actor=0.005", "run.head_priors={'defend': [0.96, 0.01, 0.01, 0.01, 0.01]}"))
        try:
            return r.train(6, final=False)[-1]["entropy_defend"]
        finally:
            r.close()
    assert ent(5.0) > ent(0.0)


def test_explore_preset():
    x = presets.get("11v11_def_x")
    assert x.ppo.lr_actor == 3e-4 and x.ppo.kl_ref == 0.03 and x.ppo.entropy_defend == 0.01
    assert x.run.head_priors == {"defend": presets.DEFEND_PRIOR_X} and "def_11v11" in x.env.scenarios


def test_episode_summary_splits_mixed_scenes():
    from mappo.runner import Runner as R
    eps = [{"return": 1.0, "length": 10, "outcome": "won_ball", "parts": {"goals_for": 0, "goals_against": 0},
            "zero_sum": None, "rules": None, "scene": "def_11v11"},
           {"return": -1.0, "length": 3000, "outcome": "time", "parts": {"goals_for": 0, "goals_against": 2},
            "zero_sum": None, "rules": None, "scene": "11_vs_11_stochastic"}]
    s = R._summarise(eps)
    assert s["episodes"] == 2 and s["goal_diff"] == pytest.approx(-1.0)
    m = R._summarise([e for e in eps if e["scene"] == "11_vs_11_stochastic"])
    assert m["goal_diff"] == -2.0


def test_compare_summary_has_error_bars_and_paired_differences_for_every_column():
    from mappo import compare_ft as cf
    zs = {k: 0 for k in ("holding_us", "holding_them", "passes_us", "passes_them", "goal_passes_us",
                         "goal_passes_them", "grouped_us", "grouped_them", "off_pitch_us", "off_pitch_them",
                         "won_us", "won_them", "their_possessions", "their_carrier_steps", "pressed_steps")}

    def ep(gd, won, poss):
        return {"gd": gd, "goals_for": 0, "goals_against": -gd,
                "zs": {**zs, "won_us": won, "their_possessions": poss, "their_carrier_steps": 10, "pressed_steps": won}}
    s = cf.summarise({"a": [ep(-3, 1, 10), ep(-1, 2, 10), ep(-2, 0, 10)],
                      "b": [ep(-1, 3, 10), ep(0, 4, 10), ep(-2, 2, 10)]})
    b = s["b"]
    assert b["n"] == 3 and b["mean"]["won_back_share"][0] == pytest.approx(0.3)
    assert b["minus_first"]["won_back_share"][0] == pytest.approx(0.2)
    assert b["minus_first"]["gd"] == pytest.approx((1.0, 1 / np.sqrt(3)))
    lo, hi = b["minus_first_ci95"]["gd"]
    assert lo < 1.0 < hi and hi - 1.0 == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)   # t(0.975, 2)
    assert all(k in s["a"]["ci95"] for k in s["a"]["mean"])


def test_train_summary_se_uses_matches_not_updates():
    from mappo import train_summary as ts
    rng = np.random.default_rng(0)
    matches = rng.normal(-4, 2, size=(400, 8))           # 400 updates of 8 matches each
    m, se = ts.weighted_mean_se(matches.mean(1), np.full(400, 8))
    assert m == pytest.approx(matches.mean()) and se == pytest.approx(2 / np.sqrt(3200), rel=0.1)


def test_defence_drill_in_the_engine_ends_on_a_ball_win():
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("def_11v11", seed=7, ai_on_ball=False, keeper="builtin", sampler=None,
                      config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    acts = {h: np.zeros(11, np.int64) for h in ("move", "speed", "ball", "defend")}
    acts["power"] = np.zeros(11, np.float32)
    outcomes = []
    try:
        for _ in range(4):
            obs = env.reset()
            raw0 = env.raw_list[0]
            assert np.asarray(raw0["right_team"]).shape[0] == 11 and obs["present"].sum() == 11
            while True:
                teach = obs["present"].copy()
                teach[0] = False                          # the AI defends for us
                obs, r, term, trunc, info = env.step(acts, teacher=teach)
                if term or trunc:
                    outcomes.append(info["outcome"])
                    if info["outcome"] == "won_ball":
                        assert r["def_outcome"][1] == pytest.approx(rw.DEF_WON)
                    break
    finally:
        env.close()
    assert "won_ball" in outcomes and all(o in ("won_ball", "lost_ball", "goal_against", "goal_for",
                                                "out_of_play", "time") for o in outcomes)


def test_vecenv_mixes_a_drill_with_a_full_match():
    from outfield.env.vec import VecEnv
    v = VecEnv(2, scenarios=["def_11v11", "11_vs_11_stochastic"], seeds=[1, 2], ai_on_ball=False,
               keeper="builtin", sampler=None, config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    try:
        obs = v.reset()
        assert obs["actor"].shape[0] == 2 and obs["present"].all()
        acts = {h: np.zeros((2, 11), np.int64) for h in ("move", "speed", "ball", "defend")}
        acts["power"] = np.zeros((2, 11), np.float32)
        _, _, _, _, infos = v.step(acts)
        assert len(infos) == 2
    finally:
        v.close()
