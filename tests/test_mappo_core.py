"""MAPPO core, no engine: GAE, ValueNorm, distributions, model, loss masks,
reward mixing, config, and the runner on the mock env (docs/mappo_plan.md §9)."""

import copy
import math

import numpy as np
import pytest
import torch

from outfield.env import rewards as rw

from mappo import config as C
from mappo import presets
from mappo.buffer import Buffer
from mappo.distributions import HEADS, SIZES, ActionDist, head_weights, joint
from mappo.model import ROW, SELF_ACTIVE, Actor, Critic, MATES
from mappo.ppo import PPO
from mappo.rewards_mix import RewardMixer
from mappo.runner import FrameStack, Policy, Runner
from mappo.valuenorm import ValueNorm
from outfield.env import observation as ob

N = 11
MASK_SIZES = {h: SIZES[h] for h in HEADS}


# --- GAE ----------------------------------------------------------------------------------------

def _naive_gae(r, v, last, term, trunc, boot, gamma, lam):
    T, E, n = r.shape
    adv = np.zeros_like(r)
    for e in range(E):
        for i in range(n):
            a = 0.0
            for t in reversed(range(T)):
                if term[t, e]:
                    nxt, a = 0.0, 0.0
                elif trunc[t, e]:
                    nxt, a = boot[t, e, i], 0.0
                else:
                    nxt = last[e, i] if t == T - 1 else v[t + 1, e, i]
                delta = r[t, e, i] + gamma * nxt - v[t, e, i]
                a = delta + gamma * lam * a
                adv[t, e, i] = a
    return adv


def test_gae_matches_a_naive_loop_with_both_kinds_of_end():
    rng = np.random.default_rng(0)
    T, E = 12, 3
    buf = Buffer(T, E, 4, 4, MASK_SIZES)
    buf.rewards[:] = rng.normal(size=buf.rewards.shape)
    buf.values[:] = rng.normal(size=buf.values.shape)
    buf.last_values[:] = rng.normal(size=buf.last_values.shape)
    buf.boot[:] = rng.normal(size=buf.boot.shape)
    buf.terminated[3, 0] = buf.terminated[7, 2] = True
    buf.truncated[5, 1] = buf.truncated[9, 0] = True
    buf.present[:, :, :4] = True
    adv, ret = buf.gae(0.97, 0.9)
    want = _naive_gae(buf.rewards, buf.values, buf.last_values, buf.terminated, buf.truncated, buf.boot, 0.97, 0.9)
    np.testing.assert_allclose(adv[:, :, :4], want[:, :, :4], rtol=1e-5, atol=1e-5)
    assert not adv[:, :, 4:].any() and not ret[:, :, 4:].any(), "absent agents get nothing"
    np.testing.assert_allclose(ret, (adv + buf.values) * buf.present, atol=1e-6)


# --- ValueNorm ------------------------------------------------------------------------------------

def test_value_norm_tracks_mean_and_variance():
    vn = ValueNorm(beta=0.9)
    rng = np.random.default_rng(1)
    xs = [rng.normal(3.0, 2.0, 500) for _ in range(5)]
    m = msq = deb = 0.0
    for x in xs:
        vn.update(torch.tensor(x, dtype=torch.float32))
        m, msq, deb = m * 0.9 + x.mean() * 0.1, msq * 0.9 + (x ** 2).mean() * 0.1, deb * 0.9 + 0.1
    mean, var = vn.mean_var()
    assert float(mean) == pytest.approx(m / deb, rel=1e-4)
    assert float(var) == pytest.approx(msq / deb - (m / deb) ** 2, rel=1e-3)
    y = torch.randn(100)
    torch.testing.assert_close(vn.denormalize(vn.normalize(y)), y, rtol=1e-5, atol=1e-5)


# --- distributions -------------------------------------------------------------------------------

def _dist(B=64, seed=0, masks=None):
    g = torch.Generator().manual_seed(seed)
    logits = {h: torch.randn(B, SIZES[h], generator=g) for h in HEADS}
    if masks is None:
        masks = {h: torch.rand(B, SIZES[h], generator=g) < 0.5 for h in HEADS}
        for h in HEADS:
            masks[h][:, 0] = True
    a, b = 1 + torch.rand(B, generator=g) * 3, 1 + torch.rand(B, generator=g) * 3
    return ActionDist(logits, masks, a, b), masks


def test_masked_heads_never_sample_an_illegal_choice():
    torch.manual_seed(0)
    d, masks = _dist(512)
    for _ in range(20):
        acts = d.sample()
        for h in HEADS:
            assert masks[h].gather(1, acts[h].unsqueeze(1)).all(), h
        assert ((acts["power"] > 0) & (acts["power"] < 1)).all()


def test_joint_log_prob_is_the_sum_of_heads_and_power_counts_only_with_a_kick():
    torch.manual_seed(1)
    d, _ = _dist(256)
    acts = d.sample()
    lp = d.head_log_probs(acts)
    assert torch.isfinite(lp).all()
    w = head_weights(acts["ball"], None)
    kick = (acts["ball"] >= 1).float()
    want = lp[:, :4].sum(-1) + kick * lp[:, 4]
    torch.testing.assert_close(joint(lp, w), want)
    # a head with one legal choice: log-prob 0, entropy 0
    only0 = {h: torch.zeros(4, SIZES[h], dtype=torch.bool) for h in HEADS}
    for h in HEADS:
        only0[h][:, 0] = True
    d0, _ = _dist(4, masks=only0)
    a0 = d0.sample()
    assert (d0.head_log_probs(a0)[:, :4].abs() < 1e-6).all()
    assert (d0.head_entropies()[:, :4].abs() < 1e-6).all()
    # extreme power samples stay finite after the clamp
    a0["power"] = torch.tensor([0.0, 1.0, 1e-9, 1 - 1e-9])
    assert torch.isfinite(d0.head_log_probs(a0)[:, 4]).all()


def test_executed_weights_drop_a_heads_log_prob():
    torch.manual_seed(2)
    d, _ = _dist(32)
    acts = d.sample()
    lp = d.head_log_probs(acts)
    ex = torch.ones(32, 5, dtype=torch.bool)
    ex[:, 1] = False  # speed deferred
    w = head_weights(acts["ball"], ex)
    torch.testing.assert_close(joint(lp, w), lp[:, 0] + lp[:, 2] + lp[:, 3] + w[:, 4] * lp[:, 4])


# --- model ----------------------------------------------------------------------------------------

def _rows(n_present, B=5, seed=0):
    """[B, 11, 960] rows like the wrapper's: n_present players, active, with noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros((B, N, ROW), np.float32)
    x[:, :n_present] = rng.normal(0, 0.5, (B, n_present, ROW))
    for i in range(n_present):
        x[:, i, SELF_ACTIVE] = 1.0
        mates = x[:, i, MATES].reshape(B, 10, ob.MATE_SIZE)
        mates[:, :, ob.MATE["active"].start] = 0.0
        mates[:, :n_present - 1, ob.MATE["active"].start] = 1.0
        mates[:, n_present - 1:] = 0.0
        x[:, i, MATES] = mates.reshape(B, -1)
        opps = x[:, i, ob.ACTOR_LAYOUT["opponents"]].reshape(B, N, ob.OPP_SIZE)
        opps[:, n_present:] = 0.0
        opps[:, :n_present, ob.OPP["active"].start] = 1.0
        x[:, i, ob.ACTOR_LAYOUT["opponents"]] = opps.reshape(B, -1)
    return x


@pytest.mark.parametrize("pool", ["meanmax", "attention"])
def test_actor_shapes_order_invariance_and_absent_rows(pool):
    torch.manual_seed(0)
    actor = Actor(C.ModelCfg(pool=pool))
    for n in (3, 4, 6, 11):
        x = torch.from_numpy(_rows(n)[:, 0])
        logits, a, b = actor(x)
        assert logits["move"].shape == (5, 17) and a.shape == (5,) and (a > 1).all()
    x = _rows(5)[:, 0].copy()
    ref = actor(torch.from_numpy(x))[0]["move"]
    mates = x[:, MATES].reshape(5, 10, ob.MATE_SIZE)
    perm = mates[:, [3, 1, 0, 2, 4, 5, 6, 7, 8, 9]]
    x2 = x.copy()
    x2[:, MATES] = perm.reshape(5, -1)
    torch.testing.assert_close(actor(torch.from_numpy(x2))[0]["move"], ref, rtol=1e-5, atol=1e-5)
    # junk in an inactive row changes nothing
    x3 = x.copy()
    junk = x3[:, MATES].reshape(5, 10, ob.MATE_SIZE)
    junk[:, 8, :] = 7.0
    junk[:, 8, ob.MATE["active"].start] = 0.0
    x3[:, MATES] = junk.reshape(5, -1)
    torch.testing.assert_close(actor(torch.from_numpy(x3))[0]["move"], ref, rtol=1e-5, atol=1e-5)
    # nobody active at all: still finite (bug D2)
    x4 = np.zeros((2, ROW), np.float32)
    assert all(torch.isfinite(v).all() for v in actor(torch.from_numpy(x4))[0].values())


@pytest.mark.parametrize("mode", ["ep", "as", "fp"])
def test_critic_modes_and_death_mask(mode):
    torch.manual_seed(0)
    critic = Critic(C.ModelCfg(critic_input=mode))
    B = 6
    state = torch.randn(B, 2016)
    row = torch.randn(B, ROW)
    slot = torch.arange(B)
    v = critic(state, row, slot, torch.ones(B, dtype=torch.bool))
    assert v.shape == (B,) and torch.isfinite(v).all()
    dead = torch.zeros(B, dtype=torch.bool)
    torch.testing.assert_close(critic(state, row, slot, dead),
                               critic(torch.zeros_like(state), torch.zeros_like(row), slot, dead))


def test_compact_mode_equals_padded_mode():
    torch.manual_seed(0)
    cfg = C.ModelCfg()
    actor, critic = Actor(cfg), Critic(cfg)
    from mappo.valuenorm import Identity
    x = _rows(4, B=3)
    present = np.zeros((3, N), bool)
    present[:, :4] = True
    state = np.random.default_rng(0).normal(size=(3, 2016)).astype(np.float32)
    masks = {h: np.ones((3, N, SIZES[h]), bool) for h in HEADS}
    alive = present.copy()
    out = []
    for compact in (False, True):
        p = Policy(actor, critic, Identity(), torch.device("cpu"), compact=compact)
        out.append(p.act(x, state, masks, present, alive, greedy=True))
    for h in HEADS:
        np.testing.assert_array_equal(out[0][0][h][present], out[1][0][h][present])
    np.testing.assert_allclose(out[0][1][present], out[1][1][present], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[0][2][present], out[1][2][present], rtol=1e-5, atol=1e-5)


# --- the loss masks --------------------------------------------------------------------------------

def _filled_buffer(seed=0):
    rng = np.random.default_rng(seed)
    T, E = 6, 2
    buf = Buffer(T, E, ROW, 2016, MASK_SIZES)
    x = _rows(4, B=T * E, seed=seed).reshape(T, E, N, ROW)
    buf.actor[:] = x
    buf.state[:] = rng.normal(size=buf.state.shape)
    for h in HEADS:
        buf.masks[h][:] = True
        buf.actions[h][:] = rng.integers(0, SIZES[h], buf.actions[h].shape)
    buf.actions["power"][:] = rng.uniform(0.1, 0.9, buf.actions["power"].shape)
    buf.logp[:] = -1.0
    buf.values[:] = rng.normal(size=buf.values.shape)
    buf.rewards[:] = rng.normal(size=buf.rewards.shape)
    buf.present[:, :, :4] = True
    buf.trained[:, :, 1:4] = True
    buf.alive[:, :, :4] = True
    buf.t = T
    return buf


def _actor_after_update(buf, cfg):
    torch.manual_seed(0)
    np.random.seed(0)
    m = C.ModelCfg(own_hidden=32, set_hidden=16, trunk=32, critic_hidden=32)
    actor, critic = Actor(m), Critic(m)
    ppo = PPO(actor, critic, ValueNorm(), cfg, torch.device("cpu"))
    adv, ret = buf.gae(0.99, 0.95)
    ppo.update(buf, adv, ret)
    return actor, critic


def test_actor_loss_ignores_overridden_and_absent_rows_and_critic_keeps_overridden():
    cfg = C.PPOCfg(epochs=1, minibatches=1)
    a = _filled_buffer()
    a.overridden[:, :, 2] = True
    b = copy.deepcopy(a)
    # Change only what overridden (slot 2) and absent (slots 4+) rows did.
    rng = np.random.default_rng(5)
    for h in HEADS:
        b.actions[h][:, :, 2] = rng.integers(0, SIZES[h], b.actions[h][:, :, 2].shape)
        b.actions[h][:, :, 4:] = 0
    b.rewards[:, :, 4:] = 100.0
    actor_a, critic_a = _actor_after_update(a, cfg)
    actor_b, critic_b = _actor_after_update(b, cfg)
    for pa, pb in zip(actor_a.parameters(), actor_b.parameters()):
        torch.testing.assert_close(pa, pb)
    # ...while a trained, executed slot's actions do move the actor (the test can fail).
    d = copy.deepcopy(a)
    for h in HEADS:
        d.actions[h][:, :, 1] = rng.integers(0, SIZES[h], d.actions[h][:, :, 1].shape)
    actor_d, _ = _actor_after_update(d, cfg)
    with torch.no_grad():
        moved = sum(float((pa - pd).abs().sum()) for pa, pd in zip(actor_a.parameters(), actor_d.parameters()))
    assert moved > 0
    # The critic does learn from the overridden slot's returns.
    c = copy.deepcopy(a)
    c.rewards[:, :, 2] += 5.0
    _, critic_c = _actor_after_update(c, cfg)
    with torch.no_grad():
        diff = sum(float((pa - pc).abs().sum()) for pa, pc in zip(critic_a.parameters(), critic_c.parameters()))
    assert diff > 0


def test_entropy_ball_only_acts_where_a_kick_is_allowed():
    def run(coef, kick_rows):
        buf = _filled_buffer()
        buf.masks["ball"][:] = False
        buf.masks["ball"][..., 0] = True                    # "none" only...
        buf.masks["ball"][:, :, kick_rows, :] = True        # ...except these slots
        buf.actions["ball"][:] = 0
        cfg = C.PPOCfg(epochs=1, minibatches=1, entropy_ball=coef)
        torch.manual_seed(0); np.random.seed(0)
        m = C.ModelCfg(own_hidden=32, set_hidden=16, trunk=32, critic_hidden=32)
        actor, critic = Actor(m), Critic(m)
        adv, ret = buf.gae(0.99, 0.95)
        out = PPO(actor, critic, ValueNorm(), cfg, torch.device("cpu")).update(buf, adv, ret)
        return actor, out
    flat = lambda a: torch.cat([q.detach().flatten() for q in a.parameters()])
    base, out = run(0.0, [1])
    assert out["entropy_ball_kickable"] > 1.0                # ~log 8 at init, on slot 1 only
    assert not torch.equal(flat(base), flat(run(0.5, [1])[0]))
    # No row may kick: the bonus has nothing to act on.
    torch.testing.assert_close(flat(run(0.0, [])[0]), flat(run(0.5, [])[0]))


def test_entropy_ball_fades_to_zero():
    """The coefficient fades linearly with the runner's fraction and never goes negative."""
    cfg = C.PPOCfg(epochs=1, minibatches=1, entropy_ball=0.3, entropy_ball_updates=10)
    m = C.ModelCfg(own_hidden=32, set_hidden=16, trunk=32, critic_hidden=32)
    torch.manual_seed(0)
    ppo = PPO(Actor(m), Critic(m), ValueNorm(), cfg, torch.device("cpu"))
    ppo.set_entropy_ball_fraction(0.5)
    assert ppo.entropy_ball == pytest.approx(0.15)
    ppo.set_entropy_ball_fraction(-1.0)
    assert ppo.entropy_ball == 0.0


# --- rewards mix, config ------------------------------------------------------------------------

def test_reward_stages_fade_and_nan_guard():
    mix = RewardMixer(C.RewardCfg(stage="C", fade_start=100, fade_steps=1000), "ss_4v4_match")
    assert "checkpoint" not in mix.keys and "duty" in mix.keys, "no checkpoints in match-like scenes"
    assert mix.beta(0) == 1.0 and mix.beta(600) == pytest.approx(0.5) and mix.beta(5000) == 0.0
    rewards = {k: np.ones((2, N), np.float32) for k in mix.keys}
    total, parts = mix(rewards, 600)
    assert total[0, 0] == pytest.approx(2 * 1.0 + 5 * 0.5)  # goal, result in full; 5 shaping terms at beta 0.5
    assert RewardMixer(C.RewardCfg(stage="A"), "ss_1v0_attack").keys == ("goal", "approach")
    assert RewardMixer(C.RewardCfg(stage="A"), "ss_4v4_match").keys == ("goal",), "no approach in matches"
    rewards["duty"][0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        mix(rewards, 0)


def test_config_overrides():
    cfg = C.apply_overrides(presets.get("3v3_attack"),
                            ["ppo.clip=0.1", "env.n_envs=32", "reward.weights.duty=0", "env.config.ss_duration=600",
                             "model.critic_input=ep"])
    assert cfg.ppo.clip == 0.1 and cfg.env.n_envs == 32 and cfg.reward.weights == {"duty": 0}
    assert cfg.env.config == {"ss_duration": 600} and cfg.model.critic_input == "ep"
    assert C.from_dict(C.to_dict(cfg)) == cfg
    with pytest.raises(ValueError):
        C.apply_overrides(cfg, ["ppo.nope=1"])


# --- the runner on the mock env ------------------------------------------------------------------

def _mock_cfg(tmp_path, **over):
    cfg = presets.get("mock")
    cfg.env.n_envs = 4
    cfg.ppo.rollout = 30
    cfg.run.out_dir = str(tmp_path)
    cfg.run.debug = True
    for k, v in over.items():
        cfg = C.apply_overrides(cfg, [f"{k}={v}"])
    return cfg


def test_first_update_ratio_is_one(tmp_path):
    r = Runner(_mock_cfg(tmp_path))
    try:
        row = r.train(1, final=False)[0]
    finally:
        r.close()
    assert row["first_ratio_dev"] < 1e-5 and row["first_kl"] < 1e-6


def test_auto_reset_lines_up_rewards_and_ends(tmp_path):
    r = Runner(_mock_cfg(tmp_path))
    try:
        r.start()
        r.envs.p_term = 0.05  # some games end early (terminated), the rest at 20 steps (truncated)
        r.collect()
        buf, eps = r.buf, r.episodes
    finally:
        r.close()
    assert eps, "games finished inside the rollout"
    for e in eps:  # what the env says the game was worth == what the trainer added up for it
        assert e["return"] == pytest.approx(e["env_return"], abs=1e-4)
    ends = buf.terminated | buf.truncated
    assert buf.terminated.any() and buf.truncated.any()
    # bootstrap values only on truncated steps
    assert not buf.boot[~buf.truncated].any() and buf.boot[buf.truncated][:, 1:4].any()
    assert ends.sum() == len(eps)


def test_frame_stack_clears_at_episode_start():
    rows = np.arange(2 * N * ROW, dtype=np.float32).reshape(2, N, ROW)
    fs = FrameStack(3, rows)
    fs.push(rows + 1, np.array([False, True]))
    v = fs.view().reshape(2, N, 3, ROW)
    np.testing.assert_array_equal(v[1, :, 0], rows[1] + 1), "reset game: every frame is the new first one"
    np.testing.assert_array_equal(v[0, :, 0], rows[0])
    np.testing.assert_array_equal(v[0, :, 2], rows[0] + 1)


def test_checkpoint_resume_gives_the_same_next_update(tmp_path):
    cfg = _mock_cfg(tmp_path, **{"run.name": "a"})
    a = Runner(cfg)
    try:
        a.train(2, final=False)
        a.save(tmp_path / "ck.pt")
        row_a = a.train(3, final=False)[-1]
        params_a = [p.detach().clone() for p in a.actor.parameters()]
    finally:
        a.close()
    b = Runner(C.apply_overrides(cfg, ["run.name=b"]))
    try:
        b.start()
        b.load(tmp_path / "ck.pt")
        row_b = b.train(3, final=False)[-1]
    finally:
        b.close()
    assert row_a["actor_loss"] == row_b["actor_loss"] and row_a["critic_loss"] == row_b["critic_loss"]
    for pa, pb in zip(params_a, b.actor.parameters()):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0)


def test_init_from_copies_the_networks_but_not_the_counters_or_optimiser(tmp_path):
    cfg = _mock_cfg(tmp_path, **{"run.name": "a"})
    a = Runner(cfg)
    try:
        a.train(2, final=False)
        a.save(tmp_path / "ck.pt")
    finally:
        a.close()
    b = Runner(C.apply_overrides(cfg, ["run.name=b", f"run.init_from='{tmp_path / 'ck.pt'}'"]))
    try:
        for pa, pb in zip(a.actor.parameters(), b.actor.parameters()):
            torch.testing.assert_close(pa, pb, rtol=0, atol=0)
        for pa, pb in zip(a.critic.parameters(), b.critic.parameters()):
            torch.testing.assert_close(pa, pb, rtol=0, atol=0)
        assert b.update_i == 0 and b.env_steps == 0
        assert not b.ppo.opt_actor.state_dict()["state"], "fresh optimiser"
    finally:
        b.close()


def test_3v2_attack_preset():
    cfg = presets.get("3v2_attack")
    assert cfg.env.scenario == "ss_3v2_attack" and cfg.ppo.entropy == 0.01
    assert cfg.env.fetch_first_touch == 0.5 and cfg.env.config["ss_start_x"] == [0.0, 0.7]
    mix = RewardMixer(cfg.reward, cfg.env.scenario)
    assert mix.keys == ("goal", "advance", "chase")
    assert cfg.ppo.gamma == rw.CHASE_GAMMA, "chase is policy-invariant only at the trainer's gamma"


def test_3v2_pass_preset():
    cfg = presets.get("3v2_pass")
    base = presets.get("3v2_attack")
    assert cfg.preset == "3v2_pass" and cfg.ppo.entropy_ball == 0.0 and cfg.ppo.entropy == base.ppo.entropy
    assert cfg.ppo.pass_explore == 0.0 and not cfg.env.no_dribble
    nd = presets.get("3v2_nodribble")
    assert nd.env.no_dribble and nd.reward.keys == cfg.reward.keys + ["hold"] and nd.ppo == cfg.ppo
    assert nd.env.difficulty == 0.5
    assert RewardMixer(cfg.reward, cfg.env.scenario).keys == ("goal", "advance", "chase", "pass", "loose")
    assert cfg.env == base.env and cfg.ppo.entropy == base.ppo.entropy and cfg.run == base.run


def test_3v2_support_preset():
    cfg, base = presets.get("3v2_support"), presets.get("3v2_pass")
    assert not cfg.env.no_dribble and cfg.env.difficulty == 0.05
    assert cfg.env.config["ss_support"] == [0.03, 0.11] and "ss_support" not in base.env.config
    mix = RewardMixer(cfg.reward, cfg.env.scenario)
    assert mix.keys == ("goal", "advance", "chase", "pass", "loose", "pass_fail")
    assert mix.weights["pass_fail"] * rw.PASS_FAILED == pytest.approx(-0.1)
    assert cfg.ppo == base.ppo and cfg.run == base.run


def test_set_parses_true_false_in_any_case():
    cfg = C.apply_overrides(presets.get("3v2_attack"),
                            ["ppo.lr_decay=false", "ppo.value_norm=False", "run.tensorboard=TRUE",
                             "env.config.ss_start_x=[0.0,0.5]", "run.name=probe"])
    assert cfg.ppo.lr_decay is False and cfg.ppo.value_norm is False and cfg.run.tensorboard is True
    assert cfg.env.config["ss_start_x"] == [0.0, 0.5] and cfg.run.name == "probe"


def test_pass_explore_mixes_short_pass_in_for_the_player_on_the_ball_only():
    from mappo.model import SELF_HAS_BALL, SHORT_PASS
    m = C.ModelCfg(own_hidden=32, set_hidden=16, trunk=32, critic_hidden=32)
    torch.manual_seed(0)
    actor = Actor(m)
    x = torch.from_numpy(_rows(4, B=6, seed=1)).reshape(-1, ROW)
    x[:, SELF_HAS_BALL] = 0.0
    x[::2, SELF_HAS_BALL] = 1.0                          # every other row is on the ball
    with torch.no_grad():
        before = torch.softmax(actor(x)[0]["ball"], -1)
        actor.pass_eps = 0.2
        logits, _, _ = actor(x)
        after = torch.softmax(logits["ball"], -1)
    on = x[:, SELF_HAS_BALL] > 0.5
    torch.testing.assert_close(after[~on], before[~on])
    torch.testing.assert_close(after[on, SHORT_PASS], 0.8 * before[on, SHORT_PASS] + 0.2)
    torch.testing.assert_close(after[on].sum(-1), torch.ones(int(on.sum())))
    # Gradients still reach the policy through the mixed rows.
    actor.pass_eps = 0.2
    actor(x)[0]["ball"][on].logsumexp(-1).sum().backward()
    assert actor.heads["ball"].weight.grad is not None


def test_runner_fades_pass_explore():
    cfg = C.apply_overrides(presets.get("mock"), ["ppo.pass_explore=0.1", "ppo.pass_explore_updates=10"])
    r = Runner(cfg)
    assert r.pass_eps() == pytest.approx(0.1)
    r.update_i = 5
    assert r.pass_eps() == pytest.approx(0.05)
    r.update_i = 20
    assert r.pass_eps() == 0.0


# --- per-kick power (model.power_per_kick) ---------------------------------------------------

def _kick_dist(B=16, seed=0, ball_only=None):
    """A per-kick ActionDist with random pairs [B, 7]; ball_only = k makes k the only legal kick."""
    g = torch.Generator().manual_seed(seed)
    logits = {h: torch.randn(B, SIZES[h], generator=g) for h in HEADS}
    masks = {h: torch.ones(B, SIZES[h], dtype=torch.bool) for h in HEADS}
    if ball_only is not None:
        masks["ball"][:] = False
        masks["ball"][:, ball_only] = True
    a = 1 + torch.rand(B, 7, generator=g) * 5
    b = 1 + torch.rand(B, 7, generator=g) * 5
    return ActionDist(logits, masks, a, b), a, b


def _pair(a, b, ball):
    k = (ball.long() - 1).clamp(0, 6).unsqueeze(-1)
    return torch.distributions.Beta(a.gather(-1, k).squeeze(-1), b.gather(-1, k).squeeze(-1))


def test_per_kick_power_picks_the_pair_of_the_ball_action():
    d, a, b = _kick_dist()
    assert d.per_kick
    B = a.shape[0]
    for k in range(1, 8):
        acts = {h: torch.zeros(B, dtype=torch.long) for h in HEADS}
        acts["ball"][:] = k
        acts["power"] = torch.full((B,), 0.3)
        want = torch.distributions.Beta(a[:, k - 1], b[:, k - 1])
        torch.testing.assert_close(d.head_log_probs(acts)[:, 4], want.log_prob(torch.tensor(0.3)))
        torch.testing.assert_close(d.head_entropies(acts["ball"])[:, 4], want.entropy())
    m = d.mode()                                  # greedy power: the mean of the chosen kick's pair
    p = _pair(a, b, m["ball"])
    torch.testing.assert_close(m["power"], (p.concentration1 / (p.concentration1 + p.concentration0)).clamp(1e-4, 1 - 1e-4))
    # Sampling draws power from the pair of the ball choice it just sampled.
    a2 = torch.full((4000, 7), 50.0)
    b2 = torch.full((4000, 7), 50.0)
    a2[:, 0], b2[:, 0] = 2.0, 60.0                # short pass: mean ~0.03; everything else 0.5
    logits = {h: torch.zeros(4000, SIZES[h]) for h in HEADS}
    masks = {h: torch.ones(4000, SIZES[h], dtype=torch.bool) for h in HEADS}
    torch.manual_seed(0)
    s = ActionDist(logits, masks, a2, b2).sample()
    short, other = s["ball"] == 1, s["ball"] >= 2     # ball "none" also uses pair 0 (its power never counts)
    assert s["power"][short].mean() < 0.06 and (s["power"][other].mean() - 0.5).abs() < 0.02


def test_per_kick_log_prob_uses_the_stored_ball_action_and_ignores_power_without_a_kick():
    d, a, b = _kick_dist(seed=3)
    torch.manual_seed(1)
    s = d.sample()
    stored = dict(s)
    stored["ball"] = (s["ball"] % 7) + 1          # a different kick than the one sampled
    torch.testing.assert_close(d.head_log_probs(stored)[:, 4],
                               _pair(a, b, stored["ball"]).log_prob(s["power"].clamp(1e-4, 1 - 1e-4)))
    none = dict(s)
    none["ball"] = torch.zeros_like(s["ball"])
    other = dict(none)
    other["power"] = 1 - none["power"]
    w = head_weights(none["ball"], None)
    assert not w[:, 4].any()
    torch.testing.assert_close(joint(d.head_log_probs(none), w), joint(d.head_log_probs(other), w))
    # The shared (one-pair) path is unchanged: power [B] works as before.
    d1, _ = _dist(8)
    assert not d1.per_kick and d1.power_means().shape == (8, 1)


def _small(per_kick):
    return C.ModelCfg(own_hidden=32, set_hidden=16, trunk=32, critic_hidden=32, power_per_kick=per_kick)


def test_per_kick_actor_starts_passes_short_and_shots_as_before():
    from mappo.model import KICK_NAMES, power_init_means
    torch.manual_seed(0)
    actor = Actor(_small(True))
    x = torch.from_numpy(_rows(4, B=6, seed=2)).reshape(-1, ROW)
    with torch.no_grad():
        _, a, b = actor(x)
    assert a.shape == (66, 7) and b.shape == (66, 7)
    mean, conc = a / (a + b), a + b
    for name, m in power_init_means().items():
        k = KICK_NAMES.index(name)
        assert (mean[:, k] - m).abs().max() < 0.03, name
        assert (conc[:, k] - 6.0).abs().max() < 0.3
    assert power_init_means()["short_pass"] == pytest.approx(0.2)
    for name in ("shot", "curl_shot", "chip"):
        assert (mean[:, KICK_NAMES.index(name)] - 0.5).abs().max() < 0.03
    with torch.no_grad():
        _, a1, _ = Actor(_small(False))(x)
    assert a1.shape == (66,), "default: one shared pair"


def test_old_checkpoint_loads_into_per_kick_layer_shot_pairs_copied():
    from mappo.model import PASS_KICKS, SHOT_KICKS, load_actor_state
    torch.manual_seed(0)
    old = Actor(_small(False))
    with torch.no_grad():
        for p in old.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    new = Actor(_small(True))
    fresh = {k: v.clone() for k, v in new.state_dict().items()}
    log = load_actor_state(new, old.state_dict())
    assert log and "shot" in log[0]
    for k in SHOT_KICKS:
        torch.testing.assert_close(new.power.weight[2 * k:2 * k + 2], old.power.weight)
        torch.testing.assert_close(new.power.bias[2 * k:2 * k + 2], old.power.bias)
    for k in PASS_KICKS:
        torch.testing.assert_close(new.power.weight[2 * k:2 * k + 2], fresh["power.weight"][2 * k:2 * k + 2])
        torch.testing.assert_close(new.power.bias[2 * k:2 * k + 2], fresh["power.bias"][2 * k:2 * k + 2])
    o = old.state_dict()
    for name, v in new.state_dict().items():
        if not name.startswith("power."):
            torch.testing.assert_close(v, o[name])
    # Same-shape loads are plain loads.
    assert load_actor_state(Actor(_small(True)), new.state_dict()) == []


def test_runner_init_from_maps_power_and_reinit_changes_only_the_named_parts(tmp_path):
    from mappo.model import PASS_KICKS, SHOT_KICKS
    cfg = _mock_cfg(tmp_path, **{"run.name": "a"})
    a = Runner(cfg)
    try:
        a.train(1, final=False)
        a.save(tmp_path / "ck.pt")
    finally:
        a.close()
    base = ["run.name=b", f"run.init_from='{tmp_path / 'ck.pt'}'", "model.power_per_kick=True"]
    plain = Runner(C.apply_overrides(cfg, base))
    b = Runner(C.apply_overrides(cfg, base + ["run.reinit=['ball_head','power_pass']"]))
    try:
        assert any("shot" in line for line in plain.init_log)
        before, after = plain.actor.state_dict(), b.actor.state_dict()
        pass_rows = [2 * k + j for k in PASS_KICKS for j in (0, 1)]
        shot_rows = [2 * k + j for k in SHOT_KICKS for j in (0, 1)]
        for name, v in after.items():
            if name.startswith("heads.ball."):
                assert not torch.equal(v, before[name]) or not v.any(), name   # bias: zeros either way
            elif name.startswith("power."):
                torch.testing.assert_close(v[shot_rows], before[name][shot_rows])
            else:
                torch.testing.assert_close(v, before[name])
        assert not torch.equal(after["heads.ball.weight"], before["heads.ball.weight"])
        assert not torch.equal(after["power.weight"][pass_rows], before["power.weight"][pass_rows])
        row = b.train(1, final=False)[0]                       # the whole PPO path, per kick
        assert row["first_ratio_dev"] < 1e-5
        ent = row["reinit_ball_entropy_kickable"]
        assert ent["rows"] > 0 and np.isfinite(ent["before"]) and np.isfinite(ent["after"])
        only = Runner(C.apply_overrides(cfg, base + ["run.reinit=['ball_head']", "run.name=c"]))
        o = only.actor.state_dict()
        for name, v in o.items():
            if not name.startswith("heads.ball."):
                torch.testing.assert_close(v, before[name])
        with pytest.raises(ValueError):
            Runner(C.apply_overrides(cfg, ["run.name=d", "run.reinit=['power_pass']"]))
    finally:
        plain.close()
        b.close()


def test_ball_head_entropy_where_all_kicks_are_legal_is_near_ln8_after_reinit():
    torch.manual_seed(0)
    actor = Actor(_small(True))
    with torch.no_grad():
        actor.heads["ball"].weight.mul_(2000.0)            # a near-deterministic head, like run 5's
        actor.heads["ball"].bias.copy_(torch.tensor([8.0, -4, -4, -4, 2, -4, -4, -4]))
    x = torch.from_numpy(_rows(4, B=20, seed=5)).reshape(-1, ROW)

    def entropy():
        with torch.no_grad():
            logp = torch.log_softmax(actor(x)[0]["ball"], -1)
        return float(-(logp.exp() * logp).sum(-1).mean())

    assert entropy() < 1.0
    actor.reinit(["ball_head"])
    assert entropy() == pytest.approx(math.log(8), abs=0.02)


def test_3v2_pass_power_preset():
    cfg, base = presets.get("3v2_pass_power"), presets.get("3v2_support")
    assert cfg.model.power_per_kick and not base.model.power_per_kick
    assert cfg.run.reinit == ["ball_head", "power_pass"] and base.run.reinit == []
    assert cfg.run.updates == 100
    assert cfg.env == base.env and cfg.reward == base.reward and cfg.ppo == base.ppo
    for name in presets.PRESETS:                               # existing presets unchanged
        if name not in ("3v2_pass_power", "A_1v0", "B_4v4", "Midfielder_Policy", "Midfielder_Pass") and name not in STAGE_TABLE:   # the curriculum stages are new
            p = presets.get(name)
            assert not p.model.power_per_kick and p.run.reinit == []


# --- curriculum presets and gates (2026-12-03) ---------------------------------------------------

STAGE_TABLE = {   # preset: (scene, start depth, weights)
    "D1a_shoot": ("ss_1v0_attack", [0.6, 0.85],
                  {"goal": 1, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3, "timeout": -0.3}),
    "D1b_shoot": ("ss_1v0_attack", [0.0, 0.85],
                  {"goal": 1, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3, "timeout": -0.3}),
    "D2_pass": (None, None,
                {"goal": 1, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3, "timeout": -0.3,
                 "pass_first": 0.1, "lose_ball": -0.3, "advance": 0.2}),
    "D3a_defend": (None, None, {"goal": 1, "win_ball": 0.3, "foul": -0.3}),
    "D3b_defend": (None, None, {"goal": 1, "win_ball": 0.3, "foul": -0.3, "duty_pot": 1}),
    "D4a_match": (None, None,
                  {"goal": 1, "result": 1, "shot_on_target": 0.1, "shot_wide": -0.05, "out_off_us": -0.3,
                   "pass_first": 0.1, "lose_ball": -0.3, "advance_attack": 0.2, "win_ball": 0.3, "foul": -0.3,
                   "duty_pot": 1}),
}


@pytest.mark.parametrize("name", sorted(STAGE_TABLE))
def test_curriculum_presets_follow_the_reward_table(name):
    scene, start, weights = STAGE_TABLE[name]
    cfg, base = presets.get(name), presets.get("A_1v0")
    assert cfg.preset == name and cfg.reward.fade_steps == 0 and cfg.model.power_per_kick
    assert cfg.ppo == base.ppo, "PPO as A_1v0"
    assert not cfg.env.no_dribble and not cfg.env.ai_on_ball and cfg.env.fetch_first_touch == 0.0
    assert "use_magnet" not in cfg.env.config
    if scene:
        assert cfg.env.scenario == scene and cfg.env.config == {"ss_start_x": start}
    assert set(cfg.reward.keys) == set(weights) and set(cfg.reward.keys) <= set(rw.KEYS)
    assert cfg.env.sampler == ("duty_pot" in weights), "duties are sampled exactly where duty_pot is on"
    mixer = RewardMixer(cfg.reward, cfg.env.scenario)
    assert mixer.weights == pytest.approx(weights) and mixer.beta(10**9) == 1.0, "nothing fades"
    ones = {k: np.ones((1, 11), np.float32) for k in rw.KEYS}
    total, parts = mixer(ones, env_steps=10**8)
    assert total[0, 1] == pytest.approx(sum(weights.values()))
    assert cfg.run.gate and C.from_dict(C.to_dict(cfg)).run.gate == cfg.run.gate, "the gate survives config.json"


def test_drill_2_sum_check():
    w = presets.get("D2_pass").reward.weights
    assert w["shot_on_target"] + w["pass_first"] + w["advance"] == pytest.approx(0.4), "the most without a goal"
    assert w["goal"] + 0.4 == pytest.approx(1.4)
    assert -w["pass_first"] + w["lose_ball"] == pytest.approx(-0.4), "first pass intercepted"
    assert w["timeout"] == w["out_off_us"] == w["lose_ball"], "no exit is cheaper than losing the ball"


def _eval_result(episodes=500, greedy=True, **metrics):
    return {"episodes": episodes, "greedy": greedy, "goal_rate": 0.0, "win_rate": 0.0, "pass_share": 0.0,
            "conceded_share": 0.0, "ball_won_share": 0.0, **metrics}


def test_gate_line_pass_fail_per_stage():
    from mappo.evaluate import check_gate
    assert check_gate(presets.get("3v2_attack"), {"ss_3v2_attack": _eval_result()}) is None, "no gate, no line"
    cfg = presets.get("D1a_shoot")
    ok, line = check_gate(cfg, {"ss_1v0_attack": _eval_result(goal_rate=0.70)})
    assert ok and line.startswith("GATE PASS D1a_shoot (greedy, 500 episodes): goals 70.0% >= 70%")
    ok, line = check_gate(cfg, {"ss_1v0_attack": _eval_result(episodes=200, goal_rate=0.695)})
    assert not ok and line.startswith("GATE FAIL D1a_shoot") and "the gate needs 500" in line and "NO" in line
    assert "sampled" in check_gate(cfg, {"ss_1v0_attack": _eval_result(greedy=False, goal_rate=0.9)})[1]
    # D2: goals over every scene (pooled by episodes), the pass share over the two academy scenes only.
    cfg = presets.get("D2_pass")
    a, b, s = presets.STAGE2_SCENES
    by_scene = {a: _eval_result(200, goal_rate=0.7, pass_share=0.4), b: _eval_result(200, goal_rate=0.6, pass_share=0.2),
                s: _eval_result(100, goal_rate=0.5, pass_share=0.0)}
    ok, line = check_gate(cfg, by_scene)
    assert ok and "goals 62.0% >= 60% ok" in line and "30.0% >= 25% ok" in line
    by_scene[b]["pass_share"] = 0.05
    assert not check_gate(cfg, by_scene)[0]
    # D3: needs the defend scene, stage 2's scenes and stage 2's own goal rate as the reference.
    cfg = presets.get("D3a_defend")
    defend = {"ss_1v1_defend": _eval_result(250, conceded_share=0.4, ball_won_share=0.3)}
    ok, line = check_gate(cfg, defend)
    assert not ok and "no data" in line and "conceded 40.0% <= 40% ok" in line and "ball won 30.0% >= 30% ok" in line
    both = {**defend, a: _eval_result(250, goal_rate=0.58)}
    ok, line = check_gate(cfg, both)
    assert not ok and "no reference (--set run.gate_refs.stage2_goals=<rate>)" in line
    cfg = C.apply_overrides(cfg, ["run.gate_refs.stage2_goals=0.62"])
    ok, line = check_gate(cfg, both)
    assert ok and "stage-2 goals 58.0% >= 57.0%" in line
    both[a]["goal_rate"] = 0.56
    assert not check_gate(cfg, both)[0]
    cfg = presets.get("D4a_match")
    ok, line = check_gate(cfg, {"ss_3v3_match": _eval_result(50, win_rate=0.5)})
    assert ok and "the gate needs 200" in line and "win rate 50.0% >= 50% ok" in line


# --- scene mixes and threads (B3) ---------------------------------------------------------------

def test_assign_scenes_follows_the_weights_and_interleaves():
    from outfield.env.vec import assign_scenes
    assert assign_scenes({"a": 1, "b": 1, "c": 1}, 9) == ["a", "b", "c"] * 3
    got = assign_scenes({"d": 3, "a": 1, "b": 1, "c": 1}, 12)
    assert {s: got.count(s) for s in "dabc"} == {"d": 6, "a": 2, "b": 2, "c": 2}
    assert got[:2] != ["d", "d"] or got[2] != "d", "interleaved, not in blocks"
    assert assign_scenes({"a": 1, "b": 0}, 3) == ["a"] * 3 and assign_scenes({"a": 2.5}, 2) == ["a", "a"]
    for name in ("D2_pass", "D3a_defend", "D3b_defend", "D4a_match"):
        mix = presets.get(name).env.scenario_mix
        total = sum(mix.values())
        assert total == pytest.approx(1.0)
        for n in (8, 44, 60):
            got = assign_scenes(mix, n)
            assert len(got) == n and got == assign_scenes(mix, n), "deterministic"
            for scene, w in mix.items():      # every prefix within one worker of its share
                for upto in (n // 2, n):
                    assert abs(got[:upto].count(scene) - upto * w / total) < 1.0 + 1e-9, (name, n, scene)
    with pytest.raises(ValueError):
        assign_scenes({"a": 0}, 4)


def test_curriculum_mixes_follow_the_stage_table():
    a, b, s = presets.STAGE2_SCENES
    third = pytest.approx(1 / 3)
    assert presets.get("D2_pass").env.scenario_mix == {a: third, b: third, s: third}
    assert not presets.get("D1a_shoot").env.scenario_mix and not presets.get("D1b_shoot").env.scenario_mix
    for name, scene in (("D3a_defend", "ss_1v1_defend"), ("D3b_defend", "ss_2v2_defend")):
        cfg = presets.get(name)
        mix = cfg.env.scenario_mix
        assert mix[scene] == 0.5 and mix[a] == mix[b] == mix[s] == pytest.approx(0.5 / 3)
        assert set(cfg.reward.by_scene) == {a, b, s}, "stage 2's scenes keep stage 2's rewards"
        assert all(w == presets.get("D2_pass").reward.weights for w in cfg.reward.by_scene.values())
    cfg = presets.get("D4a_match")
    mix = cfg.env.scenario_mix
    assert mix["ss_3v3_match"] == 0.70 and sum(v for k, v in mix.items() if k != "ss_3v3_match") == pytest.approx(0.30)
    assert "timeout" in cfg.reward.by_scene[s] and "timeout" not in cfg.reward.keys
    assert cfg.reward.by_scene["ss_2v2_defend"]["duty_pot"] == 1.0 and "duty_pot" not in cfg.reward.by_scene["ss_1v1_defend"]
    assert C.from_dict(C.to_dict(cfg)).reward.by_scene == cfg.reward.by_scene


def test_each_scene_of_a_mix_gets_its_own_reward_set():
    from mappo.rewards_mix import scene_mixers
    from mappo.runner import scene_names
    cfg = presets.get("D3a_defend")
    mixers = scene_mixers(cfg.reward, scene_names(cfg))
    assert list(mixers) == list(cfg.env.scenario_mix)
    ones = {k: np.ones((2, 11), np.float32) for k in rw.KEYS}
    defend, _ = mixers["ss_1v1_defend"](ones, 0)
    attack, _ = mixers["ss_2v1_attack"](ones, 0)
    assert defend[0, 1] == pytest.approx(1 + 0.3 - 0.3)
    assert attack[0, 1] == pytest.approx(sum(presets.PASS.values()))
    assert scene_names(presets.get("D1a_shoot")) == ["ss_1v0_attack"]


def test_evaluation_episodes_are_split_by_the_mix():
    from mappo.evaluate import scene_quotas
    assert scene_quotas(["x"] * 4, {}, 50) == {"x": 50}
    assert scene_quotas(["a", "b", "c", "a"], {"a": 1, "b": 1, "c": 1}, 500) == {"a": 167, "b": 167, "c": 166}
    q = scene_quotas(["m", "a", "d"], {"m": 0.7, "a": 0.05, "d": 0.25}, 200)
    assert q == {"m": 140, "a": 10, "d": 50}
    assert scene_quotas(["m", "a"], {"m": 0.99, "a": 0.01}, 10)["a"] == 1, "every scene gets at least one"
    assert scene_quotas(["a", "b"], {}, 9) == {"a": 5, "b": 4}, "no weights: equal shares"


def test_learner_threads_default_and_override(tmp_path, monkeypatch):
    from mappo import runner as R
    for cores, want in ((48, 8), (96, 8), (24, 4), (10, 1), (2, 1)):
        monkeypatch.setattr(R, "cpu_cores", lambda cores=cores: cores)
        assert R.learner_threads(presets.get("mock")) == want
    before = torch.get_num_threads()
    try:
        cfg = C.apply_overrides(presets.get("mock"), ["run.torch_threads=3", f"run.out_dir='{tmp_path}'"])
        r = R.Runner(cfg)
        assert torch.get_num_threads() == 3 and r.threads["learner"] == 3
        rows = r.train(1, final=False)
        r.close()
        assert rows[0]["threads"]["learner"] == 3 and "scenes" not in rows[0]
    finally:
        torch.set_num_threads(before)


def test_evaluate_gate_mode_exits_3_when_the_gate_fails(capsys):
    from mappo import evaluate as E
    base = ["--preset", "mock", "--greedy", "--gate", "--episodes", "4", "--set", "run.eval_envs=2"]
    E.main(base)                                              # the mock preset has no gate: plain evaluation
    assert "GATE" not in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:                   # the mock env scores no goals
        E.main(base + ["run.gate=[{'metric': 'goal_rate', 'min': 0.5}]"])
    assert stop.value.code == 3 and "GATE FAIL mock (greedy, 4 episodes; the gate needs 500): goals 0.0% >= 50% NO" in capsys.readouterr().out
    E.main(base + ["run.gate=[{'metric': 'conceded_share', 'max': 0.4}]", "run.gate_episodes=4"])
    assert "GATE PASS mock (greedy, 4 episodes): conceded 0.0% <= 40% ok" in capsys.readouterr().out


def test_pass_init_m_sets_the_starting_pass_distance_and_stage_b_builds():
    from mappo import presets
    from mappo.model import PASS_DISTANCE, Actor, power_init_means
    m = power_init_means(20.0)
    d0, span = PASS_DISTANCE["short_pass"]
    assert d0 + span * m["short_pass"] == pytest.approx(20.0)
    assert power_init_means(None) == power_init_means()
    cfg = presets.get("B_4v4")
    assert cfg.env.scenario == "ss_4v4_attack" and cfg.env.config["ss_duration"] == 450
    assert cfg.reward.weights == {"goal": 1.0, "pass_done": 0.35, "pass_bonus": 0.1, "no_shot": -0.3, "far_goal": 1.0,
                                  "chase": 1.0}
    assert cfg.env.config["shaping_gamma"] == cfg.ppo.gamma == 0.995 and cfg.env.fetch_first_touch == 0.5
    assert sum(cfg.env.scenario_mix.values()) == pytest.approx(1.0) and cfg.run.reinit == ["ball_head_none"]
    actor = Actor(cfg.model)
    m = power_init_means(cfg.model.pass_init_m)
    a, b = (1 + torch.nn.functional.softplus(actor.power.bias.view(-1, 2))).unbind(-1)
    assert float((a / (a + b))[0].detach()) == pytest.approx(m["short_pass"], abs=1e-4)


def test_reinit_ball_head_none_favours_none_where_every_kick_is_legal():
    from mappo import presets
    from mappo.model import BALL_NONE_INIT, Actor
    actor = Actor(presets.get("B_4v4").model)
    log = actor.reinit(["ball_head_none"])
    p = torch.softmax(actor.heads["ball"].bias.detach(), -1)
    assert float(p[0]) == pytest.approx(BALL_NONE_INIT, abs=1e-5) and "none 0.90" in log[0]
    assert torch.allclose(p[1:], torch.full((7,), (1 - BALL_NONE_INIT) / 7), atol=1e-6)


def test_midfielder_policy_preset():
    from mappo import presets
    cfg = presets.get("Midfielder_Policy")
    assert cfg.env.scenario == "ss_4v4_midfield" and not cfg.env.scenario_mix
    assert cfg.reward.weights == {"final_third": 1.0, "their_third": -1.0, "possession": 0.001, "chase": 1.0,
                                  "goal": 1.0, "pass_done": 0.35, "pass_bonus": 0.1, "no_shot": -0.3,
                                  "far_goal": 1.0}
    assert cfg.env.config["ss_start_x"] == pytest.approx([-1 / 3, 1 / 3]) and cfg.env.config["ss_duration"] == 450
    assert cfg.env.config["shaping_gamma"] == cfg.ppo.gamma == 0.995
    assert cfg.run.init_from == "checkpoints/Midfielder_Policy/checkpoint.pt" and cfg.run.reinit == []
    assert cfg.run.gate[0]["metric"] == "final_third_rate"


def test_midfielder_pass_preset():
    from mappo import presets
    base, cfg = presets.get("Midfielder_Policy"), presets.get("Midfielder_Pass")
    assert cfg.env.config == {**base.env.config, "final_third_needs_pass": True, "ss_their_ball": 0.5}
    assert cfg.reward == base.reward and cfg.run.init_from == base.run.init_from
