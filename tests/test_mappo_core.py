"""MAPPO core, no engine: GAE, ValueNorm, distributions, model, loss masks,
reward mixing, config, and the runner on the mock env (docs/mappo_plan.md §9)."""

import copy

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
    assert RewardMixer(C.RewardCfg(stage="A"), "ss_3v3_attack").keys == ("goal", "checkpoint")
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
