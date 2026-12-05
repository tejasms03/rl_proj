"""PPO core: the choice maker, the memory (GAE) and the update's bookkeeping."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from ppo import PPO, PPOConfig, ActionDist, MLPActorCritic, RolloutBuffer, TupleNet, act
from ppo.policy import HEAD_SIZES

torch.manual_seed(0)


# --- choice maker ---------------------------------------------------------------------------------

def test_blocked_options_are_never_picked():
    B = 10_000
    logits = {"ball": torch.zeros(B, 8), "move": torch.randn(B, 17) * 5}
    mask = torch.ones(B, 8, dtype=torch.bool)
    mask[:, 4:] = False
    move_mask = torch.rand(B, 17) > 0.5
    move_mask[:, 0] = True
    dist = ActionDist(logits, {"ball": mask, "move": move_mask}, power=torch.full((B, 2), 2.0))
    a = dist.sample()
    assert (a["ball"] < 4).all()
    assert move_mask[torch.arange(B), a["move"]].all()
    assert torch.isfinite(dist.entropy()).all()


def test_row_with_nothing_allowed_falls_back_to_zero():
    dist = ActionDist({"ball": torch.randn(3, 8)}, {"ball": torch.zeros(3, 8, dtype=torch.bool)})
    assert (dist.sample()["ball"] == 0).all()


def test_kick_power_stays_in_range():
    power = torch.rand(10_000, 2) * 20 + 1
    a = ActionDist({"ball": torch.zeros(10_000, 8)}, power=power).sample()
    assert ((a["power"] > 0) & (a["power"] < 1)).all()


def test_power_does_not_count_when_not_kicking():
    logits = {"ball": torch.zeros(4, 8)}
    dist = ActionDist(logits, power=torch.tensor([[2.0, 5.0]] * 4))
    no_kick = {"ball": torch.zeros(4, dtype=torch.long), "power": torch.tensor([0.1, 0.3, 0.6, 0.9])}
    lp = dist.log_prob(no_kick)
    assert torch.allclose(lp, lp[0].expand(4))                 # power value makes no difference
    kick = {"ball": torch.ones(4, dtype=torch.long), "power": no_kick["power"]}
    assert not torch.allclose(dist.log_prob(kick), dist.log_prob(kick)[0].expand(4))


# --- memory: advantages by hand (gamma 0.9, lambda 0.8, rewards 1, values 0.5) ---------------------

def _buffer(term=(False, False, False), trunc=(False, False, False), boot=(0, 0, 0), dt=(1, 1, 1)):
    b = RolloutBuffer(3, 1, obs_dim=1, head_sizes={"move": 2}, power=False)
    for t in range(3):
        b.add(np.zeros((1, 1)), {"move": np.zeros(1)}, np.zeros(1), np.full(1, 0.5), np.ones(1),
              np.array([term[t]]), np.array([trunc[t]]), boot_value=np.array([boot[t]]),
              dt=np.array([dt[t]]))
    adv, ret = b.compute(np.array([0.5]), gamma=0.9, lam=0.8)
    return adv[:, 0]


def test_gae_even_gaps():
    # delta = 1 + 0.9 * 0.5 - 0.5 = 0.95 every step; A2 = 0.95, A1 = 0.95 + 0.72 * 0.95, ...
    assert np.allclose(_buffer(), [2.12648, 1.634, 0.95], atol=1e-5)


def test_gae_uneven_gaps():
    # step 0 has dt = 2: discount 0.9**2 = 0.81, gamma*lambda becomes 0.72**2 = 0.5184
    assert np.allclose(_buffer(dt=(2, 1, 1)), [0.905 + 0.5184 * 1.634, 1.634, 0.95], atol=1e-5)


def test_gae_terminated_has_no_future():
    # episode ends after step 1: A1 = 1 - 0.5; step 2 starts a new episode
    assert np.allclose(_buffer(term=(False, True, False)), [0.95 + 0.72 * 0.5, 0.5, 0.95], atol=1e-5)


def test_gae_truncated_bootstraps_from_the_cut_off_state():
    # cut off after step 1, the critic guessed 2.0 for the cut-off state: A1 = 1 + 0.9*2 - 0.5
    assert np.allclose(_buffer(trunc=(False, True, False), boot=(0, 2.0, 0)),
                       [0.95 + 0.72 * 2.3, 2.3, 0.95], atol=1e-5)


# --- update ---------------------------------------------------------------------------------------

def _filled(policy, valid: bool, T=16, N=4, obs_dim=6):
    b = RolloutBuffer(T, N, obs_dim, HEAD_SIZES, power=True)
    for _ in range(T):
        x = np.random.randn(N, obs_dim).astype(np.float32)
        masks = {k: np.ones((N, n), bool) for k, n in HEAD_SIZES.items()}
        a, logp, v = act(policy, x, None, masks)
        b.add(x, a, logp, v, np.random.randn(N).astype(np.float32), np.zeros(N, bool),
              np.zeros(N, bool), masks=masks, valid=np.full(N, valid))
    b.compute(np.zeros(N), 0.99, 0.95)
    return b


def test_overridden_steps_do_not_move_the_policy():
    policy = MLPActorCritic(6, hidden=(16,))
    before = [p.detach().clone() for p in policy.trunk.parameters()]
    PPO(policy, PPOConfig(epochs=2, target_kl=None)).update(_filled(policy, valid=False))
    after = list(policy.trunk.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after))      # actor untouched
    # (the critic still learns: its state was real even when the choice wasn't ours)


def test_update_runs_and_reports():
    policy = MLPActorCritic(6, hidden=(16,))
    stats = PPO(policy, PPOConfig(epochs=2)).update(_filled(policy, valid=True))
    for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac", "explained_variance"):
        assert k in stats and np.isfinite(stats[k])


# --- networks -------------------------------------------------------------------------------------

class KeeperLike(nn.Module):
    """Bernard's KeeperNet shape: (move, speed, ball, defend, power), value [B, 1]."""

    def __init__(self, n_in=960):
        super().__init__()
        self.body = nn.Linear(n_in, 32)
        self.out = nn.ModuleList(nn.Linear(32, n) for n in (17, 3, 8, 5, 2))
        self.v = nn.Linear(32, 1)

    def forward(self, x):
        h = torch.relu(self.body(x))
        *heads, p = [o(h) for o in self.out]
        return (*heads, nn.functional.softplus(p) + 1), self.v(h)


def test_tuple_net_plugs_in():
    net = TupleNet(KeeperLike())
    masks = {k: np.ones((5, n), bool) for k, n in HEAD_SIZES.items()}
    masks["defend"][:, 1:] = False
    a, logp, v = act(net, np.random.randn(5, 960).astype(np.float32), None, masks)
    assert set(a) == {"move", "speed", "ball", "defend", "power"}
    assert (a["defend"] == 0).all() and logp.shape == (5,) and v.shape == (5,)


def test_mlp_with_state_critic_shapes():
    net = MLPActorCritic(960, critic_dim=2016, hidden=(32,))
    logits, power, value = net(torch.randn(3, 960), torch.randn(3, 2016))
    assert {k: v.shape[-1] for k, v in logits.items()} == HEAD_SIZES
    assert power.shape == (3, 2) and (power > 1).all() and value.shape == (3,)
