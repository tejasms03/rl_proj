"""Rollout storage [T, E, 11, ...] and GAE (docs/mappo_plan.md §5.4).

    delta_t = r_t + gamma (1 - d_t) V(s_t+1) - V(s_t)
    A_t     = delta_t + gamma lambda (1 - e_t) A_t+1

d_t = 1 only for `terminated`. For `truncated`, V(s_t+1) is the value of the
finished game's last observation (VecEnv's infos[k]["final_obs"], bug B1),
stored in `boot`. e_t = 1 for either end: the advantage chain never crosses
into the next game. Values here are denormalised (bug C1).

Loss masks (bug D1):
    present False   excluded everywhere
    overridden      actor out, critic in, returns in
    alive False     actor out, critic in (death-masked input), returns in
"""

from __future__ import annotations

import numpy as np

N = 11


class Buffer:
    def __init__(self, T: int, E: int, row: int, state: int, mask_sizes: dict[str, int]):
        self.T, self.E = T, E
        f32 = np.float32
        self.actor = np.zeros((T, E, N, row), f32)
        self.state = np.zeros((T, E, state), f32)
        self.masks = {h: np.zeros((T, E, N, n), bool) for h, n in mask_sizes.items()}
        self.heads = tuple(mask_sizes)                   # categorical heads (+ "defer" with the defer head)
        self.head_names = self.heads + ("power",)        # columns of logp / executed; power last
        self.actions = {h: np.zeros((T, E, N), np.int64) for h in self.heads}
        self.actions["power"] = np.zeros((T, E, N), f32)
        self.logp = np.zeros((T, E, N, len(self.head_names)), f32)   # per head, unweighted
        self.values = np.zeros((T, E, N), f32)           # denormalised
        self.rewards = np.zeros((T, E, N), f32)
        self.present = np.zeros((T, E, N), bool)
        self.trained = np.zeros((T, E, N), bool)         # slots this run trains (outfield by default)
        self.overridden = np.zeros((T, E, N), bool)
        self.alive = np.zeros((T, E, N), bool)
        self.executed = np.ones((T, E, N, len(self.head_names)), bool)
        self.terminated = np.zeros((T, E), bool)
        self.truncated = np.zeros((T, E), bool)
        self.boot = np.zeros((T, E, N), f32)             # V(final_obs) for truncated steps
        self.last_values = np.zeros((E, N), f32)
        self.t = 0

    def add(self, **kw) -> None:
        t = self.t
        for key, value in kw.items():
            target = getattr(self, key)
            if isinstance(target, dict):
                for h, v in value.items():
                    target[h][t] = v
            else:
                target[t] = value
        self.t += 1

    @property
    def full(self) -> bool:
        return self.t >= self.T

    def reset(self) -> None:
        self.t = 0

    def gae(self, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
        """(advantages, returns), both [T, E, 11], zero where not present."""
        adv = np.zeros_like(self.rewards)
        last = np.zeros((self.E, N), np.float32)
        for t in reversed(range(self.T)):
            term = self.terminated[t][:, None].astype(np.float32)
            trunc = self.truncated[t][:, None].astype(np.float32)
            nxt = self.last_values if t == self.T - 1 else self.values[t + 1]
            nxt = np.where(trunc > 0, self.boot[t], nxt)
            delta = self.rewards[t] + gamma * (1.0 - term) * nxt - self.values[t]
            ended = np.maximum(term, trunc)
            last = delta + gamma * lam * (1.0 - ended) * last
            adv[t] = last
        adv *= self.present
        return adv, (adv + self.values) * self.present
