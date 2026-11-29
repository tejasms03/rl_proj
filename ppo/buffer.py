"""Memory for one round of play, and "how much better than expected" (GAE).

Shapes are [T, N]: T steps, N "agents" (games x controlled players, flattened).

Per step it stores what the player saw, which choices were allowed, what it
chose, how likely that choice was, the critic's guess, the reward, and how the
step ended. Three flags per step and agent:

    terminated   the episode really ended after this step (goal, final whistle): no future value
    truncated    the episode was cut off (a drill's time limit): the future still had value;
                 `boot_value` holds the critic's guess for the cut-off state
    valid        this step's choice counts in the policy loss (False when the env overrode the
                 choice, e.g. the game's AI had the ball, or the slot is absent)
    value_valid  this step counts in the value loss (False only for absent slots)

dt is the time that passed until the next decision (1 for players; the manager's
decisions are uneven, so its discount is gamma ** dt).
"""

from __future__ import annotations

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, T: int, N: int, obs_dim: int, head_sizes: dict[str, int], power: bool,
                 critic_dim: int = 0):
        self.T, self.N = T, N
        self.head_sizes, self.power, self.critic_dim = dict(head_sizes), power, critic_dim
        f = np.float32
        self.actor = np.zeros((T, N, obs_dim), f)
        self.critic = np.zeros((T, N, critic_dim), f) if critic_dim else None
        self.masks = {k: np.ones((T, N, n), bool) for k, n in self.head_sizes.items()}
        self.actions = {k: np.zeros((T, N), np.int64) for k in self.head_sizes}
        if power:
            self.actions["power"] = np.zeros((T, N), f)
        self.logp = np.zeros((T, N), f)
        self.value = np.zeros((T, N), f)
        self.reward = np.zeros((T, N), f)
        self.terminated = np.zeros((T, N), bool)
        self.truncated = np.zeros((T, N), bool)
        self.boot_value = np.zeros((T, N), f)
        self.valid = np.ones((T, N), bool)
        self.value_valid = np.ones((T, N), bool)
        self.dt = np.ones((T, N), f)
        self.t = 0

    def add(self, actor, actions, logp, value, reward, terminated, truncated, *, critic=None,
            masks=None, valid=None, value_valid=None, boot_value=None, dt=None):
        t = self.t
        assert t < self.T, "buffer full: call compute() and reset()"
        self.actor[t] = actor
        if self.critic is not None:
            self.critic[t] = critic
        if masks is not None:
            for k in self.masks:
                self.masks[k][t] = masks[k]
        for k in self.actions:
            self.actions[k][t] = actions[k]
        self.logp[t], self.value[t], self.reward[t] = logp, value, reward
        self.terminated[t], self.truncated[t] = terminated, truncated
        self.valid[t] = True if valid is None else valid
        self.value_valid[t] = True if value_valid is None else value_valid
        self.boot_value[t] = 0.0 if boot_value is None else boot_value
        self.dt[t] = 1.0 if dt is None else dt
        self.t += 1

    def reset(self):
        self.t = 0

    @property
    def full(self) -> bool:
        return self.t == self.T

    def compute(self, last_value: np.ndarray, gamma: float, lam: float):
        """GAE advantages and returns. last_value [N]: the critic's guess for the state
        after the last stored step (used unless that step ended the episode)."""
        T = self.t
        adv = np.zeros((T, self.N), np.float32)
        next_adv = np.zeros(self.N, np.float32)
        next_value = np.asarray(last_value, np.float32)
        for t in reversed(range(T)):
            g = gamma ** self.dt[t]
            gl = (gamma * lam) ** self.dt[t]
            ended = self.terminated[t] | self.truncated[t]
            # Value of what comes next: nothing if terminated, the cut-off state's guess if
            # truncated, else the next stored step's guess.
            v_next = np.where(self.truncated[t], self.boot_value[t], next_value)
            v_next = np.where(self.terminated[t], 0.0, v_next)
            delta = self.reward[t] + g * v_next - self.value[t]
            adv[t] = delta + gl * np.where(ended, 0.0, next_adv)
            next_adv = adv[t]
            next_value = self.value[t]
        self.advantages = adv
        self.returns = adv + self.value[:T]
        return self.advantages, self.returns

    def tensors(self, device="cpu") -> dict:
        """Everything flattened to [T*N, ...] torch tensors for the update."""
        T = self.t
        flat = lambda a: torch.as_tensor(a[:T].reshape(T * self.N, *a.shape[2:]), device=device)
        out = {
            "actor": flat(self.actor),
            "critic": None if self.critic is None else flat(self.critic),
            "masks": {k: flat(v) for k, v in self.masks.items()},
            "actions": {k: flat(v) for k, v in self.actions.items()},
            "logp": flat(self.logp), "value": flat(self.value),
            "advantages": torch.as_tensor(self.advantages.reshape(-1), device=device),
            "returns": torch.as_tensor(self.returns.reshape(-1), device=device),
            "valid": flat(self.valid), "value_valid": flat(self.value_valid),
        }
        return out
