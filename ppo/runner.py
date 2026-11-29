"""Plays the games and fills one buffer per brain.

A Group is one brain driving some slots of every game:

    keeper   = Group("keeper", keeper_policy, slots=[0], rewards={"keeper": 1.0})
    outfield = Group("outfield", outfield_policy, slots=range(1, 11), rewards={"score": 1.0},
                     critic="state")
    runner = Runner(venv, [keeper, outfield], steps=128)
    buffers, stats = runner.collect()

Slots no group drives get choice 0 everywhere (stand still, no button), or
random allowed choices with Runner(..., others="random").

critic="state" gives the critic the env's obs["state"] (the whole match) next
to the player's own 960 numbers: one guess per player that sees everything.
A frozen group (trainable=False) plays but gets no buffer.

Games can report extra numbers in info["metrics"] ({name: value}, e.g. from a
reward hook); each is logged as its average per update.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict

import numpy as np
import torch

from ppo.buffer import RolloutBuffer
from ppo.policy import act


@dataclasses.dataclass
class Group:
    name: str
    policy: torch.nn.Module
    slots: list[int]
    rewards: dict[str, float] = dataclasses.field(default_factory=lambda: {"score": 1.0})
    critic: str | None = None        # None: actor obs only; "state": obs["state"] too
    trainable: bool = True
    head_sizes: dict[str, int] | None = None  # default: read from the env's masks
    power: bool = True

    def __post_init__(self):
        self.slots = list(self.slots)


class Runner:
    def __init__(self, venv, groups: list[Group], steps: int = 128, others: str = "idle",
                 device: str = "cpu", seed: int = 0):
        self.venv, self.groups, self.T, self.others, self.device = venv, groups, steps, others, device
        self.rng = np.random.default_rng(seed)
        self.obs = venv.reset()
        E = venv.n
        P = self.obs["actor"].shape[1]
        self.E, self.P = E, P
        self.buffers: dict[str, RolloutBuffer] = {}
        for g in groups:
            if g.head_sizes is None:
                g.head_sizes = {k: v.shape[-1] for k, v in self.obs["masks"].items()}
            if not g.trainable:
                continue
            cdim = self.obs["state"].shape[-1] if g.critic == "state" else 0
            self.buffers[g.name] = RolloutBuffer(steps, E * len(g.slots), self.obs["actor"].shape[-1],
                                                 g.head_sizes, g.power, cdim)
        self.ep_return = {g.name: np.zeros(E) for g in groups}
        self.ep_len = np.zeros(E, int)
        self.total_steps = 0

    # --- helpers ---------------------------------------------------------------------------------

    def _inputs(self, g: Group, obs: dict):
        """Flattened [E * S, ...] inputs for a group's slots."""
        S = len(g.slots)
        actor = obs["actor"][:, g.slots].reshape(-1, obs["actor"].shape[-1])
        critic = None
        if g.critic == "state":
            critic = np.repeat(obs["state"][:, None, :], S, axis=1).reshape(-1, obs["state"].shape[-1])
        masks = {k: obs["masks"][k][:, g.slots].reshape(-1, obs["masks"][k].shape[-1])
                 for k in g.head_sizes}
        return actor, critic, masks

    def _value(self, g: Group, obs: dict) -> np.ndarray:
        actor, critic, masks = self._inputs(g, obs)
        _, _, value = act(g.policy, actor, critic, masks, device=self.device)
        return value

    def _base_actions(self, obs) -> dict:
        E, P = self.E, self.P
        if self.others == "random":
            out = {}
            for head, m in obs["masks"].items():
                out[head] = np.argmax(np.where(m, self.rng.random(m.shape), -1.0), axis=-1)
            out["power"] = self.rng.uniform(0, 1, (E, P)).astype(np.float32)
            return out
        out = {head: np.zeros((E, P), np.int64) for head in obs["masks"]}
        out["power"] = np.full((E, P), 0.5, np.float32)
        return out

    # --- collection ----------------------------------------------------------------------------

    def collect(self):
        """Play self.T steps in every game. Returns (buffers, last_values, stats):
        one filled buffer per trainable group, the critic's guess for each group's
        current state (to finish the advantages), and lists of per-step numbers."""
        for b in self.buffers.values():
            b.reset()
        stats = defaultdict(list)
        for _ in range(self.T):
            obs = self.obs
            actions = self._base_actions(obs)
            chosen = {}
            for g in self.groups:
                actor, critic, masks = self._inputs(g, obs)
                a, logp, value = act(g.policy, actor, critic, masks, device=self.device)
                S = len(g.slots)
                for head, v in a.items():
                    actions[head][:, g.slots] = v.reshape(self.E, S)
                chosen[g.name] = (actor, critic, masks, a, logp, value)

            next_obs, rewards, terminated, truncated, infos = self.venv.step(actions)
            self.total_steps += self.E
            self.ep_len += 1
            overridden = np.stack([np.asarray(i.get("overridden", np.zeros(self.P, bool)))
                                   for i in infos])

            for g in self.groups:
                S = len(g.slots)
                r = sum(w * rewards[k][:, g.slots] for k, w in g.rewards.items())  # [E, S]
                present = obs["present"][:, g.slots]
                r = np.where(present, r, 0.0)
                self.ep_return[g.name] += r.mean(axis=1)
                duty = np.stack([np.asarray(i["duty_ok"])[g.slots] for i in infos]) if "duty_ok" in infos[0] else None
                if duty is not None:
                    ok = duty[present & ~np.isnan(duty)]
                    if ok.size:
                        stats[f"{g.name}/duty_ok"].append(float(ok.mean()))
                for k in g.rewards:
                    stats[f"{g.name}/reward_{k}"].append(float(rewards[k][:, g.slots][present].mean())
                                                         if present.any() else 0.0)
                if g.name not in self.buffers:
                    continue
                actor, critic, masks, a, logp, value = chosen[g.name]
                boot = np.zeros((self.E, S), np.float32)
                for k in np.flatnonzero(truncated):
                    final = infos[k]["final_obs"]
                    one = {key: (v[None] if not isinstance(v, dict) else {h: m[None] for h, m in v.items()})
                           for key, v in final.items()}
                    boot[k] = self._value(g, one)
                term = np.repeat(terminated[:, None], S, axis=1)
                trunc = np.repeat(truncated[:, None], S, axis=1)
                valid = present & ~overridden[:, g.slots]
                dt = (np.stack([np.asarray(i["dt"])[g.slots] for i in infos]).reshape(-1)
                      if "dt" in infos[0] else None)  # uneven decision gaps (manager)
                self.buffers[g.name].add(
                    actor.reshape(self.E * S, -1), a, logp, value, r.reshape(-1).astype(np.float32),
                    term.reshape(-1), trunc.reshape(-1), critic=critic, masks=masks,
                    valid=valid.reshape(-1), value_valid=present.reshape(-1),
                    boot_value=boot.reshape(-1), dt=dt)

            for info in infos:  # numbers the games report themselves (reward hooks)
                for key, val in info.get("metrics", {}).items():
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        stats[key].append(float(val))

            for k in np.flatnonzero(terminated | truncated):
                for g in self.groups:
                    stats[f"{g.name}/episode_return"].append(float(self.ep_return[g.name][k]))
                    self.ep_return[g.name][k] = 0.0
                stats["episode_length"].append(int(self.ep_len[k]))
                self.ep_len[k] = 0
                outcome = infos[k].get("outcome")
                if outcome is not None:
                    stats[f"outcome/{outcome}"].append(1)
            self.obs = next_obs

        last_values = {g.name: self._value(g, self.obs) for g in self.groups if g.name in self.buffers}
        return self.buffers, last_values, stats
