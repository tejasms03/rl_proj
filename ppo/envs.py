"""Small test envs in the OutfieldEnv-style interface (see ppo/vec.py).

GymDiscrete    a gym env with one discrete action (CartPole), as one player, one head
ToyKick        a tiny task for the football-shaped choices: pick the right ball action
               (some are blocked) and the right kick power
ToyUneven      a task whose decisions come at uneven time gaps (the manager's case)
"""

from __future__ import annotations

import numpy as np


class GymDiscrete:
    """One player, one head named "move". Old gym API (0.25): step -> obs, r, done, info."""

    def __init__(self, name: str = "CartPole-v1", seed: int = 0, max_steps: int | None = None):
        import gym
        self.env = gym.make(name, disable_env_checker=True)  # the checker crashes on numpy 2
        self.n = self.env.action_space.n
        self.seed, self.max_steps, self.steps = seed, max_steps, 0
        self._first = True

    def _obs(self, x):
        return {"actor": np.asarray(x, np.float32)[None], "present": np.ones(1, bool),
                "masks": {"move": np.ones((1, self.n), bool)}}

    def reset(self, seed=None):
        self.steps = 0
        if self._first or seed is not None:
            self._first = False
            out = self.env.reset(seed=self.seed if seed is None else seed)
        else:
            out = self.env.reset()
        x = out[0] if isinstance(out, tuple) else out
        return self._obs(x)

    def step(self, actions):
        out = self.env.step(int(actions["move"][0]))
        if len(out) == 5:
            x, r, term, trunc, info = out
        else:
            x, r, done, info = out
            trunc = bool(info.get("TimeLimit.truncated", False))
            term = done and not trunc
        self.steps += 1
        if self.max_steps and self.steps >= self.max_steps and not term:
            trunc = True
        return self._obs(x), {"score": np.array([r], np.float32)}, bool(term), bool(trunc), {}

    def close(self):
        self.env.close()


class ToyKick:
    """One player, football-shaped heads (ball 8 + power), 8-step episodes.

    Each step the obs says which ball action is wanted (one-hot of 8) and what
    power is wanted (a number in [0.1, 0.9]). Ball actions 5-7 are always blocked.
    Reward: 1 for the wanted button, minus |power - wanted power| when kicking,
    and -1 if a blocked button ever arrives (the policy must never send one).
    Best average reward per step: 1.0.
    """

    N_BALL = 8
    BLOCKED = (5, 6, 7)

    def __init__(self, seed: int = 0, length: int = 8):
        self.rng = np.random.default_rng(seed)
        self.length, self.t = length, 0

    def _new(self):
        self.want = int(self.rng.integers(0, 5))       # 0-4: never a blocked one
        self.want_power = float(self.rng.uniform(0.1, 0.9))
        x = np.zeros(self.N_BALL + 1, np.float32)
        x[self.want] = 1.0
        x[-1] = self.want_power
        mask = np.ones((1, self.N_BALL), bool)
        mask[0, list(self.BLOCKED)] = False
        return {"actor": x[None], "present": np.ones(1, bool), "masks": {"ball": mask}}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        return self._new()

    def step(self, actions):
        ball, power = int(actions["ball"][0]), float(actions["power"][0])
        if ball in self.BLOCKED:
            r = -1.0
        else:
            r = float(ball == self.want)
            if ball != 0:
                r -= abs(power - self.want_power)
        self.t += 1
        return self._new(), {"score": np.array([r], np.float32)}, False, self.t >= self.length, {
            "blocked_sent": ball in self.BLOCKED}

    def close(self):
        pass


class ToyUneven:
    """Decisions at uneven time gaps (info["dt"]), the manager's case.

    Two options each decision. Option 1 pays 1.0 and the next decision comes after 1
    time unit. Option 0 pays 1.6 but the next decision comes after dt_long units.
    With gamma = 0.9 and dt_long = 8, discounting by gamma ** dt makes option 1 best
    (always-1 is worth 10 per decision; option 0 then is 1.6 + 0.9**8 * 10 = 5.9).
    Ignoring the gaps (dt = 1) would make option 0 look best (1.6 + 0.9 * 10).
    """

    def __init__(self, seed: int = 0, dt_long: float = 8.0, length: int = 16, report_gaps: bool = True):
        self.dt_long, self.length, self.t, self.report_gaps = dt_long, length, 0, report_gaps

    def _obs(self):
        return {"actor": np.ones((1, 1), np.float32), "present": np.ones(1, bool),
                "masks": {"move": np.ones((1, 2), bool)}}

    def reset(self, seed=None):
        self.t = 0
        return self._obs()

    def step(self, actions):
        a = int(actions["move"][0])
        r, dt = (1.6, self.dt_long) if a == 0 else (1.0, 1.0)
        self.t += 1
        info = {"dt": np.array([dt], np.float32)} if self.report_gaps else {}
        return self._obs(), {"score": np.array([r], np.float32)}, False, self.t >= self.length, info

    def close(self):
        pass
