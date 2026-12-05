"""Extra outfield reward terms that run inside each game (see RewardHook in ppo/vec.py).

CheckpointHook: "move the ball toward goal", the same idea as GRF's own
"checkpoints" reward (upstream/gfootball/env/wrappers.py, CheckpointRewardWrapper).

- Ten rings around the opponent's goal (x = 1, y = 0 in the game's units, where the pitch is
  x -1..1). Ring k has radius 0.99 - 0.08 k, so they run from 0.99 (about the halfway line)
  in to 0.27 (the edge of the box).
- The first time in an episode that one of our players has the ball inside a ring, the whole
  team gets +0.1 for that ring. Each ring pays once per episode, so running back and forth
  earns nothing.
- When we score, the rings not yet collected are paid out too, so a quick goal is never worth
  less than a slow one: an episode that ends in a goal always totals 1.0 from this term.
- Like "score", it goes to every player who is on the pitch (team reward).

Differences from GRF's version: theirs only counts the one player the agent controls; here
any of our players on the ball counts, because our brain plays the whole team.
"""

from __future__ import annotations

import numpy as np

from ppo.vec import RewardHook


class CheckpointHook(RewardHook):
    name = "checkpoints"

    def __init__(self, n: int = 10, value: float = 0.1):
        self.n, self.value = n, value
        self.radii = [0.99 - (0.8 / (n - 1)) * k if n > 1 else 0.19 for k in range(n)]

    def reset(self, env):
        self.collected = 0

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:
        if not hasattr(self, "collected"):
            self.collected = 0
        raw = env.raw_list[0]
        gained = 0
        if raw["score"][0] > prev_raw[0]["score"][0]:  # we scored: pay the rest
            gained = self.n - self.collected
        elif int(raw["ball_owned_team"]) == 0:
            bx, by = float(raw["ball"][0]), float(raw["ball"][1])
            d = ((bx - 1.0) ** 2 + by ** 2) ** 0.5
            while self.collected + gained < self.n and d <= self.radii[self.collected + gained]:
                gained += 1
        self.collected += gained
        present = np.asarray(obs["present"], bool)
        return np.where(present, gained * self.value, 0.0).astype(np.float32)
