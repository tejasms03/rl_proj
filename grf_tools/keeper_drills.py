"""Keeper drills that need the ball launched at the start of each attack.

The game's AI won't cross reliably (from out wide it plays the ball back), so
drill_keeper_cross launches the cross itself: at every reset the ball leaves
the winger's spot in a curve into our box, where two attackers wait.

Engine coordinates are metres: x = raw_x * 54.4, y = raw_y * -83.6 (our goal
is at x = -55). The winger stands at raw (-0.85, 0.30), i.e. engine (-46, -25).
"""

from __future__ import annotations

import numpy as np

CROSS_SCENARIO = "drill_keeper_cross"
BALL_RADIUS = 0.11


def engine_of(env):
    """The game engine behind an OutfieldEnv (for the launch_ball test hook)."""
    return env._env.unwrapped._env._env


def launch_cross(env, rng: np.random.Generator) -> None:
    """Fire one cross from the winger's spot into our box. A little random
    variation each time so the ball lands at different spots (near post,
    penalty spot, far post) and heights."""
    vx = rng.uniform(-2.0, 2.0)    # m/s along the pitch (- = toward our goal line)
    vy = rng.uniform(19.0, 24.0)   # m/s across, into the box
    vz = rng.uniform(7.5, 9.5)     # m/s up: a lofted cross
    engine_of(env).launch_ball(-46.0, -24.0, BALL_RADIUS, vx, vy, vz, 0.0, 0.0, 0.0)


def needs_launch(scenario: str) -> bool:
    return scenario == CROSS_SCENARIO


class CrossLaunchHook:
    """For ppo's make_outfield(hooks=[...]): launches a cross at every reset.
    Adds no reward (returns zeros). Its random numbers are seeded from the
    game's own seed, so each parallel game gets different crosses."""

    name = "cross_launch"

    def __init__(self):
        self.rng = None

    def reset(self, env):
        if self.rng is None:
            self.rng = np.random.default_rng(env.seed)
        launch_cross(env, self.rng)

    def __call__(self, env, prev_raw, obs, info):
        return np.zeros(len(info["duty_ok"]), np.float32)
