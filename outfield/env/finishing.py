"""Finishing drill: one outfield player of ours against their keeper.

Scene name: fin_1v0. Our side is the keeper (slot 0, left to the game's AI as
everywhere) and one outfield player (slot 1); their side is the keeper alone,
played by the game's AI. Every episode the ball starts at a random spot in
their half and our player about 1 m behind it, facing a free run at goal. One
attack per episode: it ends on a goal, the ball going out of play or their
keeper taking the ball (terminated), or after 20 s (truncated). Offside off.

Options through the env config (OutfieldEnv(config={...})):
    fin_x           where the ball starts along the pitch, in pitch units (0 halfway,
                    1 their goal line): [lo, hi] for a uniform draw per episode, or a
                    number. Default [0.0, 0.8] (halfway line to ~11 m from the goal line).
    fin_y           the same across the pitch (0 the middle, +-0.42 the touchlines).
                    Default [-0.3, 0.3] (25 m either side of the middle).
    fin_difficulty  the game's AI level for their keeper, 0-1 (default 0.05)
    fin_duration    time limit in steps (default 200)

The draw depends on the engine seed and the episode number only (as the
small-sided scenes), so a seed replays the same starts.
"""

from __future__ import annotations

import sys
import types

from gfootball.scenarios import Team, e_PlayerRole_CF, e_PlayerRole_GK

from outfield.env.smallsided import DEFAULT_DIFFICULTY, _option, _rng

NAME = "fin_1v0"
STEPS = 200
START_X = (0.0, 0.8)
START_Y = (-0.3, 0.3)
GAP = 0.02           # our player starts this far behind the ball (~1 m), as the ss_* attacks
X_LIMIT, Y_LIMIT = 0.97, 0.40   # keep the ball inside the pitch (goal line 1.0, touchline 0.42)


def _draw(value, rng) -> float:
    if isinstance(value, (list, tuple)):
        return rng.uniform(float(value[0]), float(value[1]))
    return float(value)


def build_scenario(builder):
    config = builder.config()
    rng = _rng(builder)
    config.game_duration = int(_option(builder, "fin_duration", STEPS))
    config.right_team_difficulty = float(_option(builder, "fin_difficulty", DEFAULT_DIFFICULTY))
    config.deterministic = False
    config.offsides = False
    config.end_episode_on_score = True
    config.end_episode_on_out_of_play = True
    config.end_episode_on_possession_change = True
    x = _draw(_option(builder, "fin_x", START_X), rng)
    y = _draw(_option(builder, "fin_y", START_Y), rng)
    if not (-X_LIMIT + GAP < x < X_LIMIT and abs(y) < Y_LIMIT):
        raise ValueError(f"fin_x / fin_y put the ball outside the pitch: ({x:.3f}, {y:.3f})")
    builder.SetBallPosition(x, y)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    builder.AddPlayer(x - GAP, y, e_PlayerRole_CF)
    builder.SetTeam(Team.e_Right)  # their frame: x is mirrored
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)


def register() -> None:
    module = types.ModuleType(f"gfootball.scenarios.{NAME}")
    module.build_scenario = build_scenario
    sys.modules[module.__name__] = module


register()
