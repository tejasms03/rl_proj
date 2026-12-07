"""Defence drill: 11 v 11, they start on the ball; one defensive phase per episode.

Scene name: def_11v11 (2026-12-07). Both teams in the 11_vs_11_stochastic shape, shifted
along the pitch to where the ball starts: their central midfielder ~1 m behind the ball,
facing our goal; our side goal-side of it. The episode ends when we win the ball (the
possession changes: outcome won_ball), they score, the ball goes out of play (terminated),
or after 30 s (truncated). Offside on. The point is a dense, short-horizon signal for
defending (reward key def_outcome), which full matches give once or twice a match.

Options through the env config (OutfieldEnv(config={...})):
    def_x           where the ball starts along the pitch, raw x in our frame (-1 our goal line,
                    +1 theirs): [lo, hi] for a uniform draw per episode, or a number.
                    Default [-0.3, 0.3] (their build-up around halfway).
    def_y           the same across the pitch. Default [-0.15, 0.15].
    def_duration    time limit in steps (default 300)
    def_jitter      starting-spot jitter in pitch units (default 0.02)
The difficulty keys are the engine's own (left_team_difficulty, right_team_difficulty).
"""

from __future__ import annotations

import sys
import types

from gfootball.scenarios import (Team, e_PlayerRole_CB, e_PlayerRole_CF, e_PlayerRole_CM,
                                 e_PlayerRole_GK, e_PlayerRole_LB, e_PlayerRole_LM,
                                 e_PlayerRole_RB, e_PlayerRole_RM)

from outfield.env.finishing import _draw
from outfield.env.smallsided import _option, _rng

NAME = "def_11v11"
STEPS = 300
START_X = (-0.3, 0.3)
START_Y = (-0.15, 0.15)
GAP = 0.02            # their carrier this far behind the ball (~1 m), their frame
X_MAX = 0.95          # keep outfield players inside the pitch

# The 11_vs_11_stochastic outfield shape (own frame, attacking +x), without the kick-off pair:
# the first entry is the carrier (their CM) / our deepest CM.
SHAPE = [(e_PlayerRole_CM, -0.267574, 0.0),
         (e_PlayerRole_LB, -0.422, -0.19576), (e_PlayerRole_CB, -0.5, -0.06356),
         (e_PlayerRole_CB, -0.5, 0.063559), (e_PlayerRole_RB, -0.422, 0.19576),
         (e_PlayerRole_CM, -0.184212, -0.10568), (e_PlayerRole_CM, -0.184212, 0.10568),
         (e_PlayerRole_LM, -0.01, -0.2161), (e_PlayerRole_RM, -0.05, 0.2161),
         (e_PlayerRole_CF, -0.01, 0.0)]
OUR_SHIFT = -0.05     # our deepest CM this much deeper than the ball's x


def _clip(x: float) -> float:
    return max(-X_MAX, min(X_MAX, x))


def build_scenario(builder):
    config = builder.config()
    rng = _rng(builder)
    config.game_duration = int(_option(builder, "def_duration", STEPS))
    config.deterministic = False
    config.offsides = True
    config.end_episode_on_score = True
    config.end_episode_on_out_of_play = True
    config.end_episode_on_possession_change = True
    jitter = float(_option(builder, "def_jitter", 0.02))
    x = _draw(_option(builder, "def_x", START_X), rng)
    y = _draw(_option(builder, "def_y", START_Y), rng)
    if not (-0.8 < x < 0.8 and abs(y) < 0.35):
        raise ValueError(f"def_x / def_y put the ball too close to a line: ({x:.3f}, {y:.3f})")
    j = lambda: rng.uniform(-jitter, jitter)  # noqa: E731
    builder.SetBallPosition(x, y)

    builder.SetTeam(Team.e_Left)                       # ours: goal-side of the ball
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    shift = x - SHAPE[0][1] + OUR_SHIFT                # our deepest CM just behind the ball's x
    for role, px, py in SHAPE:
        builder.AddPlayer(_clip(px + shift + j()), py + 0.5 * y + j(), role)

    builder.SetTeam(Team.e_Right)                      # theirs, own frame (x and y mirrored)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    bx, by = -x, -y                                    # the ball in their frame
    role, _, _ = SHAPE[0]
    builder.AddPlayer(bx - GAP, by, role)              # the carrier: no jitter, same gap
    shift = bx - SHAPE[0][1]                           # their shape around the carrier
    for role, px, py in SHAPE[1:]:
        builder.AddPlayer(_clip(px + shift + j()), py + 0.5 * by + j(), role)


def register() -> None:
    module = types.ModuleType(f"gfootball.scenarios.{NAME}")
    module.build_scenario = build_scenario
    sys.modules[module.__name__] = module


register()
