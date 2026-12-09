"""Scenes the wrapper can run, and how many players each side has.

Importing this module registers our own scenes next to the game's built-in
ones: the duty lab's `lab_*` scenes, `outfield_3v3`, the small-sided
`ss_{n}v{m}_{attack|match|defend|midfield}` scenes (smallsided.py) and the finishing
drill `fin_1v0` (finishing.py).
"""

from __future__ import annotations

from functools import lru_cache

import grf_tools.duty_lab.scenes  # noqa: F401  registers lab_* scenes
import outfield.scripted.scene  # noqa: F401  registers outfield_3v3
from outfield.env import finishing  # noqa: F401  registers fin_1v0
from outfield.env import smallsided  # noqa: F401  registers ss_* scenes
from gfootball.env import config as gfootball_config


@lru_cache(maxsize=None)
def counts(name: str) -> tuple[int, int]:
    """(left players, right players) the scene puts on the pitch."""
    scenario = gfootball_config.Config({"level": name}).ScenarioConfig()
    return int(scenario.controllable_left_players), int(scenario.controllable_right_players)


def is_full_match(name: str) -> bool:
    """A real match, 11 v 11 or a small-sided `ss_*_match`: the end of time is
    the final whistle (terminal), not a drill's time limit (truncation)."""
    if name.startswith("11_vs_11"):
        return True
    parsed = smallsided.parse(name)
    return parsed is not None and parsed[2] == "match"


@lru_cache(maxsize=None)
def ends_on_possession_change(name: str) -> bool:
    """The scene asks the engine to end the episode when the ball changes teams (attack drills,
    the academy scenes, defend drills)."""
    return bool(gfootball_config.Config({"level": name}).ScenarioConfig().end_episode_on_possession_change)


def is_midfield_drill(name: str) -> bool:
    """A small-sided `ss_*_midfield` scene: ends when a team reaches the other's third (env.py)."""
    parsed = smallsided.parse(name)
    return parsed is not None and parsed[2] == "midfield"


def is_defend_drill(name: str) -> bool:
    """A small-sided `ss_*_defend` scene: one of their attacks per episode."""
    parsed = smallsided.parse(name)
    return parsed is not None and parsed[2] == "defend"
