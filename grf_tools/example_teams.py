"""Example teams for `grf_tools.matchstats --team ...` (also a template for M2).

A team factory takes the config dict and returns a callable mapping the list of
11 raw observations (agent i = player i, we are the left team) to 11 actions.

    python -m grf_tools.matchstats --team grf_tools.example_teams:passer
    python -m grf_tools.matchstats --team grf_tools.example_teams:kick_trap
"""

from __future__ import annotations

from gfootball.env import football_action_set


def _names(config):
    return [a._name for a in football_action_set.get_action_set({"action_set": config.get("action_set", "v4")})]


def passer(config):
    """The game's AI everywhere, except the player on the ball presses short
    pass and stays under our control until the ball has left him (the
    wind-up rule)."""
    names = _names(config)
    ai, short, idle = names.index("builtin_ai"), names.index("short_pass"), names.index("idle")
    kicking = {}

    def act(obs):
        o = obs[0]
        acts = []
        for i in range(len(obs)):
            on_ball = o["ball_owned_team"] == 0 and o["ball_owned_player"] == i
            if i in kicking:
                if not on_ball or kicking[i] >= 10:
                    del kicking[i]
                    acts.append(ai)
                else:
                    kicking[i] += 1
                    acts.append(idle)
            elif on_ball and i != 0 and o["game_mode"] == 0:
                kicking[i] = 0
                acts.append(short)
            else:
                acts.append(ai)
        return acts
    return act


def kick_trap(config):
    """Broken on purpose: presses short pass, then hands the player straight
    back to the game's AI, which cancels the kick during its wind-up."""
    names = _names(config)
    ai, short = names.index("builtin_ai"), names.index("short_pass")
    last = {}

    def act(obs):
        o = obs[0]
        acts = []
        for i in range(len(obs)):
            on_ball = o["ball_owned_team"] == 0 and o["ball_owned_player"] == i
            if on_ball and i != 0 and o["game_mode"] == 0 and last.get(i) != "short":
                acts.append(short)
                last[i] = "short"
            else:
                acts.append(ai)
                last[i] = "ai"
        return acts
    return act
