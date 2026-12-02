"""Shots on target, saves and save percentage for our keeper, from the raw game data.

    t = SaveTracker()
    t.reset()
    for each step: events = t.update(raw)   # raw = env.raw_list[0] (our team's view)
    each event is "goal", "save", "blocked" or "off_target"

A shot starts when Bernard's own test (grf_tools.keeper.shot_incoming) switches on:
the ball is heading between our posts and will reach the line within 1.5 s, and
the last team to have the ball was the opponent (so our own back-passes don't count).
It ends the first step one of these happens:

- goal        the opponent's score went up
- save        our keeper has the ball, or the ball stops heading in while it is
              within SAVE_REACH_M of him (a parry, punch or tip)
- blocked     the ball stops heading in anywhere else (a defender, or the post)
- off_target  it stops heading in and play stops (out for a corner / goal kick)
              without the keeper near it

Shots on target = goals + saves. Save % = saves / (goals + saves).
"""

from __future__ import annotations

from outfield.config import METRES_X, METRES_Y

SAVE_REACH_M = 2.5      # ball this close to the keeper when it turns away = his save
MAX_FLIGHT_STEPS = 25   # give up on a shot after 2.5 s (then judge it like a turn-away)


def _shot_incoming(raw) -> bool:
    from grf_tools.keeper import shot_incoming
    return bool(shot_incoming(raw))


class SaveTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.steps = 0
        self.last_team = -1          # last team that owned the ball (never "nobody")
        self.score_against = None

    def _keeper_dist_m(self, raw) -> float:
        kx, ky = raw["left_team"][0][:2]
        bx, by = raw["ball"][0], raw["ball"][1]
        return float((((bx - kx) * METRES_X) ** 2 + ((by - ky) * METRES_Y) ** 2) ** 0.5)

    def update(self, raw) -> list[str]:
        events = []
        against = int(raw["score"][1])
        team, player = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
        if self.score_against is None:
            self.score_against = against

        if self.active:
            self.steps += 1
            if against > self.score_against:
                events.append("goal")
                self.active = False
            elif team == 0 and player == 0:
                events.append("save")
                self.active = False
            elif not _shot_incoming(raw) or team == 0 or self.steps >= MAX_FLIGHT_STEPS:
                if self._keeper_dist_m(raw) <= SAVE_REACH_M:
                    events.append("save")
                elif int(raw["game_mode"]) != 0:
                    events.append("off_target")
                else:
                    events.append("blocked")
                self.active = False
        elif against > self.score_against:
            events.append("goal")    # a goal we never saw as a shot (e.g. a deflection): still a shot faced

        if team != -1:
            self.last_team = team
        if (not self.active and not events and team == -1 and self.last_team == 1
                and int(raw["game_mode"]) == 0 and _shot_incoming(raw)):
            self.active, self.steps = True, 0
        self.score_against = against
        return events


def summarise(counts: dict) -> dict:
    """counts: {"goal": n, "save": n, "blocked": n, "off_target": n} -> shots on target, save %."""
    g, s = counts.get("goal", 0), counts.get("save", 0)
    on = g + s
    return {"shots_on_target": on, "saves": s, "goals": g,
            "save_pct": (100.0 * s / on) if on else float("nan"),
            "blocked": counts.get("blocked", 0), "off_target": counts.get("off_target", 0)}
