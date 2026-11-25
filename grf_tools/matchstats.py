"""Match statistics from raw observations (test T5, and "does a team play football?").

    python -m grf_tools.matchstats --matches 40                       # A: the game's AI
    python -m grf_tools.matchstats --matches 40 --team control        # 11 agents, all handed to the AI
    python -m grf_tools.matchstats --matches 40 --team my_pkg.team:make_team --config skill_stats

We are always the left team. The opponent is the scenario's built-in AI.

A team (`--team module:function`) is a function `make_team(config)` returning
an object (or function) that maps the list of 11 raw observations to a list of
11 actions, one per player (agent i = player i). Optional attribute `agents`
(default 11). Actions are indices into the config's action set (default `v4`),
or `(index, power)` with kick power. Everything below is measured from the
observations and from those actions, so the team needs no extra logging.

Metrics (per match, averaged over matches by `summarize`):
1. Nothing broken
   - cancelled_kicks: a kick pressed by the player on the ball, who still has
     it 1 s later
   - handovers_per_player_min: switches between `builtin_ai` and our own
     control; max_handovers_in_1s: the most for one player within 1 s
   - frozen_spells: an outfield player hardly moving (< 0.3 m/s) for 5 s or
     more while play is on
   - failed: matches that crashed (counted by `play_matches`)
2. Shape (our outfield players, split by who has the ball)
   - length_m, width_m: deepest to highest, widest left to right
   - nearest_mate_m: average distance to the nearest teammate
   - back_line_spread_m: spread (std) of the defenders' depth (roles CB, LB, RB)
3. With the ball
   - possession (with a 1 s memory for the blink between touches), our passes
     and pass completion, metres gained toward their goal per spell on the ball,
     turnovers in our own third, shots for
4. Without the ball
   - shots against, where we win it back (m from our goal), seconds to win it
     back, entries into our box while they have it
5. Goals for and against

Two older fields stay as they were: `possession_left` (raw ownership) and
`passes` / `turnovers` (both teams), so earlier results stay comparable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import importlib
import json
import math
import multiprocessing

import numpy as np

from grf_tools.play import BUILTIN_AI
from grf_tools.trace import make_env

from gfootball.env import football_action_set  # isort: skip

X_M, Y_M = 54.4, 83.6
KICKS = {"short_pass", "long_pass", "high_pass", "shot", "curl_shot", "chip", "through_ball"}
OWN_THIRD_X = -1.0 / 3.0          # obs units: our third ends 18 m from halfway
BOX_X, BOX_Y = -0.70, 0.24        # our penalty box: 16.5 m deep, 40.3 m wide
MEMORY_S = 1.0                    # keep the last owner through 1 s of loose ball
FROZEN_SPEED = 0.3                # m/s
FROZEN_S = 5.0
CANCEL_S = 1.0
DEFENDER_ROLES = (1, 2, 3)        # e_PlayerRole: CB, LB, RB


@dataclasses.dataclass
class MatchStats:
    goals: tuple[int, int]
    possession_left: float
    passes: int  # completed, both teams (older field)
    turnovers: int  # both teams (older field)
    steps: int
    shots: tuple[int, int] = (0, 0)
    # 1. nothing broken
    cancelled_kicks: int = 0
    kicks_pressed: int = 0
    handovers: int = 0
    max_handovers_in_1s: int = 0
    frozen_spells: int = 0
    # 2. shape: (we have the ball, they have the ball)
    length_m: tuple[float, float] = (math.nan, math.nan)
    width_m: tuple[float, float] = (math.nan, math.nan)
    nearest_mate_m: tuple[float, float] = (math.nan, math.nan)
    back_line_spread_m: tuple[float, float] = (math.nan, math.nan)
    # 3. with the ball
    possession: float = math.nan
    our_passes: int = 0
    our_turnovers: int = 0
    progress_m_per_spell: float = math.nan
    turnovers_own_third: int = 0
    # 4. without the ball
    regain_m_from_goal: float = math.nan
    regain_s: float = math.nan
    box_entries_against: int = 0
    minutes: float = 0.0
    agents: int = 1


class _Mean:
    def __init__(self):
        self.total, self.n = 0.0, 0

    def add(self, v):
        self.total += v
        self.n += 1

    def get(self):
        return self.total / self.n if self.n else math.nan


def _load_team(team: str, config: dict):
    """'ai' -> None (1 agent on builtin_ai, as before); 'control' -> 11 agents
    all on builtin_ai; 'module:function' -> that factory's team."""
    if team == "ai":
        return None
    if team == "control":
        idx = _names(config).index("builtin_ai")

        def control(obs):
            return [idx] * len(obs)
        control.agents = 11
        return control
    module, _, func = team.partition(":")
    return getattr(importlib.import_module(module), func)(config)


def _names(config: dict) -> list[str]:
    return [a._name for a in football_action_set.get_action_set({"action_set": config.get("action_set", "v4")})]


def play_match(seed: int, config: dict | None = None,
               scenario: str = "11_vs_11_stochastic", team: str = "ai") -> MatchStats:
    config = dict(config or {})
    if team == "ai":
        config.setdefault("action_set", "v2")
    else:
        config.setdefault("action_set", "v4")
    policy = _load_team(team, config)
    agents = getattr(policy, "agents", 11) if policy is not None else 1
    env_config = dict(config)
    if agents != 1:
        env_config["number_of_left_players_agent_controls"] = agents
    env = make_env(scenario, seed, env_config)
    dt = config.get("physics_steps_per_frame", 10) / 100.0
    names = _names(config)
    ai_index = names.index("builtin_ai") if "builtin_ai" in names else None

    owner = None  # (team, player) of the last raw owner (older fields)
    owned = [0, 0]
    passes = turnovers = steps = 0
    shots = [0, 0]
    shot_open = False

    s = MatchStats((0, 0), 0.0, 0, 0, 0, agents=agents)
    mem_team, mem_age = -1, 0.0             # possession with memory
    poss_steps = [0, 0]
    spell_start_x = None
    lost_at_step = None
    regain_x, regain_s, progress = _Mean(), _Mean(), _Mean()
    in_box = False
    shape = {k: (_Mean(), _Mean()) for k in ("length", "width", "nearest", "back")}
    last_ai = [None] * 11
    flip_steps = [[] for _ in range(11)]
    pending_kick = {}                       # player -> step pressed
    still = [0.0] * 11
    frozen_counted = [False] * 11
    prev_pos = None

    try:
        obs = env.reset()
        done = False
        while not done:
            if policy is None:
                actions = BUILTIN_AI
            else:
                actions = policy(obs)
                for i, a in enumerate(actions[:11]):
                    a0 = a[0] if isinstance(a, (tuple, list)) else a
                    is_ai = ai_index is not None and int(a0) == ai_index
                    if last_ai[i] is not None and is_ai != last_ai[i]:
                        s.handovers += 1
                        flip_steps[i].append(steps)
                        recent = [t for t in flip_steps[i] if steps - t <= round(1.0 / dt)]
                        flip_steps[i] = recent
                        s.max_handovers_in_1s = max(s.max_handovers_in_1s, len(recent))
                    last_ai[i] = is_ai
                    o0 = obs[0]
                    if (not is_ai and names[int(a0)] in KICKS and i not in pending_kick
                            and o0["ball_owned_team"] == 0 and o0["ball_owned_player"] == i):
                        pending_kick[i] = steps
                        s.kicks_pressed += 1
            obs, _, done, _ = env.step(actions)
            o = obs[0]
            steps += 1

            # cancelled kicks: the presser still has the ball 1 s later
            for i, t0 in list(pending_kick.items()):
                if o["ball_owned_team"] != 0 or o["ball_owned_player"] != i:
                    del pending_kick[i]
                elif (steps - t0) * dt >= CANCEL_S:
                    s.cancelled_kicks += 1
                    del pending_kick[i]

            # possession with memory, spells, regains, turnovers in our third
            raw = int(o["ball_owned_team"])
            if raw != -1:
                new_team, mem_age = raw, 0.0
            else:
                mem_age += dt
                new_team = mem_team if mem_age <= MEMORY_S else -1
            bx = float(o["ball"][0])
            if new_team != mem_team:
                if mem_team == 0 and spell_start_x is not None:
                    progress.add((bx - spell_start_x) * X_M)
                    if new_team == 1 and bx < OWN_THIRD_X:
                        s.turnovers_own_third += 1
                if new_team == 1:
                    lost_at_step = steps
                if new_team == 0:
                    spell_start_x = bx
                    if mem_team == 1 or lost_at_step is not None:
                        regain_x.add((bx + 1.0) * X_M)
                        if lost_at_step is not None:
                            regain_s.add((steps - lost_at_step) * dt)
                mem_team = new_team
            if mem_team in (0, 1):
                poss_steps[mem_team] += 1
            box = bx < BOX_X and abs(float(o["ball"][1])) < BOX_Y
            if mem_team == 1 and box and not in_box:
                s.box_entries_against += 1
            in_box = box

            # shape of our outfield players
            pos = np.array(o["left_team"]) * [X_M, Y_M]
            roles = np.array(o["left_team_roles"])
            active = np.array(o["left_team_active"], dtype=bool)
            field = active & (roles != 0)
            if mem_team in (0, 1) and field.sum() >= 3:
                p = pos[field]
                phase = mem_team
                shape["length"][phase].add(float(p[:, 0].max() - p[:, 0].min()))
                shape["width"][phase].add(float(p[:, 1].max() - p[:, 1].min()))
                d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
                np.fill_diagonal(d, np.inf)
                shape["nearest"][phase].add(float(d.min(axis=1).mean()))
                back = active & np.isin(roles, DEFENDER_ROLES)
                if back.sum() >= 2:
                    shape["back"][phase].add(float(pos[back, 0].std()))

            # frozen outfield players while play is on
            if prev_pos is not None and o["game_mode"] == 0:
                speed = np.linalg.norm(pos - prev_pos, axis=1) / dt
                for i in range(min(11, len(speed))):
                    if not field[i] or speed[i] >= FROZEN_SPEED:
                        still[i], frozen_counted[i] = 0.0, False
                        continue
                    still[i] += dt
                    if still[i] >= FROZEN_S and not frozen_counted[i]:
                        s.frozen_spells += 1
                        frozen_counted[i] = True
            prev_pos = pos

            # older fields, unchanged
            if raw == -1:
                if owner is not None and not shot_open and _is_shot(o, owner[0]):
                    shots[owner[0]] += 1
                    shot_open = True
                continue
            shot_open = False
            owned[raw] += 1
            current = (raw, int(o["ball_owned_player"]))
            if owner is not None and current != owner:
                if current[0] == owner[0]:
                    passes += 1
                    if raw == 0:
                        s.our_passes += 1
                else:
                    turnovers += 1
                    if owner[0] == 0:
                        s.our_turnovers += 1
            owner = current
    finally:
        env.close()

    total = max(sum(owned), 1)
    s.goals = tuple(int(x) for x in o["score"])
    s.possession_left = owned[0] / total
    s.passes, s.turnovers, s.steps, s.shots = passes, turnovers, steps, tuple(shots)
    s.possession = poss_steps[0] / max(sum(poss_steps), 1)
    s.progress_m_per_spell = progress.get()
    s.regain_m_from_goal = regain_x.get()
    s.regain_s = regain_s.get()
    s.length_m = tuple(m.get() for m in shape["length"])
    s.width_m = tuple(m.get() for m in shape["width"])
    s.nearest_mate_m = tuple(m.get() for m in shape["nearest"])
    s.back_line_spread_m = tuple(m.get() for m in shape["back"])
    s.minutes = steps * dt / 60.0
    return s


def _is_shot(o, team: int) -> bool:
    """Loose ball moving fast toward the goal `team` attacks, aimed near it."""
    x, y = o["ball"][0] * 54.4, o["ball"][1] * 83.6
    vx = o["ball_direction"][0] * 54.4 * 10
    vy = o["ball_direction"][1] * 83.6 * 10
    goal_x = 55.0 if team == 0 else -55.0
    toward = vx * (goal_x - x) > 0
    if not toward or abs(goal_x - x) > 35 or (vx * vx + vy * vy) < 12 ** 2:
        return False
    y_at_line = y + vy * (goal_x - x) / vx
    return abs(y_at_line) < 12


def _play_many(seeds, config, scenario="11_vs_11_stochastic", team="ai"):
    out = []
    for seed in seeds:
        try:
            out.append(play_match(seed, config, scenario, team))
        except Exception as e:  # counted as a failed match, not hidden
            out.append(e)
    return out


def play_matches(n: int, config: dict | None = None, workers: int = 4,
                 scenario: str = "11_vs_11_stochastic", team: str = "ai") -> list:
    """Results per match; a crashed match is returned as its exception."""
    ctx = multiprocessing.get_context("spawn")
    chunks = [list(range(i, n, workers)) for i in range(workers)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_play_many, c, config, scenario, team) for c in chunks if c]
        return [m for f in futures for m in f.result()]


def _nanmean(values):
    values = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else math.nan


def summarize(results: list) -> dict[str, float]:
    matches = [m for m in results if isinstance(m, MatchStats)]
    n = max(len(matches), 1)
    passes = sum(m.passes for m in matches)
    turnovers = sum(m.turnovers for m in matches)
    our_p = sum(m.our_passes for m in matches)
    our_t = sum(m.our_turnovers for m in matches)
    minutes = sum(m.minutes for m in matches)
    gd = [m.goals[0] - m.goals[1] for m in matches]
    out = {
        "matches": len(matches),
        "failed": len(results) - len(matches),
        # older summary
        "goals_per_match": sum(sum(m.goals) for m in matches) / n,
        "passes_per_match": passes / n,
        "pass_completion": passes / max(passes + turnovers, 1),
        "shots_per_match": sum(sum(m.shots) for m in matches) / n,
        "conversion": sum(sum(m.goals) for m in matches) / max(sum(sum(m.shots) for m in matches), 1),
        "left_goals": sum(m.goals[0] for m in matches) / n,
        "right_goals": sum(m.goals[1] for m in matches) / n,
        # 5. result
        "goal_difference": sum(gd) / n,
        "goal_difference_se": (float(np.std(gd)) / math.sqrt(n)) if len(gd) > 1 else math.nan,
        # 1. nothing broken
        "cancelled_kicks_per_match": sum(m.cancelled_kicks for m in matches) / n,
        "kicks_pressed_per_match": sum(m.kicks_pressed for m in matches) / n,
        "handovers_per_player_min": sum(m.handovers for m in matches) / max(minutes * 11, 1e-9)
        if any(m.agents > 1 for m in matches) else math.nan,
        "max_handovers_in_1s": max((m.max_handovers_in_1s for m in matches), default=0),
        "frozen_spells_per_match": sum(m.frozen_spells for m in matches) / n,
        # 2. shape (we have it / they have it)
        "length_m_attacking": _nanmean([m.length_m[0] for m in matches]),
        "length_m_defending": _nanmean([m.length_m[1] for m in matches]),
        "width_m_attacking": _nanmean([m.width_m[0] for m in matches]),
        "width_m_defending": _nanmean([m.width_m[1] for m in matches]),
        "nearest_mate_m_attacking": _nanmean([m.nearest_mate_m[0] for m in matches]),
        "nearest_mate_m_defending": _nanmean([m.nearest_mate_m[1] for m in matches]),
        "back_line_spread_m_defending": _nanmean([m.back_line_spread_m[1] for m in matches]),
        # 3. with the ball
        "possession": _nanmean([m.possession for m in matches]),
        "our_passes_per_match": our_p / n,
        "our_pass_completion": our_p / max(our_p + our_t, 1),
        "progress_m_per_spell": _nanmean([m.progress_m_per_spell for m in matches]),
        "turnovers_own_third_per_match": sum(m.turnovers_own_third for m in matches) / n,
        "shots_for_per_match": sum(m.shots[0] for m in matches) / n,
        # 4. without the ball
        "shots_against_per_match": sum(m.shots[1] for m in matches) / n,
        "regain_m_from_our_goal": _nanmean([m.regain_m_from_goal for m in matches]),
        "regain_s": _nanmean([m.regain_s for m in matches]),
        "box_entries_against_per_match": sum(m.box_entries_against for m in matches) / n,
    }
    return out


SECTIONS = [
    ("Result", ["matches", "failed", "left_goals", "right_goals", "goal_difference", "goal_difference_se"]),
    ("1. Nothing broken", ["cancelled_kicks_per_match", "kicks_pressed_per_match",
                           "handovers_per_player_min", "max_handovers_in_1s", "frozen_spells_per_match"]),
    ("2. Shape", ["length_m_attacking", "length_m_defending", "width_m_attacking", "width_m_defending",
                  "nearest_mate_m_attacking", "nearest_mate_m_defending", "back_line_spread_m_defending"]),
    ("3. With the ball", ["possession", "our_passes_per_match", "our_pass_completion",
                          "progress_m_per_spell", "turnovers_own_third_per_match", "shots_for_per_match"]),
    ("4. Without the ball", ["shots_against_per_match", "regain_m_from_our_goal", "regain_s",
                             "box_entries_against_per_match"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=int, default=12)
    parser.add_argument("--config", action="append", default=[], help="engine switch to turn on")
    parser.add_argument("--team", default="ai", help="ai | control | module:function")
    parser.add_argument("--scenario", default="11_vs_11_stochastic")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", help="also write the summary to this file")
    args = parser.parse_args()
    config = {name: True for name in args.config}
    stats = summarize(play_matches(args.matches, config, args.workers, args.scenario, args.team))
    print(f"team {args.team}, scenario {args.scenario}, switches {sorted(config)}")
    for title, keys in SECTIONS:
        print(f"\n{title}")
        for k in keys:
            v = stats[k]
            print(f"  {k:32s} {v:.3g}" if isinstance(v, float) else f"  {k:32s} {v}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
