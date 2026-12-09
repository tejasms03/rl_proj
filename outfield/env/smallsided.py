"""Small-sided scenes plus keepers (docs/mappo_plan.md §3): attack mode takes 1 to 5 of
our outfield players against 0 to 5 of theirs (ss_1v0_attack = one attacker v their
keeper); match mode 2 to 5 a side; defend mode 1 to 5 of our defenders against 1 to 5 of
their attackers.

Names: ss_{n}v{m}_{mode}. n = our outfield players, m = theirs, mode:
    attack   one attack per episode, as outfield_3v3: ball at our midfielder;
             ends on a goal, the ball going out, a lost ball (terminated) or 30 s
             (truncated). Offside off.
    match    both teams attack and defend: kickoff at the centre (the kicking
             team alternates with the episode number, as in 11_vs_11), play
             restarts after goals and outs; the time limit (120 s) is a real
             final whistle (terminated, see scenarios.is_full_match). Offside on
             from 4 a side.
    midfield one of ours starts on the ball in the middle third (attack-mode layout; default
             ss_start_x [-1/3, 1/3]); both teams play on: no end on a change of possession
             or on the ball going out (play restarts). Ends on a goal (terminated) or 45 s
             (truncated); the env ends it when one of ours is on the ball in their final third
             or one of theirs in ours (x = +-1/3, env.py). Offside off.
    defend   one of THEIR attacks per episode (n = our defenders, m = their attackers):
             their first attacker starts on the ball in our half, 15-35 m from our goal;
             our defenders start goal-side, between the ball and our goal; their other
             attackers spread level with or behind the ball for passes. The game's AI
             attacks. Ends when they score, we win the ball, the ball goes out or play
             stops for a foul (terminated), or after 30 s (truncated). Offside off.

Every combination is registered at import (as sys.modules entries, like the
duty lab), so the names work in VecEnv workers too. Our team is always the
left team. Options through the env config (OutfieldEnv(config={...})):
    ss_difficulty   the game's AI level for the opponent, 0-1 (default 0.05)
    ss_duration     match length in steps (default 1200)
    ss_offsides     True / False, overrides the mode's default
    ss_jitter       starting-spot jitter in pitch units (default 0.02)
    ss_start_x      attack mode: where the ball starts, x in pitch units (0 halfway, 1 their
                    goal line). A number, or [lo, hi] for a uniform draw per episode, or bands
                    [[lo, hi, weight], ...]: a band picked by weight, then a uniform draw in it
                    (e.g. [[0.6, 0.85, 0.7], [0.3, 0.6, 0.3]]: 70% near the box). The
                    layout is squeezed into the space left (attackers behind the ball,
                    defenders between it and their goal); the starter keeps his ~1 m gap
                    to the ball (closer, even the game's AI dithers). Default -0.02, as before.
                    Defend mode: the ball's x in OUR frame (-1 our goal line, 0 halfway), a
                    number or [lo, hi]; default [-0.72, -0.36], 15-35 m from our goal line.
    ss_start_y      attack mode: the ball's y in pitch units (|y| < 0.42), a number or [lo, hi]
                    for a uniform draw per episode (drawn after ss_start_x). The starter and
                    the other attackers shift with it (kept within |y| <= 0.40); defenders
                    stay goal-central. Default 0.0. Defend mode: the same for their attack
                    (our defenders stay on the line from the ball to our goal).
    ss_their_ball   midfield mode: the chance (0-1, default 0) that an episode starts with one
                    of THEIRS on the ball instead: the same layout mirrored (their carrier at
                    the start point in their frame, our defenders between the ball and our
                    goal). ss_start_y is then read in their frame, and so is ss_start_x unless
    ss_their_start_x gives those games a start of their own (their frame, same forms).
    ss_support      attack mode: [dx, dy] in pitch units, or None (default, off). One of our
                    wide players, picked at random, starts close and open instead: dx ahead
                    of the ball and dy to his own side of it (not squeezed, no jitter), wider
                    than the defenders. Makes a completed pass easy to find by chance.

Coordinates: each team's players in its own frame (it attacks +x), as GRF
scenarios do; the engine mirrors the right team.
"""

from __future__ import annotations

import random
import sys
import types

from gfootball.scenarios import (Team, e_PlayerRole_CB, e_PlayerRole_CF, e_PlayerRole_CM,
                                 e_PlayerRole_GK, e_PlayerRole_LM, e_PlayerRole_RM)

SIZES = range(2, 6)                         # match mode, both sides
ATTACK_OURS, ATTACK_THEIRS = range(1, 6), range(0, 6)
DEFEND_OURS, DEFEND_THEIRS = range(1, 6), range(1, 6)
MODES = ("attack", "match", "defend", "midfield")
MIDFIELD_STEPS = 450
MIDFIELD_START_X = [-1 / 3, 1 / 3]  # the middle third
ATTACK_STEPS = 300
MATCH_STEPS = 1200
DEFAULT_DIFFICULTY = 0.05

ROLE = {"CB": e_PlayerRole_CB, "CM": e_PlayerRole_CM, "LM": e_PlayerRole_LM,
        "RM": e_PlayerRole_RM, "CF": e_PlayerRole_CF}

# attack mode: slot 1 starts on the ball, the rest spread for passes.
ATTACKERS = {
    1: [("CM", -0.04, 0.0)],
    2: [("CM", -0.04, 0.0), ("RM", -0.10, 0.18)],
    3: [("CM", -0.04, 0.0), ("LM", -0.10, -0.20), ("RM", -0.10, 0.20)],
    4: [("CM", -0.04, 0.0), ("LM", -0.10, -0.20), ("RM", -0.10, 0.20), ("CB", -0.30, 0.0)],
    5: [("CM", -0.04, 0.0), ("LM", -0.10, -0.20), ("RM", -0.10, 0.20), ("CB", -0.30, 0.0),
        ("CF", 0.05, 0.08)],
}
# attack mode, their side: defenders between the ball and their goal.
DEFENDERS = {
    0: [],
    1: [("CB", -0.45, 0.0)],
    2: [("CB", -0.45, -0.08), ("CB", -0.45, 0.08)],
    3: [("CB", -0.45, -0.12), ("CB", -0.45, 0.12), ("CM", -0.20, 0.0)],
    4: [("CB", -0.45, -0.12), ("CB", -0.45, 0.12), ("CM", -0.20, -0.10), ("CM", -0.20, 0.10)],
    5: [("CB", -0.45, -0.15), ("CB", -0.45, 0.0), ("CB", -0.45, 0.15), ("CM", -0.20, -0.10),
        ("CM", -0.20, 0.10)],
}
# match mode, either side, own half; the last player kicks off.
MATCH = {
    2: [("CB", -0.45, 0.0), ("CF", -0.15, 0.0)],
    3: [("CB", -0.45, 0.0), ("LM", -0.25, -0.18), ("CF", -0.15, 0.05)],
    4: [("CB", -0.45, -0.08), ("CB", -0.45, 0.08), ("LM", -0.22, -0.20), ("CF", -0.15, 0.05)],
    5: [("CB", -0.45, -0.08), ("CB", -0.45, 0.08), ("LM", -0.22, -0.20), ("RM", -0.22, 0.20),
        ("CF", -0.15, 0.05)],
}
KICKOFF_SPOT = (0.0, 0.02)
# defend mode, our frame. Their attackers: (role, dx from the ball, dy from the ball); the first
# starts on the ball (his ~1 m gap on the far side from our goal), the rest spread for passes.
RAIDERS = [("CF", 0.02, 0.0), ("RM", 0.04, 0.18), ("LM", 0.04, -0.18), ("CM", 0.14, 0.0), ("CM", 0.12, 0.30)]
# Our defenders: (role, f, dy): f of the way from the ball to our goal's centre, then dy sideways.
# Jitter (<= 0.02) never takes the nearest (f = 0.30 of >= 15 m) past the ball.
GUARDS = [("CB", 0.40, 0.0), ("CB", 0.50, 0.10), ("CB", 0.50, -0.10), ("CM", 0.30, 0.16), ("CM", 0.30, -0.16)]
DEFEND_START_X = (-0.72, -0.36)   # the ball 15-35 m from our goal line (x = -1 + d / 54.4)


def name(n: int, m: int, mode: str) -> str:
    return f"ss_{n}v{m}_{mode}"


def sizes(mode: str) -> tuple[range, range]:
    """(our outfield counts, theirs) the mode supports."""
    return {"attack": (ATTACK_OURS, ATTACK_THEIRS), "midfield": (ATTACK_OURS, ATTACK_THEIRS),
            "defend": (DEFEND_OURS, DEFEND_THEIRS)}.get(mode, (SIZES, SIZES))


def parse(scene: str) -> tuple[int, int, str] | None:
    """'ss_3v4_match' -> (3, 4, 'match'); None for other names."""
    if not scene.startswith("ss_"):
        return None
    try:
        counts, mode = scene[3:].split("_")
        n, m = (int(v) for v in counts.split("v"))
    except ValueError:
        return None
    if mode not in MODES:
        return None
    ours, theirs = sizes(mode)
    return (n, m, mode) if n in ours and m in theirs else None


def _option(builder, key, default):
    try:
        values = builder._config._values  # noqa: SLF001  the builder has no public getter
    except AttributeError:
        return default
    return values[key] if key in values else default


def _rng(builder) -> random.Random:
    seed = _option(builder, "game_engine_random_seed", 0)
    return random.Random(int(seed) * 7919 + int(builder.EpisodeNumber()))


def _add(builder, players, rng, jitter):
    for role, x, y in players:
        builder.AddPlayer(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), ROLE[role])


BALL_X = -0.02  # attack mode's default kick-off spot for the ball, our frame
Y_EDGE, Y_KEEP = 0.42, 0.40  # touchline |y|; attackers shifted by ss_start_y stay inside Y_KEEP


def _squeeze(start: float):
    """Our-frame x -> x for an attack starting at `start`: the ball lands on `start` and the
    distance to their goal line (x = 1) shrinks in proportion, so attackers stay behind the
    ball and defenders between it and the goal. Identity for start = BALL_X."""
    if not -1.0 < start < 1.0:
        raise ValueError(f"ss_start_x must be inside the pitch (-1, 1), got {start}")
    k = (1.0 - start) / (1.0 - BALL_X)
    return lambda x: start + (x - BALL_X) * k


def _draw(value, rng) -> float:
    """A number, [lo, hi] for a uniform draw, or bands [[lo, hi, weight], ...] picked by weight."""
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        if any(len(b) != 3 or float(b[2]) < 0 for b in value) or not sum(float(b[2]) for b in value) > 0:
            raise ValueError(f"start bands must be [[lo, hi, weight >= 0], ...] with a positive total, got {value}")
        lo, hi, _ = rng.choices(value, weights=[float(b[2]) for b in value])[0]
        return rng.uniform(float(lo), float(hi))
    if isinstance(value, (list, tuple)):
        return rng.uniform(float(value[0]), float(value[1]))
    return float(value)


def _build_defend(builder, n: int, m: int, rng, jitter: float) -> None:
    """One of their attacks on our goal. Right-team spots go in that team's own frame, which
    is ours turned half a circle: (x, y) -> (-x, -y)."""
    config = builder.config()
    config.game_duration = ATTACK_STEPS
    config.offsides = bool(_option(builder, "ss_offsides", False))
    config.end_episode_on_score = True
    config.end_episode_on_out_of_play = True
    config.end_episode_on_possession_change = True
    bx = _draw(_option(builder, "ss_start_x", DEFEND_START_X), rng)
    by = _draw(_option(builder, "ss_start_y", 0.0), rng)
    if not -0.95 < bx < 0.0:
        raise ValueError(f"defend mode: ss_start_x must be in our half (-0.95, 0), got {bx}")
    if not -Y_EDGE < by < Y_EDGE:
        raise ValueError(f"ss_start_y must be inside the pitch (|y| < {Y_EDGE}), got {by}")
    keep = lambda y: max(-Y_KEEP, min(Y_KEEP, y))  # noqa: E731
    builder.SetBallPosition(bx, by)
    builder.SetTeam(Team.e_Left)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    for role, f, dy in GUARDS[:n]:
        x = bx + f * (-1.0 - bx) + rng.uniform(-jitter, jitter)
        y = by * (1.0 - f) + dy + rng.uniform(-jitter, jitter)
        builder.AddPlayer(max(-0.98, x), keep(y), ROLE[role])
    builder.SetTeam(Team.e_Right)
    builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
    role, dx, dy = RAIDERS[0]
    builder.AddPlayer(-(bx + dx), -(by + dy), ROLE[role])  # on the ball: no jitter, same gap
    for role, dx, dy in RAIDERS[1:m]:
        x = bx + dx + rng.uniform(-jitter, jitter)
        y = by + dy + rng.uniform(-jitter, jitter)
        builder.AddPlayer(-x, -keep(y), ROLE[role])


def _build(n: int, m: int, mode: str):
    def build_scenario(builder):
        config = builder.config()
        rng = _rng(builder)
        jitter = float(_option(builder, "ss_jitter", 0.02))
        config.right_team_difficulty = float(_option(builder, "ss_difficulty", DEFAULT_DIFFICULTY))
        config.deterministic = False
        if mode == "defend":
            _build_defend(builder, n, m, rng, jitter)
            return
        if mode in ("attack", "midfield"):
            one_attack = mode == "attack"
            config.game_duration = int(_option(builder, "ss_duration",
                                               ATTACK_STEPS if one_attack else MIDFIELD_STEPS))
            config.offsides = bool(_option(builder, "ss_offsides", False))
            config.end_episode_on_score = True
            config.end_episode_on_out_of_play = one_attack
            config.end_episode_on_possession_change = one_attack
            start = _draw(_option(builder, "ss_start_x", BALL_X if one_attack else MIDFIELD_START_X), rng)
            fit = _squeeze(float(start))
            start_y = _option(builder, "ss_start_y", 0.0)
            if isinstance(start_y, (list, tuple)):
                start_y = rng.uniform(float(start_y[0]), float(start_y[1]))
            start_y = float(start_y)
            if not -Y_EDGE < start_y < Y_EDGE:
                raise ValueError(f"ss_start_y must be inside the pitch (|y| < {Y_EDGE}), got {start_y}")
            shift = lambda y: max(-Y_KEEP, min(Y_KEEP, y + start_y))  # noqa: E731
            their_ball = 0.0 if one_attack or m == 0 else float(_option(builder, "ss_their_ball", 0.0))
            if their_ball > 0.0 and rng.random() < their_ball:
                # Their kick-off: the attack layout mirrored. Ball in our frame; each team in its own.
                own = _option(builder, "ss_their_start_x", None)
                if own is not None:
                    start = _draw(own, rng)
                    fit = _squeeze(float(start))
                builder.SetBallPosition(-fit(BALL_X), -start_y)
                builder.SetTeam(Team.e_Left)
                builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
                _add(builder, [(r, -fit(-x), -y) for r, x, y in DEFENDERS[n]], rng, jitter)
                builder.SetTeam(Team.e_Right)
                builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
                role, x, y = ATTACKERS[m][0]
                builder.AddPlayer(start + x - BALL_X, y + start_y, ROLE[role])
                _add(builder, [(r, fit(x), shift(y)) for r, x, y in ATTACKERS[m][1:]], rng, jitter)
                return
            builder.SetBallPosition(fit(BALL_X), start_y)
            builder.SetTeam(Team.e_Left)
            builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
            role, x, y = ATTACKERS[n][0]
            builder.AddPlayer(start + x - BALL_X, y + start_y, ROLE[role])  # on the ball: no jitter, same gap
            rest = [(r, fit(x), shift(y)) for r, x, y in ATTACKERS[n][1:]]
            support = _option(builder, "ss_support", None)
            if support is not None and rest:
                k = rng.randrange(len(rest))
                r, _, y = rest[k]
                y -= start_y  # which side of the ball he's on
                dx, dy = (float(v) for v in support)
                for j, (r2, x2, y2) in enumerate(rest):
                    if j == k:
                        builder.AddPlayer(fit(BALL_X) + dx, shift(dy if y >= 0 else -dy), ROLE[r2])
                    else:
                        _add(builder, [(r2, x2, y2)], rng, jitter)
            else:
                _add(builder, rest, rng, jitter)
            builder.SetTeam(Team.e_Right)  # their frame: x is mirrored
            builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
            _add(builder, [(r, -fit(-x), y) for r, x, y in DEFENDERS[m]], rng, jitter)
            return
        config.game_duration = int(_option(builder, "ss_duration", MATCH_STEPS))
        config.offsides = bool(_option(builder, "ss_offsides", min(n, m) >= 4))
        config.end_episode_on_score = False
        config.end_episode_on_out_of_play = False
        config.end_episode_on_possession_change = False
        ours_first = builder.EpisodeNumber() % 2 == 0
        order = [(Team.e_Left, n), (Team.e_Right, m)]
        if not ours_first:
            order.reverse()
        for k, (team, size) in enumerate(order):
            builder.SetTeam(team)
            builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)
            players = list(MATCH[size])
            if k == 0:  # the team set first kicks off (as 11_vs_11_* scenarios)
                role = players[-1][0]
                _add(builder, players[:-1], rng, jitter)
                builder.AddPlayer(*KICKOFF_SPOT, ROLE[role])
            else:
                _add(builder, players, rng, jitter)

    return build_scenario


def register() -> None:
    for mode in MODES:
        ours, theirs = sizes(mode)
        for n in ours:
            for m in theirs:
                module = types.ModuleType(f"gfootball.scenarios.{name(n, m, mode)}")
                module.build_scenario = _build(n, m, mode)
                sys.modules[module.__name__] = module


register()
