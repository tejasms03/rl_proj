"""Pros/cons cards per tactic and the gap list vs the hard AI, from manager.probe_hard recordings.

    PYTHONPATH=. python -m manager.probe_report runs/probe_hard

Every number is a mean over matches with its standard error (matches are the independent unit),
for us (one row per tactic) and for the hard AI in those same matches. Measured the same way for
both teams, each in its own attacking frame (x = metres from its own goal line, 0..109).

Possession spells come from the possession memory (`mem_team`, loose ball < 1 s keeps the owner).
A shot belongs to the spell it happened in. Spell kinds:
  set_piece  the spell started in a restart (game_mode != 0 in its first 10 steps)
  counter    open play, shot within 10 s of winning the ball
  build_up   open play, shot 10 s or more after winning the ball
"""

from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MX, MY = 54.4, 83.6
HALF = 54.4
BACK = (1, 2, 3)
OPEN_M = 5.0       # a team-mate is open with no opponent this close
NEAR_M = 30.0      # ... and within this of the carrier
FAST_S = 10.0
FPS = 10.0


def frame(xy, side):
    """raw [..., 2] -> metres in that side's attacking frame (x from own goal line, y left +)."""
    s = 1.0 if side == 0 else -1.0
    out = np.empty(xy.shape, np.float64)
    out[..., 0] = s * xy[..., 0] * MX + HALF
    out[..., 1] = -s * xy[..., 1] * MY
    return out


def spells(mem):
    """[(team, start, end_exclusive)] of contiguous possession, -1 runs skipped."""
    out, t0, cur = [], 0, mem[0]
    for i in range(1, len(mem) + 1):
        v = mem[i] if i < len(mem) else None
        if v != cur:
            if cur in (0, 1):
                out.append((int(cur), t0, i))
            t0, cur = i, v
    return out


def side_metrics(d, side):
    """One match, one team (0 = us, 1 = hard AI), in that team's frame."""
    other = 1 - side
    us = frame(d["left"] if side == 0 else d["right"], side)
    them = frame(d["right"] if side == 0 else d["left"], side)
    ball = frame(d["ball"][:, :2], side)
    roles = d["roles_left"] if side == 0 else d["roles_right"]
    back = [i for i in range(11) if roles[i] in BACK]
    owned_t, owned_p, mode = d["owned_team"], d["owned_player"], d["game_mode"]
    sp = spells(d["mem_team"])
    m = {}
    # --- results
    sc = d["score"][-1]
    m["goals_for"], m["goals_against"] = float(sc[side]), float(sc[other])
    shots = d["shots"]
    m["shots_for"] = float((shots[:, 1] == side).sum()) if len(shots) else 0.0
    m["possession"] = float((owned_t == side).sum() / max(1, (owned_t >= 0).sum()))
    # --- defending (they have the ball)
    opp_has = np.nonzero(owned_t == other)[0]
    press = [np.min(np.linalg.norm(us[t, 1:] - them[t, owned_p[t]], axis=1)) for t in opp_has
             if owned_p[t] >= 0]
    m["press_dist_m"] = float(np.mean(press)) if press else np.nan
    defending = np.nonzero(d["mem_team"] == other)[0]
    m["line_height_def_m"] = float(us[defending][:, back, 0].mean()) if len(defending) else np.nan
    m["team_length_def_m"] = float(np.mean(us[defending, 1:, 0].max(1) - us[defending, 1:, 0].min(1)))
    m["width_def_m"] = float(np.mean(us[defending, 1:, 1].max(1) - us[defending, 1:, 1].min(1)))
    opp_spells = [s for s in sp if s[0] == other]
    m["their_spell_s"] = float(np.mean([(e - b) / FPS for _, b, e in opp_spells])) if opp_spells else np.nan
    # --- attacking (we have the ball)
    has = np.nonzero(owned_t == side)[0]
    opens = []
    for t in has[::5]:
        c = owned_p[t]
        if c < 0:
            continue
        mates = [j for j in range(1, 11) if j != c and np.linalg.norm(us[t, j] - us[t, c]) < NEAR_M]
        opens.append(sum(np.min(np.linalg.norm(them[t] - us[t, j], axis=1)) > OPEN_M for j in mates))
    m["open_mates"] = float(np.mean(opens)) if opens else np.nan
    attacking = np.nonzero(d["mem_team"] == side)[0]
    m["line_height_att_m"] = float(us[attacking][:, back, 0].mean()) if len(attacking) else np.nan
    m["width_att_m"] = float(np.mean(us[attacking, 1:, 1].max(1) - us[attacking, 1:, 1].min(1)))
    # passes: consecutive owners of the same team, different player
    own = [(t, owned_t[t], owned_p[t]) for t in range(len(owned_t)) if owned_t[t] >= 0]
    plen, fwd = [], []
    for (t1, a1, p1), (t2, a2, p2) in zip(own, own[1:]):
        if a1 == a2 == side and p1 != p2 and t2 - t1 < 40:
            dv = ball[t2] - ball[t1]
            plen.append(float(np.linalg.norm(dv)))
            fwd.append(dv[0] > 2.0)
    m["passes"] = float(len(plen))
    m["pass_len_m"] = float(np.mean(plen)) if plen else np.nan
    m["pass_forward_share"] = float(np.mean(fwd)) if fwd else np.nan
    # --- spells: regains, losses, shots by kind
    my_spells = [s for s in sp if s[0] == side]
    m["regains"] = float(sum(1 for i, s in enumerate(sp) if s[0] == side and i > 0 and sp[i - 1][0] == other))
    m["regain_x_m"] = float(np.mean([ball[b, 0] for i, (k, b, e) in enumerate(sp)
                                     if k == side and i > 0 and sp[i - 1][0] == other] or [np.nan]))
    losses = [ball[e - 1, 0] for i, (k, b, e) in enumerate(sp)
              if k == side and i + 1 < len(sp) and sp[i + 1][0] == other]
    m["losses_own_half"] = float(sum(x < HALF for x in losses))
    kinds = defaultdict(float)
    to_shot = []
    for k, b, e in my_spells:
        st = [s for s in shots if s[1] == side and b <= s[0] < e + 5]
        if not st:
            continue
        setp = bool((mode[max(0, b - 10):b + 10] != 0).any())
        dt = (st[0][0] - b) / FPS
        to_shot.append(dt)
        kinds["set_piece" if setp else ("counter" if dt < FAST_S else "build_up")] += len(st)
    for k in ("set_piece", "counter", "build_up"):
        m[f"shots_{k}"] = kinds[k]
    m["secs_win_to_shot"] = float(np.median(to_shot)) if to_shot else np.nan
    own_shots = [s for s in shots if s[1] == side]
    if own_shots:
        xy = frame(np.array([[s[2], s[3]] for s in own_shots]), 0 if side == 0 else 1)
        m["shot_dist_m"] = float(np.mean(np.hypot(2 * HALF + 0.6 - xy[:, 0], xy[:, 1])))
    else:
        m["shot_dist_m"] = np.nan
    # our outfield players goal-side of where the opponent last had the ball before each shot
    th = [s for s in shots if s[1] == other]
    beh = []
    for s in th:
        t = min(int(s[0]), len(us) - 1)
        x0 = frame(np.array([s[2], s[3]]), side)[0]
        beh.append(float((us[t, 1:, 0] < x0).sum()))
    m["behind_ball_at_their_shot"] = float(np.mean(beh)) if beh else np.nan
    return m


def ms(v):
    v = np.asarray([x for x in v if not np.isnan(x)], float)
    if len(v) == 0:
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)


def main(run):
    run = Path(run)
    rows = defaultdict(lambda: defaultdict(list))  # (tactic, side) -> metric -> [per match]
    summary = [json.loads(line) for line in open(run / "matches.jsonl")]
    xg = {(r["tactic"], r["seed"]): r for r in summary}
    for f in sorted(glob.glob(str(run / "m_*.npz"))):
        stem = Path(f).stem[2:]
        tactic, seed = stem.rsplit("_", 1)
        d = dict(np.load(f))
        for side in (0, 1):
            for k, v in side_metrics(d, side).items():
                rows[tactic, side][k].append(v)
        r = xg.get((tactic, int(seed)))
        if r:
            rows[tactic, 0]["xg_for"].append(r["xg_for"])
            rows[tactic, 1]["xg_for"].append(r["xg_against"])
    tactics = [t for t in ("high_press", "low_block", "possession", "counter", "wing_play", "false_nine")
               if (t, 0) in rows]
    out = {t: {side: {k: ms(v) + (len(v),) for k, v in rows[t, side].items()} for side in (0, 1)}
           for t in tactics}
    (run / "report.json").write_text(json.dumps(
        {t: {("us" if s == 0 else "hard_ai"): v for s, v in sv.items()} for t, sv in out.items()},
        indent=1, default=float))
    keys = list(next(iter(rows.values())).keys())
    lines = ["Per match, mean ± SE over matches. Row pairs: our tactic, then the hard AI in those "
             "matches.\n", "| team | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for t in tactics:
        for side in (0, 1):
            cells = [f"{out[t][side][k][0]:.2f} ± {out[t][side][k][1]:.2f}" for k in keys]
            lines.append(f"| {t if side == 0 else '  hard AI vs ' + t} | {out[t][side][keys[0]][2]} | "
                         + " | ".join(cells) + " |")
    text = "\n".join(lines)
    (run / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/probe_hard")
