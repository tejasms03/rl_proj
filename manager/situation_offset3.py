"""Position-offset test v3 (2026-12-08). Pass mark: runs/situations/offset_v3/PREREGISTERED.md.

    PYTHONPATH=ops/local/engine_offset3:upstream:. python -m manager.situation_offset3 offset_v3 --seeds 7721-7760 --jobs 8

As manager/situation_offset.py (v1/v2, frozen), on the offset-v3 engine (translation as v2; the
attack/defend offset switched on actual possession) and on the RIGHT players: slot labels in
left_team_roles are scrambled (manager/slots.py on attack-run); v1/v2 moved centre-backs (slots 3
and 2). Here: full-back FB = slot 1 (side a), striker = slot 9.
Trigger: settled possession in their half (we have owned it 20 steps / 2 s, ball x > 0, open play).
Arms (attack offsets; defend (0, 0)): none; home (FB 1, (0, 0)); attacking (FB 1, (15, 0));
inverted (FB 1, (5, -10)); deep striker (striker 9, (-15, 0)).
Measure: mean position over 3-10 s after the trigger while we keep the ball (stop when they own it
or at a restart). Forward = toward their goal. The full-back's outward = toward his own (side a)
touchline; the side is taken in each trace from the wingers: side a = winger 8, side b = winger 10.
Move = arm - none on the same snapshot; the profile table is appended to summary.md.
"""
import json
from pathlib import Path

import numpy as np

from manager import situation_offset as v1   # trigger and _obs only
from manager import situation_replay as sr

MY = 34.0 / 0.42
FB, ST = 1, 9                  # manager/slots.py: FULLBACK_A, STRIKER
WING_A, WING_B = 8, 10         # manager/slots.py: WINGER_A, WINGER_B
PROFILES = {
    "home": (FB, (0.0, 0.0)),
    "attacking": (FB, (15.0, 0.0)),
    "inverted": (FB, (5.0, -10.0)),
    "deep_striker": (ST, (-15.0, 0.0)),
}
START, END = 30, 100

sr._obs = v1._obs


def _clear(u):
    v1._clear(u)
    u.set_position_offset("left", -1)


sr._clear = _clear
trigger = v1.trigger


def measure(trace, slot):
    xs = {FB: [], ST: []}
    ys = {FB: [], WING_A: [], WING_B: []}
    for k, o in enumerate(trace):
        if k > 0 and (o["mode"] != 0 or o["team"] == 1):
            break
        if START <= k <= END:
            for s in (FB, ST):
                xs[s].append(o["left"][s][0] * sr.MX)
            for s in (FB, WING_A, WING_B):
                ys[s].append(o["left"][s][1] * MY)
    n = len(xs[FB])
    if n == 0:
        return {"fb_x_m": None, "fb_out_m": None, "st_x_m": None, "side_a": None, "steps": 0}
    side_a = 1.0 if np.mean(ys[WING_A]) >= np.mean(ys[WING_B]) else -1.0
    return {"fb_x_m": float(np.mean(xs[FB])), "fb_out_m": float(np.mean(ys[FB]) * side_a),
            "st_x_m": float(np.mean(xs[ST])), "side_a": side_a, "steps": n}


def _arm(profile):
    slot, (dx, dy) = PROFILES[profile]

    def f(u, s):
        u.set_position_offset("left", slot, attack=(dx, dy), defend=(0.0, 0.0))
    return f


sr.SITUATIONS["offset_v3"] = {"trigger": trigger, "measure": measure,
                              "arms": {"none": lambda u, s: None, **{p: _arm(p) for p in PROFILES}},
                              "base": "none", "test": "attacking", "primary": ("fb_x_m",)}


def _move(row, profile):
    a, b = row.get(profile), row.get("none")
    if not a or not b or a["steps"] == 0 or b["steps"] == 0:
        return None
    if PROFILES[profile][0] == FB:
        return a["fb_x_m"] - b["fb_x_m"], a["fb_out_m"] - b["fb_out_m"]
    return a["st_x_m"] - b["st_x_m"], 0.0


def profile_table(rows):
    L = ["", "## Profiles (pass mark: PREREGISTERED.md)", "",
         "Move = profile − none on the same snapshot (metres, forward / outward for that player). "
         "Toward = move along the ordered direction. Per match first, then mean ± SE over matches.", "",
         "| profile | player | ordered (dx, dy) | forward move | outward move | toward | mean move to spot | per-moment distance | matches (moments) | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for p, (slot, (dx, dy)) in PROFILES.items():
        per = {}
        for r in rows:
            mv = _move(r, p)
            if mv is None:
                continue
            fx, fy = mv
            norm = float(np.hypot(dx, dy))
            tow = (fx * dx + fy * dy) / norm if norm > 0 else float(np.hypot(fx, fy))
            per.setdefault(r["seed"], []).append((fx, fy, tow, float(np.hypot(fx - dx, fy - dy))))
        if not per:
            L.append(f"| {p} | {slot} | ({dx:g}, {dy:g}) | – | – | – | – | – | 0 | no data |")
            continue
        m = np.array([np.mean(v, axis=0) for v in per.values()])
        mean = m.mean(0)
        se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.full(4, np.nan)
        n_mom = sum(len(v) for v in per.values())
        to_spot = float(np.hypot(mean[0] - dx, mean[1] - dy))
        if dx == 0 and dy == 0:
            ok = all(abs(mean[i]) <= 2 * se[i] or (mean[i] == 0 and se[i] == 0) for i in (0, 1))
            verdict = "control OK 🟢" if ok else "control MOVED 🔴 (measure broken)"
        else:
            ok = mean[2] > 2.5 * se[2] and to_spot <= 3.0
            verdict = "PASS 🟢" if ok else ("FAIL 🔴 (" + ("no move > 2.5 SE" if mean[2] <= 2.5 * se[2] else f"{to_spot:.1f} m from spot") + ")")
        out[p] = (mean, se, len(m), to_spot, ok)
        L.append(f"| {p} | {slot} | ({dx:g}, {dy:g}) | {mean[0]:+.2f} ± {se[0]:.2f} | {mean[1]:+.2f} ± {se[1]:.2f} | "
                 f"{mean[2]:+.2f} ± {se[2]:.2f} | {to_spot:.2f} | {mean[3]:.2f} ± {se[3]:.2f} | {len(m)} ({n_mom}) | {verdict} |")
    return L, out


if __name__ == "__main__":
    sr.main()
    log = Path("runs/situations/offset_v3/situations.jsonl")
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    L, _ = profile_table(rows)
    summ = Path("runs/situations/offset_v3/summary.md")
    summ.write_text(summ.read_text() + "\n".join(L) + "\n")
    print("\n".join(L))
