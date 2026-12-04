"""Do the game AI's team tactics, set from Python, change how it plays? (2026-12-03)

    PYTHONPATH=upstream:. nice -n 19 python -m manager.engine_styles --seeds $(seq 1 8) --jobs 6 \\
        --out runs/engine_styles

Game AI vs game AI, both at difficulty 0.95 (equal player stats), `11_vs_11_stochastic` layout.
Our side (left) gets one tactic setting per match (`left_team_tactics`, engine patch 2026-12-03);
the right side is the untouched game AI. Each match is recorded in manager.probe_hard's format and
measured with manager.probe_report.side_metrics (left team's shape and results).

Pass (set before running): deep vs high differ in defending line height, narrow vs wide in
width, press_low vs press_high in distance to the opposing carrier, each by > 2 SE over matches.
The goal difference vs the untouched AI says how much each setting costs or gains in strength.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import multiprocessing
from pathlib import Path

import numpy as np

STYLES = {
    "default": {},
    "deep": {"position_defense_ownhalf_factor": 0.15, "position_offense_ownhalf_factor": 0.25},
    "high": {"position_defense_ownhalf_factor": 0.85, "position_offense_ownhalf_factor": 0.85},
    "narrow": {"position_defense_width_factor": 0.45, "position_offense_width_factor": 0.5},
    "wide": {"position_defense_width_factor": 1.0, "position_offense_width_factor": 1.0},
    "press_low": {"press_scale": 0.6},
    "press_high": {"press_scale": 1.6},
}
CHECKS = [("deep", "high", "line_height_def_m"), ("narrow", "wide", "width_def_m"),
          ("narrow", "wide", "width_att_m"), ("press_low", "press_high", "press_dist_m")]


def play(style: str, seed: int, out: str, extra: dict | None = None) -> dict:
    if extra:
        STYLES.update(extra)
    from grf_tools.matchstats import _is_shot
    from outfield.env import OutfieldEnv

    cfg = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    if STYLES[style]:
        cfg["left_team_tactics"] = STYLES[style]
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11), config=cfg)
    obs = env.reset(seed=seed)
    rec = {k: [] for k in ("ball", "owned_team", "owned_player", "mem_team", "left", "right",
                           "left_dir", "right_dir", "game_mode", "score")}
    shots, owner, shot_open, last_ball, roles = [], None, False, [None, None], None
    while True:
        a = {h: np.zeros(11, int) for h in obs["masks"]}
        a["power"] = np.zeros(11)
        obs, _, term, trunc, _ = env.step(a)
        raw = env.raw_list[0]
        if roles is None:
            roles = (np.asarray(raw["left_team_roles"]), np.asarray(raw["right_team_roles"]))
        t = int(raw["ball_owned_team"])
        if t == -1:
            if owner is not None and not shot_open and _is_shot(raw, owner) and last_ball[owner] is not None:
                shots.append([len(rec["ball"]), owner, *last_ball[owner]])
                shot_open = True
        else:
            shot_open, owner = False, t
            last_ball[t] = (float(raw["ball"][0]), float(raw["ball"][1]))
        rec["ball"].append(np.asarray(raw["ball"], np.float32))
        rec["owned_team"].append(t)
        rec["owned_player"].append(int(raw["ball_owned_player"]))
        rec["mem_team"].append(int(env.possession.team) if env.possession.team is not None else -1)
        rec["left"].append(np.asarray(raw["left_team"], np.float32)[:, :2])
        rec["right"].append(np.asarray(raw["right_team"], np.float32)[:, :2])
        rec["left_dir"].append(np.asarray(raw["left_team_direction"], np.float32)[:, :2])
        rec["right_dir"].append(np.asarray(raw["right_team_direction"], np.float32)[:, :2])
        rec["game_mode"].append(int(raw["game_mode"]))
        rec["score"].append([int(x) for x in raw["score"]])
        if term or trunc:
            break
    env.close()
    arr = {k: np.asarray(v) for k, v in rec.items()}
    arr["shots"] = np.asarray(shots, np.float32).reshape(-1, 4)
    arr["roles_left"], arr["roles_right"] = roles
    np.savez_compressed(Path(out) / f"m_{style}_{seed}.npz", **arr)
    s = arr["score"][-1]
    return {"style": style, "seed": seed, "goals_for": int(s[0]), "goals_against": int(s[1])}


def _run(job):
    return play(*job)


def summarize(out: Path) -> str:
    from manager.probe_report import side_metrics
    vals = {}
    for f in sorted(glob.glob(str(out / "m_*.npz"))):
        style = Path(f).stem[2:].rsplit("_", 1)[0]
        m = side_metrics(dict(np.load(f)), 0)
        m["gd"] = m["goals_for"] - m["goals_against"]
        for k, v in m.items():
            vals.setdefault((style, k), []).append(v)

    def ms(v):
        v = np.array([x for x in v if not np.isnan(x)], float)
        return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)

    keys = ("gd", "line_height_def_m", "line_height_att_m", "team_length_def_m", "width_def_m",
            "width_att_m", "press_dist_m", "regain_x_m", "possession")
    lines = ["| style | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for s in sorted({k[0] for k in vals}, key=lambda x: (x not in STYLES, x)):
        if (s, "gd") not in vals:
            continue
        lines.append(f"| {s} | {ms(vals[s, 'gd'])[2]} | " + " | ".join(
            "%.2f ± %.2f" % ms(vals[s, k])[:2] for k in keys) + " |")
    lines.append("")
    ok_all = True
    for a, b, k in CHECKS:
        if (a, k) not in vals or (b, k) not in vals:
            continue
        ma, sa, _ = ms(vals[a, k])
        mb, sb, _ = ms(vals[b, k])
        d, se = mb - ma, float(np.hypot(sa, sb))
        ok = abs(d) > 2 * se
        ok_all &= ok
        lines.append(f"- {b} − {a}, {k}: {d:+.2f} ± {se:.2f} → {'🟢' if ok else '🔴'}")
    lines.append(f"\nPass (all checks > 2 SE): **{'PASS' if ok_all else 'FAIL'}**")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--styles", nargs="+", default=list(STYLES))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", default="runs/engine_styles")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--extra", default=None, help="JSON file {name: tactics} added to STYLES")
    a = p.parse_args()
    if a.extra:
        STYLES.update(json.loads(Path(a.extra).read_text()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        done = {(r["style"], r["seed"]) for r in map(json.loads, open(out / "matches.jsonl"))} \
            if (out / "matches.jsonl").exists() else set()
        extra = json.loads(Path(a.extra).read_text()) if a.extra else None
        jobs = [(s, k, str(out), extra) for k in a.seeds for s in a.styles if (s, k) not in done]
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
            for r in pool.map(_run, jobs):
                print(json.dumps(r), flush=True)
                with open(out / "matches.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
    text = summarize(out)
    (out / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
