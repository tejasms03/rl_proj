"""Diagnosis (2026-12-08, no pass mark): why does pressing cut our xG for?
Whole matches as manager/press_cover_check.py, arms off and cover (press 3/50/10 + cover 0.3),
seeds 5801-5832. Per step: our outfield players' tired factor (all, and the 3 press chasers'
usual roles: forwards and midfield). Per possession we win in open play: where we won it (m from
our goal), how long we kept it, how far the ball got (m from our goal), xG we made in it.
    PYTHONPATH=<engine>:upstream:. python -m manager.press_diag --jobs 4
"""
import argparse, concurrent.futures, json, multiprocessing
from pathlib import Path
import numpy as np

OUT = Path("runs/press_diag")
MX = 52.5


def _run(job):
    seed, arm = job
    from manager import ai_env
    if not hasattr(ai_env.AIManagerEnv, "_apply_upstream"):
        ai_env.AIManagerEnv._apply_upstream = ai_env.AIManagerEnv._apply
        ai_env.AIManagerEnv._track_upstream = ai_env.AIManagerEnv._track
    rec = {"tired": [], "tired_fwd": [], "poss": []}
    state = {"cur": None, "prev": None}

    def _apply(self, side, style):
        ai_env.AIManagerEnv._apply_upstream(self, side, style)
        if side == "left" and arm == "cover":
            u = self.env._env.unwrapped
            u.set_press("left", 3, 50.0, 10.0)
            u.set_press_cover("left", 0.3)

    def _track(self, raw):
        ai_env.AIManagerEnv._track_upstream(self, raw)
        tf = np.asarray(raw["left_team_tired_factor"], float)
        roles = np.asarray(raw["left_team_roles"])
        rec["tired"].append(float(tf[1:].mean()))
        fwd = [i for i, r in enumerate(roles) if r >= 5]          # CM, LM, RM, AM, CF
        rec["tired_fwd"].append(float(tf[fwd].mean()))
        team, mode = int(raw["ball_owned_team"]), int(raw["game_mode"])
        bx = (float(raw["ball"][0]) + 1.0) * MX
        cur = state["cur"]
        if team == 0 and cur is None and state["prev"] == 1 and mode == 0:
            p = int(raw["ball_owned_player"])
            state["cur"] = {"won_m": (float(raw["left_team"][p][0]) + 1.0) * MX, "steps": 0,
                            "max_m": bx, "xg0": float(self.match_xg[0])}
        elif cur is not None:
            if team == 1 or mode != 0:
                cur["xg"] = float(self.match_xg[0]) - cur.pop("xg0")
                rec["poss"].append(cur)
                state["cur"] = None
            else:
                cur["steps"] += 1
                cur["max_m"] = max(cur["max_m"], bx)
        if team != -1:
            state["prev"] = team

    ai_env.AIManagerEnv._apply = _apply
    ai_env.AIManagerEnv._track = _track
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    t = np.array(rec["tired"]); tf = np.array(rec["tired_fwd"]); n = len(t)
    P = rec["poss"]
    return {"seed": seed, "arm": arm, "xg_for": r["xg"][0], "stalled": r["stalled"],
            "tired": float(t.mean()), "tired_2nd": float(t[n // 2:].mean()),
            "tired_fwd": float(tf.mean()), "tired_fwd_2nd": float(tf[n // 2:].mean()),
            "n_won": len(P), "won_m": float(np.mean([p["won_m"] for p in P])) if P else None,
            "kept_steps": float(np.mean([p["steps"] for p in P])) if P else None,
            "max_m": float(np.mean([p["max_m"] for p in P])) if P else None,
            "xg_per_poss": float(np.mean([p["xg"] for p in P])) if P else None,
            "won_own_third": float(np.mean([p["won_m"] < 35 for p in P])) if P else None,
            "won_their_half": float(np.mean([p["won_m"] > 52.5 for p in P])) if P else None}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--jobs", type=int, default=4); a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, arm) for s in range(5801, 5833) for arm in ("off", "cover")]
    ctx = multiprocessing.get_context("spawn")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(OUT / "matches.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    by = {(r["seed"], r["arm"]): r for r in rows}
    S = sorted({r["seed"] for r in rows})
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = ["# Why pressing cuts our xG: diagnosis (no pass mark)", "",
         f"cover - off, paired by seed, mean ± SE over {len(S)} matches.", "",
         "| measure | off | cover - off |", "|---|---|---|"]
    for k in ("xg_for", "tired", "tired_2nd", "tired_fwd", "tired_fwd_2nd", "n_won", "won_m",
              "won_own_third", "won_their_half", "kept_steps", "max_m", "xg_per_poss"):
        pairs = [(by[(s, "off")][k], by[(s, "cover")][k]) for s in S
                 if by[(s, "off")][k] is not None and by[(s, "cover")][k] is not None]
        x0 = np.array([p[0] for p in pairs]); d = np.array([p[1] - p[0] for p in pairs])
        L.append(f"| {k} | {x0.mean():.3f} | {d.mean():+.3f} ± {se(d):.3f} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
