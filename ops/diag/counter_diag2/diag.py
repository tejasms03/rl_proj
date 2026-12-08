"""Where does the counter run break? (exploratory, no pass mark). Run from rl_marking with the
slot-fix engine (counter v3 logic, runners = front three):
    PYTHONPATH=ops/local/engine_slotfix:upstream:.:<this dir> python -m diag counter_diag --seeds 10601-10630 --jobs 6
For each 'we win it in our half' moment, both arms, over the first 8 s while we keep it:
is a runner ON (ahead of the carrier by 5+ m, free 5+ m, lane open, onside), how far the pass would
be, the engine's goal-distance rating runner minus carrier, runners vs their defenders goal-side of
the ball, and the first thing the ball does (pass to a runner / pass to someone else / lost / kept)."""
import numpy as np

from manager import situation_counter as sc
from manager import situation_counter3 as c3
from manager import situation_counter4  # noqa: F401  (sets sc.RUNNERS = front three, registers counter_v4)
from manager import situation_replay as sr

MX, MY = sr.MX, 34.0 / 0.42
GX = 52.5


def fr(p):
    d = np.hypot(GX - p[0], p[1])
    return (1 - np.clip(d / 105.0, 0, 1)) ** 1.5


def P(q):
    return np.array([q[0] * MX, q[1] * MY])


def diag(trace, slot):
    out = c3.measure(trace, slot)
    KEYS = ("d_first_pass_runner", "d_first_pass_other", "d_first_lost", "d_first_kept", "d_passes_8s",
            "d_any_pass_runner", "d_on_any", "d_on_s", "d_fr_gap", "d_pass_dist_m", "d_runner_free_m",
            "d_runners_ahead", "d_their_goal_side")
    if out.get("final_third_15s") is None:          # not held 1 s: excluded, as in v4
        return {**out, **{k: None for k in KEYS}}
    R = sc.RUNNERS
    on_any = on_frames = 0
    gaps, dists, frees = [], [], []
    first, carrier0 = "kept it (8 s)", trace[0]["player"]
    passes = []
    for k, o in enumerate(trace[:81]):
        if k > 0 and o["mode"] != 0:
            first = first if passes else "restart"; break
        if o["team"] == 1:
            if not passes:
                first = "lost it"
            break
        if o["team"] == 0 and k > 0 and o["player"] != trace[k - 1]["player"] and trace[k - 1]["team"] in (0, -1):
            passes.append(o["player"])
            if len(passes) == 1:
                first = "pass to a runner" if o["player"] in R else "pass to someone else"
        if o["team"] != 0 or o["player"] in R:
            continue
        c = P(o["left"][o["player"]])
        opp = [P(q) for q in o["right"]]
        last_def = sorted(q[0] for q in opp)[-2]           # offside line: their second-last player
        for s in R:
            r = P(o["left"][s])
            free = min(np.linalg.norm(r - q) for q in opp[1:])
            lane = c3._gap(c, r, opp)
            on = r[0] - c[0] > 5 and free > 5 and lane > 2.5 and r[0] <= max(last_def, 0.0)
            if r[0] - c[0] > 5:
                gaps.append(fr(r) - fr(c)); dists.append(np.linalg.norm(r - c)); frees.append(free)
            if on:
                on_frames += 1; on_any = 1
                break
    o = trace[min(10, len(trace) - 1)]                     # numbers 1 s in
    bx = o["ball"][0] * MX
    ours_ahead = sum(P(o["left"][s])[0] > bx for s in R)
    their_back = sum(P(q)[0] > bx for q in o["right"][1:])
    out.update({"d_first_pass_runner": int(first == "pass to a runner"),
                "d_first_pass_other": int(first == "pass to someone else"),
                "d_first_lost": int(first == "lost it"), "d_first_kept": int(first.startswith("kept")),
                "d_passes_8s": len(passes), "d_any_pass_runner": int(any(p in R for p in passes)),
                "d_on_any": int(on_any), "d_on_s": float(on_frames) / 10,
                "d_fr_gap": float(np.mean(gaps)) if gaps else None,
                "d_pass_dist_m": float(np.mean(dists)) if dists else None,
                "d_runner_free_m": float(np.mean(frees)) if frees else None,
                "d_runners_ahead": int(ours_ahead), "d_their_goal_side": int(their_back)})
    return out


sr.SITUATIONS["counter_diag"] = {**sr.SITUATIONS["counter_v4"], "measure": diag}

if __name__ == "__main__":
    sr.main()
