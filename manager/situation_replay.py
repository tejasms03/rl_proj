"""Situation replay (2026-12-08): test a lever on the same game moment, with and without it.

1. Harvest: play whole matches (every player game AI, both teams 0.95, our side compact) and
   save an engine snapshot (`get_state`) each time a trigger fires.
2. Replay: for every snapshot and every arm, reload it (`set_state`), clear all levers, apply
   the arm's levers, and play on for HORIZON steps with the whole team. Replay is exact: the
   same snapshot with the same arm gives the same play, so arms are paired per situation.
3. Measure each replay; the per-situation difference (arm - base) is averaged per match, and
   mean ± SE is over matches (situations from one match are not independent).

Situations: SITUATIONS below. Each has a trigger (raw obs, previous raw obs -> slot or None),
arms (name -> fn(u, slot)), and a measure (trace, slot -> dict).

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_replay cb_mindset --jobs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import pickle
from pathlib import Path

import numpy as np

MX = 52.5    # raw x unit -> m (half length)
GAP_STEPS = 50
HORIZON = 100   # 10 s


def _env(seed):
    import gfootball.env as fe
    env = fe.create_environment(
        "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
        number_of_right_players_agent_controls=0,
        other_config_options={"game_engine_random_seed": int(seed),
                              "left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    env.reset()
    return env


def _base(u):
    from manager.style_counter import STYLES
    u.set_team_tactics("left", {})
    u.set_team_tactics("left", STYLES["compact"])


def _clear(u):
    u.set_mindset("left", -1, 0.0)
    u.set_runner("left", -1)
    u.set_position_offset("left", -1)


def _obs(u):
    o = u._env._observation
    return {"mode": int(o["game_mode"]), "team": int(o["ball_owned_team"]),
            "player": int(o["ball_owned_player"]), "ball_x": float(o["ball"][0]),
            "left_x": np.asarray(o["left_team"])[:, 0].astype(float).tolist()}


# --- situations -----------------------------------------------------------------------------

CBS = (4, 5)


def cb_trigger(o, prev):
    """A centre-back gets the ball in open play (he did not have it the step before)."""
    if o["mode"] == 0 and o["team"] == 0 and o["player"] in CBS and \
            (prev is None or (prev["team"], prev["player"]) != (0, o["player"])):
        return o["player"]
    return None


def cb_measure(trace, slot):
    """What the centre-back does with it: the first change of owner after he holds it."""
    x0 = trace[0]["left_x"][slot] * MX
    last_x, out = x0, {"released": 0, "given_away": 0, "completed": 0, "gain_m": None,
                       "kept_10s": 0, "ball_dx_m": (trace[-1]["ball_x"] - trace[0]["ball_x"]) * MX,
                       "held_steps": 0}
    for t, o in enumerate(trace):
        if o["mode"] != 0 and t > 0:
            out.update(released=1, given_away=1)      # ball out of play / foul before a new owner
            break
        if o["team"] == 0 and o["player"] == slot:
            last_x = o["left_x"][slot] * MX
            out["held_steps"] = t
            continue
        if o["team"] == 0:
            out.update(released=1, completed=1, gain_m=o["left_x"][o["player"]] * MX - last_x)
            break
        if o["team"] == 1:
            out.update(released=1, given_away=1)
            break
    owners = [o["team"] for o in trace if o["team"] >= 0]
    out["kept_10s"] = int(bool(owners) and owners[-1] == 0)
    return out


def _mind(v):
    def f(u, slot):
        for s in CBS:
            u.set_mindset("left", s, v)
    return f


SITUATIONS = {
    "cb_mindset": {"trigger": cb_trigger, "measure": cb_measure,
                   "arms": {"given": lambda u, s: None, "mind_0.5": _mind(0.5), "mind_1.0": _mind(1.0)},
                   "base": "given", "test": "mind_0.5",
                   "primary": ("given_away", "gain_m")},
}


# --- harvest and replay ---------------------------------------------------------------------

def _harvest_and_replay(job):
    name, seed, max_snaps = job
    sit = SITUATIONS[name]
    env = _env(seed)
    u = env.unwrapped
    _base(u)
    snaps, prev, last_t, t = [], None, -GAP_STEPS, 0
    while True:
        _, _, done, _ = env.step([])
        t += 1
        if done:
            break
        o = _obs(u)
        slot = sit["trigger"](o, prev)
        if slot is not None and t - last_t >= GAP_STEPS and t < 3000 - HORIZON:
            snaps.append((t, slot, u.get_state()))
            last_t = t
            if len(snaps) >= max_snaps:
                break
        prev = o
    rows = []
    for t0, slot, snap in snaps:
        row = {"seed": seed, "step": t0, "slot": slot}
        for arm, fn in sit["arms"].items():
            u.set_state(snap)
            _clear(u)
            _base(u)
            fn(u, slot)
            trace = [_obs(u)]
            for _ in range(HORIZON):
                _, _, done, _ = env.step([])
                trace.append(_obs(u))
                if done:
                    break
            row[arm] = sit["measure"](trace, slot)
        rows.append(row)
    env.close()
    return rows


def _per_match(rows, arm, base, key):
    """Per match: mean over its situations of (arm - base) for key (None values skipped)."""
    by = {}
    for r in rows:
        a, b = r[arm][key], r[base][key]
        if a is not None and b is not None:
            by.setdefault(r["seed"], []).append(a - b)
    return np.array([np.mean(v) for v in by.values()], float), sum(len(v) for v in by.values())


def summarise(name, rows):
    sit = SITUATIONS[name]
    base = sit["base"]
    keys = list(rows[0][base].keys())
    se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
    L = [f"| measure | {base} | " + " | ".join(f"{a} - {base}" for a in sit["arms"] if a != base) + " |",
         "|---|---|" + "---|" * (len(sit["arms"]) - 1)]
    res = {}
    for k in keys:
        vals = [r[base][k] for r in rows if r[base][k] is not None]
        cells = []
        for a in sit["arms"]:
            if a == base:
                continue
            d, n = _per_match(rows, a, base, k)
            res[(a, k)] = (d.mean(), se(d), len(d), n)
            cells.append(f"{d.mean():+.3f} ± {se(d):.3f} ({len(d)} matches, {n} situations)")
        L.append(f"| {k} | {np.mean(vals):.3f} | " + " | ".join(cells) + " |")
    return L, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("situation", choices=list(SITUATIONS))
    p.add_argument("--seeds", default="4801-4840")
    p.add_argument("--max-per-match", type=int, default=12)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    out = Path("runs/situations") / a.situation
    out.mkdir(parents=True, exist_ok=True)
    log = out / "situations.jsonl"
    done = set()
    rows = []
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            rows.append(r)
            done.add(r["seed"])
    jobs = [(a.situation, s, a.max_per_match) for s in range(lo, hi + 1) if s not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as pool:
        for rs in pool.map(_harvest_and_replay, jobs):
            with open(log, "a") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
            rows += rs
            print(f"seed {rs[0]['seed'] if rs else '?'}: {len(rs)} situations", flush=True)
    sit = SITUATIONS[a.situation]
    L, res = summarise(a.situation, rows)
    test, base = sit["test"], sit["base"]
    verdicts = []
    for k in sit["primary"]:
        m, s, nm, ns = res[(test, k)]
        verdicts.append((k, m, s, abs(m) > 2.5 * s))
    ok = any(v[3] for v in verdicts)
    head = [f"# Situation replay: {a.situation}", "",
            "Pass mark: `PREREGISTERED.md` (hash in `frozen.sha256`). Per-situation difference "
            "(arm - base, same snapshot), averaged per match; mean ± SE over matches.", ""]
    head += [f"- {k}, {test} - {base}: {m:+.3f} ± {s:.3f} -> {'moved > 2.5 SE' if v else 'within 2.5 SE'}"
             for k, m, s, v in verdicts]
    head += ["", f"**{'PASS 🟢' if ok else 'FAIL 🔴'}** (pass: either primary measure moves by more than 2.5 SE)", ""]
    text = "\n".join(head + L) + "\n"
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
