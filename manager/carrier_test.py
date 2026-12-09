"""Piece C (brief §2.4): Aggressive_MF as low block's counter carrier, on replayed deep regains.

    PYTHONPATH=upstream:. python -m manager.carrier_test --seeds $(seq 14100 14109) --jobs 6 \\
        --out runs/carrier_screen

1. Harvest: whole 11 v 11 matches, the game's hard AI on both sides, our side low block (levers as
   `manager/low_block_test.py`), theirs on one habit per seed in rotation (HABITS, paired by seed).
   Each time we win the ball in open play in our half (`DeepRegain`), save a snapshot
   (`OutfieldEnv.get_state`), at most one per GAP_STEPS.
2. Replay every snapshot twice: arm "ai" (the AI keeps the carrier) and arm "amf" (the carrier is
   handed to `checkpoints/Aggressive_MF`, greedy, until the window ends: 5 s, he loses it, another of
   ours has it, he lets it go, or play stops; then the AI). Levers are re-applied after each reload.
   Replay is exact, so the arms are paired per situation.
3. Measure the 10 s after the regain: final third reached (one of ours on the ball at raw x > 1/3),
   ball lost (theirs on it), our xG (project table, shots as in engine_styles.play). The
   per-situation difference (amf - ai) is averaged per match; mean ± SE over matches.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np

HABITS = ("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball")  # crosser: no signature yet
CHECKPOINT = "checkpoints/Aggressive_MF/actor.pt"
GAP_STEPS = 50
HORIZON = 100          # 10 s
WINDOW_STEPS = 50      # 5 s
RELEASE_M = 5.0        # the ball loose this far from him: he let it go (pass, shot, heavy touch)
THIRD_X = 1.0 / 3.0
MX, MY = 54.4, 83.6
WINDOW_ENDS = ("open", "lost", "teammate", "released", "play_stopped", "time")
MEASURES = ("final_third", "lost", "xg", "window_s", "carry_m")


def habit_of(seed: int) -> str:
    return HABITS[seed % len(HABITS)]


# --- the policy ---------------------------------------------------------------------------------

class CheckpointPolicy:
    """A MAPPO actor (mappo.runner.load_actor) as a MomentPolicy: greedy, overrules every step."""

    def __init__(self, path: str = CHECKPOINT, name: str = "aggressive_mf"):
        import torch
        from mappo.runner import load_actor
        torch.set_num_threads(1)
        self.name, self.torch = name, torch
        assert torch.load(path, map_location="cpu", weights_only=False)["model"].get("stack_frames", 1) == 1, \
            "frame-stacked actors need the last k observations: not supported here"
        self.actor = load_actor(path).eval()

    def act(self, obs, slots, shadow):
        from mappo.distributions import ActionDist
        from outfield.env import HEADS
        torch, idx = self.torch, np.asarray(slots, int)
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(obs["actor"][idx], np.float32))
            m = {h: torch.from_numpy(np.ascontiguousarray(obs["masks"][h][idx])) for h in HEADS}
            logits, a, b = self.actor(x)
            mode = ActionDist(logits, m, a, b).mode()
        out = {h: mode[h].numpy().astype(int) for h in HEADS}
        out["power"] = mode["power"].numpy().astype(float)
        return out


# --- trigger and window -------------------------------------------------------------------------

class DeepRegain:
    """We win the ball in open play in our half: the last team on the ball was theirs, now one of
    our outfield players has it with the ball at raw x < 0. Slot: the carrier."""

    def __init__(self):
        self.last_team = -1

    def start(self, raw):
        team, mode = int(raw["ball_owned_team"]), int(raw["game_mode"])
        player, x = int(raw["ball_owned_player"]), float(raw["ball"][0])
        won = mode == 0 and team == 0 and self.last_team == 1 and player > 0 and x < 0
        if team != -1:
            self.last_team = team
        return player if won else None


def window_end(raw, carrier: int, steps: int) -> int:
    """0 = the window stays open, else an index into WINDOW_ENDS."""
    team, player, mode = int(raw["ball_owned_team"]), int(raw["ball_owned_player"]), int(raw["game_mode"])
    if mode != 0:
        return WINDOW_ENDS.index("play_stopped")
    if team == 1:
        return WINDOW_ENDS.index("lost")
    if team == 0 and player != carrier:
        return WINDOW_ENDS.index("teammate")
    if team == -1:
        d = (np.asarray(raw["ball"][:2]) - np.asarray(raw["left_team"][carrier][:2])) * (MX, MY)
        if np.hypot(*d) > RELEASE_M:
            return WINDOW_ENDS.index("released")
    if steps >= WINDOW_STEPS:
        return WINDOW_ENDS.index("time")
    return 0


# --- one match: harvest, then replay both arms -----------------------------------------------------

def _make_env(seed: int, habit: str):
    from manager.policy_runner import match_config, setup_ours, setup_theirs
    from outfield.env import OutfieldEnv
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11),
                      ai_on_ball=False, config=match_config("lowblock", shadow=False))
    env.reset(seed=seed)

    def levers():
        u = env._env.unwrapped
        setup_ours(u, "lowblock")
        setup_theirs(u, habit)
    levers()
    return env, levers


def _idle():
    from outfield.env import HEADS
    a = {h: np.zeros(11, int) for h in HEADS}
    a["power"] = np.zeros(11)
    return a


def harvest(env, max_snaps: int) -> list:
    trig, snaps, last_t, t = DeepRegain(), [], -GAP_STEPS, 0
    idle = _idle()
    while True:
        _, _, term, trunc, _ = env.step(idle)
        t += 1
        if term or trunc:
            break
        carrier = trig.start(env.raw_list[0])
        if carrier is not None and t - last_t >= GAP_STEPS and t < 3000 - HORIZON:
            snaps.append((t, carrier, env.get_state()))
            last_t = t
            if len(snaps) >= max_snaps:
                break
    return snaps


def replay(env, levers, snap, carrier: int, policy) -> dict:
    """10 s from the snapshot; `policy` None = the AI keeps the carrier."""
    from grf_tools.matchstats import _is_shot
    from manager.oracle_env import XG_TABLE
    from manager.policy_contract import check_actions, to_env_actions
    from value.xg import Table

    obs = env.set_state(snap)
    levers()
    idle = _idle()
    held, end, window = policy is not None, 0, 0
    if held:
        obs["masks"] = env.set_policy_slots((carrier,))
    x0 = float(env.raw_list[0]["left_team"][carrier][0])
    reached = lost = 0
    xg, owner, shot_open, last_ball = 0.0, 0, False, None
    table = Table.load(XG_TABLE)
    carry = 0.0
    for k in range(HORIZON):
        if held:
            out = policy.act(obs, (carrier,), None)
            check_actions(out, (carrier,), env.masks)
            a = to_env_actions(out, (carrier,))
        else:
            a = idle
        obs, _, term, trunc, _ = env.step(a)
        raw = env.raw_list[0]
        team, x = int(raw["ball_owned_team"]), float(raw["ball"][0])
        reached |= team == 0 and x > THIRD_X
        lost |= team == 1
        if team == -1:
            if owner == 0 and not shot_open and _is_shot(raw, 0) and last_ball is not None:
                xg += float(table(last_ball[0] * MX, last_ball[1] * MY))
                shot_open = True
        else:
            shot_open, owner = False, team
            if team == 0:
                last_ball = (x, float(raw["ball"][1]))
        if held or window == 0:
            why = window_end(raw, carrier, k + 1)
            if why and window == 0:
                window, end = k + 1, why
                carry = (float(raw["left_team"][carrier][0]) - x0) * MX
            if why and held:
                held = False
                obs["masks"] = env.set_policy_slots(())
        if term or trunc:
            break
    if window == 0:
        window, end = HORIZON, WINDOW_ENDS.index("time")
        carry = (float(env.raw_list[0]["left_team"][carrier][0]) - x0) * MX
    if held:
        env.set_policy_slots(())
    return {"final_third": int(reached), "lost": int(lost), "xg": xg, "window_s": window / 10.0,
            "carry_m": carry, "end": WINDOW_ENDS[end]}


def run_match(job) -> list:
    seed, max_snaps = job
    habit = habit_of(seed)
    env, levers = _make_env(seed, habit)
    policy = CheckpointPolicy()
    rows = []
    try:
        for t0, carrier, snap in harvest(env, max_snaps):
            row = {"seed": seed, "habit": habit, "step": t0, "carrier": carrier,
                   "ball_x_m": float(snap["wrapper"]["raw_list"][0]["ball"][0]) * MX}
            row["ai"] = replay(env, levers, snap, carrier, None)
            row["amf"] = replay(env, levers, snap, carrier, policy)
            rows.append(row)
    finally:
        env.close()
    return rows


# --- summary --------------------------------------------------------------------------------------

def per_match(rows, key):
    by = {}
    for r in rows:
        by.setdefault(r["seed"], []).append(r["amf"][key] - r["ai"][key])
    return np.array([np.mean(v) for v in by.values()])


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")), len(v)


def summarise(rows, title: str) -> str:
    want = {"final_third": "↑", "lost": "↓", "xg": "↑", "window_s": "", "carry_m": "↑"}
    seeds = sorted({r["seed"] for r in rows})
    L = [f"# {title}", "",
         f"{len(rows)} deep regains from {len(seeds)} matches (seeds {seeds[0]}-{seeds[-1]}); habits rotated "
         f"by seed ({', '.join(HABITS)}). Per regain amf - ai, averaged per match; mean ± SE over matches.", "",
         "| measure (want) | ai | amf | amf - ai |", "|---|---|---|---|"]
    for k in MEASURES:
        a = np.mean([r["ai"][k] for r in rows])
        b = np.mean([r["amf"][k] for r in rows])
        m, se, n = ms(per_match(rows, k))
        flag = " 🟢" if want[k] == "↑" and m > 2 * se else " 🔴" if want[k] == "↓" and m > 2 * se else \
            " 🔴" if want[k] == "↑" and m < -2 * se else " 🟢" if want[k] == "↓" and m < -2 * se else ""
        L.append(f"| {k} ({want[k] or 'info'}) | {a:.3f} | {b:.3f} | {m:+.3f} ± {se:.3f} ({n}){flag} |")
    L += ["", "How the window ended (share of regains):", "", "| end | ai | amf |", "|---|---|---|"]
    for e in WINDOW_ENDS[1:]:
        L.append(f"| {e} | {np.mean([r['ai']['end'] == e for r in rows]):.2f} | "
                 f"{np.mean([r['amf']['end'] == e for r in rows]):.2f} |")
    L += ["", "By habit (amf - ai, per regain, no SE):", "", "| habit | regains | final third | lost | xG |",
          "|---|---|---|---|---|"]
    for h in HABITS:
        hr = [r for r in rows if r["habit"] == h]
        if hr:
            d = {k: np.mean([r["amf"][k] - r["ai"][k] for r in hr]) for k in ("final_third", "lost", "xg")}
            L.append(f"| {h} | {len(hr)} | {d['final_third']:+.3f} | {d['lost']:+.3f} | {d['xg']:+.4f} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--max-snaps", type=int, default=12)
    p.add_argument("--out", default="runs/carrier_screen")
    p.add_argument("--title", default="Aggressive_MF as low block's counter carrier: screen")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["seed"] for l in rows_path.open()}
    jobs = [(s, a.max_snaps) for s in a.seeds if s not in done]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=ctx) as ex, rows_path.open("a") as f:
        for rows in ex.map(run_match, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if rows:
                print(f"seed {rows[0]['seed']} ({rows[0]['habit']}): {len(rows)} regains", flush=True)
    rows = [json.loads(l) for l in rows_path.open() if json.loads(l)["seed"] in set(a.seeds)]
    text = summarise(rows, a.title)
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
