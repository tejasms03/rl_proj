"""Whole 11 v 11 matches with a moment policy (docs/policies/CONTRACT.md, brief piece A).

    from manager.policy_runner import run_match, CounterPress
    from manager.policy_contract import DeferAI
    run_match(DeferAI(), CounterPress(), 14001, "gegen", "dribbler", "runs/hunters/npz")

The game's hard AI plays both teams. Every step the trigger is asked whether a window opens; while
one is open its slots are handed to the policy (`OutfieldEnv.set_policy_slots`), the policy's output
is checked (`check_actions`) and played, and the trigger says when the window ends; then the slots
go back to the AI. The saved trace (`m_<name>_<seed>.npz`) has exactly the keys and format of
`manager.engine_styles.play`, so `manager.high_line_check.press_measures` and
`manager.probe_report.side_metrics` work unchanged, plus `policy_slots` bool[T, 11] (who the
policy played at each step) and `windows` int[W, 6] (WINDOW_COLUMNS).

Team setups copy the frozen tests exactly (`manager/gegenpress_test.py`, `manager/low_block_test.py`
`_run`): ours "default", "gegen" or "lowblock"; theirs "none" or an on-ball habit name
(set_on_ball_style on all ten outfield players).

    PYTHONPATH=upstream:. python -m manager.policy_runner --check   # inert vs engine_styles.play
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

UP = {"position_defense_ownhalf_factor": 0.30, "position_offense_ownhalf_factor": 0.35}
DEEP = {"position_defense_ownhalf_factor": 0.95, "position_defense_depth_factor": 0.45}
TACTICS = {"default": {}, "gegen": UP, "lowblock": DEEP, "gegen2": UP}
WINDOW_COLUMNS = ("start", "end", "slot_a", "slot_b", "slot_c", "reason", "won_by")
END_REASONS = ("open", "won_back", "play_stopped", "time", "match_end", "foul")
FOUL_MODES = (3, 6)   # the engine's e_GameMode: free kick, penalty
MX = 54.4    # raw x unit -> m (manager/probe_report.py `frame`)


def setup_ours(u, ours: str) -> None:
    """Engine levers for our side, as the frozen tests set them after reset."""
    if ours in ("gegen", "gegen2"):
        u.set_high_line("left", 65.0, 0.25, 22.0)
        u.set_press("left", 3, 50.0, 10.0)
        u.set_press_cover("left", 0.3)
        u.set_press_slide("left", False)
        if ours == "gegen2":   # V2 = manager/style_registry.py "gegen2" (second balls), 2026-12-09
            u.set_position_offset("left", 6, defend=(-10.0, 0.0))
            for s in (5, 7):
                u.set_position_offset("left", s, defend=(-5.0, 0.0))
    elif ours == "lowblock":
        u.set_marking("left", 2, 9)
        for s in (8, 9, 10):
            u.set_counter("left", s, 4.0)
            u.set_position_offset("left", s, defend=(15.0, 0.0))
    else:
        assert ours == "default", ours


def setup_theirs(u, theirs: str) -> None:
    if theirs != "none":
        for p in range(1, 11):
            u.set_on_ball_style("right", p, theirs)


def match_config(ours: str, shadow: bool = True) -> dict:
    cfg = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    if TACTICS[ours]:
        cfg["left_team_tactics"] = TACTICS[ours]
    if shadow:
        cfg["shadow_commands"] = 1
    return cfg


# --- triggers -----------------------------------------------------------------------------------

class Never:
    """No window ever opens (inert check)."""
    name = "never"

    def start(self, obs, raw):
        return None

    def end(self, obs, raw, steps):
        return 0


class Periodic:
    """Hands `n_slots` random outfield slots to the policy for `every` steps, then gives them back
    for `every` steps, all match (the handover stress check)."""
    name = "periodic"

    def __init__(self, every: int = 20, n_slots: int = 3, seed: int = 0):
        self.every, self.n_slots = every, n_slots
        self.rng = np.random.default_rng(seed)
        self.t = 0

    def start(self, obs, raw):
        self.t += 1
        if self.t >= self.every:
            self.t = 0
            return tuple(sorted(int(i) for i in self.rng.choice(np.arange(1, 11), self.n_slots, replace=False)))
        return None

    def end(self, obs, raw, steps):
        return END_REASONS.index("time") if steps >= self.every else 0


class CounterPress:
    """Brief §2.3: in open play the opponent wins the ball from us (the last team on the ball goes
    ours -> theirs). Slots: our 3 outfield players nearest their carrier then, fixed for the
    window. Ends when one of ours has the ball (won_back), play stops, or after 10 s."""
    name = "counterpress"

    def __init__(self, n_slots: int = 3, window_steps: int = 100):
        self.n_slots, self.window_steps = n_slots, window_steps
        self.last_team = -1

    def start(self, obs, raw):
        team, mode = int(raw["ball_owned_team"]), int(raw["game_mode"])
        lost = mode == 0 and team == 1 and self.last_team == 0
        if team != -1:
            self.last_team = team
        if not lost:
            return None
        carrier = np.asarray(raw["right_team"][int(raw["ball_owned_player"])][:2])
        ours = np.asarray(raw["left_team"])[1:, :2]
        d = np.hypot(*((ours - carrier) * (MX, 83.6)).T)
        return tuple(sorted(int(i) + 1 for i in np.argsort(d)[:self.n_slots]))

    def end(self, obs, raw, steps):
        """0 = still open, else an index into END_REASONS."""
        team, mode = int(raw["ball_owned_team"]), int(raw["game_mode"])
        if team != -1:
            self.last_team = team
        if mode in FOUL_MODES:
            # A free kick or penalty during the window: a failed window (Tejas, 2026-12-08), never
            # a regain. window_measures splits out ours (they take it) as foul_ours.
            return END_REASONS.index("foul")
        if team == 0:
            return END_REASONS.index("won_back")
        if mode != 0:
            return END_REASONS.index("play_stopped")
        if steps >= self.window_steps:
            return END_REASONS.index("time")
        return 0


# --- the match ------------------------------------------------------------------------------------

def run_match(policy, trigger, seed: int, ours_setup: str = "default", theirs_setup: str = "none",
              out_dir: str | Path = "runs/policy_runner/npz", name: str | None = None,
              shadow: bool = True) -> dict:
    from grf_tools.matchstats import _is_shot
    from manager.policy_contract import check_actions, to_env_actions
    from outfield.env import OutfieldEnv

    name = name or f"{policy.name}-{trigger.name}-{ours_setup}-{theirs_setup}"
    env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11),
                      ai_on_ball=False, config=match_config(ours_setup, shadow))
    obs = env.reset(seed=seed)
    u = env._env.unwrapped
    setup_ours(u, ours_setup)
    setup_theirs(u, theirs_setup)
    rec = {k: [] for k in ("ball", "owned_team", "owned_player", "mem_team", "left", "right",
                           "left_dir", "right_dir", "game_mode", "score")}
    shots, owner, shot_open, last_ball, roles = [], None, False, [None, None], None
    held, windows, slots, opened = [], [], (), 0
    idle = {h: np.zeros(11, int) for h in obs["masks"]}
    idle["power"] = np.zeros(11)
    while True:
        if slots:
            sh = u._env.get_shadow_commands(True) if shadow else np.zeros((11, 9), np.float32)
            out = policy.act(obs, slots, sh)
            check_actions(out, slots, env.masks)
            a = to_env_actions(out, slots)
        else:
            a = idle
        held.append(np.isin(np.arange(11), slots))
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
        step = len(rec["ball"])
        if term or trunc:
            if slots:
                windows.append([opened, step, *_pad(slots), END_REASONS.index("match_end"), -1])
            break
        if slots:
            why = trigger.end(obs, raw, step - opened)
            if why:
                won_by = int(raw["ball_owned_player"]) if why == END_REASONS.index("won_back") else -1
                windows.append([opened, step, *_pad(slots), why, won_by])
                slots = ()
                obs["masks"] = env.set_policy_slots(())
        else:
            new = trigger.start(obs, raw)
            if new:
                slots, opened = tuple(new), step
                obs["masks"] = env.set_policy_slots(slots)
    env.close()
    arr = {k: np.asarray(v) for k, v in rec.items()}
    arr["shots"] = np.asarray(shots, np.float32).reshape(-1, 4)
    arr["roles_left"], arr["roles_right"] = roles
    arr["policy_slots"] = np.asarray(held, bool)
    arr["windows"] = np.asarray(windows, np.int32).reshape(-1, len(WINDOW_COLUMNS))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / f"m_{name}_{seed}.npz", **arr)
    s = arr["score"][-1]
    return {"name": name, "seed": seed, "goals_for": int(s[0]), "goals_against": int(s[1]),
            "windows": len(windows), "policy_steps": int(arr["policy_slots"].any(1).sum())}


def window_measures(d) -> dict:
    """Per match, from a run_match trace's `windows` (counter-press windows): how many, the share
    won back (in the window, before a foul or a stoppage), the share won back by one of the
    window's slots (the hunters), the median time to win it back (s), and the share ended by a
    foul. Tejas's secondary measures for B (2026-12-08)."""
    w = np.asarray(d["windows"]).reshape(-1, len(WINDOW_COLUMNS))
    w = w[w[:, 5] != END_REASONS.index("match_end")]
    n = len(w)
    won = w[:, 5] == END_REASONS.index("won_back")
    by_hunter = won & np.array([r[6] in r[2:5] for r in w], bool) if n else won
    t = (w[won, 1] - w[won, 0]) / 10.0
    foul = w[:, 5] == END_REASONS.index("foul")
    ot = np.asarray(d["owned_team"])
    ours = np.zeros(n, bool)      # a foul of ours: they are the next team on the ball (the taker)
    for k in np.flatnonzero(foul):
        nxt = ot[w[k, 1]:][ot[w[k, 1]:] != -1]
        ours[k] = len(nxt) > 0 and nxt[0] == 1
    nan = float("nan")
    return {"windows": n, "won_back": float(won.mean()) if n else nan,
            "won_by_hunter": float(by_hunter.mean()) if n else nan,
            "median_s_to_win": float(np.median(t)) if len(t) else nan,
            "foul": float(foul.mean()) if n else nan,
            "foul_ours": float(ours.mean()) if n else nan}


def _pad(slots, n=3):
    return [*slots, *([-1] * (n - len(slots)))][:n]


# --- checks ---------------------------------------------------------------------------------------

def inert_check(seed: int, ours: str, theirs: str, out: Path) -> bool:
    """A match run here with nothing handed over (Never) and with every window deferred to the AI
    (DeferAI + CounterPress) must equal manager.engine_styles.play on every key it saves."""
    from manager import engine_styles as es
    from manager.policy_contract import DeferAI
    from outfield import env as oe

    reset0 = oe.OutfieldEnv.reset

    def reset(self, *a, **k):
        o = reset0(self, *a, **k)
        setup_ours(self._env.unwrapped, ours)
        setup_theirs(self._env.unwrapped, theirs)
        return o

    oe.OutfieldEnv.reset = reset
    try:
        es.STYLES[f"ref-{ours}-{theirs}"] = TACTICS[ours]
        es.play(f"ref-{ours}-{theirs}", seed, str(out))
    finally:
        oe.OutfieldEnv.reset = reset0
    ref = np.load(out / f"m_ref-{ours}-{theirs}_{seed}.npz")
    ok = True
    for pol, trig, sh in ((DeferAI(), Never(), False), (DeferAI(), CounterPress(), True)):
        r = run_match(pol, trig, seed, ours, theirs, out, shadow=sh)
        d = np.load(out / f"m_{r['name']}_{seed}.npz")
        diff = [k for k in ref.files if not np.array_equal(ref[k], d[k])]
        print(f"{r['name']} seed {seed} shadow={sh}: windows {r['windows']}, policy steps "
              f"{r['policy_steps']}: {'identical' if not diff else 'DIFFERENT in ' + ', '.join(diff)}")
        ok &= not diff
    return ok


def control_check(seeds, ours: str, theirs: str, out: Path) -> None:
    """The handover really takes control: hunters handed to FollowAI (idle, no defer) must play
    clearly worse than hunters deferring to the AI (won back within 10 s, their distance covered
    in the windows), and a whole match switching 3 slots every 2 s must finish."""
    from manager.high_line_check import press_measures
    from manager.policy_contract import DeferAI, FollowAI
    from manager.probe_report import side_metrics

    rows = []
    for seed in seeds:
        row = {"seed": seed}
        for pol in (DeferAI(), FollowAI()):
            r = run_match(pol, CounterPress(), seed, ours, theirs, out)
            d = dict(np.load(out / f"m_{r['name']}_{seed}.npz"))
            pm, sm = press_measures(d), side_metrics(d, 0)
            held = d["policy_slots"]
            step_m = np.hypot(*((np.diff(d["left"], axis=0)) * (MX, 83.6)).transpose(2, 0, 1))
            row[pol.name] = {"won_back_10s": pm["won_back_10s"], "windows": r["windows"],
                             "hunter_m_per_s": float(step_m[held[1:]].mean() * 10),
                             "goals_against": r["goals_against"], "metrics": len(sm)}
        rows.append(row)
        print(seed, {k: v for k, v in row.items() if k != "seed"})
    for k in ("won_back_10s", "hunter_m_per_s"):
        a = np.array([r["defer_ai"][k] for r in rows]); b = np.array([r["follow_ai"][k] for r in rows])
        dlt = b - a
        print(f"{k}: defer {a.mean():.3f}, idle {b.mean():.3f}, idle - defer {dlt.mean():+.3f} ± "
              f"{dlt.std(ddof=1) / np.sqrt(len(dlt)):.3f} (n {len(dlt)})")
    r = run_match(DeferAI(), Periodic(seed=seeds[0]), seeds[0], ours, theirs, out)
    print(f"periodic switching, whole match: {r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="inert check vs engine_styles.play")
    p.add_argument("--seed", type=int, default=14010)
    p.add_argument("--ours", default="gegen")
    p.add_argument("--theirs", default="dribbler")
    p.add_argument("--out", default="runs/policy_runner/check")
    p.add_argument("--control", type=int, default=0, help="control check on this many seeds")
    a = p.parse_args()
    if a.control:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        control_check(list(range(a.seed, a.seed + a.control)), a.ours, a.theirs, out)
    if a.check:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        ok = inert_check(a.seed, a.ours, a.theirs, out)
        print("INERT: identical" if ok else "INERT: DIFFERENT")


if __name__ == "__main__":
    main()
