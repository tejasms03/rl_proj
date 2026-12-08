"""Step 1 of 'cover on loss' (exploratory, no pass mark): when do shots against come after we lose
the ball, and where is the hole? Arms off / mind_att (as manager/slotfix_matches.py), new seeds.
Run from the rl_marking root with the slotfix engine on PYTHONPATH.
One JSON line per shot against and one per loss (summary of what followed)."""
import concurrent.futures, json, multiprocessing, sys
import numpy as np

SEEDS = list(range(10401, 10433))
ARMS = ("off", "mind_att", "mind_anchor")
ANCHORS = (6, 1, 4)
BUF = 200  # 20 s of frames kept for clips
ATT = (8, 9, 10, 7)
OUT = sys.argv[1]
SPS = 10  # steps per second (project convention)


def _run(job):
    seed, arm = job
    from manager import ai_env
    from value.xg import MX, MY
    E = ai_env.AIManagerEnv
    if not hasattr(E, "_apply_upstream"):
        E._apply_upstream = E._apply
        E._track_upstream = E._track
    a0, t0 = E._apply_upstream, E._track_upstream

    def _apply(self, side, style):
        a0(self, side, style)
        if side == "left" and arm == "mind_att":
            u = self.env._env.unwrapped
            for s in ATT:
                u.set_mindset("left", s, 1.0)
        if side == "left" and arm == "mind_anchor":
            u = self.env._env.unwrapped
            for s in ATT:
                u.set_mindset("left", s, 1.0)
            for s in ANCHORS:
                u.set_mindset("left", s, 0.25)
    rec = {"losses": [], "shots": [], "ft": {"frames": 0, "us_box": 0, "them_box": 0, "us_ahead": 0,
                                             "them_goal_side": 0, "box_entries": 0}}

    def _track(self, raw):
        st = self.__dict__.setdefault("_ls", {"prev": None, "loss": None, "buf": []})
        st["buf"].append({"step": self.env.steps,
                          "l": np.round(np.asarray(raw["left_team"])[:, :2], 3).tolist(),
                          "r": np.round(np.asarray(raw["right_team"])[:, :2], 3).tolist(),
                          "b": [round(float(v), 3) for v in raw["ball"][:3]],
                          "o": [int(raw["ball_owned_team"]), int(raw["ball_owned_player"])],
                          "sc": [int(x) for x in raw["score"]]})
        if len(st["buf"]) > BUF:
            st["buf"].pop(0)
        pend = st.get("pend")
        if pend:                                 # 1.5 s after the shot, to see the outcome
            pend[0]["frames"].append(st["buf"][-1]); pend[1] -= 1
            if pend[1] <= 0:
                st["pend"] = None
        team = int(raw["ball_owned_team"])
        us = np.asarray(raw["left_team"])[:, :2] * (MX, MY)
        th = np.asarray(raw["right_team"])[:, :2] * (MX, MY)
        bl = np.asarray(raw["ball"][:2]) * (MX, MY)
        if team == 0 and int(raw["game_mode"]) == 0 and bl[0] > 17.5:   # we have it in their third
            ft = rec["ft"]; ft["frames"] += 1
            box = lambda p: (p[:, 0] > 36.0) & (np.abs(p[:, 1]) < 20.0)
            ft["us_box"] += int(box(us[1:]).sum()); ft["them_box"] += int(box(th[1:]).sum())
            ft["us_ahead"] += int((us[1:, 0] > bl[0]).sum()); ft["them_goal_side"] += int((th[1:, 0] > bl[0]).sum())
            inbox = bl[0] > 36.0 and abs(bl[1]) < 20.0
            if inbox and not st.get("inbox"):
                ft["box_entries"] += 1
            st["inbox"] = inbox
        ball = np.asarray(raw["ball"][:2]) * (MX, MY)
        if team in (0, 1):
            if st["prev"] == 0 and team == 1 and int(raw["game_mode"]) == 0:
                ahead = [int(i) for i in range(1, 11) if us[i, 0] > ball[0]]
                st["loss"] = {"step": self.env.steps, "ball": ball.round(1).tolist(),
                              "ahead": ahead, "us": us.round(1).tolist()}
                rec["losses"].append({"step": self.env.steps, "ball_x": round(float(ball[0]), 1),
                                      "ahead": ahead, "shot_s": None})
            st["prev"] = team
        n = len(self.shots_against)
        t0(self, raw)
        if len(self.shots_against) > n:
            s = self.shots_against[-1]
            L = st["loss"]
            b = np.asarray(self.last_ball[1]) * (MX, MY)  # where the shooter had the ball
            d = np.hypot(*(us[1:] - b).T)
            row = {"step": s["step"], "xg": s["xg"], "goal_side": s["goal_side"],
                   "shooter": b.round(1).tolist(), "nearest_now": int(np.argmin(d)) + 1,
                   "nearest_now_m": round(float(d.min()), 1)}
            if L is not None:
                row["since_loss_s"] = (s["step"] - L["step"]) / SPS
                row["loss_ball_x"] = L["ball"][0]
                row["ahead_at_loss"] = L["ahead"]
                ul = np.asarray(L["us"])
                dl = np.hypot(*(ul[1:] - b).T)   # who stood nearest the shot spot when we lost it
                row["nearest_at_loss"] = int(np.argmin(dl)) + 1
                row["nearest_at_loss_m"] = round(float(dl.min()), 1)
                if rec["losses"] and rec["losses"][-1]["shot_s"] is None:
                    rec["losses"][-1]["shot_s"] = row["since_loss_s"]
            row["frames"] = list(st["buf"])
            st["pend"] = [row, 15]
            rec["shots"].append(row)

    E._apply, E._track = _apply, _track
    r = ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)
    return {"seed": seed, "arm": arm, "score": r["score"], "xg_for": r["xg"][0], "xg_against": r["xg"][1], **rec}


if __name__ == "__main__":
    jobs = [(s, a) for s in SEEDS[:int(sys.argv[2]) if len(sys.argv) > 2 else None] for a in ARMS]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6,
                                                mp_context=ctx) as ex, open(OUT, "a") as f:
        for r in ex.map(_run, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["seed"], r["arm"], r["score"], len(r["shots"]), "shots", len(r["losses"]), "losses", flush=True)
