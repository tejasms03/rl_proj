"""Set-piece control check (2026-12-09). One of our free kicks from a V2 (gegen2) match is restored
six times: the AI takes it, then a policy taker (slot from manager.set_piece_moments.SetPieceTrigger)
walks in and kicks with four different kick types / directions. PASS = the restarts differ from the
AI and from each other (the policy controls the kick). 2026-12-09 on engine_jockey1: FAIL, all six
identical (restart at step 5, same ball path): the engine takes the free kick for him.

    PYTHONPATH=<engine>:upstream:. python ops/diag/set_piece_control_check.py 16219 626
"""
import sys, numpy as np, warnings, pickle, tempfile; warnings.filterwarnings("ignore")
from manager.moment_pool import harvest
from outfield.env.moment import MomentEnv
from outfield.env import HEADS
from outfield.env.actions import BALL, ball_gap, direction_index, METRES
from manager.policy_runner import match_config
seed, step = int(sys.argv[1]), int(sys.argv[2])
snaps = [s for s in harvest(("set_piece", "gegen2", seed, 0)) if s["step"] == step]
pool = {"meta": {"trigger": "set_piece", "ours": "gegen2", "scenario": "11_vs_11_stochastic", "config": match_config("gegen2", shadow=False)}, "snaps": snaps}
path = tempfile.mktemp(suffix=".pkl"); pickle.dump(pool, open(path, "wb"))
env = MomentEnv(seed=1, moment={"pool": path, "task": "set_piece", "n_slots": 1})
variants = [("AI", None, None, "walk"), ("long_pass dir1", "long_pass", 1, "hold"), ("short_pass dir5", "short_pass", 5, "hold"),
            ("high_pass dir13", "high_pass", 13, "hold"), ("shot dir1", "shot", 1, "hold"), ("long_pass dir1 press-at-ball", "long_pass", 1, "at_ball")]
for name, kick, dirn, how in variants:
    env.reset(); slot = snaps[0]["slots"][0]; path_ = []; kicked_at = None
    for k in range(25):
        a = {h: np.zeros(11, int) for h in HEADS}; a["power"] = np.full(11, 0.7); a["defer"] = np.ones(11, int)
        raw = env.raw_list[0]
        if kick:
            a["defer"][slot] = 0
            g = ball_gap(raw, slot)
            if int(raw["game_mode"]) != 0:
                if how == "hold" and env.masks["ball"][slot, BALL.index(kick)]:
                    a["ball"][slot] = BALL.index(kick); a["move"][slot] = dirn
                elif how == "at_ball" and g <= 0.9 and env.masks["ball"][slot, BALL.index(kick)]:
                    a["ball"][slot] = BALL.index(kick); a["move"][slot] = dirn
                else:
                    d = (np.asarray(raw["ball"][:2]) - np.asarray(raw["left_team"][slot][:2])) * METRES
                    a["move"][slot] = direction_index(*d)
        obs, r, term, trunc, info = env.step(a)
        raw = env.raw_list[0]
        if kicked_at is None and int(raw["game_mode"]) == 0: kicked_at = k
        path_.append(np.round(np.asarray(raw["ball"][:2]) * (54.4, 83.6), 1))
        if term: break
    end = path_[min(len(path_) - 1, (kicked_at or 0) + 8)]
    print(f"{name:30s} restart at step {kicked_at}, ball 8 steps later at {end}", flush=True)
