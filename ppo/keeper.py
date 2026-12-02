"""Bernard's keeper reward, run inside each game's process (the raw game data stays there).

    hooks=[KeeperRewardHook()]   adds rewards["keeper"] (float32[11], only slot 0 non-zero)
                                 and info["metrics"]: keeper/passes_completed_count,
                                 keeper/passes_lost_count, keeper/goals_against_count (summed per
                                 update) and keeper/b4_ok (B4 ok-rate while duty_active is GK_check)

It calls grf_tools.keeper.keeper_reward exactly as grf_tools/keeper_env_test.py does:
keeper_reward(prev_raw, raw, duty_ok == 1, memory, duty=DUTY_CODES[duty_active] or None).
"""

from __future__ import annotations

import numpy as np

from ppo.keeper_stats import SaveTracker
from ppo.vec import RewardHook


class KeeperRewardHook(RewardHook):
    name = "keeper"

    def reset(self, env):
        self.memory = {"pass_in_air": False}
        self.saves = SaveTracker()

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:
        from grf_tools.keeper import keeper_reward
        from outfield.env.duties import DUTY_CODES
        if not hasattr(self, "memory"):
            self.memory = {"pass_in_air": False}
        if not hasattr(self, "saves"):
            self.saves = SaveTracker()
        raw = env.raw_list[0]
        k = int(info["duty_active"][0])
        duty = DUTY_CODES[k] if k >= 0 else None
        in_air = self.memory["pass_in_air"]
        last_owner = self.memory.get("last_owner")
        r = keeper_reward(prev_raw[0], raw, info["duty_ok"][0] == 1, self.memory, duty=duty)

        metrics = info.setdefault("metrics", {})
        if in_air and not self.memory["pass_in_air"]:  # one of his passes just landed
            team, player = int(raw["ball_owned_team"]), int(raw["ball_owned_player"])
            if team == 0 and player != 0:
                metrics["keeper/passes_completed_count"] = 1.0
            elif team == 1:
                metrics["keeper/passes_lost_count"] = 1.0
        if int(raw["ball_owned_team"]) == 0 and int(raw["ball_owned_player"]) == 0 and last_owner != 0:
            metrics["keeper/ball_wins_count"] = 1.0  # he won the ball (the +0.5 term)
        if duty == "GK_check" and not np.isnan(info["duty_ok"][0]):
            metrics["keeper/b4_ok"] = float(info["duty_ok"][0])
        if raw["score"][1] > prev_raw[0]["score"][1]:
            metrics["keeper/goals_against_count"] = 1.0
        for event in self.saves.update(raw):  # shots on target, saves (ppo/keeper_stats.py)
            metrics[f"keeper/shot_{event}_count"] = metrics.get(f"keeper/shot_{event}_count", 0.0) + 1.0

        out = np.zeros(len(info["duty_ok"]), np.float32)
        out[0] = r
        return out


class SaveBonusHook(RewardHook):
    """rewards["keeper_save"]: +bonus to the keeper for a save he doesn't hold on to (a parry,
    punch or tip). A catch already earns keeper_reward's +0.5 for winning the ball, so a
    parry earned nothing directly; this puts the two on equal terms. Train with
    Group(rewards={"keeper": 1.0, "keeper_save": 1.0}), see train_keeper --save-bonus."""

    name = "keeper_save"

    def __init__(self, bonus: float = 0.5):
        self.bonus = bonus

    def reset(self, env):
        self.saves = SaveTracker()

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:
        if not hasattr(self, "saves"):
            self.saves = SaveTracker()
        raw = env.raw_list[0]
        out = np.zeros(len(info["duty_ok"]), np.float32)
        caught = int(raw["ball_owned_team"]) == 0 and int(raw["ball_owned_player"]) == 0
        if "save" in self.saves.update(raw) and not caught:
            out[0] = self.bonus
            info.setdefault("metrics", {})["keeper/parries_count"] = 1.0
        return out


class AngleBonusHook(RewardHook):
    """rewards["keeper_angle"]: +bonus when a shot starts (Bernard's shot_incoming switches on)
    and the keeper is on the angle: within 1 m of the line from the ball to the centre of our
    goal and not inside the net (Bernard's own B4 test, grf_tools.keeper.check_shot_position).

    keeper_reward's "in position" +0.8 checks only a box covering the whole goal mouth, so
    standing by a post pays the same as covering the shot. Logs keeper/on_angle_at_shot
    (1 or 0 per shot start). Train with train_keeper --angle-bonus."""

    name = "keeper_angle"

    def __init__(self, bonus: float = 0.5):
        self.bonus = bonus

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:
        from grf_tools.keeper import check_shot_position, shot_incoming
        raw = env.raw_list[0]
        out = np.zeros(len(info["duty_ok"]), np.float32)
        if shot_incoming(raw) and not shot_incoming(prev_raw[0]) and int(raw["game_mode"]) == 0:
            ok = bool(check_shot_position(raw, 0, None))
            out[0] = self.bonus if ok else 0.0
            info.setdefault("metrics", {})["keeper/on_angle_at_shot"] = float(ok)
        return out
