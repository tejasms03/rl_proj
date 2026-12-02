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


def catch_point(raw, max_steps: int = 30, height_m: float = 2.4, keeper_speed_m: float = 0.75):
    """Where the keeper can first meet the loose ball: the first point on its flight (straight
    line plus gravity, per-step ball_direction) that is below height_m and within keeper_speed_m
    per step of him. Falls back to where the ball is now."""
    from outfield.config import METRES_X, METRES_Y
    kx, ky = raw["left_team"][0][:2]
    bx, by, z = raw["ball"][:3]
    dx, dy, dz = raw["ball_direction"][:3]
    for n in range(1, max_steps + 1):
        px, py, pz = bx + dx * n, by + dy * n, z + dz * n - 0.049 * n * n
        if pz < height_m and (((px - kx) * METRES_X) ** 2 + ((py - ky) * METRES_Y) ** 2) ** 0.5 <= keeper_speed_m * n:
            return px, py
    return bx, by


class ApproachBonusHook(RewardHook):
    """rewards["keeper_approach"]: while the opponent's ball is loose in our third (a cross,
    a through ball, a rebound), pay the keeper for closing the distance to where he can first
    meet it (catch_point). Potential-based (gamma * phi' - phi, phi = -metres * bonus / 10),
    so it guides him without changing which behaviour is best. Logs
    keeper/approach_steps (steps the term was active). Train with train_keeper --approach-bonus."""

    name = "keeper_approach"

    def __init__(self, bonus: float = 0.1, gamma: float = 0.993, third_x: float = -0.33):
        self.bonus, self.gamma, self.third_x = bonus, gamma, third_x

    def reset(self, env):
        self.last_team, self.phi = -1, None

    def _active(self, raw) -> bool:
        return (int(raw["ball_owned_team"]) == -1 and self.last_team == 1
                and raw["ball"][0] < self.third_x and int(raw["game_mode"]) == 0)

    def _phi(self, raw) -> float:
        from outfield.config import METRES_X, METRES_Y
        kx, ky = raw["left_team"][0][:2]
        px, py = catch_point(raw)
        return -self.bonus * (((px - kx) * METRES_X) ** 2 + ((py - ky) * METRES_Y) ** 2) ** 0.5 / 10.0

    def __call__(self, env, prev_raw, obs, info) -> np.ndarray:
        if not hasattr(self, "phi"):
            self.reset(env)
        raw = env.raw_list[0]
        out = np.zeros(len(info["duty_ok"]), np.float32)
        if self._active(raw):
            phi = self._phi(raw)
            if self.phi is not None:
                out[0] = self.gamma * phi - self.phi
            self.phi = phi
            info.setdefault("metrics", {})["keeper/approach_steps"] = 1.0
        else:
            self.phi = None
        if int(raw["ball_owned_team"]) != -1:
            self.last_team = int(raw["ball_owned_team"])
        return out
