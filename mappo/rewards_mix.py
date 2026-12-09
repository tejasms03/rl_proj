"""Combine the wrapper's reward keys into the one number each agent learns from
(docs/mappo_plan.md §2.2):

    r_i,t = sum_outcome w_k r^k_i,t + beta(t) sum_shaping w_k r^k_i,t
    beta(t) = max(0, 1 - (t - t0) / T_fade)        t = env steps (bug E5)

Stages: A = goal + approach (potential-based pull of the ball toward their goal; the
fresh-start curriculum, 2026-12-03); B = goal, result, progression, shot quality,
turnover, attack_fail (+ checkpoint outside match-like scenes); C = B + duty. Checkpoint,
advance and approach are dropped in match-like scenes (ss_*_match, 11 v 11): the
once-per-episode bands run out early there, and kick-offs move the ball for nothing.
"""

from __future__ import annotations

import copy

import numpy as np

OUTCOME = ("goal", "result", "mock")
STAGES = {
    "A": ("goal", "approach"),
    "B": ("goal", "result", "checkpoint", "progression", "shot_quality", "turnover", "attack_fail"),
    "C": ("goal", "result", "checkpoint", "progression", "shot_quality", "turnover", "attack_fail",
          "duty"),
}


def match_like(scenario: str) -> bool:
    return scenario.startswith("11_vs_11") or (scenario.startswith("ss_") and scenario.endswith("_match"))


class RewardMixer:
    def __init__(self, cfg, scenario: str):
        if cfg.keys is not None:
            keys = tuple(cfg.keys)
        else:
            if cfg.stage not in STAGES:
                raise ValueError(f"reward.stage must be one of {sorted(STAGES)}, got {cfg.stage!r}")
            keys = STAGES[cfg.stage]
            if match_like(scenario):  # once-per-episode terms run out early in long games
                keys = tuple(k for k in keys if k not in ("checkpoint", "advance", "approach"))
        self.keys = keys
        self.weights = {k: float(cfg.weights.get(k, 1.0)) for k in keys}
        self.fade_start, self.fade_steps = int(cfg.fade_start), int(cfg.fade_steps)

    def beta(self, env_steps: int) -> float:
        if self.fade_steps <= 0:
            return 1.0
        return float(max(0.0, 1.0 - max(0, env_steps - self.fade_start) / self.fade_steps))

    def __call__(self, rewards: dict[str, np.ndarray], env_steps: int) -> tuple[np.ndarray, dict]:
        """rewards: {key: [..., 11]} -> (combined [..., 11] float32, {key: weighted part})."""
        missing = [k for k in self.keys if k not in rewards]
        if missing:
            raise KeyError(f"reward keys {missing} not returned by the env (it has {sorted(rewards)})")
        b = self.beta(env_steps)
        total, parts = None, {}
        for k in self.keys:
            scale = self.weights[k] * (1.0 if k in OUTCOME else b)
            part = np.asarray(rewards[k], np.float32) * scale
            parts[k] = part
            total = part if total is None else total + part
        if not np.isfinite(total).all():  # bug E1
            raise FloatingPointError(f"non-finite reward from {[k for k, v in parts.items() if not np.isfinite(v).all()]}")
        return total.astype(np.float32), parts


def scene_mixers(cfg, scenes) -> dict[str, RewardMixer]:
    """One mixer per scene of a run. A scene named in cfg.by_scene ({scene: {key: weight}})
    gets that reward set (same fade settings); every other scene gets cfg's own keys."""
    out = {}
    for scene in dict.fromkeys(scenes):
        own = cfg.by_scene.get(scene)
        if own is None:
            out[scene] = RewardMixer(cfg, scene)
        else:
            c = copy.copy(cfg)
            c.keys, c.weights = list(own), dict(own)
            out[scene] = RewardMixer(c, scene)
    return out
