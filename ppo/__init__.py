"""PPO core shared by the manager, outfield and keeper groups.

Reference implementation written by Claude for the team (2026-11-29); M1 writes
his own later in `rl/`. Interface and usage: `ppo/README.md`.

    from ppo import ActionDist, MLPActorCritic, TupleNet, PPO, PPOConfig, RolloutBuffer
"""

from ppo.distributions import ActionDist, kick_mask
from ppo.policy import HEADS, HEAD_SIZES, MLPActorCritic, TupleNet, act, evaluate
from ppo.buffer import RolloutBuffer
from ppo.ppo import PPO, PPOConfig

__all__ = ["ActionDist", "kick_mask", "HEADS", "HEAD_SIZES", "MLPActorCritic", "TupleNet",
           "act", "evaluate", "RolloutBuffer", "PPO", "PPOConfig"]
