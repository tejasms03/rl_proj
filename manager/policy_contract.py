"""Contract for a moment policy called inside a match (proposal 2026-12-08, docs/policies/CONTRACT.md).

A moment policy controls a few of our outfield slots for a short window (e.g. the counter-press
hunters for up to 10 s after they win the ball) while the game's hard AI plays everyone else.
It is residual: each step it receives the AI's own choice for its slots (shadow commands) and
returns actions in the OutfieldEnv action format for those slots only.

    class MyPolicy:
        name = "hunters_v1"
        def act(self, obs, slots, shadow) -> dict: ...

`check_actions(actions, slots)` is what the contract test (tests/test_policy_contract.py) and the
match runner call on every output.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from outfield.env.actions import HEADS

OBS_SIZE = 960                 # obs["actor"] row per player (outfield/env/env.py)
N_PLAYERS = 11                 # observation order, slot 0 = keeper (manager/slots.py)


class MomentPolicy(Protocol):
    name: str

    def act(self, obs: dict, slots: Sequence[int], shadow: np.ndarray) -> dict:
        """obs: OutfieldEnv observation (obs["actor"] float32[11, 960], obs["masks"]).
        slots: our outfield slots (1-10) this policy controls this step.
        shadow: get_shadow_commands("left") rows, float32[11, 9] (SHADOW_COLUMNS): the AI's choice.
        Returns {head: int array [len(slots)] for every head in HEADS, "power": float [len(slots)] in [0, 1]}."""


def check_actions(actions: dict, slots: Sequence[int], masks: dict | None = None) -> None:
    """Raise AssertionError if a policy's output breaks the contract."""
    n = len(slots)
    assert all(1 <= s <= 10 for s in slots), f"outfield slots only (1-10): {slots}"
    for head, size in HEADS.items():
        assert head in actions, f"missing head {head}"
        a = np.asarray(actions[head])
        assert a.shape == (n,), f"{head}: shape {a.shape}, want ({n},)"
        assert np.issubdtype(a.dtype, np.integer), f"{head}: integer actions"
        assert ((a >= 0) & (a < size)).all(), f"{head}: out of range 0..{size - 1}"
        if masks is not None:
            for k, s in enumerate(slots):
                assert masks[head][s, a[k]], f"{head}: masked action {a[k]} for slot {s}"
    p = np.asarray(actions["power"], float)
    assert p.shape == (n,) and ((p >= 0) & (p <= 1)).all(), "power: [len(slots)] in [0, 1]"


class FollowAI:
    """Reference policy: does nothing of its own (idle on every head). Used by the contract test."""
    name = "follow_ai"

    def act(self, obs, slots, shadow):
        n = len(slots)
        out = {h: np.zeros(n, int) for h in HEADS}
        out["power"] = np.zeros(n)
        return out
