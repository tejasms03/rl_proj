"""AIManagerEnv ends a frozen match (end_stalls, 2026-12-08). Seed 4209 with compact froze in the
attacking-run check (no orders: our player stood on the ball near their box from step ~660);
seed 4201 did not."""

from manager.ai_env import STALL_STEPS, play_fixed


def test_frozen_match_ends_early():
    r = play_fixed(4209, "compact")
    assert r["stalled"]
    assert len(r["styles"]) < 20          # a full match is about 30 decisions


def test_normal_match_plays_to_the_end():
    r = play_fixed(4201, "compact")
    assert not r["stalled"]
    assert len(r["styles"]) >= 25
    assert STALL_STEPS == 300
