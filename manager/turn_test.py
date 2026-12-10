"""Shot turn test (pre-registered in docs/v3/SHOT_TURN_PREREG.md): the RL_SHOT_TURN switch off vs on,
Barca = gegen2_last vs the human-like bot, demo settings incl. RL_AI_FINISH=2, seeds 20001-20080 paired.
    RL_AI_FINISH=2 RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_turn:upstream:. python -m manager.turn_test --arm off
    RL_SHOT_TURN=2 RL_AI_FINISH=2 RL_OFFSIDE_AWARE=2 PYTHONPATH=ops/local/engine_turn:upstream:. python -m manager.turn_test --arm on
    python -m manager.turn_test --summary
Same runner and summary as manager.pull_test (shots and wide shots from the ball)."""
import argparse, json, os
from pathlib import Path
import manager.pull_test as pt

pt.OUT = Path("runs/shot_turn/matches.jsonl")
pt.SEEDS = list(range(20001, 20081))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=("off", "on")); ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    if a.summary:
        return pt.summary()
    assert (os.environ.get("RL_SHOT_TURN") == "2") == (a.arm == "on"), "RL_SHOT_TURN must be 2 for --arm on, unset for off"
    assert os.environ.get("RL_AI_FINISH") == "2" and not os.environ.get("RL_SHOT_PULL") and not os.environ.get("RL_SHOT_TARGET") and not os.environ.get("RL_SHOT_NOISE"), "demo settings: RL_AI_FINISH=2, no RL_SHOT_PULL, RL_SHOT_TARGET or RL_SHOT_NOISE"
    pt.OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(l)["seed"], json.loads(l)["arm"]) for l in open(pt.OUT)} if pt.OUT.exists() else set()
    todo = [s for s in pt.SEEDS if (s, a.arm) not in done]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs) as pool, open(pt.OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(pt.run, todo), 1):
            r["arm"] = a.arm; fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"{a.arm}: {i} of {len(todo)} done", flush=True)


if __name__ == "__main__":
    main()
