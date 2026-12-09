"""Outlet screen v2 (2026-12-08, SCREEN on spare seeds 11101-11123 + 11125, counts nothing).
Copied from the GPT session's /tmp/grf-low-block-outlet.slnWpB/screen.py. Change: arm 'preference'
(bonus after the engine's floors: never reached the outlet) replaced by 'preference2' (hard rule
after the floors, short-pass odds >= 0.5). Engine ops/local/engine_outlet2 (inert: identical).
Primary measure, named before the run: forward reception share, preference2 minus movement.
Source snapshots: the GPT screen's regains.pkl, copied to runs/outlet_screen/<habit>/<seed>/."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINE = Path(__file__).resolve().parents[1] / "local/engine_outlet2"
DATA = Path(__file__).resolve().parents[2] / "runs/outlet_screen"
WORKTREE = Path.home() / "projects/rl_marking"
HABITS = ("quick_counter", "through_ball")
SEEDS = (*range(11101, 11124), 11125)
ARMS = ("off", "movement", "preference2")
LABELS = {
    "forward_reception": "Forward reception share (want ↑)",
    "final_third": "Final-third entry share (want ↑)",
    "lost_within_2s": "Ball lost by 2 seconds share (want ↓)",
    "lost_within_10s": "Ball lost by 10 seconds share (want ↓)",
    "xg_against": "Expected goals against per regain (want ↓)",
    "xg_for": "Expected goals for per regain (want ↑)",
}


def run_command(args, engine, arm, log):
    env = dict(os.environ, PYTHONPATH=f"{engine}:upstream:.", GRF_LOW_BLOCK_OUTLET=arm)
    with log.open("a") as f:
        subprocess.run(["nice", "-n", "19", sys.executable, "-B", *map(str, args)], cwd=WORKTREE, env=env,
                       stdout=f, stderr=subprocess.STDOUT, check=True)


def run_seed(habit, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        return json.loads(complete.read_text())
    snapshots = folder / "regains.pkl"
    if not snapshots.exists():
        run_command([ROOT / "harvest_screen.py", habit, seed, folder],
                    WORKTREE / "ops/local/engine_habit5", "", folder / "harvest.log")
    results = {}
    original_frames = None
    for arm in ARMS:
        arm_output = folder / arm
        arm_output.mkdir(exist_ok=True)
        arm_marker = arm_output / "done"
        if not arm_marker.exists():
            run_command([ROOT / "replay_regains.py", snapshots, arm_output,
                         "--seed", seed, "--habit", habit, "--quiet"],
                        ENGINE, arm, arm_output / "replay.log")
            arm_marker.touch()
        rows = [json.loads(line) for line in (arm_output / "regains.jsonl").read_text().splitlines()]
        frames = [r["frame"] for r in rows]
        if original_frames is None:
            original_frames = frames
        if not frames or frames != original_frames:
            raise ValueError(f"Regains did not pair: {habit}/{seed}/{arm}")
        results[arm] = {key: float(np.mean([r[key] for r in rows])) for key in LABELS}
    result = {"habit": habit, "seed": seed, "regains": len(original_frames), "arms": results}
    pending = folder / "complete.pending"
    pending.write_text(json.dumps(result) + "\n")
    pending.replace(complete)
    return result


def summarize(results):
    text = ["# Low-block outlet screen", "",
            "Pairs are source matches. Each arm is averaged over that match’s regains first.",
            "Share differences are percentage points.", ""]
    for habit in HABITS:
        pairs = sorted((r for r in results if r["habit"] == habit), key=lambda r: r["seed"])
        text += [f"## {habit.replace('_', ' ')} ({len(pairs)}/{len(SEEDS)} seed pairs)", ""]
        if not pairs:
            continue
        text += [f"{sum(p['regains'] for p in pairs)} paired regains across these matches.", "",
                 "| Measure | Today’s low block | Short outlet minus today | Outlet + preference minus today | Added preference minus movement |",
                 "|---|---:|---:|---:|---:|"]
        for key, label in LABELS.items():
            scale = 100 if key.startswith(("forward", "final", "lost")) else 1
            baseline, movement, preference = np.array(
                [[p["arms"][a][key] for p in pairs] for a in ARMS]) * scale
            direction = -1 if key.startswith(("lost", "xg_against")) else 1

            def effect(diffs):
                mean = diffs.mean()
                if len(pairs) < 2:
                    return f"{mean:+.3f} (one seed)"
                se = diffs.std(ddof=1) / np.sqrt(len(pairs))
                signed = mean * direction
                if mean == 0:
                    mark = "⚪"
                elif abs(mean) > 2 * se:
                    mark = "🟢" if signed > 0 else "🔴"
                else:
                    mark = "↗🟢?" if signed > 0 else "↘🔴?"
                return f"{mark} {mean:+.3f} ± {se:.3f}"

            text.append(f"| {label} | {baseline.mean():.3f} | {effect(movement - baseline)} | "
                        f"{effect(preference - baseline)} | {effect(preference - movement)} |")
        text.append("")
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4, 5, 6))
    args = parser.parse_args()
    folder = DATA
    folder.mkdir(exist_ok=True)
    results, jobs = [], []
    for seed in SEEDS:
        for habit in HABITS:
            target = folder / habit / str(seed)
            marker = target / "complete.json"
            if marker.exists():
                results.append(json.loads(marker.read_text()))
            else:
                jobs.append((habit, seed, target))
    for habit in HABITS:
        print(f"{habit}: {sum(r['habit'] == habit for r in results)}/{len(SEEDS)} seed pairs", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(run_seed, *job): job for job in jobs}
        for future in as_completed(pending):
            habit, seed, target = pending[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failed.append((habit, seed))
                print(f"FAILED {habit}/{seed}: {exc}; logs in {target}", flush=True)
            print(f"{habit}: {sum(r['habit'] == habit for r in results)}/{len(SEEDS)} seed pairs", flush=True)
            summary_tmp = folder / "summary.pending"
            summary_tmp.write_text(summarize(results))
            summary_tmp.replace(folder / "summary.md")
    print(f"Finished {len(results)}/{len(HABITS) * len(SEEDS)} seed pairs; failed={failed}", flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
