"""Where does the left-side lean in one-sided runs come from? (2026-12-03)

    PYTHONPATH=upstream:. nice -n 19 python -m grf_tools.side_bias --seeds $(seq 1 32) --jobs 6

Every player on both teams is the game's AI, both at difficulty 0.95, `11_vs_11_stochastic`.
  raw          engine with no agents at all (no project code)
  raw_reverse  same, reverse_team_processing on
  wrapper      OutfieldEnv, all ten outfield slots handed to the AI (as in manager.engine_styles)
Goal difference is left minus right; with identical teams it should be 0.
"""
import argparse, concurrent.futures, json, multiprocessing
import numpy as np

CFG = {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}


def play(mode, seed):
    import gfootball.env as football_env
    if mode.startswith("raw"):
        env = football_env.create_environment(
            "11_vs_11_stochastic", representation="raw",
            number_of_left_players_agent_controls=0, number_of_right_players_agent_controls=0,
            other_config_options={**CFG, "game_engine_random_seed": seed,
                                  "reverse_team_processing": mode == "raw_reverse"})
        env.reset()
        done, obs = False, None
        while not done:
            obs, _, done, _ = env.step([])
        score = obs[0]["score"] if isinstance(obs, list) and obs else env.unwrapped._env._observation["score"]
        env.close()
    else:
        from outfield.env import OutfieldEnv
        env = OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_slots=range(1, 11), config=CFG)
        o = env.reset(seed=seed)
        while True:
            a = {h: np.zeros(11, int) for h in o["masks"]}
            a["power"] = np.zeros(11)
            o, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        score = env.raw_list[0]["score"]
        env.close()
    return {"mode": mode, "seed": seed, "gd": int(score[0]) - int(score[1])}


def _run(j):
    return play(*j)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 33)))
    p.add_argument("--modes", nargs="+", default=["raw", "raw_reverse", "wrapper"])
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", default="runs/side_bias.jsonl")
    a = p.parse_args()
    jobs = [(m, s) for s in a.seeds for m in a.modes]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for r in pool.map(_run, jobs):
            rows.append(r)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    for m in a.modes:
        g = np.array([r["gd"] for r in rows if r["mode"] == m], float)
        print(f"{m:12s} n={len(g)} left GD {g.mean():+.2f} ± {g.std(ddof=1) / np.sqrt(len(g)):.2f}")


if __name__ == "__main__":
    main()
