"""One whole match in a fresh process (brief §3.6): used by train.py and eval.py.

A job is a dict: seed, theirs, gap, arm, and for arm "net": weights (numpy MLP), greedy,
rng (int); optional fake_obs (float32[n, OBS_SIZE]) = the observation sequence of another match,
fed to the policy instead of its own (the shuffled-observation control); past its end the last
row is repeated (matches differ in their number of decisions).
"""
from __future__ import annotations

import time

import numpy as np

from manager.v1.env import CHOICES, OBS_SIZE, ManagerEnv

N = len(CHOICES)
# Hand-rule arms (screen 2026-12-09): gegen, low block + counter-press when the rule says protect.
RULES = {"rule_ahead60": lambda gd, step: gd > 0 and step >= 2000,
         "rule_ahead": lambda gd, step: gd > 0}


def forward(weights, x):
    """numpy MLP: tanh hidden layers, linear logits."""
    h = np.asarray(x, np.float64)
    for i, (w, b) in enumerate(weights):
        h = h @ w.T + b
        if i < len(weights) - 1:
            h = np.tanh(h)
    return h


def _probs(logits):
    z = np.exp(logits - logits.max())
    return z / z.sum()


def play_match(job: dict) -> dict:
    t0 = time.time()
    rng = np.random.default_rng([job["seed"], job.get("rng", 0), 7919])
    env = ManagerEnv(job["seed"], job["theirs"], job["gap"])
    o = env.reset()
    obs, real, acts, logps, ents, states, dts, trig = [], [], [], [], [], [], [], []
    fake = job.get("fake_obs")
    done, k, reward = False, 0, 0.0
    while not done:
        seen = np.asarray(fake[min(k, len(fake) - 1)], np.float32) if fake is not None else o
        arm = job["arm"]
        if arm == "net":
            p = _probs(forward(job["weights"], seen))
            a = int(np.argmax(p)) if job.get("greedy") else int(rng.choice(N, p=p))
            logps.append(float(np.log(p[a] + 1e-12)))
            ents.append(float(-(p * np.log(p + 1e-12)).sum()))
        elif arm == "random":
            a = int(rng.integers(N))
        elif arm in RULES:          # hand rules: score and time only (what a coach sees)
            gf, ga = env.score
            a = CHOICES.index("lowblock_cp" if RULES[arm](gf - ga, env.steps) else "gegen")
        else:
            a = CHOICES.index(arm)
        s = env.score
        states.append((s[0] - s[1], env.steps))
        obs.append(seen)
        real.append(o)
        acts.append(a)
        o, reward, done, info = env.step(a)
        dts.append(int(info["dt"]))
        trig.append(info["trigger"])
        k += 1
    gf, ga = env.score
    xf, xa = env.xg()
    styles = np.asarray(acts)
    return {"seed": job["seed"], "theirs": job["theirs"], "gap": job["gap"],
            "arm": job.get("label", arm), "goals_for": gf, "goals_against": ga,
            "points": reward, "xg_for": xf, "xg_against": xa,
            "shots_for": env.shots[0], "shots_against": env.shots[1],
            "styles": styles.tolist(), "switches": int((styles[1:] != styles[:-1]).sum()),
            "states": states, "dt": dts, "triggers": trig, "end_step": env.steps, "entropy": float(np.mean(ents)) if ents else None,
            "obs": np.asarray(obs, np.float32), "real_obs": np.asarray(real, np.float32), "logp": logps, "seconds": time.time() - t0}
