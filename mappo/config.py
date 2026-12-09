"""Every setting of a run, as dataclasses (docs/mappo_plan.md §4, §6.5).

    cfg = presets.get("3v3_attack")
    cfg = apply_overrides(cfg, ["ppo.clip=0.1", "env.n_envs=32"])

A value after "=" is read as a Python literal when it parses as one
(numbers, True/False, lists, dicts), else as a string.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from dataclasses import dataclass, field


@dataclass
class EnvCfg:
    scenario: str = "ss_3v3_attack"
    scenario_mix: dict = field(default_factory=dict)   # {scene: weight}: train on several scenes at once.
                                      # Worker k keeps one scene for life (weighted round-robin,
                                      # outfield.env.vec.assign_scenes); empty = `scenario` alone
    scene_config: dict = field(default_factory=dict)   # {scene: {options}} on top of `config` for that scene
    n_envs: int = 8
    seed: int = 1                     # training game k uses seed * 1000 + k
    ai_on_ball: bool = False
    fetch_first_touch: float = 0.0    # attack drills: share of episodes in which our nearest player is
                                      # walked to the ball until we first have it (True = 1, False = 0)
    no_dribble: bool = False          # drill: our player on the ball stands still unless kicking
                                      # (actions.Adapter); passing is the only way forward
    keeper: str = "builtin"           # "builtin" (the game's AI) or "agent"
    sampler: bool = False             # the wrapper's random-duty sampler
    difficulty: float = 0.05          # opponent level for ss_* scenes (config key ss_difficulty)
    config: dict = field(default_factory=dict)   # extra OutfieldEnv engine / scene options
    moment: dict = field(default_factory=dict)   # moment-policy episodes (outfield/env/moment.py):
                                      # {"pool": training snapshot pool, "eval_pool": held-out pool,
                                      #  "task": "carrier", ...task options}; empty = ordinary drills
    mock: bool = False                # mock_env.MockVecEnv instead of real games
    mock_agents: int = 3


@dataclass
class ModelCfg:
    own_hidden: int = 128             # self + ball + context + instructions -> this
    set_hidden: int = 64              # per-row encoder width for teammates / opponents
    trunk: int = 256                  # two trunk layers of this width
    pool: str = "meanmax"             # "meanmax" or "attention"
    stack_frames: int = 1             # k > 1: the actor sees its last k rows (memory ablation)
    critic_input: str = "fp"          # "ep", "as" or "fp" (paper §5.2)
    critic_hidden: int = 256
    compact: bool = False             # forward only present rows (same results, less compute)
    power_per_kick: bool = False      # one Beta power per kick type (7 pairs) instead of one shared:
                                      # shots pull a shared power to ~1 and short passes overshoot
    pass_init_m: float | None = None  # power_per_kick: metres the pass types start at (None: 9.4 m,
                                      # POWER_INIT_SHORT); the academy pass is ~25 m (checkpoint log)
    defer_head: bool = False          # moment policies: a 2-way head per player, 1 = the game's AI plays
                                      # him this step (the residual default; docs/policies/CONTRACT.md)
    defer_init: float = 0.9           # a fresh defer head's P(defer)


@dataclass
class PPOCfg:
    rollout: int = 200                # T steps per env per update
    epochs: int = 15
    minibatches: int = 2
    clip: float = 0.2                 # actor ratio clip, and the value clip
    gamma: float = 0.99
    lam: float = 0.95
    lr_actor: float = 5e-4
    lr_critic: float = 5e-4
    lr_decay: bool = False            # linear to 0 over run.updates
    entropy: float = 0.01             # per categorical head
    power_entropy: float = 0.001      # the Beta head's own coefficient (bug A5)
    entropy_ball: float = 0.0         # extra bonus on the ball head's entropy where a kick is allowed
                                      # (elsewhere "none" is its only choice), normalised like the
                                      # policy loss: comparable with `entropy`
    entropy_ball_updates: int = 0     # fade entropy_ball linearly to 0 over this many updates (0 = constant)
    pass_explore: float = 0.0         # share of on-ball steps that press short pass, mixed into the
                                      # policy (model.Actor.pass_eps); training only, not evaluation
    pass_explore_updates: int = 0     # fade pass_explore linearly to 0 over this many updates (0 = constant)
    huber: bool = True
    huber_delta: float = 10.0
    value_clip: bool = True
    value_norm: bool = True
    adv_norm: bool = True
    max_grad_norm: float = 10.0
    adam_eps: float = 1e-5
    use_executed: bool = True         # weight each head by info["executed"] (bug A1)
    train_keeper: bool = False        # slot 0 in the losses (only with env.keeper="agent")


@dataclass
class RewardCfg:
    stage: str = "A"                  # A, B or C (docs/mappo_plan.md §2.2)
    keys: list | None = None          # explicit term list instead of the stage's
    weights: dict = field(default_factory=dict)  # per-key weight, default 1.0
    fade_start: int = 0               # env steps before the shaping fade starts
    fade_steps: int = 50_000_000      # env steps for shaping to fall from 1 to 0 (0 = never fade)
    duty_potential: bool = False      # reserved: potential-based duty term (ablation)
    by_scene: dict = field(default_factory=dict)   # {scene: {key: weight}}: that scene's own reward set
                                      # in a scenario_mix run (its drill's row of the reward table);
                                      # scenes not listed use keys / weights above


@dataclass
class RunCfg:
    updates: int = 1000
    device: str = "auto"              # auto = CUDA if available, else CPU; "mps" only on request
    out_dir: str = "runs"
    name: str = ""                    # run folder name; default <date>_<seed>
    eval_every: int = 50              # updates; 0 = never
    eval_episodes: int = 50
    eval_envs: int = 4
    eval_seed: int = 900_000          # held-out seeds start here, disjoint from training
    checkpoint_minutes: float = 20.0
    init_from: str = ""               # checkpoint.pt to start the networks from (warm start: weights
                                      # and value norm only; fresh optimiser, counters and config)
    reinit: list = field(default_factory=list)   # after init_from, give these parts their fresh init:
                                      # "ball_head" (ball head output layer, gain 0.01: near uniform),
                                      # "power_pass" (per-kick power pairs of the pass types)
    gate: list = field(default_factory=list)     # the stage's gate to move on, checked on every greedy
                                      # evaluation and printed as one GATE PASS / FAIL line. Conditions:
                                      # {"name", "metric" (a share from evaluate()), "min" or "max"} or
                                      # {..., "ref": key of gate_refs, "within": points below it allowed},
                                      # each with optional "scenes": [names] (default: every scene, pooled)
    gate_refs: dict = field(default_factory=dict)  # reference numbers for "ref" conditions, e.g. stage 2's
                                      # goal rate: --set run.gate_refs.stage2_goals=0.64
    gate_episodes: int = 500          # episodes the gate is defined on (fewer: the line says so)
    torch_threads: int = 0            # the learner's torch threads; 0 = min(8, cores // 6), at least 1
                                      # (env workers always run single-threaded)
    debug: bool = False               # assert legal sampled actions and finite outputs
    tensorboard: bool = True


@dataclass
class Config:
    preset: str = "custom"
    env: EnvCfg = field(default_factory=EnvCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    ppo: PPOCfg = field(default_factory=PPOCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    run: RunCfg = field(default_factory=RunCfg)


SECTIONS = {"env": EnvCfg, "model": ModelCfg, "ppo": PPOCfg, "reward": RewardCfg, "run": RunCfg}


_WORDS = {"true": True, "false": False, "none": None, "null": None}


def _parse(text: str):
    """A Python literal (1, 0.5, [0, 0.7], "x"); true / false / none / null in any case (so
    `ppo.lr_decay=false` is False, not the truthy string "false"); anything else stays text."""
    if text.strip().lower() in _WORDS:
        return _WORDS[text.strip().lower()]
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set wants section.key=value, got {item!r}")
        path, text = item.split("=", 1)
        parts = path.strip().split(".")
        if parts == ["preset"]:
            cfg.preset = text
            continue
        if len(parts) < 2 or parts[0] not in SECTIONS:
            raise ValueError(f"unknown setting {path!r}: sections are {sorted(SECTIONS)}")
        section = getattr(cfg, parts[0])
        names = {f.name for f in dataclasses.fields(section)}
        if parts[1] not in names:
            raise ValueError(f"{parts[0]} has no setting {parts[1]!r}; it has {sorted(names)}")
        value = _parse(text)
        if len(parts) > 2:  # e.g. reward.weights.duty=0 or env.config.ss_duration=600
            target = getattr(section, parts[1])
            for p in parts[2:-1]:
                target = target.setdefault(p, {})
            target[parts[-1]] = value
        else:
            setattr(section, parts[1], value)
    return cfg


def to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def from_dict(d: dict) -> Config:
    return Config(preset=d.get("preset", "custom"),
                  **{name: cls(**d.get(name, {})) for name, cls in SECTIONS.items()})
