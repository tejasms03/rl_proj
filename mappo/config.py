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
    n_envs: int = 8
    seed: int = 1                     # training game k uses seed * 1000 + k
    ai_on_ball: bool = False
    fetch_first_touch: float = 0.0    # attack drills: share of episodes in which our nearest player is
                                      # walked to the ball until we first have it (True = 1, False = 0)
    keeper: str = "builtin"           # "builtin" (the game's AI) or "agent"
    sampler: bool = False             # the wrapper's random-duty sampler
    difficulty: float = 0.05          # opponent level for ss_* scenes (config key ss_difficulty)
    config: dict = field(default_factory=dict)   # extra OutfieldEnv engine / scene options
    reseed: bool = True               # OutfieldEnv(reseed=): a new engine seed per game (False = as
                                      # before 2026-12-02, e.g. to reproduce older evaluations)
    strict_kick_mask: bool = True     # OutfieldEnv(strict_kick_mask=): kicks only on one's own or a
                                      # loose ball (False = the mask before 2026-12-05)
    set_pieces_ai: bool = False       # OutfieldEnv(set_pieces_ai=): outfield players to the game's AI
                                      # during set pieces (game_mode != 0); rows come back overridden
    scenarios: list = field(default_factory=list)   # one scene per game (mixed drill + match);
                                      # cycled over n_envs; empty = `scenario` for all
    mask_rules: list = field(default_factory=list)   # OutfieldEnv(mask_rules=): actions.RULES names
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
    entropy_ball: float = 0.0         # extra bonus on the ball head, averaged only over rows where
                                      # a kick is allowed (elsewhere "none" is its only choice)
    entropy_defend: float = 0.0       # the same for the defend head, over rows with a defend choice
    critic_warmup: int = 0            # first N updates: critic and value norm only, actor not stepped
    critic_warmup_ev: float = 0.0     # > 0: after critic_warmup, keep the actor frozen until the mean
                                      # explained variance of the last 10 updates reaches this...
    critic_warmup_max: int = 0        # ...or this many updates have passed (then release anyway)
    kl_ref: float = 0.0               # weight of KL(initial actor || actor) on actor rows, categorical
                                      # heads (anchors a fine-tune to the copy it starts from)
    kl_ref_heads: list = field(default_factory=lambda: ["move", "speed", "ball", "defend"])
                                      # heads kl_ref covers (drop one whose reference is degenerate)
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
    init_parts: list = field(default_factory=lambda: ["actor", "critic", "value_norm"])
                                      # which of them init_from loads (the rest start fresh)
    head_priors: dict = field(default_factory=dict)
                                      # {head: [p per choice]}: after the warm start, that head's output
                                      # layer is re-initialised (weights ~0, bias = log p), so it starts
                                      # at these probabilities (renormalised over the legal choices)
    save_every: int = 0               # updates; also keep checkpoint_u<n>.pt every n (0 = never)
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


def _parse(text: str):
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
