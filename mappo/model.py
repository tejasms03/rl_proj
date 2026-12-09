"""Actor and critic (docs/mappo_plan.md §5.1, §5.3).

Actor, per player (one 960 row, or k stacked rows):
    self 58 + ball 13 + context 20 + instructions 91 --LayerNorm--> MLP -> own (128)
    teammates 10 x 47 --LayerNorm--> phi_mate (same weights every row) --masked pool--> 128
    opponents 11 x 28 --LayerNorm--> phi_opp                              --masked pool--> 128
    [own, mates, opps] -> MLP 256 -> 256 -> heads (move 17, speed 3, ball 8, defend 5, power Beta)
Power: one Beta (alpha, beta), or with power_per_kick one pair per kick type (ball choices 1-7,
actions.BALL order). Per kick, pass types start at a short-ish pass (power_init_bias) and the
shot types as the shared layer did; a shared-power checkpoint warm-starts the shot types only
(load_actor_state).

Rows are pooled only where their "active" column is 1 (absent slots are all
zeros, so they never count); an empty set pools to zeros. Pooling is order
invariant. Layout offsets come from outfield.env.observation, never typed in.

Critic, per player: the global state (ball, clock, every player of both teams,
every instruction block) plus agent-specific features by `critic_input`:
    ep  state + slot one-hot
    as  state + own 960 row + slot one-hot
    fp  state + slot one-hot + own self, ball, context and instruction blocks (default)
Player rows of both teams go through one shared encoder, pooled per team on
their "present" column. Death masking (paper App. C.3): a present player who
is off the pitch gets zeros plus his slot one-hot.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from outfield.env import instructions as ins
from outfield.env import observation as ob

N = 11
ROW = ob.ACTOR_SIZE + ins.SIZE                       # 960
OWN_SLICES = [ob.ACTOR_LAYOUT["self"], ob.ACTOR_LAYOUT["ball"], ob.ACTOR_LAYOUT["context"],
              slice(ob.ACTOR_SIZE, ROW)]
OWN_SIZE = sum(s.stop - s.start for s in OWN_SLICES)  # 182
MATES, OPPS = ob.ACTOR_LAYOUT["teammates"], ob.ACTOR_LAYOUT["opponents"]
MATE_ACTIVE = ob.MATE["active"].start
OPP_ACTIVE = ob.OPP["active"].start
SELF_ACTIVE = ob.ACTOR_LAYOUT["self"].start + ob.SELF["active"].start
SELF_HAS_BALL = ob.ACTOR_LAYOUT["self"].start + ob.SELF["has_ball"].start
SHORT_PASS = 1                                        # actions.BALL.index("short_pass")
STATE_LAYOUT, STATE_SIZE = ob.state_layout(ins.SIZE)
GLOBAL_SIZE = ob.STATE_GLOBAL_SIZE
PLAYER_SIZE = ob.STATE_PLAYER_SIZE
PLAYER_PRESENT = ob.STATE_PLAYER["present"].start
assert OWN_SIZE == 182 and ROW == 960 and STATE_SIZE == 2016


# Per-kick power, pair k - 1 for ball choice k (actions.BALL[1:]).
KICK_NAMES = ("short_pass", "high_pass", "long_pass", "shot", "curl_shot", "chip", "through_ball")
PASS_KICKS = (0, 1, 2, 6)
SHOT_KICKS = (3, 4, 5)
# Pass distance per power under kick_power_control (AI_GetPass, AIfunctions.cpp): d0 + span x p.
PASS_DISTANCE = {"short_pass": (3.0, 32.0), "high_pass": (10.0, 50.0), "long_pass": (15.0, 35.0),
                 "through_ball": (3.0, 32.0)}
POWER_INIT_SHORT = 0.2        # short pass starts at 3 + 32 x 0.2 = 9.4 m (Test 1a: 0.1-0.2 arrive and are kept)
BALL_NONE_INIT = 0.9          # reinit ball_head_none: P(none) where every kick is legal
POWER_INIT_CONC = 6.0         # alpha + beta: loose enough to move
POWER_INIT_MIN_ALPHA = 1.1    # alpha = 1 + softplus >= 1: the lowest mean at this concentration is ~0.18


def _softplus_inv(y: float) -> float:
    return math.log(math.expm1(y))


def power_init_means(target_m: float | None = None) -> dict[str, float]:
    """Starting Beta mean per pass type: the power that sends it target_m metres (None: as far
    as a short pass at POWER_INIT_SHORT, 9.4 m), clipped where the type can't go that short
    (high >= 10 m, long >= 15 m) or that far at the means the concentration allows."""
    d0, span = PASS_DISTANCE["short_pass"]
    target = d0 + span * POWER_INIT_SHORT if target_m is None else float(target_m)
    floor = POWER_INIT_MIN_ALPHA / POWER_INIT_CONC
    return {name: max(floor, min(1.0 - floor, (target - a) / b)) for name, (a, b) in PASS_DISTANCE.items()}


def power_init_bias(target_m: float | None = None) -> torch.Tensor:
    """[7, 2] raw (pre-softplus) biases: pass types at power_init_means with concentration
    POWER_INIT_CONC; shot types 0 (alpha = beta = 1 + softplus(0), mean 0.5, as the shared layer)."""
    bias = torch.zeros(len(KICK_NAMES), 2)
    for name, m in power_init_means(target_m).items():
        k = KICK_NAMES.index(name)
        a, b = m * POWER_INIT_CONC, (1.0 - m) * POWER_INIT_CONC
        bias[k] = torch.tensor([_softplus_inv(a - 1.0), _softplus_inv(b - 1.0)])
    return bias


def init_layer(layer: nn.Linear, gain: float = math.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [init_layer(nn.Linear(a, b)), nn.ReLU()]
    return nn.Sequential(*layers)


class SetEncoder(nn.Module):
    """One small network for every row of a set, then masked pooling."""

    def __init__(self, row: int, hidden: int, pool: str = "meanmax", query: int | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(row)
        self.phi = mlp([row, hidden, hidden])
        self.pool, self.out_size = pool, 2 * hidden
        if pool == "attention":
            assert query is not None
            self.q = init_layer(nn.Linear(query, hidden), 1.0)
            self.k = init_layer(nn.Linear(hidden, hidden), 1.0)
            self.v = init_layer(nn.Linear(hidden, 2 * hidden), 1.0)

    def forward(self, rows: torch.Tensor, mask: torch.Tensor, query: torch.Tensor | None = None):
        """rows [B, n, d], mask [B, n] bool -> [B, 2 * hidden]."""
        h = self.phi(self.norm(rows))
        m = mask.unsqueeze(-1).float()
        count = m.sum(1)
        if self.pool == "attention":
            score = (self.k(h) * self.q(query).unsqueeze(1)).sum(-1) / math.sqrt(h.shape[-1])
            score = score.masked_fill(~mask, -1e9)
            w = torch.softmax(score, dim=1) * m.squeeze(-1)
            return (w.unsqueeze(-1) * self.v(h)).sum(1) * (count > 0).float()
        mean = (h * m).sum(1) / count.clamp(min=1.0)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e9).max(1).values
        mx = torch.where(count > 0, mx, torch.zeros_like(mx))  # empty set -> zeros (bug D2)
        return torch.cat([mean, mx], dim=-1)


def split_actor(x: torch.Tensor, k: int):
    """[B, k * 960] -> own [B, k * 182], mates [B, 10, k * 47], opps [B, 11, k * 28],
    mate / opp masks from the newest frame."""
    b = x.shape[0]
    f = x.reshape(b, k, ROW)
    own = torch.cat([f[..., s] for s in OWN_SLICES], dim=-1).reshape(b, k * OWN_SIZE)
    mates = f[..., MATES].reshape(b, k, 10, ob.MATE_SIZE)
    opps = f[..., OPPS].reshape(b, k, N, ob.OPP_SIZE)
    mate_mask = mates[:, -1, :, MATE_ACTIVE] > 0.5
    opp_mask = opps[:, -1, :, OPP_ACTIVE] > 0.5
    mates = mates.permute(0, 2, 1, 3).reshape(b, 10, k * ob.MATE_SIZE)
    opps = opps.permute(0, 2, 1, 3).reshape(b, N, k * ob.OPP_SIZE)
    return own, mates, mate_mask, opps, opp_mask


class Actor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        k = self.k = max(1, int(cfg.stack_frames))
        self.own = nn.Sequential(nn.LayerNorm(k * OWN_SIZE), *mlp([k * OWN_SIZE, cfg.own_hidden]))
        self.mates = SetEncoder(k * ob.MATE_SIZE, cfg.set_hidden, cfg.pool, cfg.own_hidden)
        self.opps = SetEncoder(k * ob.OPP_SIZE, cfg.set_hidden, cfg.pool, cfg.own_hidden)
        width = cfg.own_hidden + self.mates.out_size + self.opps.out_size
        self.trunk = mlp([width, cfg.trunk, cfg.trunk])
        self.heads = nn.ModuleDict({h: init_layer(nn.Linear(cfg.trunk, n), 0.01)
                                    for h, n in (("move", 17), ("speed", 3), ("ball", 8), ("defend", 5))})
        if getattr(cfg, "defer_head", False):
            # Moment policies: 1 = the game's AI plays this player this step (residual default).
            # Starts at P(defer) = defer_init, so a fresh head mostly follows the AI.
            self.heads["defer"] = init_layer(nn.Linear(cfg.trunk, 2), 0.01)
            p = float(getattr(cfg, "defer_init", 0.9))
            with torch.no_grad():
                self.heads["defer"].bias[1] = math.log(p / (1.0 - p))
        self.per_kick = bool(getattr(cfg, "power_per_kick", False))
        self.pass_init_m = getattr(cfg, "pass_init_m", None)
        self.power = init_layer(nn.Linear(cfg.trunk, 2 * len(KICK_NAMES) if self.per_kick else 2), 0.01)
        if self.per_kick:
            with torch.no_grad():
                self.power.bias.copy_(power_init_bias(self.pass_init_m).reshape(-1))
        # Pass exploration (ppo.pass_explore; the runner sets and fades it, 0 = off): for the
        # player on the ball, the ball head becomes (1 - eps) x policy + eps x short pass. It is
        # part of the network's output, so sampling and PPO's log-probabilities agree.
        self.pass_eps = 0.0

    def forward(self, x: torch.Tensor):
        own, mates, mate_mask, opps, opp_mask = split_actor(x, self.k)
        e = self.own(own)
        z = torch.cat([e, self.mates(mates, mate_mask, e), self.opps(opps, opp_mask, e)], dim=-1)
        h = self.trunk(z)
        logits = {name: head(h) for name, head in self.heads.items()}
        if self.pass_eps > 0:
            on_ball = x[..., (self.k - 1) * ROW + SELF_HAS_BALL] > 0.5
            probs = torch.softmax(logits["ball"], dim=-1) * (1.0 - self.pass_eps)
            probs[..., SHORT_PASS] = probs[..., SHORT_PASS] + self.pass_eps
            mixed = torch.log(probs.clamp(min=1e-30))
            logits["ball"] = torch.where(on_ball.unsqueeze(-1), mixed, logits["ball"])
        raw = self.power(h)
        if self.per_kick:
            raw = raw.reshape(*raw.shape[:-1], len(KICK_NAMES), 2)
        ab = 1.0 + nn.functional.softplus(raw)
        return logits, ab[..., 0], ab[..., 1]          # [B] each, or [B, 7] per kick

    def reinit(self, parts) -> list[str]:
        """Give named parts their fresh initialisation: "ball_head" (the ball head's output layer,
        gain 0.01: on-ball choices start near uniform), "ball_head_none" (the same, with the bias
        giving "none" BALL_NONE_INIT where every kick is legal and the 7 kicks the rest equally:
        kicks get tried without a press on most steps near the ball, which broke run 6's play off
        the ball), "power_pass" (per-kick power rows of the pass types: weights as a fresh layer,
        biases power_init_bias). Returns what was done."""
        done = []
        for part in parts:
            if part == "ball_head":
                init_layer(self.heads["ball"], 0.01)
                done.append("ball_head: output layer re-initialised (orthogonal, gain 0.01, zero bias)")
            elif part == "ball_head_none":
                init_layer(self.heads["ball"], 0.01)
                n = self.heads["ball"].out_features
                with torch.no_grad():
                    self.heads["ball"].bias[0] = math.log(BALL_NONE_INIT * (n - 1) / (1.0 - BALL_NONE_INIT))
                done.append(f"ball_head_none: output layer re-initialised (gain 0.01), none {BALL_NONE_INIT:.2f}, "
                            f"each kick {(1.0 - BALL_NONE_INIT) / (n - 1):.3f} where all are legal")
            elif part == "power_pass":
                if not self.per_kick:
                    raise ValueError("reinit power_pass needs model.power_per_kick=True")
                fresh = init_layer(nn.Linear(self.power.in_features, self.power.out_features), 0.01)
                bias = power_init_bias(self.pass_init_m).reshape(-1)
                rows = [2 * k + j for k in PASS_KICKS for j in (0, 1)]
                with torch.no_grad():
                    self.power.weight[rows] = fresh.weight[rows]
                    self.power.bias[rows] = bias[rows]
                done.append("power_pass: " + ", ".join(
                    f"{KICK_NAMES[k]} mean {m:.3f}" for k, m in
                    ((KICK_NAMES.index(n), v) for n, v in power_init_means(self.pass_init_m).items())))
            else:
                raise ValueError(f"unknown reinit part {part!r}: ball_head, ball_head_none, power_pass")
        return done


def load_actor_state(actor: "Actor", state: dict) -> list[str]:
    """Load an actor state dict. A shared-power checkpoint (power layer [2, trunk]) into a
    per-kick actor: its pair goes to the shot types (shot, curl_shot, chip); pass types keep
    their fresh init. Returns what was mapped (empty for a plain load)."""
    log = []
    if "heads.defer.weight" in actor.state_dict() and "heads.defer.weight" not in state:
        # A checkpoint without the defer head (every drill so far) into a moment-policy actor: the
        # head keeps its fresh init (mostly defer).
        state = {**state, **{k: v for k, v in actor.state_dict().items() if k.startswith("heads.defer.")}}
        log.append("defer head: not in the checkpoint, fresh init")
    w = state.get("power.weight")
    if not (actor.per_kick and w is not None and w.shape[0] == 2):
        actor.load_state_dict(state)
        return log
    rest = {k: v for k, v in state.items() if not k.startswith("power.")}
    missing, unexpected = actor.load_state_dict(rest, strict=False)
    assert set(missing) == {"power.weight", "power.bias"} and not unexpected, (missing, unexpected)
    with torch.no_grad():
        for k in SHOT_KICKS:
            actor.power.weight[2 * k:2 * k + 2] = w
            actor.power.bias[2 * k:2 * k + 2] = state["power.bias"]
    return log + [f"power: shared pair -> {', '.join(KICK_NAMES[k] for k in SHOT_KICKS)}; "
                  f"{', '.join(KICK_NAMES[k] for k in PASS_KICKS)} keep the fresh init"]


class Critic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg.critic_input
        assert self.mode in ("ep", "as", "fp"), self.mode
        hid = cfg.set_hidden
        self.glob = nn.Sequential(nn.LayerNorm(GLOBAL_SIZE), *mlp([GLOBAL_SIZE, hid]))
        self.players = SetEncoder(PLAYER_SIZE, hid)           # both teams, shared weights
        self.instr = SetEncoder(ins.SIZE, hid)                # our instruction blocks
        own = {"ep": 0, "as": ROW, "fp": OWN_SIZE}[self.mode]
        self.own = nn.Sequential(nn.LayerNorm(own), *mlp([own, cfg.own_hidden])) if own else None
        width = hid + 2 * self.players.out_size + self.instr.out_size + N + (cfg.own_hidden if own else 0)
        self.body = mlp([width, cfg.critic_hidden, cfg.critic_hidden])
        self.out = init_layer(nn.Linear(cfg.critic_hidden, 1), 1.0)

    def forward(self, state: torch.Tensor, row: torch.Tensor, slot: torch.Tensor, alive: torch.Tensor):
        """state [B, 2016], row [B, 960] (the player's newest actor row), slot [B]
        long, alive [B] bool -> normalised value [B]."""
        live = alive.float().unsqueeze(-1)
        state = state * live
        row = row * live
        g = state[:, STATE_LAYOUT["global"]]
        ours = state[:, STATE_LAYOUT["ours"]].reshape(-1, N, PLAYER_SIZE)
        theirs = state[:, STATE_LAYOUT["theirs"]].reshape(-1, N, PLAYER_SIZE)
        blocks = state[:, STATE_LAYOUT["instructions"]].reshape(-1, N, ins.SIZE)
        ours_mask = ours[..., PLAYER_PRESENT] > 0.5
        theirs_mask = theirs[..., PLAYER_PRESENT] > 0.5
        parts = [self.glob(g), self.players(ours, ours_mask), self.players(theirs, theirs_mask),
                 self.instr(blocks, ours_mask), nn.functional.one_hot(slot.long(), N).float()]
        if self.mode == "as":
            parts.append(self.own(row))
        elif self.mode == "fp":
            parts.append(self.own(torch.cat([row[:, s] for s in OWN_SLICES], dim=-1)))
        return self.out(self.body(torch.cat(parts, dim=-1))).squeeze(-1)
