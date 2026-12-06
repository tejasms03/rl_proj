"""DAgger with the game's built-in AI as teacher, by mixed control (no engine change).

    python -m mappo.dagger --init runs/3v2_attack/<run>/checkpoint.pt --scene 11v11 \\
        --betas 1.0 0.5 0.3 0.2 0.2 0.2 --matches 8 --out runs/dagger/<name>

The engine reports the AI's command only for players it actually plays, so the student plays
and each outfield player is handed to the AI in short bursts (OutfieldEnv.step(teacher=...));
the AI's choices in a burst are the labels for the states the student led it into.

Per iteration i, with teacher share beta_i:
  1. collect `--matches` full matches (fresh seeds env.seed * 1000 + ...). The student samples.
     A burst is requested per student step with probability beta / (burst * (1 - beta));
     beta = 1: the AI plays every outfield player all match (plain behaviour cloning data).
       off-ball burst: `--burst` steps from the first real hand-off;
       on-ball burst (he has the ball at the first hand-off): until the AI chooses a kick or
       he loses the ball, at most `--burst-ball` steps;
     set pieces (game_mode != 0) are always the AI's and never labelled (dagger_eval).
     Labels: imitate_labels.BurstTracker (requested, handed, external 0, burst fresh).
  2. aggregate the labelled rows with every earlier iteration's (`--max-rows`: drop
     movement-only rows of the oldest iterations first; kick rows are always kept);
  3. train the actor on all of it: masked cross-entropy per head (move, speed, ball, defend;
     power has no label), Adam. Split by match id % 8: 6 is the calibration set, 7 the test
     set, the rest is trained on;
  4. choose the kick decision's operating point on the calibration set (`--threshold f1`: a
     shift of the ball head's 'none' logit with the best F1 of 'any kick', apply_ball_shift;
     training always continues from the unshifted weights), report label metrics on the test
     set, play a student-only evaluation on the `iter` seeds (dagger_eval.paired_eval,
     greedy, set pieces to the AI) and save checkpoint_iter<i>.pt, shift included.
The ball head weights kick labels by `--kick-weight` (default 100) on rows where a kick is
allowed (a weighted mean); 1 is the plain loss. Kicks are ~0.2% of rows, and unweighted the
copy never kicked (run 4). `--carrier-weight W` weights the move and speed loss the same way
on rows within NEAR_CARRIER_M of their ball carrier while they have it (the AI closes down by
movement; the copy imitated it worst there). Each iteration's rows are saved to <out>/data/iter<i>.npz;
`--retrain <out>/data` replays the same aggregation schedule on them without collecting;
`--epochs 0` collects and saves only; `--matches-first` sets iteration 0's matches.
At the end every iteration's actor is scored on the final calibration set; the lowest
weighted label loss becomes checkpoint.pt / actor.pt (actor trained and shifted, critic and
value norm the --init ones), then the original and the chosen actor play the same `final`
matches (`--final-matches`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import torch

from mappo import dagger_eval as de
from mappo import imitate_labels as il
from mappo.distributions import ActionDist
from outfield.env import instructions as ins
from outfield.env import observation as ob

N = 11
HEADS = il.TRAINED_HEADS
STICKY_COLS = slice(ob.ACTOR_LAYOUT["self"].start + ob.SELF["sticky"].start,
                    ob.ACTOR_LAYOUT["self"].start + ob.SELF["sticky"].stop)
SPRINT_COL = STICKY_COLS.start + 8     # actions.STICKY order: 8 directions, sprint, dribble, ...
DRIBBLE_COL = STICKY_COLS.start + 9
MEMORY_COLS = slice(ob.ACTOR_SIZE + ins.MANAGER_SIZE, ob.ACTOR_SIZE + ins.MANAGER_SIZE + 3)
PASS = (1, 2, 3)     # BALL indices: short, high, long pass
SHOT = 4
HOLDOUT_EVERY = 8    # match id % 8: CAL_ID calibration, TEST_ID test, the rest trained
CAL_ID, TEST_ID = 6, 7
WAIT_MAX = 20        # a request that gets no hand-off within this many steps is dropped


# --- the burst scheduler ------------------------------------------------------------------

class Scheduler:
    """Which players the trainer hands to the AI next step, per game and player."""

    def __init__(self, n_envs: int, beta: float, burst: int, burst_ball: int, rng):
        self.E, self.beta, self.B, self.BB, self.rng = n_envs, beta, burst, burst_ball, rng
        self.p = 1.0 if beta >= 1 else beta / (burst * (1 - beta))
        self.active = np.zeros((n_envs, N), bool)
        self.since = np.full((n_envs, N), -1)       # steps since the first hand-off
        self.kind = np.zeros((n_envs, N), int)      # 1 off-ball, 2 on-ball
        self.wait = np.zeros((n_envs, N), int)
        self.stats = {"off_ball": 0, "on_ball": 0, "on_ball_kick": 0, "on_ball_lost": 0,
                      "on_ball_cap": 0, "no_handoff": 0, "set_piece_cut": 0}

    def request(self, present, set_piece) -> np.ndarray:
        """bool[E, 11]: DAgger requests for the next step (set pieces excluded)."""
        free = present.copy()
        free[:, 0] = False
        free &= ~set_piece
        cut = self.active & set_piece
        self.stats["set_piece_cut"] += int(cut.sum())
        self._end(cut)
        if self.beta >= 1:
            self.active = free.copy()
        else:
            start = free & ~self.active & (self.rng.random(free.shape) < self.p)
            self.active |= start
        self.active &= free
        return self.active.copy()

    def _end(self, rows):
        self.active[rows] = False
        self.since[rows] = -1
        self.kind[rows] = 0
        self.wait[rows] = 0

    def after_step(self, infos, kick_now, done):
        if self.beta >= 1:
            for k in np.flatnonzero(done):
                self._end(np.eye(self.E, dtype=bool)[k][:, None] & np.ones(N, bool))
            return
        for k, info in enumerate(infos):
            handed, before, after = info["teacher_handed"], tuple(info["owner_before"]), tuple(info["owner"])
            for i in np.flatnonzero(self.active[k]):
                if self.since[k, i] < 0:
                    if handed[i]:
                        self.since[k, i] = 0
                        self.kind[k, i] = 2 if before == (0, i) else 1
                        self.stats["on_ball" if self.kind[k, i] == 2 else "off_ball"] += 1
                    else:
                        self.wait[k, i] += 1
                        if self.wait[k, i] >= WAIT_MAX:
                            self.stats["no_handoff"] += 1
                            self._end((np.arange(self.E)[:, None] == k) & (np.arange(N) == i))
                        continue
                else:
                    self.since[k, i] += 1
                end = None
                if self.kind[k, i] == 1 and self.since[k, i] + 1 >= self.B:
                    end = "off"
                elif self.kind[k, i] == 2:
                    lost = after[0] == 1 or (after[0] == 0 and after[1] != i)
                    if kick_now[k, i]:
                        end = "on_ball_kick"
                    elif lost:
                        end = "on_ball_lost"
                    elif self.since[k, i] + 1 >= self.BB:
                        end = "on_ball_cap"
                if end is not None:
                    if end != "off":
                        self.stats[end] += 1
                    self._end((np.arange(self.E)[:, None] == k) & (np.arange(N) == i))
            if done[k]:
                self._end((np.arange(self.E)[:, None] == k) & np.ones(N, bool))


# --- the dataset ----------------------------------------------------------------------------

class Dataset:
    FIELDS = ("x", "label", "valid", "mask_move", "mask_speed", "mask_ball", "mask_defend",
              "match", "iteration", "burst_step", "set_piece", "step", "slot")

    def __init__(self):
        self.parts: list[dict] = []

    def add(self, part: dict) -> None:
        if len(part["x"]):
            self.parts.append(part)

    def __len__(self):
        return sum(len(p["x"]) for p in self.parts)

    def cap(self, max_rows: int, rng) -> int:
        """Drop movement-only rows, oldest iteration first, until at most max_rows. Returns
        the number dropped."""
        dropped = 0
        for p in self.parts:
            over = len(self) - max_rows
            if over <= 0:
                break
            kick = p["valid"][:, 2] & (p["label"][:, 2] > 0)
            movable = np.flatnonzero(~kick)
            drop = rng.choice(movable, size=min(over, len(movable)), replace=False)
            keep = np.ones(len(p["x"]), bool)
            keep[drop] = False
            for f in self.FIELDS:
                p[f] = p[f][keep]
            dropped += len(drop)
        return dropped

    def arrays(self) -> dict:
        return {f: np.concatenate([p[f] for p in self.parts]) for f in self.FIELDS}


# --- collection ---------------------------------------------------------------------------

def collect(cfg, policy, seeds: list[int], beta: float, args, rng, iteration: int,
            match_base: int) -> tuple[dict, dict]:
    """Play one full match per seed, student sampled, teacher bursts at share beta.
    Returns the labelled rows and the iteration's collection statistics."""
    from mappo.runner import alive_of, make_envs
    E = len(seeds)
    envs = make_envs(cfg, E, seeds)
    tracker = il.BurstTracker(E)
    sched = Scheduler(E, beta, args.burst, args.burst_ball, rng)
    rows = {f: [] for f in Dataset.FIELDS}
    st = {"steps": 0, "player_steps": 0, "requested": 0, "handed": 0, "set_piece_handed": 0,
          "labelled": 0, "valid": {h: 0 for h in HEADS}, "mask_conflicts": {h: 0 for h in HEADS},
          "labels": {h: {} for h in HEADS}, "goals_for": 0, "goals_against": 0}
    shift = {"labelled": [np.zeros(16), 0], "student": [np.zeros(16), 0]}
    t0 = time.time()
    try:
        obs = envs.reset(seeds=seeds)
        live = np.ones(E, bool)
        mode = np.zeros(E, int)
        last_speed = np.full((E, N), -1)              # the teacher's speed label one step ago
        t_step = 0                                    # step of the match (all start together)
        while live.any():
            present = obs["present"] & live[:, None]
            outfield = present.copy()
            outfield[:, 0] = False
            set_piece = outfield & (mode != 0)[:, None]
            req = sched.request(present, set_piece)
            teacher = req | set_piece
            alive = alive_of(obs["actor"], obs["present"])
            acts, _, _ = policy.act(obs["actor"], obs["state"], obs["masks"], obs["present"], alive,
                                    greedy=False)
            nxt, rewards, term, trunc, infos = envs.step(acts, teacher=teacher)
            done = (term | trunc) & live
            out = tracker.update(present, infos, done, exclude=set_piece)
            kick_now = out["fresh_now"] & (out["labels"]["ball"] > 0)
            sched.after_step(infos, kick_now, done)

            valid = {h: out["valid"][h].copy() for h in HEADS}
            for h in HEADS:
                m = obs["masks"][h]
                lab = out["labels"][h]
                allowed = np.take_along_axis(m, lab[..., None], -1)[..., 0]
                bad = valid[h] & ~allowed
                st["mask_conflicts"][h] += int(bad.sum())
                valid[h] &= allowed
            row = np.any([valid[h] for h in HEADS], axis=0) & live[:, None]
            n = int(row.sum())
            if n:
                k_idx = np.nonzero(row)[0]
                # Input shift (brief trap 3.6): a hand-off releases held buttons, so on every
                # labelled row sprint / dribble read 0, while the student playing holds them.
                # Rebuild them as the student would hold them: from the teacher's speed label
                # one step earlier (the current one on a burst's first labelled row).
                x = obs["actor"][row].copy()
                held = np.where(last_speed >= 0, last_speed, out["labels"]["speed"])[row]
                x[:, SPRINT_COL] = held == 1
                x[:, DRIBBLE_COL] = held == 2
                rows["x"].append(x.astype(np.float16))
                rows["label"].append(np.stack([out["labels"][h][row] for h in HEADS], 1).astype(np.int8))
                rows["valid"].append(np.stack([valid[h][row] for h in HEADS], 1))
                for h in HEADS:
                    rows[f"mask_{h}"].append(obs["masks"][h][row])
                rows["match"].append((match_base + k_idx).astype(np.int32))
                rows["iteration"].append(np.full(n, iteration, np.int16))
                rows["burst_step"].append(out["burst_step"][row].astype(np.int16))
                rows["set_piece"].append(np.zeros(n, bool))
                rows["step"].append(np.full(n, t_step, np.int16))
                rows["slot"].append(np.nonzero(row)[1].astype(np.int8))
                cols = np.concatenate([x[:, STICKY_COLS], x[:, MEMORY_COLS]], 1)
                shift["labelled"][0] += cols.sum(0)
                shift["labelled"][1] += n
                for h in HEADS:
                    st["valid"][h] += int(valid[h][row].sum())
                    vals, cnt = np.unique(out["labels"][h][valid[h] & row], return_counts=True)
                    for v, c in zip(vals, cnt):
                        st["labels"][h][int(v)] = st["labels"][h].get(int(v), 0) + int(c)
            last_speed = np.where(valid["speed"] & row, out["labels"]["speed"], -1)
            student = outfield & ~teacher
            if student.any():
                cols = np.concatenate([obs["actor"][student][:, STICKY_COLS],
                                       obs["actor"][student][:, MEMORY_COLS]], 1)
                shift["student"][0] += cols.sum(0)
                shift["student"][1] += int(student.sum())
            st["steps"] += int(live.sum())
            st["player_steps"] += int(outfield.sum())
            st["requested"] += int(out["requested"][outfield].sum())
            st["handed"] += int((out["handed"] & ~set_piece)[outfield].sum())
            st["set_piece_handed"] += int((out["handed"] & set_piece)[outfield].sum())
            st["labelled"] += n
            g = rewards["goal"][:, 1]
            st["goals_for"] += int(((g > 0) & live).sum())
            st["goals_against"] += int(((g < 0) & live).sum())
            for k in range(E):
                mode[k] = int(infos[k]["game_mode"])
            live &= ~done
            obs = nxt
            t_step += 1
    finally:
        envs.close()
    st["seconds"] = time.time() - t0
    st["teacher_share"] = st["handed"] / max(1, st["player_steps"])
    st["scheduler"] = sched.stats
    st["bursts"] = _burst_summary(tracker.pop_finished())
    means = {k: (v[0] / max(1, v[1])) for k, v in shift.items()}
    names = [f"sticky_{i}" for i in range(13)] + ["mem_0", "mem_1", "mem_2"]
    st["input_shift"] = {nm: [round(float(means["labelled"][j]), 4), round(float(means["student"][j]), 4)]
                         for j, nm in enumerate(names)}
    st["input_shift_max"] = float(np.abs(means["labelled"] - means["student"]).max())
    part = {f: (np.concatenate(v) if v else np.zeros((0,) + _shape(f), _dtype(f)))
            for f, v in rows.items()}
    return part, st


def _shape(f):
    return {"x": (ob.ACTOR_SIZE + ins.SIZE,), "label": (4,), "valid": (4,), "mask_move": (17,),
            "mask_speed": (3,), "mask_ball": (8,), "mask_defend": (5,)}.get(f, ())


def _dtype(f):
    return {"x": np.float16, "label": np.int8, "valid": bool, "match": np.int32,
            "iteration": np.int16, "burst_step": np.int16, "step": np.int16,
            "slot": np.int8}.get(f, bool)


def _burst_summary(recs: list[dict]) -> dict:
    def stat(xs):
        xs = np.array([x for x in xs if x is not None], float)
        if not len(xs):
            return {"n": 0}
        return {"mean": float(xs.mean()), "median": float(np.median(xs)),
                "p90": float(np.percentile(xs, 90)), "n": int(len(xs))}
    owned = [r for r in recs if r["owned_at_request"]]
    return {"n": len(recs), "request_to_handoff": stat(r["handoff_delay"] for r in recs),
            "handoff_to_fresh": stat(r["fresh_delay"] for r in recs),
            "no_handoff": sum(r["handoff_delay"] is None for r in recs),
            "no_fresh": sum(r["fresh_delay"] is None for r in recs),
            "owned_at_request": len(owned),
            "owned_first_label_while_owning": sum(bool(r["first_label_owned"]) for r in owned),
            "owned_first_label_kick": sum(r["first_label_ball"] not in (None, "none") for r in owned)}


# --- training and label metrics ---------------------------------------------------------------

BALL_NAMES = ("none", "short_pass", "high_pass", "long_pass", "shot")   # BALL[0:5]; 5-7 never labelled
KICKS = (1, 2, 3, 4)


def _batch(d: dict, idx: np.ndarray, device):
    x = torch.from_numpy(d["x"][idx].astype(np.float32)).to(device)
    masks = {h: torch.from_numpy(d[f"mask_{h}"][idx]).to(device) for h in HEADS}
    lab = torch.from_numpy(d["label"][idx].astype(np.int64)).to(device)
    val = torch.from_numpy(d["valid"][idx]).to(device)
    return x, masks, lab, val


def _logp(actor, x, masks):
    logits, a, b = actor(x)
    return ActionDist(logits, masks, a, b).logp


NEAR_CARRIER_M = 15.0          # rows within this of their ball carrier, while they have it
_OWNER = slice(ob.ACTOR_LAYOUT["ball"].start + ob.BALL["owner"].start,
               ob.ACTOR_LAYOUT["ball"].start + ob.BALL["owner"].stop)
_OPP0 = ob.ACTOR_LAYOUT["opponents"].start
_OPP_HAS_BALL, _OPP_DIST = ob.OPP["has_ball"].start, ob.OPP["dist"].start


def near_carrier(x):
    """bool[n] (numpy or torch, as x): the possession memory says they have the ball (owner
    one-hot index 1), one of them has it (opponent row has_ball) and this player is within
    NEAR_CARRIER_M of him. x: actor rows [n, >= ACTOR_SIZE]."""
    n = x.shape[0]
    opp = x[:, _OPP0:_OPP0 + N * ob.OPP_SIZE].reshape(n, N, ob.OPP_SIZE)
    close = (opp[..., _OPP_HAS_BALL] > 0.5) & (opp[..., _OPP_DIST] * ob.DIST_SCALE <= NEAR_CARRIER_M)
    return (x[:, _OWNER].argmax(1) == 1) & close.any(1)


def carrier_weights(x: torch.Tensor, carrier_weight: float) -> torch.Tensor:
    """Per-row weight of the move and speed heads: carrier_weight near their carrier, else 1."""
    w = torch.ones(x.shape[0], device=x.device)
    if carrier_weight != 1.0:
        w[near_carrier(x)] = float(carrier_weight)
    return w


def ball_weights(label_ball: torch.Tensor, mask_ball: torch.Tensor, kick_weight: float) -> torch.Tensor:
    """Per-row weight of the ball head: kick_weight where a kick is allowed (eligible) and the
    label is a kick, else 1. Rows without an allowed kick have one legal choice: no loss."""
    eligible = mask_ball[:, 1:].any(-1)
    kick = (label_ball >= 1) & (label_ball <= 4)
    w = torch.ones(label_ball.shape, device=label_ball.device)
    w[eligible & kick] = float(kick_weight)
    return w


def head_losses(logp: dict, lab: torch.Tensor, val: torch.Tensor, masks: dict,
                kick_weight: float, carrier_w: torch.Tensor | None = None) -> dict:
    """Mean NLL per head over valid rows; the ball head is a weighted mean (ball_weights), and
    so are move and speed when carrier_w (carrier_weights) is given."""
    out = {}
    for j, h in enumerate(HEADS):
        nll = -logp[h].gather(-1, lab[:, j:j + 1]).squeeze(-1)
        w = val[:, j].float()
        if h == "ball":
            w = w * ball_weights(lab[:, j], masks["ball"], kick_weight)
        elif h in ("move", "speed") and carrier_w is not None:
            w = w * carrier_w
        out[h] = (nll * w).sum() / w.sum().clamp(min=1.0)
    return out


def train(actor, opt, d: dict, idx: np.ndarray, epochs: int, batch: int, max_grad_norm: float,
          rng, device, kick_weight: float = 1.0, progress: str | None = None,
          epoch_hook=None, carrier_weight: float = 1.0) -> dict:
    """progress: a prefix; if given, prints each epoch's mean training loss. epoch_hook(ep):
    called after each epoch (e.g. calibration metrics)."""
    actor.train()
    losses = []
    for ep in range(epochs):
        n0, t0 = len(losses), time.time()
        perm = rng.permutation(idx)
        for s in range(0, len(perm), batch):
            x, masks, lab, val = _batch(d, perm[s:s + batch], device)
            cw = carrier_weights(x, carrier_weight) if carrier_weight != 1.0 else None
            loss = sum(head_losses(_logp(actor, x, masks), lab, val, masks, kick_weight, cw).values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            opt.step()
            losses.append(loss.item())
        if progress:
            print(f"{progress} epoch {ep + 1}/{epochs}  train loss {np.mean(losses[n0:]):.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        if epoch_hook is not None:
            epoch_hook(ep)
            actor.train()
    actor.eval()
    return {"train_loss_last_epoch": float(np.mean(losses[-max(1, len(losses) // max(1, epochs)):]))
            if losses else None, "batches": len(losses)}


# --- the kick decision's operating point ------------------------------------------------------

SHIFT_GRID = np.round(np.arange(-4.0, 10.0 + 1e-9, 0.25), 2)
TOLERANCE = (3, 5)                     # steps, for tolerant kick precision / recall


@torch.no_grad()
def apply_ball_shift(actor, s: float) -> None:
    """The kick decision's operating point: the ball head's 'none' logit is s below the trained
    one (s > 0: more kicks). Greedy play then kicks iff the best allowed kick logit beats
    none - s; sampling shifts the same way. Folded into the layer's bias, so a saved
    checkpoint carries it and nothing else needs to know. Replaces any earlier shift."""
    bias = actor.heads["ball"].bias
    if not hasattr(actor, "_ball_none_trained"):
        actor._ball_none_trained = bias[0].item()
    bias[0] = actor._ball_none_trained - float(s)
    actor.ball_shift = float(s)


@torch.no_grad()
def remove_ball_shift(actor) -> None:
    """Back to the trained bias, exactly (training always runs on it)."""
    if hasattr(actor, "_ball_none_trained"):
        actor.heads["ball"].bias[0] = actor._ball_none_trained
        del actor._ball_none_trained
    actor.ball_shift = 0.0


def adopt_ball_shift(actor, s: float) -> None:
    """Declare that the loaded weights already carry shift s (a saved checkpoint_iter)."""
    actor._ball_none_trained = actor.heads["ball"].bias[0].item() + float(s)
    actor.ball_shift = float(s)


def f1_at(margin: np.ndarray, y: np.ndarray, s: float) -> float:
    pred = margin + s > 0
    tp, npred, nlab = int((pred & y).sum()), int(pred.sum()), int(y.sum())
    return 2 * tp / (npred + nlab) if npred + nlab else 0.0


def choose_shift(margin: np.ndarray, y: np.ndarray, grid: np.ndarray = SHIFT_GRID) -> tuple[float, np.ndarray]:
    """The shift with the best F1 of 'any kick' at the exact step (ties: the smallest |s|).
    margin: best allowed kick logit - none logit per row; y: the row's label is a kick."""
    f1 = np.array([f1_at(margin, y, s) for s in grid])
    cands = grid[f1 == f1.max()]
    return float(cands[np.argmin(np.abs(cands))]), f1


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    return (cum - (cnt - 1) / 2.0)[inv]


def roc_auc(score: np.ndarray, y: np.ndarray) -> float | None:
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return None
    r = _avg_ranks(np.asarray(score, float))
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def pr_auc(score: np.ndarray, y: np.ndarray) -> float | None:
    """Average precision (rows in descending score order)."""
    y = np.asarray(y, bool)
    if not y.any():
        return None
    o = np.argsort(-np.asarray(score, float), kind="mergesort")
    tp = np.cumsum(y[o])
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y[o]).sum() / y.sum())


def tolerant_pr(pred_keys: list, lab_keys: list, k: int) -> dict:
    """A predicted kick counts if the same player (match, slot) has a labelled kick within
    +-k steps, and the other way round for recall."""
    lab, pred = set(lab_keys), set(pred_keys)
    hit_p = sum(any((m, s, t + dt) in lab for dt in range(-k, k + 1)) for m, s, t in pred_keys)
    hit_l = sum(any((m, s, t + dt) in pred for dt in range(-k, k + 1)) for m, s, t in lab_keys)
    return {"precision": hit_p / len(pred_keys) if pred_keys else None,
            "recall": hit_l / len(lab_keys) if lab_keys else None}


def _pr(tp: int, npred: int, nlab: int) -> dict:
    return {"precision": tp / npred if npred else None, "recall": tp / nlab if nlab else None,
            "tp": tp, "predicted": npred, "labelled": nlab}


def kick_report(conf: np.ndarray) -> dict:
    """conf[label, pred]: labels none, short, high, long, shot (rows); predictions the same plus
    'other' (curl shot, chip, through ball) as column 5. Eligible ball rows only."""
    out = {"eligible_rows": int(conf.sum()),
           "confusion": {"labels": list(BALL_NAMES), "predictions": list(BALL_NAMES) + ["other"],
                         "counts": conf.astype(int).tolist()}}
    pred_kick = conf[:, 1:].sum(0)                 # per predicted class 1..5
    lab_kick = conf[1:, :].sum(1)                  # per labelled class 1..4
    out["kick_rate"] = {"predicted": float(pred_kick.sum() / max(1, conf.sum())),
                        "labelled": float(lab_kick.sum() / max(1, conf.sum()))}
    for name, cls in (("pass", [1, 2, 3]), ("shot", [4])):
        out[name] = _pr(int(conf[np.ix_(cls, cls)].sum()), int(conf[:, cls].sum()),
                        int(conf[cls, :].sum()))
    # Any kick predicted (including 'other') on a row whose label is any kick.
    out["any_kick"] = _pr(int(conf[1:5, 1:6].sum()), int(conf[:, 1:6].sum()), int(conf[1:5, :].sum()))
    for k in KICKS:
        out[BALL_NAMES[k]] = _pr(int(conf[k, k]), int(conf[:, k].sum()), int(conf[k, :].sum()))
    return out


@torch.no_grad()
def label_metrics(actor, d: dict, idx: np.ndarray, device, kick_weight: float = 1.0,
                  batch: int = 4096, shift: float = 0.0, choose: bool = False,
                  carrier_weight: float = 1.0) -> dict:
    """Label loss (unweighted, and with the training's ball and carrier weighting) and accuracy
    per head; move within one sector; move / speed accuracy on rows near their carrier
    (near_carrier). On eligible ball rows (ball label valid and a kick allowed): the
    kick decision at operating point `shift` (apply_ball_shift; `choose`: pick it on these
    rows by F1, choose_shift), its confusion with precision / recall / F1, threshold-free
    ROC-AUC and PR-AUC of p(kick), and tolerant precision / recall within TOLERANCE steps.
    The actor must be unshifted (the loss is the trained one's)."""
    actor.eval()
    acc = {h: [0.0, 0, 0] for h in HEADS}           # loss sum, correct, count
    wsum = {h: [0.0, 0.0] for h in ("move", "speed", "ball")}   # weighted NLL, weight
    near = [0, 0]
    nc = {"move": [0, 0], "move_within_1": [0, 0], "speed": [0, 0]}  # near-carrier correct, count
    margin, pk, pcls, ycls, rows = [], [], [], [], []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        x, masks, lab, val = _batch(d, b, device)
        logp = _logp(actor, x, masks)
        carr = near_carrier(x)
        cw = carrier_weights(x, carrier_weight)
        for j, h in enumerate(HEADS):
            v = val[:, j]
            if not v.any():
                continue
            nll = -logp[h].gather(-1, lab[:, j:j + 1]).squeeze(-1)
            pred = logp[h].argmax(-1)
            right = pred == lab[:, j]
            acc[h][0] += float(nll[v].sum())
            acc[h][1] += int(right[v].sum())
            acc[h][2] += int(v.sum())
            if h in ("move", "speed"):
                w = v.float() * cw
                wsum[h][0] += float((nll * w).sum())
                wsum[h][1] += float(w.sum())
                vc = v & carr
                nc[h][0] += int(right[vc].sum())
                nc[h][1] += int(vc.sum())
            if h == "move":
                p, l = pred.cpu().numpy(), lab[:, j].cpu().numpy()
                dd = (p - l) % 16
                ok = np.where((p == 0) | (l == 0), p == l, (dd == 0) | (dd == 1) | (dd == 15))
                vn, vcn = v.cpu().numpy(), (v & carr).cpu().numpy()
                near[0] += int(ok[vn].sum())
                near[1] += int(vn.sum())
                nc["move_within_1"][0] += int(ok[vcn].sum())
                nc["move_within_1"][1] += int(vcn.sum())
            if h == "ball":
                w = v.float() * ball_weights(lab[:, j], masks["ball"], kick_weight)
                wsum[h][0] += float((nll * w).sum())
                wsum[h][1] += float(w.sum())
                elig = v & masks["ball"][:, 1:].any(-1)
                lp = logp[h][elig]
                best_kick, kcls = lp[:, 1:].max(-1)
                margin.append((best_kick - lp[:, 0]).cpu().numpy())
                pk.append((1 - lp[:, 0].exp()).cpu().numpy())
                pcls.append(np.minimum(kcls.cpu().numpy() + 1, 5))
                ycls.append(lab[elig, j].cpu().numpy())
                rows.append(b[elig.cpu().numpy()])
    out = {"loss": {h: a[0] / max(1, a[2]) for h, a in acc.items()},
           "accuracy": {h: a[1] / max(1, a[2]) for h, a in acc.items()},
           "rows": {h: a[2] for h, a in acc.items()},
           "move_within_1": near[0] / max(1, near[1])}
    out["loss_total"] = float(sum(out["loss"].values()))
    out["loss_weighted"] = {h: a[0] / max(1.0, a[1]) for h, a in wsum.items()}
    out["loss_ball_weighted"] = out["loss_weighted"]["ball"]
    out["loss_total_weighted"] = (out["loss_total"] - sum(out["loss"][h] for h in wsum)
                                  + sum(out["loss_weighted"].values()))
    out["near_carrier"] = {k: (c / n if n else None) for k, (c, n) in nc.items()}
    out["near_carrier"]["rows"] = nc["move"][1]
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)  # noqa: E731
    margin, pk = cat(margin, np.float32), cat(pk, np.float32)
    pcls, ycls, rows = cat(pcls, np.int64), cat(ycls, np.int64), cat(rows, np.int64)
    y = (ycls >= 1) & (ycls <= 4)
    if choose:
        shift, _ = choose_shift(margin, y)
    kick_now = margin + shift > 0
    conf = np.zeros((5, 6), np.int64)
    np.add.at(conf, (ycls, np.where(kick_now, pcls, 0)), 1)
    k = out["kicks"] = kick_report(conf)
    k["shift"] = float(shift)
    k["f1"] = f1_at(margin, y, shift)
    k["roc_auc"], k["pr_auc"] = roc_auc(pk, y), pr_auc(pk, y)
    k["base_rate"] = float(y.mean()) if len(y) else None
    if len(rows) and (d["step"][rows] >= 0).all():
        keys = list(zip(d["match"][rows].tolist(), d["slot"][rows].tolist(), d["step"][rows].tolist()))
        pk_keys = [keys[j] for j in np.flatnonzero(kick_now)]
        lab_keys = [keys[j] for j in np.flatnonzero(y)]
        k["tolerant"] = {t: tolerant_pr(pk_keys, lab_keys, t) for t in TOLERANCE}
    return out


# --- saved data -------------------------------------------------------------------------------

def save_part(folder: Path, iteration: int, part: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"iter{iteration}.npz"
    np.savez(path, **part)
    return path


def load_parts(folder: Path) -> list[dict]:
    files = sorted(folder.glob("iter*.npz"), key=lambda f: int(f.stem[4:]))
    assert files, f"no iter*.npz in {folder}"
    parts = []
    for f in files:
        with np.load(f) as z:
            n = len(z["x"])
            # step / slot were added 2026-12-05; older data gets -1.
            parts.append({k: (z[k] if k in z.files else np.full(n, -1, _dtype(k)))
                          for k in Dataset.FIELDS})
    return parts


# --- the loop -------------------------------------------------------------------------------

def split_matches(match: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train, calibration, test) row masks by match id % HOLDOUT_EVERY: CAL_ID chooses the
    kick shift and the iteration, TEST_ID is reported, the rest is trained on."""
    r = np.asarray(match) % HOLDOUT_EVERY
    return (r != CAL_ID) & (r != TEST_ID), r == CAL_ID, r == TEST_ID


def _kick_line(m: dict) -> str:
    k = m["kicks"]
    f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    tol = k.get("tolerant", {}).get(TOLERANCE[0], {})
    return (f"shift {k['shift']:+.2f}  F1 {k['f1']:.3f}  ROC {f(k['roc_auc'])}  PR-AUC {f(k['pr_auc'])} "
            f"(base {f(k['base_rate'])})  pass P/R {f(k['pass']['precision'])}/{f(k['pass']['recall'])} "
            f"({k['pass']['predicted']} pred, {k['pass']['labelled']} lab)  "
            f"±{TOLERANCE[0]} P/R {f(tol.get('precision'))}/{f(tol.get('recall'))}  "
            f"shot P/R {f(k['shot']['precision'])}/{f(k['shot']['recall'])}  "
            f"kick rate pred/lab {k['kick_rate']['predicted']:.3f}/{k['kick_rate']['labelled']:.3f}  "
            f"move {m['accuracy']['move']:.2f} (±1 {m['move_within_1']:.2f})  near carrier move "
            f"{f(m['near_carrier']['move'])} (±1 {f(m['near_carrier']['move_within_1'])}) speed "
            f"{f(m['near_carrier']['speed'])}")


def _fit(a, cfg, runner, opt, data: Dataset, rng, i: int, out: Path, iter_seeds) -> dict:
    """Train on everything gathered so far (unshifted), choose the kick shift on the
    calibration matches, report on the test matches, then the optional per-iteration
    evaluation and checkpoint_iter<i>.pt (both with the shift applied)."""
    d = data.arrays()
    # Recount on the stored rows: labels inside their masks and no set pieces (the
    # request / hand-off / external / fresh conditions are asserted per step by BurstTracker).
    assert not d["set_piece"].any()
    for j, h in enumerate(HEADS):
        ok = np.take_along_axis(d[f"mask_{h}"], d["label"][:, j:j + 1].astype(np.int64), 1)[:, 0]
        assert (ok | ~d["valid"][:, j]).all(), f"{h}: a valid label outside its mask"
    tr_idx, cal_idx, te_idx = (np.flatnonzero(m) for m in split_matches(d["match"]))
    for x, y in ((tr_idx, cal_idx), (tr_idx, te_idx), (cal_idx, te_idx)):
        assert not set(d["match"][x]) & set(d["match"][y])
    actor, dev, choose = runner.actor, runner.device, a.threshold == "f1"
    remove_ball_shift(actor)                         # train the trained weights, not the operating point
    print(f"iter {i}: training on {len(tr_idx)} rows ({len(cal_idx)} calibration, {len(te_idx)} test)",
          flush=True)
    hook = None
    if a.epoch_report:
        def hook(ep):
            m = label_metrics(actor, d, cal_idx, dev, a.kick_weight, choose=choose,
                              carrier_weight=a.carrier_weight)
            print(f"iter {i}: epoch {ep + 1} calibration loss {m['loss_total']:.3f} (weighted "
                  f"{m['loss_total_weighted']:.3f})  {_kick_line(m)}", flush=True)
    tst = train(actor, opt, d, tr_idx, a.epochs, a.batch, cfg.ppo.max_grad_norm, rng, dev,
                a.kick_weight, progress=f"iter {i}:", epoch_hook=hook, carrier_weight=a.carrier_weight)
    cal = label_metrics(actor, d, cal_idx, dev, a.kick_weight, choose=choose,
                        carrier_weight=a.carrier_weight)
    s = cal["kicks"]["shift"]
    test = label_metrics(actor, d, te_idx, dev, a.kick_weight, shift=s, carrier_weight=a.carrier_weight)
    apply_ball_shift(actor, s)
    ev = None
    if a.eval_matches:
        print(f"iter {i}: evaluating on {a.eval_matches} matches (shift {s:+.2f})", flush=True)
        ev = de.summary(de.paired_eval(cfg, iter_seeds, runner.policy, greedy=True, n_envs=a.envs))
    runner.save(out / f"checkpoint_iter{i}.pt")
    return {"rows_total": len(data), "rows_train": len(tr_idx), "rows_calibration": len(cal_idx),
            "rows_test": len(te_idx), "ball_shift": s, "train": tst, "calibration": cal,
            "test": test, "eval": ev}


def _line(i, beta, row) -> str:
    cal, test = row["calibration"], row["test"]
    msg = (f"iter {i} beta {beta:.2f}  rows {row['rows_total']:7d}  calibration loss "
           f"{cal['loss_total']:.3f} (weighted {cal['loss_total_weighted']:.3f})  test: {_kick_line(test)}")
    if row["eval"]:
        e = row["eval"]
        msg += (f"  | eval GD {e['gd']['mean']:+.2f} ± {e['gd']['se']:.2f}  passes "
                f"{e['totals']['pass_requests']}/{e['totals']['pass_strikes']}/{e['totals']['passes_completed']}"
                f"  shots {e['totals']['shot_requests']}")
    return msg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", required=True)
    p.add_argument("--retrain", type=Path, default=None,
                   help="a saved data folder (<run>/data): replay its iterations' training, no collection")
    p.add_argument("--scene", default="11v11", choices=("3v2", "11v11"))
    p.add_argument("--betas", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.2, 0.2, 0.2])
    p.add_argument("--matches", type=int, default=8, help="matches collected per iteration")
    p.add_argument("--matches-first", type=int, default=None,
                   help="matches collected in iteration 0 (default: --matches)")
    p.add_argument("--burst", type=int, default=8)
    p.add_argument("--burst-ball", type=int, default=40)
    p.add_argument("--epochs", type=int, default=4, help="0: collect and save only")
    p.add_argument("--epoch-report", action="store_true",
                   help="calibration metrics after every epoch")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--kick-weight", type=float, default=100.0,
                   help="ball-head weight of kick labels on rows where a kick is allowed (1 = unweighted)")
    p.add_argument("--carrier-weight", type=float, default=1.0,
                   help=f"move / speed loss weight on rows within {NEAR_CARRIER_M:.0f} m of their ball "
                        "carrier while they have it (1 = off)")
    p.add_argument("--threshold", default="f1", choices=("f1", "none"),
                   help="f1: the kick shift with the best calibration F1 (apply_ball_shift); none: argmax")
    p.add_argument("--max-rows", type=int, default=2_500_000)
    p.add_argument("--eval-matches", type=int, default=8, help="per iteration; 0 skips")
    p.add_argument("--final-matches", type=int, default=32, help="0 skips the final comparison")
    p.add_argument("--envs", type=int, default=8, help="parallel games in evaluation")
    p.add_argument("--seed", type=int, default=0, help="scheduler, subsampling and shuffling")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = a.out or Path("runs/dagger") / f"{stamp}_{a.scene}"
    out.mkdir(parents=True, exist_ok=True)
    cfg, runner = de.load_runner(a.init, scene=a.scene)
    assert cfg.model.stack_frames == 1
    parts = None
    counts = match_counts(len(a.betas), a.matches, a.matches_first)
    if a.retrain is not None:
        parts = load_parts(a.retrain)
        meta = json.loads((a.retrain / "meta.json").read_text())
        a.betas = meta["betas"][:len(parts)]
        counts = meta.get("matches_per_iteration", [meta["matches"]] * len(meta["betas"]))[:len(parts)]
        assert a.scene == meta["scene"], "retrain in the scene the data was collected in"
        # Train and evaluate under the kick mask the rows were collected with (the saved
        # masks are that one); data from before 2026-12-05 has the earlier, loose mask.
        cfg.env.strict_kick_mask = bool(meta.get("strict_kick_mask", False))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(int)
    n_collect = int(sum(counts))
    assert n_collect <= 1000, "collection seeds must stay inside env.seed * 1000 + [0, 1000)"
    assert parts is not None or a.epochs > 0 or (a.eval_matches == 0 and a.final_matches == 0), \
        "--epochs 0 collects only: set --eval-matches 0 --final-matches 0"
    de.assert_disjoint(cfg, n_collect)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    device = runner.device
    actor, policy = runner.actor, runner.policy
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=cfg.ppo.adam_eps)
    setup = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
             "mode": "retrain" if parts else "dagger",
             "scenario": cfg.env.scenario, "env_config": cfg.env.config,
             "ai_on_ball": cfg.env.ai_on_ball, "sampler": cfg.env.sampler,
             "strict_kick_mask": cfg.env.strict_kick_mask,
             "set_pieces": "game AI, unlabelled", "model": C_to_dict(cfg)["model"],
             "max_grad_norm": cfg.ppo.max_grad_norm, "adam_eps": cfg.ppo.adam_eps,
             "label_cutoffs": {"V_IDLE": il.V_IDLE, "V_DRIBBLE": [il.V_DRIBBLE_LO, il.V_DRIBBLE_HI],
                               "V_SPRINT": il.V_SPRINT, "KICK_SKIP": il.KICK_SKIP},
             "ball_weighting": f"kick labels x{a.kick_weight} where a kick is allowed; weighted mean",
             "carrier_weighting": (f"move / speed x{a.carrier_weight} within {NEAR_CARRIER_M} m of their "
                                   "carrier while they have it; weighted mean"),
             "kick_threshold": ("ball 'none' logit shifted by the calibration-F1 shift (grid "
                                f"{SHIFT_GRID[0]}..{SHIFT_GRID[-1]})" if a.threshold == "f1" else "argmax"),
             "split": f"match id % {HOLDOUT_EVERY}: {CAL_ID} calibration (shift, iteration choice), "
                      f"{TEST_ID} test (reported), the rest trained",
             "matches_per_iteration": counts,
             "seeds": {"collect": [cfg.env.seed * 1000, cfg.env.seed * 1000 + n_collect - 1],
                       "iter": de.seed_list("iter", a.eval_matches)[::max(1, a.eval_matches - 1)],
                       "final": [de.SEEDS["final"], de.SEEDS["final"] + a.final_matches - 1]}}
    (out / "config.json").write_text(json.dumps(setup, indent=2))
    log = open(out / "metrics.jsonl", "a")

    def write(row):
        log.write(json.dumps(row, default=float) + "\n")
        log.flush()

    iter_seeds = de.seed_list("iter", a.eval_matches)
    if a.eval_matches:
        t0 = time.time()
        base = de.summary(de.paired_eval(cfg, iter_seeds, policy, greedy=True, n_envs=a.envs))
        write({"iteration": -1, "what": "student before training", "eval": base,
               "seconds": time.time() - t0})
        print(f"before: GD {base['gd']['mean']:+.2f} ± {base['gd']['se']:.2f}", flush=True)
    if parts is None:
        (out / "data").mkdir(parents=True, exist_ok=True)
        (out / "data" / "meta.json").write_text(json.dumps({
            "scene": a.scene, "betas": a.betas, "matches": a.matches, "matches_per_iteration": counts,
            "burst": a.burst, "burst_ball": a.burst_ball, "collect_seeds": setup["seeds"]["collect"],
            "label_cutoffs": setup["label_cutoffs"], "fields": list(Dataset.FIELDS),
            "strict_kick_mask": cfg.env.strict_kick_mask,
            "x": "actor rows (float16); sprint / dribble bits rebuilt from the teacher's previous "
                 "speed label", "init": a.init}, indent=2))

    data = Dataset()
    shifts = []
    for i, beta in enumerate(a.betas):
        t0 = time.time()
        cst = None
        if parts is None:
            seeds = collect_seeds(cfg.env.seed, starts[i], counts[i])
            print(f"iter {i}: collecting {counts[i]} matches at beta {beta:.2f}", flush=True)
            part, cst = collect(cfg, policy, seeds, beta, a, rng, i, match_base=int(starts[i]))
            save_part(out / "data", i, part)
            kicks = sum(c for v, c in cst["labels"]["ball"].items() if 1 <= v <= 4)
            print(f"iter {i}: collected {len(part['x'])} rows, {kicks} kick labels, mask conflicts "
                  f"{cst['mask_conflicts']}, teacher share {cst['teacher_share']:.2f}, "
                  f"{cst['seconds']:.0f}s", flush=True)
        else:
            part = parts[i]
        if a.epochs == 0:
            write({"iteration": i, "beta": beta, "collect": cst, "rows_new": len(part["x"]),
                   "seconds": time.time() - t0})
            continue
        data.add(part)
        dropped = data.cap(a.max_rows, rng)
        row = {"iteration": i, "beta": beta, "collect": cst, "rows_new": len(part["x"]),
               "rows_dropped": dropped, **_fit(a, cfg, runner, opt, data, rng, i, out, iter_seeds)}
        row["seconds"] = time.time() - t0
        shifts.append(row["ball_shift"])
        write(row)
        print(_line(i, beta, row) + f"  {row['seconds']:.0f}s", flush=True)
    if a.epochs == 0:
        log.close()
        print(f"collected only; data in {out / 'data'}", flush=True)
        return

    # Pick the iteration by the training objective (weighted label loss of the unshifted
    # actor) on the final calibration set (every iteration's calibration matches).
    d = data.arrays()
    _, cal_m, te_m = split_matches(d["match"])
    cal_idx, te_idx = np.flatnonzero(cal_m), np.flatnonzero(te_m)

    def load_iter(i):
        sd = torch.load(out / f"checkpoint_iter{i}.pt", map_location=device, weights_only=False)
        actor.load_state_dict(sd["actor"])
        adopt_ball_shift(actor, shifts[i])
        remove_ball_shift(actor)

    scores, unweighted = [], []
    for i in range(len(a.betas)):
        load_iter(i)
        lm = label_metrics(actor, d, cal_idx, device, a.kick_weight, carrier_weight=a.carrier_weight)
        scores.append(lm["loss_total_weighted"])
        unweighted.append(lm["loss_total"])
    best = int(np.argmin(scores))
    load_iter(best)
    final = {"iteration": "final", "calibration_weighted_loss_by_iteration": scores,
             "calibration_loss_by_iteration": unweighted, "ball_shift_by_iteration": shifts,
             "chosen": best, "chosen_ball_shift": shifts[best],
             "chosen_calibration": label_metrics(actor, d, cal_idx, device, a.kick_weight, shift=shifts[best],
                                                 carrier_weight=a.carrier_weight),
             "chosen_test": label_metrics(actor, d, te_idx, device, a.kick_weight, shift=shifts[best],
                                          carrier_weight=a.carrier_weight)}
    apply_ball_shift(actor, shifts[best])
    runner.save(out / "checkpoint.pt")
    runner.export_actor(out / "actor.pt")
    setup["chosen"] = {"iteration": best, "ball_shift": shifts[best]}
    (out / "config.json").write_text(json.dumps(setup, indent=2))
    print(f"chose iteration {best} (shift {shifts[best]:+.2f}); test: {_kick_line(final['chosen_test'])}",
          flush=True)
    if a.final_matches:
        seeds = de.seed_list("final", a.final_matches)
        print(f"final comparison on {a.final_matches} matches (chosen, then the original)", flush=True)
        chosen = de.paired_eval(cfg, seeds, policy, greedy=True, n_envs=a.envs)
        _, orig = de.load_runner(a.init, scene=a.scene)
        original = de.paired_eval(cfg, seeds, orig.policy, greedy=True, n_envs=a.envs)
        final.update({"final_chosen": de.summary(chosen), "final_original": de.summary(original),
                      "final_chosen_minus_original_gd": de.paired(chosen, original, "gd")})
        fc, fo = final["final_chosen"], final["final_original"]
        print(f"final ({a.final_matches} matches): chosen GD {fc['gd']['mean']:+.2f}, "
              f"original {fo['gd']['mean']:+.2f}, paired diff "
              f"{final['final_chosen_minus_original_gd']['mean']:+.2f} ± "
              f"{final['final_chosen_minus_original_gd']['se']:.2f}; chosen passes "
              f"{fc['totals']['pass_requests']}/{fc['totals']['pass_strikes']}/{fc['totals']['passes_completed']}",
              flush=True)
    write(final)
    log.close()
    print(f"wrote {out / 'checkpoint.pt'} and {out / 'actor.pt'}", flush=True)


def match_counts(n_iter: int, matches: int, matches_first: int | None) -> list[int]:
    return [matches if matches_first is None else matches_first] + [matches] * (n_iter - 1)


def collect_seeds(env_seed: int, start: int, count: int) -> list[int]:
    """Iteration seeds: env.seed * 1000 + the matches collected before it + j (never shared)."""
    return [env_seed * 1000 + int(start) + j for j in range(count)]


def C_to_dict(cfg):
    from mappo import config as C
    return C.to_dict(cfg)


if __name__ == "__main__":
    main()
