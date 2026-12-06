"""The game's AI's commands -> labels for our five heads (imitation / DAgger).

    heads = heads_from_commands(prev, now)            # pure: [11, 7] before and after a step
    tracker = BurstTracker(n_envs)                     # DAgger: per game and player, across steps
    out = tracker.update(present, infos, done)         # labels + which heads to train on

Commands come from `info["commands"]` (OutfieldEnv.step(..., teacher=...)), i.e.
`get_last_commands("left")`, columns COMMAND_COLUMNS, engine frame. Left team only.

Label rules (imitation brief §2.1; cut-offs are proposals, checked on the velocity histogram):
    move    0 if velocity < V_IDLE, else direction_index(dir_x, dir_y). No flip: for the left
            team the engine's (dir_x, dir_y) is already our team frame, +y up.
    speed   sprint if velocity >= V_SPRINT, close_control if V_DRIBBLE_LO <= v < V_DRIBBLE_HI,
            else walk. Unused where the command doesn't use its movement (use_movement 0).
    ball    a kick only on the step a new choice was made (n_choices went up) and its type is
            short_pass / long_pass / high_pass / shot; else none. Unused on new choices of
            header, deflect, trap, catch, interfere, trip, special (no head for them).
    defend  sliding on a new sliding choice, else none.
Never labelled (no engine equivalent): curl_shot, chip, through_ball, pressure, team_pressure,
keeper_rush. Power has no label.

DAgger by mixed control (the AI only reports what it chose for players it played): a row of
player i at step t is labelled only if
    1. the trainer requested the teacher for i at t        info["teacher_requested"]
    2. builtin_ai was actually sent                        info["teacher_handed"]
    3. the engine confirms the AI chose                    external == 0
    4. this burst has had a fresh AI choice (this step or earlier; before that the command
       is still the student's own),
and never on an episode's first step (no previous commands). The ball head is also unused
for KICK_SKIP steps after a teacher kick choice (the label is sticky; brief trap 3.10).
The row is the observation the trainer held before env.step; the label is the commands that
step returned (trap 3.4).
"""

from __future__ import annotations

import numpy as np

from outfield.env.actions import BALL, DEFEND, SPEED, direction_index

N = 11
COMMAND_COLUMNS = ("function_type", "use_movement", "dir_x", "dir_y", "velocity", "n_choices",
                   "external")
FUNCTION_TYPES = ("none", "movement", "ball_control", "trap", "short_pass", "long_pass",
                  "high_pass", "header", "shot", "deflect", "catch", "interfere", "trip", "sliding",
                  "special")
FT = {name: k for k, name in enumerate(FUNCTION_TYPES)}
FT_COL, USE_MOVE_COL, DX_COL, DY_COL, VEL_COL, N_COL, EXT_COL = range(7)

V_IDLE = 1.0
V_DRIBBLE_LO, V_DRIBBLE_HI = 2.5, 4.25
V_SPRINT = 6.5
KICK_SKIP = 10                       # steps (1 s, the adapter's kick wind-up)

KICK_TYPES = {"short_pass": "short_pass", "long_pass": "long_pass", "high_pass": "high_pass",
              "shot": "shot"}        # engine type -> BALL label
NO_BALL_HEAD = ("header", "deflect", "trap", "catch", "interfere", "trip", "special")
TRAINED_HEADS = ("move", "speed", "ball", "defend")


def heads_from_commands(prev: np.ndarray, now: np.ndarray, ai_rows: np.ndarray | None = None
                        ) -> dict[str, np.ndarray]:
    """prev, now: [11, 7] commands before and after one step. ai_rows: bool[11], the rows the
    game's AI played (default: all); they must have external == 0, and `use` is False
    elsewhere. Returns move, speed, ball, defend (int[11]), use ({head: bool[11]}), new
    (bool[11]) and kick (bool[11], a new kick choice of a labelled type)."""
    prev, now = np.asarray(prev, np.float32), np.asarray(now, np.float32)
    assert prev.shape == now.shape == (N, 7), (prev.shape, now.shape)
    rows = np.ones(N, bool) if ai_rows is None else np.asarray(ai_rows, bool)
    assert (now[rows, EXT_COL] == 0).all(), "a row the AI did not choose (external = 1)"
    ft = now[:, FT_COL].astype(int)
    vel = now[:, VEL_COL]
    new = now[:, N_COL] > prev[:, N_COL]

    move = np.zeros(N, int)
    for i in np.flatnonzero(vel >= V_IDLE):
        move[i] = direction_index(float(now[i, DX_COL]), float(now[i, DY_COL]))
    speed = np.full(N, SPEED.index("walk"))
    speed[vel >= V_SPRINT] = SPEED.index("sprint")
    speed[(vel >= V_DRIBBLE_LO) & (vel < V_DRIBBLE_HI)] = SPEED.index("close_control")

    ball = np.zeros(N, int)
    kick = np.zeros(N, bool)
    for name, label in KICK_TYPES.items():
        hit = new & (ft == FT[name])
        ball[hit] = BALL.index(label)
        kick |= hit
    defend = np.where(new & (ft == FT["sliding"]), DEFEND.index("sliding"), 0)

    no_ball = new & np.isin(ft, [FT[n] for n in NO_BALL_HEAD])
    use = {"move": rows.copy(),
           "speed": rows & (now[:, USE_MOVE_COL] > 0.5),
           "ball": rows & ~no_ball,
           "defend": rows.copy()}
    return {"move": move, "speed": speed, "ball": ball, "defend": defend, "use": use,
            "new": new, "kick": kick}


class BurstTracker:
    """Per game and player DAgger bookkeeping across steps: the open teacher burst (steps since
    it was requested, when it was first handed to the AI, whether the AI has made a fresh
    choice in it yet), steps since the player's last teacher kick, the previous commands and
    the ball owner when the burst was requested. Finished bursts are reported as records."""

    def __init__(self, n_envs: int, check: bool = True):
        self.E, self.check = n_envs, check
        shape = (n_envs, N)
        self.in_burst = np.zeros(shape, bool)
        self.burst_step = np.full(shape, -1)          # steps since the request, this burst
        self.handed_step = np.full(shape, -1)         # burst_step of the first hand-off
        self.fresh_step = np.full(shape, -1)          # burst_step of the first fresh AI choice
        self.burst_fresh = np.zeros(shape, bool)
        self.owned_at_request = np.zeros(shape, bool)
        self.first_label = [[None] * N for _ in range(n_envs)]   # (burst_step, owned, ball)
        self.since_kick = np.full(shape, 10_000)
        self.prev_cmd = np.zeros((n_envs, N, 7), np.float32)
        self.has_prev = np.zeros(n_envs, bool)
        self.finished: list[dict] = []

    def _close(self, k: int, i: int) -> None:
        if self.in_burst[k, i]:
            h, f = self.handed_step[k, i], self.fresh_step[k, i]
            first = self.first_label[k][i]
            self.finished.append({
                "steps": int(self.burst_step[k, i] + 1),
                "handoff_delay": int(h) if h >= 0 else None,
                "fresh_delay": int(f - h) if f >= 0 and h >= 0 else None,
                "owned_at_request": bool(self.owned_at_request[k, i]),
                "first_label_step": first[0] if first else None,
                "first_label_owned": first[1] if first else None,
                "first_label_ball": first[2] if first else None})
        self.in_burst[k, i] = False
        self.burst_step[k, i] = self.handed_step[k, i] = self.fresh_step[k, i] = -1
        self.burst_fresh[k, i] = self.owned_at_request[k, i] = False
        self.first_label[k][i] = None

    def _reset_game(self, k: int) -> None:
        for i in range(N):
            self._close(k, i)
        self.since_kick[k] = 10_000
        self.has_prev[k] = False

    def update(self, present: np.ndarray, infos: list[dict], done: np.ndarray,
               exclude: np.ndarray | None = None) -> dict:
        """present: bool[E, 11] of the observation the actions were chosen on; infos: the
        step's infos (with the teacher keys); done: terminated | truncated, bool[E];
        exclude: bool[E, 11] hand-offs that are not DAgger requests (set pieces handed to the
        AI): still checked by the guarantee, never a burst, never labelled.
        Returns {head: int[E, 11]} labels, valid {head: bool[E, 11]}, row (any head valid)
        and the per-row provenance fields requested, handed, external, fresh_now,
        burst_step."""
        E = self.E
        assert len(infos) == E
        req_raw = np.stack([np.asarray(f["teacher_requested"], bool) for f in infos])
        req = req_raw & ~(np.zeros_like(req_raw) if exclude is None else np.asarray(exclude, bool))
        handed = np.stack([np.asarray(f["teacher_handed"], bool) for f in infos])
        cmds = np.stack([np.asarray(f["commands"], np.float32) for f in infos])
        out_slots = np.asarray(present, bool).copy()
        out_slots[:, 0] = False                       # the keeper is never a student here
        ext = cmds[..., EXT_COL]
        if self.check:
            bad = (out_slots & handed & (ext != 0)) | (out_slots & ~handed & (ext != 1))
            assert not bad.any(), f"hand-off guarantee broken at {np.argwhere(bad).tolist()}"
            assert not (handed & ~req_raw).any(), "handed without a request"

        labels = {h: np.zeros((E, N), int) for h in TRAINED_HEADS}
        valid = {h: np.zeros((E, N), bool) for h in TRAINED_HEADS}
        fresh_now = np.zeros((E, N), bool)
        bstep = np.full((E, N), -1)
        for k in range(E):
            # Open / advance / close bursts on the request flag.
            for i in range(N):
                if req[k, i] and out_slots[k, i]:
                    if not self.in_burst[k, i]:
                        self.in_burst[k, i] = True
                        self.burst_step[k, i] = 0
                        self.owned_at_request[k, i] = tuple(infos[k]["owner_before"]) == (0, i)
                    else:
                        self.burst_step[k, i] += 1
                    if handed[k, i] and self.handed_step[k, i] < 0:
                        self.handed_step[k, i] = self.burst_step[k, i]
                elif self.in_burst[k, i]:
                    self._close(k, i)
            bstep[k] = self.burst_step[k]
            self.since_kick[k] += 1
            if not self.has_prev[k]:
                self.prev_cmd[k] = cmds[k]
                self.has_prev[k] = True
                if done[k]:
                    self._reset_game(k)
                continue
            ai = out_slots[k] & handed[k] & req[k] & (ext[k] == 0)
            h = heads_from_commands(self.prev_cmd[k], cmds[k], ai_rows=ai)
            fresh = h["new"] & ai
            fresh_now[k] = fresh
            for i in np.flatnonzero(fresh & ~self.burst_fresh[k]):
                self.burst_fresh[k, i] = True
                self.fresh_step[k, i] = self.burst_step[k, i]
            ok = ai & self.burst_fresh[k]
            skip_ball = self.since_kick[k] <= KICK_SKIP
            for head in TRAINED_HEADS:
                labels[head][k] = h[head]
                valid[head][k] = ok & h["use"][head]
            valid["ball"][k] &= ~skip_ball
            self.since_kick[k, h["kick"] & ai] = 0
            any_row = ok & np.any([valid[x][k] for x in TRAINED_HEADS], axis=0)
            owner = tuple(infos[k]["owner_before"])
            for i in np.flatnonzero(any_row):
                if self.first_label[k][i] is None:
                    self.first_label[k][i] = (int(self.burst_step[k, i]), owner == (0, i),
                                              BALL[labels["ball"][k, i]] if valid["ball"][k, i]
                                              else None)
            self.prev_cmd[k] = cmds[k]
            if done[k]:
                self._reset_game(k)
        row = np.any([valid[h] for h in TRAINED_HEADS], axis=0)
        return {"labels": labels, "valid": valid, "row": row, "requested": req, "handed": handed,
                "external": ext.astype(np.int8), "fresh_now": fresh_now,
                "burst_step": bstep}

    def pop_finished(self) -> list[dict]:
        out, self.finished = self.finished, []
        return out
