"""OutfieldEnv: the wrapper O1 (outfield), G (keeper) and M2 (manager) train on.

    env = OutfieldEnv("11_vs_11_easy_stochastic", seed=1)
    obs = env.reset()
    obs, rewards, terminated, truncated, info = env.step(actions, instructions=None)

Our team is the left team, against the game's AI. All our players are
controlled (the engine assigns players to agents in a fixed order only when
every player is controlled); slot 0, the keeper, is left to the game's AI
unless keeper="agent"; ai_slots=(1, ..., 10) leaves those outfield slots to the
game's AI too (their steps come back overridden, their masks allow only option 0). Shapes are always 11 rows: drills with fewer players
pad with zero rows and `obs["present"]` False.

Interface (docs/env_wrapper.md):
  obs["actor"]     float32[11, 960]  869 base (observation.py) + 91 instruction block
  obs["state"]     float32[S]        the critic's global state
  obs["present"]   bool[11]
  obs["masks"]     {head: bool[11, n]} for move (17), speed (3), ball (8), defend (5)
  actions          {"move","speed","ball","defend": int[11], "power": float[11]}
  instructions     float32[11, 85] or None (None = the built-in sampler, if any)
  rewards          {"score": float32[11], and one float32[11] per key of rewards.KEYS} (rewards.py);
                   the trainer weights and fades them
  info             overridden bool[11], executed {head: bool[11]},
                   duty_ok / duty_strict float32[11] (1 met,
                   0 not, NaN doesn't apply), duty_active int[11], duty_target
                   float32[11, 2] (duties.py), kicks (events), outcome, plan, raw.
                   outcome (None until the episode ends): goal_for, goal_against, time,
                   out_of_play (any stoppage), lost_ball, won_ball; defend drills
                   (ss_*_defend) also foul: see _defend_outcome
"""

from __future__ import annotations

import numpy as np

import gfootball.env as football_env

from outfield.config import TRAINING_CONFIG
from outfield.env import actions as act
from outfield.env import duties as du
from outfield.env import instructions as ins
from outfield.env import observation as ob
from outfield.env import rewards as rw
from outfield.env.possession import Possession
from outfield.env.scenarios import (counts, ends_on_possession_change, is_defend_drill, is_full_match,
                                    is_midfield_drill)

N = 11
OBS_SIZE = ob.ACTOR_SIZE + ins.SIZE
STATE_LAYOUT, STATE_SIZE = ob.state_layout(ins.SIZE)
assert OBS_SIZE == 960

_ENGINE_TICKS: int | None = None  # one engine setting per process (docs/CONTEXT.md §7.7)


class OutfieldEnv:
    def __init__(self, scenario: str = "11_vs_11_easy_stochastic", seed: int = 0, *,
                 ai_on_ball: bool = True, fetch_first_touch: float = 0.0, no_dribble: bool = False,
                 keeper: str = "builtin",
                 sampler: ins.Sampler | None | str = "default", render: bool = False,
                 config: dict | None = None, keeper_check=None, ai_slots=()):
        global _ENGINE_TICKS
        assert keeper in ("builtin", "agent")
        self.scenario, self.seed, self.render = scenario, seed, render
        self.config = {**TRAINING_CONFIG, **(config or {})}
        ticks = int(self.config.get("physics_steps_per_frame", 10))
        if _ENGINE_TICKS is not None and _ENGINE_TICKS != ticks:
            raise RuntimeError(
                f"this process already ran the engine at {_ENGINE_TICKS} ticks per step; a second "
                f"setting ({ticks}) would silently keep the first. Use another process.")
        _ENGINE_TICKS = ticks
        self.n_left, self.n_right = counts(scenario)
        self.defend_drill = is_defend_drill(scenario)
        # An attack drill: one of our attacks per episode, over when they have the ball.
        self.attack_drill = not self.defend_drill and ends_on_possession_change(scenario)
        self.midfield_drill = is_midfield_drill(scenario)
        self.present = np.zeros(N, bool)
        self.present[:self.n_left] = True
        self.keeper_agent = keeper == "agent"
        self.ai_slots = tuple(sorted(set(ai_slots)))
        assert all(1 <= i < N for i in self.ai_slots), "ai_slots: outfield slots 1-10 (use keeper= for slot 0)"
        self.adapter = act.Adapter(ai_on_ball=ai_on_ball, keeper_agent=self.keeper_agent,
                                   fetch_first_touch=False, no_dribble=no_dribble, ai_slots=self.ai_slots)
        # Share of episodes (drawn per reset) in which our nearest player is walked to the
        # ball until we first have it (actions.Adapter); True = 1.0, False = 0.0.
        self.fetch_p = float(fetch_first_touch)
        self._fetch_rng = np.random.default_rng([seed, 4242])
        self.sampler = ins.Sampler(seed) if sampler == "default" else sampler
        self.encoder = ob.Encoder(self.config.get("pitch_condition", "normal"))
        self.possession = Possession()
        self.memory = ins.Memory()
        self.duties = du.DutyChecker(keeper_check)
        self.reward_terms = rw.RewardTerms(self.config.get("on_target_range_m"),
                                           self.config.get("hurry_tau_s"),
                                           self.config.get("shaping_gamma"),
                                           self.config.get("no_shot_range_m"),
                                           self.config.get("on_target_box_m"))
        self._env = None
        self._env_seed = None

    # --- lifecycle -------------------------------------------------------------------------

    def _make(self, seed: int):
        if self._env is not None:
            self._env.close()
        self._env = football_env.create_environment(
            self.scenario, representation="raw", render=self.render,
            number_of_left_players_agent_controls=self.n_left,
            number_of_right_players_agent_controls=0,
            other_config_options={**self.config, "game_engine_random_seed": seed})
        self._env_seed = seed

    def reset(self, seed: int | None = None) -> dict:
        """seed: replay that exact game (a fresh engine); None: the next game
        of this engine, on a new engine seed drawn from a generator started
        from the env's seed (reproducible run to run). Without that the engine
        replayed the identical game on every reset (2026-12-02)."""
        if self._env is None or seed is not None:
            self._make(self.seed if seed is None else seed)
            self._seed_rng = np.random.default_rng(self._env_seed)
        else:
            next_seed = int(self._seed_rng.integers(1, 2**31 - 1))
            cfg = self._env.unwrapped._config
            cfg["game_engine_random_seed"] = next_seed
            # GRF sets which team the engine processes first from the seed's parity, but only
            # once per engine; in tight races (keeper vs striker) that order decides the
            # winner, so follow each game's seed as upstream intends for a fresh engine.
            cfg["reverse_team_processing"] = bool(next_seed % 2)
        raw_list = self._env.reset()
        actives = [int(o["active"]) for o in raw_list]
        assert actives == list(range(self.n_left)), f"agent i must control player i, got {actives}"
        self.raw_list = raw_list
        self.steps = 0
        self.score = tuple(raw_list[0]["score"])
        self.possession.reset()
        self.possession(raw_list[0])
        self.memory.reset()
        self.adapter.reset()
        if seed is not None:
            self._fetch_rng = np.random.default_rng([seed, 4242])
        self.adapter.fetch_first_touch = bool(self.fetch_p >= 1.0 or
                                              (self.fetch_p > 0.0 and self._fetch_rng.random() < self.fetch_p))
        self.duties.reset()
        self.touched = int(raw_list[0]["ball_owned_team"]) == 0
        self.reward_terms.reset(raw_list[0])
        if self.sampler is not None:
            self.sampler.reset(None if seed is None else seed)
        us = np.zeros((N, 2), np.float32)
        us[:self.n_left] = np.asarray(raw_list[0]["left_team"])[:, :2] * ob.METRES
        self.formation = us  # hold-zone / shape anchors: where everyone starts
        self.manager_part = np.zeros((N, ins.MANAGER_SIZE), np.float32)
        self.plan_name = None
        self._last_obs = self._observe(pressed=[None] * N, instructions=None)
        return self._last_obs

    # --- moment policies (docs/policies/CONTRACT.md) ---------------------------------------

    @property
    def policy_slots(self) -> tuple[int, ...]:
        """Outfield slots (1-10) that take actions from the caller (not left to the game's AI)."""
        return tuple(i for i in range(1, N) if i not in self.ai_slots)

    def set_policy_slots(self, slots) -> dict[str, np.ndarray]:
        """From the next step, exactly these outfield slots (1-10) take actions from the caller;
        every other outfield slot is played by the game's AI (as `ai_slots`). `()` hands all
        back. Callable any number of times inside a game; the keeper is unchanged. A player
        handed back while winding up a kick finishes it first (at most 1 s, actions.Adapter).
        Returns the masks for the next step (also in `self.masks`): the observation returned
        by the last step still has the old ones."""
        slots = {int(s) for s in slots}
        assert all(1 <= s < N for s in slots), f"policy slots: outfield slots 1-10, got {sorted(slots)}"
        self.ai_slots = tuple(i for i in range(1, N) if i not in slots)
        self.adapter.ai_slots = set(self.ai_slots) | (set() if self.keeper_agent else {0})
        self.masks = act.masks(self.raw_list[0], self.possession.team, self.present,
                               self.keeper_agent, self.ai_slots)
        return {k: v.copy() for k, v in self.masks.items()}

    _WRAPPER_STATE = ("adapter", "possession", "memory", "reward_terms", "duties", "encoder",
                      "sampler", "raw_list", "steps", "score", "touched", "masks", "formation",
                      "manager_part", "plan_name", "ai_slots", "_last_obs")

    def get_state(self) -> dict:
        """A snapshot of the game: the engine's state plus this wrapper's own (kick wind-ups,
        possession memory, step counter, ...). Picklable; `set_state` on any OutfieldEnv made
        with the same scenario and config replays from here exactly. Engine levers set
        through `self._env.unwrapped` (set_press, set_on_ball_style, ...) are re-applied by
        the caller after `set_state`, as manager/situation_replay.py does."""
        import copy
        return {"engine": self._env.unwrapped.get_state({}),
                "wrapper": copy.deepcopy({k: getattr(self, k) for k in self._WRAPPER_STATE})}

    def set_state(self, state: dict) -> dict:
        """Continue from a `get_state` snapshot. Returns the observation at that moment."""
        import copy
        if self._env is None:
            self._make(self.seed)
            self._env.reset()
        self._env.unwrapped.set_state(state["engine"])
        for k, v in copy.deepcopy(state["wrapper"]).items():
            setattr(self, k, v)
        return copy.deepcopy(self._last_obs)

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None

    # --- stepping ------------------------------------------------------------------------------

    def step(self, actions: dict[str, np.ndarray], instructions: np.ndarray | None = None):
        commands, overridden, pressed, kicks = self.adapter.commands(
            self.raw_list, actions, self.masks, self.present, self.steps)
        for e in kicks:  # a struck shot: how far out the shooter was (evaluation: shot distance)
            if e["event"] in rw.STRUCK and e["button"] in rw.SHOT_BUTTONS:
                x, y = self.raw_list[0]["left_team"][e["slot"]][:2]
                e["dist_m"] = float(np.hypot((1.0 - x) * ob.METRES[0], y * ob.METRES[1]))
        raw_list, _, done, _ = self._env.step(commands)
        self.raw_list = raw_list
        self.steps += 1
        raw = raw_list[0]
        had_it = self.possession.last  # the last team on the ball before this step
        self.possession(raw)
        obs = self._observe(pressed, instructions)
        self._last_obs = obs

        score = tuple(raw["score"])
        delta = (score[0] - self.score[0]) - (score[1] - self.score[1])
        self.score = score
        timed_out = raw["steps_left"] <= 0
        if self.defend_drill and int(raw["ball_owned_team"]) == 0:
            # We have the ball: their attack is over. The engine ends the episode itself when
            # the ball changes teams, but not if ours get to it before they ever had it.
            done = True
        if self.attack_drill and int(raw["ball_owned_team"]) == 1:
            # They have the ball: our attack is over. The engine only ends on a change of teams,
            # so a first-time kick of ours (the ball starts loose, ours never owned it) that they
            # picked up used to play on: they attacked and could score (B_4v4 smoke, 2026-12-07).
            done = True
        third = 0
        if self.midfield_drill and delta == 0:
            # A team reaches the other's third: one of ours on the ball (or striking it first
            # time) in their final third (+1), one of theirs on it in ours (-1). Ends the episode.
            bx, owner = float(raw["ball"][0]), int(raw["ball_owned_team"])
            struck = any(e["event"] == "first_time" for e in kicks)
            if bx >= rw.THIRD_X and (owner == 0 or struck) and (
                    not self.config.get("final_third_needs_pass")
                    or self.reward_terms.attack_has_pass(raw, kicks)):
                third = 1
            elif bx <= -rw.THIRD_X and owner == 1:
                third = -1
            if third:
                done, timed_out = True, False
        terminated = bool(done and (not timed_out or is_full_match(self.scenario)))
        truncated = bool(done and not terminated)
        view = dict(raw, ball_owned_team=self.possession.owner[0],
                    ball_owned_player=self.possession.owner[1])
        duty_ok, duty_strict, duty_active, duty_target = self.duties(
            view, self.manager_part, self.present, self.formation)
        whistle = bool(done and timed_out and is_full_match(self.scenario))
        if not done:
            outcome = None
        elif self.defend_drill:
            outcome = _defend_outcome(raw, delta, self.possession.team, had_it)
        elif third:
            outcome = "final_third" if third > 0 else "their_third"
        else:
            outcome = _outcome(raw, delta, self.possession.team)
        attack_failed = terminated and not self.defend_drill and outcome in ("lost_ball", "out_of_play")
        rewards = {"score": np.where(self.present, float(delta), 0.0).astype(np.float32),
                   **self.reward_terms(raw, self.possession.team, self.present, delta, whistle,
                                       kicks, duty_ok, attack_failed, terminated,
                                       timeout=truncated and not self.defend_drill,
                                       duty_active=duty_active, duty_target=duty_target,
                                       third=third)}
        executed = {head: v & self.present for head, v in self.adapter.executed.items()}
        info = {"overridden": overridden, "executed": executed, "deferred": self.adapter.deferred.copy(),
                "duty_ok": duty_ok,
                "duty_strict": duty_strict,
                "duty_active": duty_active, "duty_target": duty_target, "kicks": kicks,
                "outcome": outcome, "ball_stats": self._ball_stats(raw),
                "plan": self.plan_name, "raw": raw_list}
        return obs, rewards, terminated, truncated, info

    def _ball_stats(self, raw) -> dict:
        """Behaviour numbers for evaluation (raw observations stay in VecEnv workers):
        touched = one of ours has had the ball this episode; loose = nobody has it in open
        play; heading = our nearest outfield player's heading vs the ball while loose;
        passes = this episode's passes so far {attempted, completed, failed} (rewards.py, the
        `pass` term: left_foot kicks only); passes_done = the same as pass_done counts them
        (first-time passes and receptions included)."""
        self.touched |= int(raw["ball_owned_team"]) == 0
        loose = int(raw["ball_owned_team"]) == -1 and int(raw["game_mode"]) == 0
        return {"touched": bool(self.touched), "loose": bool(loose),
                "heading": _heading_to_ball(raw) if loose else float("nan"),
                "passes": dict(self.reward_terms.passes), "passes_done": dict(self.reward_terms.pd)}

    def _observe(self, pressed, instructions) -> dict:
        raw = self.raw_list[0]
        sticky = np.zeros((N, ob.N_STICKY), np.float32)
        for i, o in enumerate(self.raw_list):
            sticky[i] = o["sticky_actions"]
        actor, us, them, ball = self.encoder.actor(raw, sticky, self.possession.team)

        if instructions is not None:
            manager = np.asarray(instructions, np.float32).reshape(N, ins.MANAGER_SIZE)
            self.plan_name = "given"
        elif self.sampler is not None:
            roles = np.full(N, -1)
            roles[:self.n_left] = raw["left_team_roles"]
            plan = self.sampler(self.steps, roles, self.formation, us.pos, them.pos,
                                self.present, them.present)
            manager, self.plan_name = ins.encode(plan, self.present), plan.name
        else:
            manager = np.zeros((N, ins.MANAGER_SIZE), np.float32)
        manager = manager * self.present[:, None]
        owner = (int(raw["ball_owned_team"]), int(raw["ball_owned_player"]))
        touching = owner[1] if owner[0] == 0 else None
        memory = self.memory.update(pressed, touching, self.possession.changed_steps, manager)
        block = np.concatenate([manager, memory * self.present[:, None]], axis=1)
        self.manager_part = manager

        self.masks = act.masks(raw, self.possession.team, self.present, self.keeper_agent,
                               self.ai_slots)
        return {"actor": np.concatenate([actor, block], axis=1),
                "state": self.encoder.state(raw, us, them, ball, self.possession.team, block),
                "present": self.present.copy(),
                "masks": {k: v.copy() for k, v in self.masks.items()}}


def _heading_to_ball(raw) -> float:
    """Cosine between our nearest outfield player's running direction and the direction to
    the ball (+1 straight at it, -1 straight away); NaN if he is standing or on top of it."""
    ours = np.asarray(raw["left_team"], np.float64)[1:, :2]
    if not len(ours):
        return float("nan")
    scale = np.array([54.4, -83.6])
    to_ball = (np.asarray(raw["ball"][:2], np.float64) - ours) * scale
    j = int(np.argmin(np.hypot(to_ball[:, 0], to_ball[:, 1])))
    v = np.asarray(raw["left_team_direction"], np.float64)[1:][j, :2] * scale
    nd, nv = float(np.hypot(*to_ball[j])), float(np.hypot(*v))
    if nd < 0.5 or nv < 1e-4:
        return float("nan")
    return float(np.dot(to_ball[j], v) / (nd * nv))


def _outcome(raw, delta, possession_team) -> str:
    if delta > 0:
        return "goal_for"
    if delta < 0:
        return "goal_against"
    if raw["steps_left"] <= 0:
        return "time"
    if raw["game_mode"] != 0:
        return "out_of_play"
    if raw["ball_owned_team"] == 1 or possession_team == 1:
        return "lost_ball"
    if raw["ball_owned_team"] == 0:
        return "won_ball"  # they had it first, we took it: the engine ends a drill on any change of team
    return "other"


FREE_KICK_MODES = (3, 6)  # the engine's e_GameMode: free kick, penalty


def _defend_outcome(raw, delta, possession_team, had_it) -> str:
    """Defend drills (ss_*_defend), one of their attacks: goal_against; won_ball (one of ours,
    keeper included, has it); foul (play stopped for a free kick or penalty while they were
    the last team on the ball: the raw observation doesn't say who the kick goes to, and the
    team with the ball is the one fouled); out_of_play (any other stoppage); time."""
    if delta < 0:
        return "goal_against"
    if delta > 0:
        return "goal_for"
    if raw["steps_left"] <= 0:
        return "time"
    if raw["game_mode"] != 0:
        return "foul" if int(raw["game_mode"]) in FREE_KICK_MODES and had_it == 1 else "out_of_play"
    if raw["ball_owned_team"] == 0 or possession_team == 0:
        return "won_ball"
    return "other"
