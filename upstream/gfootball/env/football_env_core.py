# coding=utf-8
# Copyright 2019 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Football environment as close as possible to a GYM environment."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from absl import logging

import copy

try:
  import gfootball_engine as libgame
  from gfootball_engine import GameState
except ImportError:
  print('Cannot import gfootball_engine. Package was not installed properly.')
from gfootball.env import config as cfg
from gfootball.env import constants
from gfootball.env import football_action_set
from gfootball.env import observation_processor
import numpy as np
import six.moves.cPickle
from six.moves import range
import timeit

_unused_engines = []
_unused_rendering_engine = None
_active_rendering = False

try:
  import cv2
except ImportError:
  import cv2




# rl_project P1: columns of the *_team_attributes observation.
PLAYER_ATTRIBUTE_NAMES = tuple(
    name for name, _ in sorted(libgame.e_PlayerStat.names.items(),
                               key=lambda item: int(item[1]))) + (
                                   'height', 'preferred_foot')


def _attribute_rows(flat):
  rows = np.array(flat, dtype=np.float32).reshape(-1, len(PLAYER_ATTRIBUTE_NAMES))
  rows.setflags(write=False)
  return rows


class EnvState(object):

  def __init__(self):
    self.previous_score_diff = 0
    self.previous_game_mode = -1
    self.prev_ball_owned_team = -1


class FootballEnvCore(object):

  def __init__(self, config):
    global _unused_engines
    self._config = config
    self._sticky_actions = football_action_set.get_sticky_actions(config)
    self._use_rendering_engine = False
    if _unused_engines:
      self._env = _unused_engines.pop()
    else:
      self._env = self._get_new_env()
    # Reset is needed here to make sure render() API call before reset() API
    # call works fine (get/setState makes sure env. config is the same).
    self.reset(inc=0)

  def _get_new_env(self):
    env = libgame.GameEnv()
    env.game_config.physics_steps_per_frame = self._config[
        'physics_steps_per_frame']
    env.game_config.render_resolution_x = self._config['render_resolution_x']
    env.game_config.render_resolution_y = self._config['render_resolution_y']
    return env

  def _reset(self, animations, inc):
    self._player_attributes = None  # rl_project P1: refetched per episode
    global _unused_engines
    global _unused_rendering_engine
    assert (self._env.state == GameState.game_created or
            self._env.state == GameState.game_running or
            self._env.state == GameState.game_done)
    # Variables that are part of the set_state/get_state snapshot.
    self._state = EnvState()
    # Variables being re-computed upon set_state call, no need to snapshot.
    self._observation = None
    self._player_attributes = None
    # Not snapshoted variables.
    self._steps_time = 0
    self._step = 0
    self._config.NewScenario(inc=inc)
    if self._env.state == GameState.game_created:
      self._env.start_game()
    self._env.state = GameState.game_running
    scenario_config = self._config.ScenarioConfig()
    assert (
        not scenario_config.dynamic_player_selection or
        not scenario_config.control_all_players
    ), ('For this scenario you need to control either 0 or all players on the '
        'team ({} for left team, {} for right team).').format(
            scenario_config.controllable_left_players,
            scenario_config.controllable_right_players)
    self._env.reset(scenario_config, animations)
    # rl_project (2026-12-03): team tactics from the config, re-applied each
    # episode (a new match starts with no overrides).
    for side in ('left', 'right'):
      key = side + '_team_tactics'
      if key in self._config and self._config[key]:
        self.set_team_tactics(side == 'left', self._config[key])
    # rl_project (2026-12-05): shadow AI (DAgger labels), off unless the
    # config asks; 1 = agent-controlled players, 2 = every player (validation).
    self._env.set_shadow_mode(int(self._config['shadow_commands'])
                              if 'shadow_commands' in self._config else 0)

  def reset(self, inc=1):
    """Reset environment for a new episode using a given config."""
    self._episode_start = timeit.default_timer()
    self._action_set = football_action_set.get_action_set(self._config)
    trace = observation_processor.ObservationProcessor(self._config)
    self._cumulative_reward = 0
    self._step_count = 0
    self._trace = trace
    self._reset(self._env.game_config.render, inc=inc)
    while not self._retrieve_observation():
      self._env.step()
    return True

  def _rendering_in_use(self):
    global _active_rendering
    if not self._use_rendering_engine:
      assert not _active_rendering, ('Environment does not support multiple '
                                     'rendering instances in the same process.')
      _active_rendering = True
      self._use_rendering_engine = True
    self._env.game_config.render = True

  def _release_engine(self):
    global _unused_engines
    global _unused_rendering_engine
    global _active_rendering
    if self._env:
      if self._use_rendering_engine:
        assert not _unused_rendering_engine
        _unused_rendering_engine = self._env
        _active_rendering = False
      else:
        _unused_engines.append(self._env)
      self._env = None

  def close(self):
    self._release_engine()
    if self._trace:
      del self._trace
      self._trace = None

  def __del__(self):
    self.close()

  def step(self, action, extra_data={}):
    assert self._env.state != GameState.game_done, (
        'Cant call step() once episode finished (call reset() instead)')
    assert self._env.state == GameState.game_running, (
        'reset() must be called before step()')
    # rl_project phase 0: an action may be (action, kick_power) with power in
    # [0, 1]. The engine keeps the last power sent, because a kick executes a
    # step or two after the button press; plain actions leave it unchanged
    # (never set = hold-to-charge gauge).
    powers = [float(a[1]) if isinstance(a, (tuple, list)) else -1.0 for a in action]
    # (action, power, dx, dy): an analog movement direction set every step,
    # independent of the button action (human gamepad play).
    analog = [(float(a[2]), float(a[3])) if isinstance(a, (tuple, list)) and len(a) >= 4
              else None for a in action]
    # (action, power, dx, dy, sx, sy): plus a right-stick player-switch flick.
    switch = [(float(a[4]), float(a[5])) if isinstance(a, (tuple, list)) and len(a) >= 6
              and (a[4] or a[5]) else None for a in action]
    action = [a[0] if isinstance(a, (tuple, list)) else a for a in action]
    # Arrays of (action, power) rows arrive as floats.
    action = [int(a) if isinstance(a, (float, np.floating)) else a for a in action]
    action = [
        football_action_set.named_action_from_action_set(self._action_set, a)
        for a in action
    ]
    self._step_count += 1
    assert len(action) == (
        self._env.config.left_agents + self._env.config.right_agents)
    debug = {}
    debug['action'] = action
    action_index = 0
    for left_team in [True, False]:
      agents = self._env.config.left_agents if left_team else self._env.config.right_agents
      for i in range(agents):
        player_action = action[action_index]

        # If agent 'holds' the game for too long, just start it.
        if self._env.waiting_for_game_count == 20:
          player_action = football_action_set.action_short_pass
        elif self._env.waiting_for_game_count > 20:
          player_action = football_action_set.action_idle
          controlled_players = self._observation[
              'left_agent_controlled_player'] if left_team else self._observation[
                  'right_agent_controlled_player']
          if self._observation['ball_owned_team'] != -1 and self._observation[
              'ball_owned_team'] ^ left_team and controlled_players[
                  i] == self._observation['ball_owned_player']:
            if bool(self._env.waiting_for_game_count < 30) != bool(left_team):
              player_action = football_action_set.action_left
            else:
              player_action = football_action_set.action_right
        action_index += 1
        assert isinstance(player_action, football_action_set.CoreAction)
        if powers[action_index - 1] >= 0:
          self._env.set_kick_power(left_team, i, powers[action_index - 1])
        self._env.perform_action(player_action._backend_action, left_team, i)
        if analog[action_index - 1] is not None:
          self._env.set_direction(left_team, i, *analog[action_index - 1])
        if switch[action_index - 1] is not None:
          self._env.set_switch_direction(left_team, i, *switch[action_index - 1])
    while True:
      enter_time = timeit.default_timer()
      self._env.step()
      self._steps_time += timeit.default_timer() - enter_time
      if self._retrieve_observation():
        break
      if 'frame' in self._observation:
        self._trace.add_frame(self._observation['frame'])
    debug['frame_cnt'] = self._step

    # Finish the episode on score.
    if self._env.config.end_episode_on_score:
      if self._observation['score'][0] > 0 or self._observation['score'][1] > 0:
        self._env.state = GameState.game_done

    # Finish the episode if the game is out of play (e.g. foul, corner etc)
    if (self._env.config.end_episode_on_out_of_play and
        self._observation['game_mode'] != int(
            libgame.e_GameMode.e_GameMode_Normal) and
        self._state.previous_game_mode == int(
            libgame.e_GameMode.e_GameMode_Normal)):
      self._env.state = GameState.game_done
    self._state.previous_game_mode = self._observation['game_mode']

    # End episode when team possessing the ball changes.
    if (self._env.config.end_episode_on_possession_change and
        self._observation['ball_owned_team'] != -1 and
        self._state.prev_ball_owned_team != -1 and
        self._observation['ball_owned_team'] !=
        self._state.prev_ball_owned_team):
      self._env.state = GameState.game_done
    if self._observation['ball_owned_team'] != -1:
      self._state.prev_ball_owned_team = self._observation['ball_owned_team']

    # Compute reward.
    score_diff = self._observation['score'][0] - self._observation['score'][1]
    reward = score_diff - self._state.previous_score_diff
    self._state.previous_score_diff = score_diff
    if reward == 1:
      self._trace.write_dump('score')
    elif reward == -1:
      self._trace.write_dump('lost_score')
    debug['reward'] = reward
    if self._observation['game_mode'] != int(
        libgame.e_GameMode.e_GameMode_Normal):
      self._env.waiting_for_game_count += 1
    else:
      self._env.waiting_for_game_count = 0
    if self._step >= self._env.config.game_duration:
      self._env.state = GameState.game_done

    episode_done = self._env.state == GameState.game_done
    debug['time'] = timeit.default_timer()
    debug.update(extra_data)
    self._cumulative_reward += reward
    single_observation = copy.deepcopy(self._observation)
    trace = {
        'debug': debug,
        'observation': single_observation,
        'reward': reward,
        'cumulative_reward': self._cumulative_reward
    }
    info = {}
    self._trace.update(trace)
    dumps = self._trace.process_pending_dumps(episode_done)
    if dumps:
      info['dumps'] = dumps
    if episode_done:
      del self._trace
      self._trace = None
      fps = self._step_count / (debug['time'] - self._episode_start)
      game_fps = self._step_count / self._steps_time
      logging.info(
          'Episode reward: %.2f score: [%d, %d], steps: %d, '
          'FPS: %.1f, gameFPS: %.1f', self._cumulative_reward,
          single_observation['score'][0], single_observation['score'][1],
          self._step_count, fps, game_fps)
    if self._step_count == 1:
      # Start writing episode_done
      self.write_dump('episode_done')
    return self._observation, reward, episode_done, info

  def _retrieve_observation(self):
    """Constructs observations exposed by the environment.

    Returns whether game
       is on or not.
    """
    info = self._env.get_info()
    result = {}
    if self._env.game_config.render:
      frame = self._env.get_frame()
      frame = np.frombuffer(frame, dtype=np.uint8)
      frame = np.reshape(frame, [
          self._config['render_resolution_x'],
          self._config['render_resolution_y'], 3
      ])
      frame = np.reshape(
          np.concatenate([frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]]), [
              3, self._config['render_resolution_y'],
              self._config['render_resolution_x']
          ])
      frame = np.transpose(frame, [1, 2, 0])
      frame = np.flip(frame, 0)
      result['frame'] = frame
    result['ball'] = np.array(
        [info.ball_position[0], info.ball_position[1], info.ball_position[2]])
    # Ball's movement direction represented as [x, y] distance per step.
    result['ball_direction'] = np.array([
        info.ball_direction[0], info.ball_direction[1], info.ball_direction[2]
    ])
    # Ball's rotation represented as [x, y, z] rotation angle per step.
    result['ball_rotation'] = np.array(
        [info.ball_rotation[0], info.ball_rotation[1], info.ball_rotation[2]])

    self._convert_players_observation(info.left_team, 'left_team', result)
    self._convert_players_observation(info.right_team, 'right_team', result)
    # rl_project P1: per-player attributes, one row per player in the same
    # order as left_team/right_team: PLAYER_ATTRIBUTE_NAMES columns.
    if (self._player_attributes is None or
        len(self._player_attributes[0]) != len(result['left_team']) or
        len(self._player_attributes[1]) != len(result['right_team'])):
      self._player_attributes = tuple(
          _attribute_rows(self._env.get_player_attributes(left))
          for left in (True, False))
    result['left_team_attributes'] = self._player_attributes[0]
    result['right_team_attributes'] = self._player_attributes[1]
    result['left_agent_sticky_actions'] = []
    result['left_agent_controlled_player'] = []
    result['right_agent_sticky_actions'] = []
    result['right_agent_controlled_player'] = []
    for i in range(self._env.config.left_agents):
      result['left_agent_controlled_player'].append(
          info.left_controllers[i].controlled_player)
      result['left_agent_sticky_actions'].append(
          np.array(self.sticky_actions_state(True, i), dtype=np.uint8))
    for i in range(self._env.config.right_agents):
      result['right_agent_controlled_player'].append(
          info.right_controllers[i].controlled_player)
      result['right_agent_sticky_actions'].append(
          np.array(self.sticky_actions_state(False, i), dtype=np.uint8))
    result['game_mode'] = int(info.game_mode)
    result['score'] = [info.left_goals, info.right_goals]
    result['ball_owned_team'] = info.ball_owned_team
    result['ball_owned_player'] = info.ball_owned_player
    result['steps_left'] = self._env.config.game_duration - info.step
    self._observation = result
    self._step = info.step
    return info.is_in_play

  def set_player_stats(self, left_team, player, stats):
    """rl_project phase 0: change a player's base stats mid-game.

    `player` is the index in the left_team / right_team observation; `stats`
    maps stat names (scenario_builder.PLAYER_STATS) to values in [0, 1].
    Height is fixed at kickoff. env.set_state() does not undo these changes.
    """
    from gfootball.env import scenario_builder
    values = [-1.0] * len(scenario_builder.PLAYER_STATS)
    for name, value in stats.items():
      if name not in scenario_builder.PLAYER_STATS:
        raise ValueError('Unknown player stat %r' % (name,))
      if not 0.0 <= value <= 1.0:
        raise ValueError('Stat %s=%r is outside [0, 1]' % (name, value))
      values[scenario_builder.PLAYER_STATS[name]] = float(value)
    if not self._env.set_player_stats(left_team, player, values):
      raise ValueError('No player %d on the %s team' %
                       (player, 'left' if left_team else 'right'))
    self._player_attributes = None  # refresh *_team_attributes

  # rl_project (2026-12-03): the game AI's team tactics, settable mid-game.
  TEAM_TACTICS = (
      'position_offense_depth_factor', 'position_defense_depth_factor',
      'position_offense_width_factor', 'position_defense_width_factor',
      'position_offense_ownhalf_factor', 'position_defense_ownhalf_factor',
      'position_offense_midfieldfocus', 'position_defense_midfieldfocus',
      'position_offense_midfieldfocus_strength',
      'position_defense_midfieldfocus_strength',
      'position_offense_sidefocus_strength',
      'position_defense_sidefocus_strength',
      'position_offense_microfocus_strength',
      'position_defense_microfocus_strength', 'press_scale')

  def set_team_tactics(self, left_team, tactics):
    """rl_project: override the game AI's team tactics for one team.

    `tactics` maps names in TEAM_TACTICS to values: position_* in [0, 1]
    (replacing the live value, see TeamAIController::UpdateTactics);
    press_scale in [0.25, 2] multiplies how far players hunt the ball
    (1 = upstream). An empty dict clears all overrides. Only players the game
    AI controls are affected. Not part of get_state/set_state.
    """
    if not tactics:
      self._env.set_team_tactic(left_team, '', 0.0)
      return
    for name, value in tactics.items():
      if name not in self.TEAM_TACTICS:
        raise ValueError('Unknown team tactic %r' % (name,))
      lo, hi = (0.25, 2.0) if name == 'press_scale' else (0.0, 1.0)
      if not lo <= value <= hi:
        raise ValueError('Team tactic %s=%r is outside [%s, %s]' % (name, value, lo, hi))
      if not self._env.set_team_tactic(left_team, name, float(value)):
        raise ValueError('Engine rejected team tactic %r' % (name,))

  def set_marking(self, left_team, player, opponent):
    """rl_project (2026-12-07): per-player marking order for the game AI.

    Our player `player` (observation order) marks opponent `opponent` (the
    other team's observation order) from now on: re-applied each time the AI
    recomputes its man marking (every 400 ms in play), after the AI's own
    choice. If another of our players was marking that opponent, he takes the
    forced player's previous target (a swap). opponent=-1 removes the order
    for that player (the AI's own choice returns at its next recompute).
    Players the game AI does not control are left alone. Not part of
    get_state/set_state; a new match starts with no orders.
    """
    if not self._env.set_marking(left_team, int(player), int(opponent)):
      raise ValueError('Engine rejected marking order %r -> %r' % (player, opponent))

  def clear_marking(self, left_team):
    """rl_project (2026-12-07): remove every marking order for one team."""
    self._env.set_marking(left_team, -1, -1)

  def set_runner(self, left_team, player):
    """rl_project (2026-12-08): named attacking runner for the game AI.

    When the AI triggers an attacking run (its usual timing, every 500 ms
    check, with the go/no-go rating computed for this player), our player
    `player` (observation order) makes it instead of the AI's pick. Ignored
    while he is inactive, agent-driven or on the ball. player=-1 returns the
    choice to the AI. Not part of get_state/set_state; a new match starts
    with none.
    """
    if not self._env.set_runner(left_team, int(player)):
      raise ValueError('Engine rejected runner %r' % (player,))

  def set_position_offset(self, left_team, player, attack=(0.0, 0.0),
                          defend=(0.0, 0.0)):
    """rl_project (2026-12-08): per-player formation offset for the game AI.

    Our player `player` (observation order) stands this many metres away
    from the spot the AI gives him: (dx, dy), dx > 0 toward the opponent's
    goal, dy > 0 wider (toward his own touchline; no dy for a player whose
    formation spot is on the centre line). `attack` applies when his team
    has the ball, `defend` when it does not, mixed by the AI's own
    possession estimate. (0, 0) for both removes it; player=-1 removes all.
    Not part of get_state/set_state; a new match starts with none.
    """
    ok = self._env.set_position_offset(
        left_team, int(player), float(attack[0]), float(attack[1]),
        float(defend[0]), float(defend[1]))
    if not ok:
      raise ValueError('Engine rejected position offset for player %r' % (player,))

  def set_mindset(self, left_team, player, value):
    """rl_project (2026-12-08): per-player mindset for the game AI.

    Replaces the mindset the engine gives player `player` (observation
    order) by his role (GK/CB 0, FB/DM 0.25, CM/wide 0.5, AM 0.75, CF 1.0)
    in his on-ball choices (forward-pass preference, pass risk, panic
    clearances, dribble drive) and off-ball ones (laziness, defensive help,
    hunt distance). Formation spot is not changed (set_position_offset).
    value in [0, 1]; value < 0 removes it; player=-1 removes all.
    Not part of get_state/set_state; a new match starts with none.
    """
    if not self._env.set_mindset(left_team, int(player), float(value)):
      raise ValueError('Engine rejected mindset for player %r' % (player,))

  def set_press(self, left_team, chasers=0, line_m=50.0, push_m=10.0):
    """rl_project (2026-12-08): team pressing for the game AI. When they have the
    ball more than line_m from our goal: the closest outfield player engages the
    carrier straight, the next chasers-1 close his goal-side angle, everyone else
    (not the keeper) stands push_m higher. chasers=0 turns it off.
    Not part of get_state/set_state."""
    if not self._env.set_press(left_team, int(chasers), float(line_m), float(push_m)):
      raise ValueError('Engine rejected press %r' % (chasers,))

  def set_press_cover(self, left_team, shift=0.0):
    """rl_project (2026-12-08): cover for set_press. shift > 0: while pressing, the back
    line (CB, LB, RB) never chases and does not push up, and the back line and DM shift
    sideways toward the carrier by this fraction of the gap. 0 = off (press as before).
    Not part of get_state/set_state."""
    if not self._env.set_press_cover(left_team, float(shift)):
      raise ValueError('Engine rejected press cover %r' % (shift,))

  def set_high_line(self, left_team, hold_m=0.0, fallback=1.0, length_m=0.0):
    """rl_project (2026-12-08): high line. hold_m > 0: the back line may hold up to hold_m
    from our goal (upstream 30-50 m by offensiveness); the 20-30 m drop-back behind the ball is
    scaled by fallback (1 = upstream); length_m > 0 caps the formation span back to front.
    hold_m = 0 turns it off. Not part of get_state/set_state."""
    if not self._env.set_high_line(left_team, float(hold_m), float(fallback), float(length_m)):
      raise ValueError('Engine rejected high line %r' % ((hold_m, fallback, length_m),))

  def set_press_window(self, left_team, window_s=0.0):
    """rl_project (2026-12-08): counter-press window for set_press. window_s > 0: the press
    acts only for window_s seconds after they win the ball from us in open play, then the team
    drops into its shape. 0 = off (press whenever they have the ball). Not part of
    get_state/set_state."""
    if not self._env.set_press_window(left_team, float(window_s)):
      raise ValueError('Engine rejected press window %r' % (window_s,))

  def set_position_roles(self, left_team, on=True):
    """rl_project (2026-12-08): on: every role-driven rule (off-the-ball routine, default mindset,
    positioning role tweaks) uses the role of the player's formation spot, not the scenario's label
    (slot 2 plays centre-back with the CF label). off = upstream. Not part of get_state/set_state."""
    if not self._env.set_position_roles(left_team, bool(on)):
      raise ValueError('Engine rejected position roles %r' % (on,))

  def set_mindset_positioning(self, left_team, on=True):
    """rl_project (2026-12-08): on: a mindset from set_mindset also drives positioning (how far
    the player drops when we lose the ball, side focus). off = upstream (positioning by role only).
    Not part of get_state/set_state."""
    if not self._env.set_mindset_positioning(left_team, bool(on)):
      raise ValueError('Engine rejected mindset positioning %r' % (on,))

  def set_press_slide(self, left_team, on=True):
    """rl_project (2026-12-08): on=False: the press chaser never commits to a sliding
    tackle (standing tackle only); a defender stepping out still may. Default True (as
    before). Not part of get_state/set_state."""
    self._env.set_press_slide(left_team, bool(on))

  def set_counter(self, left_team, player, window_s):
    """rl_project (2026-12-08): counter run. For window_s seconds after we win the ball in
    open play, our player `player` (observation order) sprints to a spot 4 m beyond their last
    outfield defender, in his own lane. window_s <= 0 removes him; player=-1 removes all.
    Setting it while we already have the ball (first activation) starts a window at once.
    Not part of get_state/set_state."""
    if not self._env.set_counter(left_team, int(player), float(window_s)):
      raise ValueError('Engine rejected counter for player %r' % (player,))

  ON_BALL_STYLES = {'none': 0, 'stopper': 1, 'ball_player': 2, 'long_baller': 3, 'short_passer': 4,
                    'dribbler': 5, 'crosser': 6, 'quick_counter': 7, 'through_ball': 8}

  def set_on_ball_style(self, left_team, player, style):
    """rl_project (2026-12-08): on-ball role for player `player` (observation order).
    'stopper': in our half with an opponent within 6 m he clears long first.
    'ball_player': never panic-clears; prefers the short pass when its odds are >= 60%
    of the best long one. 'long_baller' (human habit): prefers the long or high ball when its
    odds are >= 60% of the short one, and favours far targets (+0.2 x distance 10-40 m in
    the mate rating). 'short_passer' (human habit): as ball_player, and favours near targets. 'none' removes it; player=-1 removes all.
    Not part of get_state/set_state."""
    if not self._env.set_on_ball_style(left_team, int(player), self.ON_BALL_STYLES[style]):
      raise ValueError('Engine rejected on-ball style for player %r' % (player,))

  def set_open_goal_shot(self, left_team, on=True):
    """rl_project (2026-12-09): this team's AI carrier shoots first (before any pass) when the
    goal is within 30 m and no opponent, keeper included, is between the ball and the goal mouth.
    Not part of get_state/set_state."""
    self._env.set_open_goal_shot(left_team, bool(on))

  def set_jockey(self, left_team, player, on=True):
    """rl_project (2026-12-09): player `player` (observation order; 0 = keeper) jockeys:
    outfield, when our closest to their carrier in our half (within 12 m, no team-mate within
    3 m of the carrier) he holds 2 m goal-side and slows as he closes instead of diving in;
    keeper, coming out he stops 2 m short (not 0.5 m) and slows. player=-1 clears all.
    Not part of get_state/set_state."""
    if not self._env.set_jockey(left_team, int(player), bool(on)):
      raise ValueError('Engine rejected jockey for player %r' % (player,))

  def set_step_out(self, left_team, player, range_m):
    """rl_project (2026-12-08): player `player` (observation order) engages their
    ball carrier straight when the carrier is in front of him and within range_m.
    range_m <= 0 removes it; player=-1 removes all. Not part of get_state/set_state."""
    if not self._env.set_step_out(left_team, int(player), float(range_m)):
      raise ValueError('Engine rejected step out for player %r' % (player,))

  # rl_project (2026-12-03): imitation labels. Columns of get_last_commands.
  COMMAND_COLUMNS = ('function_type', 'use_movement', 'dir_x', 'dir_y',
                     'velocity', 'n_choices', 'external')
  FUNCTION_TYPES = ('none', 'movement', 'ball_control', 'trap', 'short_pass',
                    'long_pass', 'high_pass', 'header', 'shot', 'deflect',
                    'catch', 'interfere', 'trip', 'sliding', 'special')

  def get_last_commands(self, left_team):
    """rl_project: per player (observation order) the last command its
    controller chose: COMMAND_COLUMNS; function_type indexes FUNCTION_TYPES,
    direction in the engine frame, n_choices counts choices so far (a new
    choice this step when it went up), external = 1 when an agent / human
    controller was active (0 = the game's AI chose)."""
    v = np.asarray(self._env.get_last_commands(left_team), np.float32)
    return v.reshape(-1, len(self.COMMAND_COLUMNS))

  # rl_project (2026-12-05): DAgger labels. Columns of get_shadow_commands.
  SHADOW_COLUMNS = ('function_type', 'use_movement', 'dir_x', 'dir_y',
                    'velocity', 'n_choices', 'external', 'checks', 'agree')

  def get_shadow_commands(self, left_team):
    """rl_project: per player (observation order) what the game's AI would
    have chosen at that player's last choice: the first command of a
    throwaway copy of its controller, asked in the same moment (config
    shadow_commands 1 or 2; play is unchanged). Same first six columns as
    get_last_commands, n_choices counting the AI's answers; external = 1
    when our agent controlled the player; checks / agree (mode 2 only, AI
    players) count how often the copy's command list equalled the real AI's."""
    v = np.asarray(self._env.get_shadow_commands(left_team), np.float32)
    return v.reshape(-1, len(self.SHADOW_COLUMNS))

  # rl_project (2026-12-06): oracle test. Columns of get_oracle (engine metres).
  ORACLE_COLUMNS = ('form_static_x', 'form_static_y', 'form_dyn_x', 'form_dyn_y',
                    'dyn_role', 'marking', 'marked_x', 'marked_y', 'time_to_ball_ms',
                    'designated', 'team_designated', 'team_pressure', 'attacking_run',
                    'team_fading_possession', 'ctrl_fading_possession', 'offside_trap_x',
                    'ball_avg3000_x', 'ball_avg3000_y', 'ball_avg3500_x', 'ball_avg3500_y',
                    'pos_x', 'pos_y')

  def get_oracle(self, left_team):
    """rl_project: per player (observation order) values the game's AI reads
    when it chooses (formation spot, marking, time to ball, who presses / runs,
    smoothed possession, offside line, the ball's average position). Read only."""
    v = np.asarray(self._env.get_oracle(left_team), np.float32)
    return v.reshape(-1, len(self.ORACLE_COLUMNS))

  def _convert_players_observation(self, players, name, result):
    """Converts internal players representation to the public one.

       Internal representation comes directly from gameplayfootball engine.
       Public representation is part of environment observations.

    Args:
      players: collection of team players to convert.
      name: name of the team being converted (left_team or right_team).
      result: collection where conversion result is added.
    """
    positions = []
    directions = []
    tired_factors = []
    active = []
    yellow_cards = []
    roles = []
    designated_player = -1
    for id, player in enumerate(players):
      positions.append(player.position[0])
      positions.append(player.position[1])
      directions.append(player.direction[0])
      directions.append(player.direction[1])
      tired_factors.append(player.tired_factor)
      active.append(player.is_active)
      yellow_cards.append(player.has_card)
      roles.append(player.role)
      if player.designated_player:
        designated_player = id
    result[name] = np.reshape(np.array(positions), [-1, 2])
    # Players' movement direction represented as [x, y] distance per step.
    result['{}_direction'.format(name)] = np.reshape(
        np.array(directions), [-1, 2])
    # Players' tired factor in the range [0, 1] (0 means not tired).
    result['{}_tired_factor'.format(name)] = np.array(tired_factors)
    result['{}_active'.format(name)] = np.array(active)
    result['{}_yellow_card'.format(name)] = np.array(yellow_cards)
    result['{}_roles'.format(name)] = np.array(roles)
    result['{}_designated_player'.format(name)] = designated_player

  def observation(self):
    """Returns the current observation of the game."""
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before observation()')
    return copy.deepcopy(self._observation)

  def sticky_actions_state(self, left_team, player_id):
    result = []
    for a in self._sticky_actions:
      result.append(
          self._env.sticky_action_state(a._backend_action, left_team,
                                        player_id))
    return np.uint8(result)

  def get_state(self, to_pickle):
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before get_state()')
    to_pickle['FootballEnvCore'] = self._state
    pickle = six.moves.cPickle.dumps(to_pickle)
    return self._env.get_state(pickle)

  def set_state(self, state):
    assert (self._env.state == GameState.game_running or
            self._env.state == GameState.game_done), (
                'reset() must be called before set_state()')
    res = self._env.set_state(state)
    assert self._retrieve_observation()
    from_picle = six.moves.cPickle.loads(res)
    self._state = from_picle['FootballEnvCore']
    if self._trace is None:
      self._trace = observation_processor.ObservationProcessor(self._config)
    return from_picle

  def tracker_setup(self, start, end):
    self._env.tracker_setup(start, end)

  def write_dump(self, name):
    return self._trace.write_dump(name)

  def render(self, mode):
    global _unused_rendering_engine
    if self._env.state == GameState.game_created:
      self._rendering_in_use()
      return False
    if not self._env.game_config.render:
      if not self._use_rendering_engine:
        if self._env.state != GameState.game_created:
          state = self.get_state({})
          self._release_engine()
          if _unused_rendering_engine:
            self._env = _unused_rendering_engine
            _unused_rendering_engine = None
          else:
            self._env = self._get_new_env()
          self._rendering_in_use()
          self._reset(animations=False, inc=0)
          self.set_state(state)
          # We call render twice, as the first call has bad camera position.
          self._env.render(False)
      else:
        self._env.game_config.render = True
      self._env.render(True)
      self._retrieve_observation()
    if mode == 'rgb_array':
      frame = self._observation['frame']
      b, g, r = cv2.split(frame)
      return cv2.merge((r, g, b))
    elif mode == 'human':
      return True
    return False

  def disable_render(self):
    self._env.game_config.render = False
