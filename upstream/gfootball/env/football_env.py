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


"""Allows different types of players to play against each other."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import importlib
from absl import logging

from gfootball.env import config as cfg
from gfootball.env import constants
from gfootball.env import football_action_set
from gfootball.env import football_env_core
from gfootball.env import observation_rotation
import gym
import numpy as np


class FootballEnv(gym.Env):
  """Allows multiple players to play in the same environment."""

  def __init__(self, config):
    self._config = config
    player_config = {'index': 0}
    # There can be at most one agent at a time. We need to remember its
    # team and the index on the team to generate observations appropriately.
    self._agent = None
    self._agent_index = -1
    self._agent_left_position = -1
    self._agent_right_position = -1
    self._players = self._construct_players(config['players'], player_config)
    self._env = football_env_core.FootballEnvCore(self._config)
    self._num_actions = len(football_action_set.get_action_set(self._config))
    self._cached_observation = None

  @property
  def action_space(self):
    if self._config.number_of_players_agent_controls() > 1:
      return gym.spaces.MultiDiscrete(
          [self._num_actions] * self._config.number_of_players_agent_controls())
    return gym.spaces.Discrete(self._num_actions)

  def _construct_players(self, definitions, config):
    result = []
    left_position = 0
    right_position = 0
    for definition in definitions:
      (name, d) = cfg.parse_player_definition(definition)
      config_name = 'player_{}'.format(name)
      if config_name in config:
        config[config_name] += 1
      else:
        config[config_name] = 0
      try:
        player_factory = importlib.import_module(
            'gfootball.env.players.{}'.format(name))
      except ImportError as e:
        logging.error('Failed loading player "%s"', name)
        logging.error(e)
        exit(1)
      player_config = copy.deepcopy(config)
      player_config.update(d)
      player = player_factory.Player(player_config, self._config)
      if name == 'agent':
        assert not self._agent, 'Only one \'agent\' player allowed'
        self._agent = player
        self._agent_index = len(result)
        self._agent_left_position = left_position
        self._agent_right_position = right_position
      result.append(player)
      left_position += player.num_controlled_left_players()
      right_position += player.num_controlled_right_players()
      config['index'] += 1
    return result

  def _convert_observations(self, original, player,
                            left_player_position, right_player_position):
    """Converts generic observations returned by the environment to
       the player specific observations.

    Args:
      original: original observations from the environment.
      player: player for which to generate observations.
      left_player_position: index into observation corresponding to the left
          player.
      right_player_position: index into observation corresponding to the right
          player.
    """
    observations = []
    for is_left in [True, False]:
      adopted = original if is_left or player.can_play_right(
      ) else observation_rotation.flip_observation(original, self._config)
      prefix = 'left' if is_left or not player.can_play_right() else 'right'
      position = left_player_position if is_left else right_player_position
      for x in range(player.num_controlled_left_players() if is_left
                     else player.num_controlled_right_players()):
        o = {}
        for v in constants.EXPOSED_OBSERVATIONS:
          o[v] = copy.deepcopy(adopted[v])
        assert (len(adopted[prefix + '_agent_controlled_player']) == len(
            adopted[prefix + '_agent_sticky_actions']))
        o['designated'] = adopted[prefix + '_team_designated_player']
        if position + x >= len(adopted[prefix + '_agent_controlled_player']):
          o['active'] = -1
          o['sticky_actions'] = []
        else:
          o['active'] = (
              adopted[prefix + '_agent_controlled_player'][position + x])
          o['sticky_actions'] = np.array(copy.deepcopy(
              adopted[prefix + '_agent_sticky_actions'][position + x]))
        # There is no frame for players on the right ATM.
        if is_left and 'frame' in original:
          o['frame'] = original['frame']
        observations.append(o)
    return observations

  def _action_to_list(self, a):
    if isinstance(a, np.ndarray):
      return a.tolist()
    if not isinstance(a, list):
      return [a]
    return a

  def _get_actions(self):
    obs = self._env.observation()
    left_actions = []
    right_actions = []
    left_player_position = 0
    right_player_position = 0
    for player in self._players:
      adopted_obs = self._convert_observations(obs, player,
                                               left_player_position,
                                               right_player_position)
      left_player_position += player.num_controlled_left_players()
      right_player_position += player.num_controlled_right_players()
      a = self._action_to_list(player.take_action(adopted_obs))
      assert len(adopted_obs) == len(
          a), 'Player provided {} actions instead of {}.'.format(
              len(a), len(adopted_obs))
      if not player.can_play_right():
        for x in range(player.num_controlled_right_players()):
          index = x + player.num_controlled_left_players()
          if isinstance(a[index], (tuple, list)):  # rl_project: (action, power[, dx, dy[, sx, sy]])
            # Rotating the pitch 180 degrees negates the analog direction and the switch
            # flick too (2026-12-02: keeping only (action, power) froze the right team).
            rest = [float(v) for v in a[index][1:]]
            for k in range(1, len(rest)):
              rest[k] = -rest[k]
            a[index] = (observation_rotation.flip_single_action(
                a[index][0], self._config), *rest)
          else:
            a[index] = observation_rotation.flip_single_action(
                a[index], self._config)
      left_actions.extend(a[:player.num_controlled_left_players()])
      right_actions.extend(a[player.num_controlled_left_players():])
    actions = left_actions + right_actions
    return actions

  def step(self, action):
    action = self._action_to_list(action)
    if self._agent:
      self._agent.set_action(action)
    else:
      assert len(
          action
      ) == 0, 'step() received {} actions, but no agent is playing.'.format(
          len(action))

    _, reward, done, info = self._env.step(self._get_actions())
    score_reward = reward
    if self._agent:
      reward = ([reward] * self._agent.num_controlled_left_players() +
                [-reward] * self._agent.num_controlled_right_players())
    self._cached_observation = None
    info['score_reward'] = score_reward
    return (self.observation(), np.array(reward, dtype=np.float32), done, info)

  def reset(self):
    self._env.reset()
    for player in self._players:
      player.reset()
    self._cached_observation = None
    return self.observation()

  def observation(self):
    if not self._cached_observation:
      self._cached_observation = self._env.observation()
      if self._agent:
        self._cached_observation = self._convert_observations(
            self._cached_observation, self._agent,
            self._agent_left_position, self._agent_right_position)
    return self._cached_observation

  def write_dump(self, name):
    return self._env.write_dump(name)

  def close(self):
    self._env.close()

  def set_player_stats(self, side, player, stats):
    """rl_project phase 0: mid-game stat change, side is 'left' or 'right'."""
    self._env.set_player_stats(side == 'left', player, stats)

  def get_last_commands(self, side):
    """rl_project (2026-12-03): FootballEnvCore.get_last_commands, side 'left' or 'right'."""
    return self._env.get_last_commands(side == 'left')

  def get_shadow_commands(self, side):
    """rl_project (2026-12-05): FootballEnvCore.get_shadow_commands, side 'left' or 'right'."""
    return self._env.get_shadow_commands(side == 'left')

  def get_oracle(self, side):
    """rl_project (2026-12-06): FootballEnvCore.get_oracle, side 'left' or 'right'."""
    return self._env.get_oracle(side == 'left')

  def set_team_tactics(self, side, tactics):
    """rl_project (2026-12-03): game AI team tactics mid-game, side 'left' or
    'right' (FootballEnvCore.set_team_tactics; {} clears)."""
    self._env.set_team_tactics(side == 'left', tactics)

  def set_marking(self, side, player, opponent):
    """rl_project (2026-12-07): FootballEnvCore.set_marking, side 'left' or
    'right'; opponent=-1 removes the player's order."""
    self._env.set_marking(side == 'left', player, opponent)

  def clear_marking(self, side):
    """rl_project (2026-12-07): FootballEnvCore.clear_marking, side 'left' or 'right'."""
    self._env.clear_marking(side == 'left')

  def set_runner(self, side, player):
    """rl_project (2026-12-08): FootballEnvCore.set_runner, side 'left' or
    'right'; player=-1 returns the choice to the AI."""
    self._env.set_runner(side == 'left', player)

  def set_counter(self, side, player, window_s):
    """rl_project (2026-12-08): FootballEnvCore.set_counter, side 'left' or 'right'."""
    self._env.set_counter(side == 'left', player, window_s)

  def set_position_roles(self, side, on=True):
    """rl_project (2026-12-08): FootballEnvCore.set_position_roles, side 'left' or 'right'."""
    self._env.set_position_roles(side == 'left', on)

  def set_mindset_positioning(self, side, on=True):
    """rl_project (2026-12-08): FootballEnvCore.set_mindset_positioning, side 'left' or 'right'."""
    self._env.set_mindset_positioning(side == 'left', on)

  def set_press_window(self, side, window_s=0.0):
    """rl_project (2026-12-08): FootballEnvCore.set_press_window, side 'left' or 'right'."""
    self._env.set_press_window(side == 'left', window_s)

  def set_press_slide(self, side, on=True):
    """rl_project (2026-12-08): FootballEnvCore.set_press_slide, side 'left' or 'right'."""
    self._env.set_press_slide(side == 'left', on)

  def set_high_line(self, side, hold_m=0.0, fallback=1.0, length_m=0.0):
    """rl_project (2026-12-08): FootballEnvCore.set_high_line, side 'left' or 'right'."""
    self._env.set_high_line(side == 'left', hold_m, fallback, length_m)

  def set_press_cover(self, side, shift=0.0):
    """rl_project (2026-12-08): FootballEnvCore.set_press_cover, side 'left' or 'right'."""
    self._env.set_press_cover(side == 'left', shift)

  def set_press(self, side, chasers=0, line_m=50.0, push_m=10.0):
    """rl_project (2026-12-08): FootballEnvCore.set_press, side 'left' or 'right'."""
    self._env.set_press(side == 'left', chasers, line_m, push_m)

  def set_on_ball_style(self, side, player, style):
    """rl_project (2026-12-08): FootballEnvCore.set_on_ball_style, side 'left' or 'right'."""
    self._env.set_on_ball_style(side == 'left', player, style)

  def set_open_goal_shot(self, side, on=True):
    """rl_project (2026-12-09): FootballEnvCore.set_open_goal_shot, side 'left' or 'right'."""
    self._env.set_open_goal_shot(side == 'left', on)

  def set_jockey(self, side, player, on=True):
    """rl_project (2026-12-09): FootballEnvCore.set_jockey, side 'left' or 'right'."""
    self._env.set_jockey(side == 'left', player, on)

  def set_step_out(self, side, player, range_m):
    """rl_project (2026-12-08): FootballEnvCore.set_step_out, side 'left' or 'right'."""
    self._env.set_step_out(side == 'left', player, range_m)

  def set_mindset(self, side, player, value):
    """rl_project (2026-12-08): FootballEnvCore.set_mindset, side 'left' or 'right'."""
    self._env.set_mindset(side == 'left', player, value)

  def set_position_offset(self, side, player, attack=(0.0, 0.0), defend=(0.0, 0.0)):
    """rl_project (2026-12-08): FootballEnvCore.set_position_offset, side 'left' or 'right'."""
    self._env.set_position_offset(side == 'left', player, attack, defend)

  def apply_archetype(self, side, player, position, name):
    """rl_project phase 0: give a player an archetype's stats mid-game
    (gfootball.env.archetypes; height only applies at kickoff)."""
    from gfootball.env import archetypes
    self.set_player_stats(side, player, archetypes.archetype(position, name)['stats'])

  def get_state(self, to_pickle={}):
    return self._env.get_state(to_pickle)

  def set_state(self, state):
    self._cached_observation = None
    return self._env.set_state(state)

  def tracker_setup(self, start, end):
    self._env.tracker_setup(start, end)

  def render(self, mode='human'):
    self._cached_observation = None
    return self._env.render(mode=mode)

  def disable_render(self):
    self._cached_observation = None
    return self._env.disable_render()
