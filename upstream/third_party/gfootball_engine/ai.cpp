// Copyright 2019 Google LLC & Bastiaan Konings
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#undef NDEBUG

#include "src/game_env.hpp"
#include <Python.h>

#ifdef WIN32
#define BOOST_USE_WINDOWS_H
#endif
#include <boost/python.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/sync/interprocess_mutex.hpp>
#include <boost/python/suite/indexing/vector_indexing_suite.hpp>

namespace bp = boost::python;
using namespace boost::python;
using namespace boost::interprocess;
using std::string;

class GameEnv_Python : public GameEnv {
 public:
  PyObject* get_frame_python() {
    ContextHolder c(this);
    screenshoot screen = get_frame();
    PyObject* str = PyBytes_FromStringAndSize(screen.data(), screen.size());
    return str;
  }

  PyObject* get_state_python(const std::string& to_pickle) {
    std::string state = get_state(to_pickle);
    PyObject* str = PyBytes_FromStringAndSize(state.data(), state.size());
    return str;
  }

  PyObject* set_state_python(const std::string& state) {
    std::string from_pickle = set_state(state);
    PyObject* str = PyBytes_FromStringAndSize(from_pickle.data(), from_pickle.size());
    return str;
  }

  // rl_project P1: flat list, see Match::GetPlayerAttributes.
  bp::list get_player_attributes_python(bool left_team) {
    ContextHolder c(this);
    bp::list result;
    for (float value :
         GetGameTask()->GetMatch()->GetPlayerAttributes(left_team ? 0 : 1)) {
      result.append(value);
    }
    return result;
  }

  // rl_project test hook: place the ball at `pos` (engine metres) with
  // velocity `vel` (m/s) and spin (rad/s, Ball::SetRotation axes). Used by
  // grf_tools.ballistics to measure ball physics without player kicks.
  void launch_ball_python(float px, float py, float pz, float vx, float vy,
                          float vz, float sx, float sy, float sz) {
    ContextHolder c(this);
    Ball *ball = GetGameTask()->GetMatch()->GetBall();
    ball->SetPosition(Vector3(px, py, pz));
    ball->SetRotation(sx, sy, sz, 1.0f);
    ball->Touch(Vector3(vx, vy, vz));
  }

  // rl_project phase 0: mid-game stat change, see Match::SetPlayerStats.
  bool set_player_stats_python(bool left_team, int player, bp::list stats) {
    ContextHolder c(this);
    std::vector<float> values;
    for (int i = 0; i < bp::len(stats); i++) values.push_back(bp::extract<float>(stats[i]));
    return GetGameTask()->GetMatch()->SetPlayerStats(left_team ? 0 : 1, player, values);
  }

  // rl_project (2026-12-03): last chosen command per player, see Match::GetLastCommands.
  bp::list get_last_commands_python(bool left_team) {
    ContextHolder c(this);
    bp::list result;
    for (float v : GetGameTask()->GetMatch()->GetLastCommands(left_team ? 0 : 1)) result.append(v);
    return result;
  }

  // rl_project (2026-12-05): what the AI would choose for each player (DAgger), see
  // Match::GetShadowCommands; mode 0 off, 1 agent-controlled players, 2 all (validation).
  bp::list get_shadow_commands_python(bool left_team) {
    ContextHolder c(this);
    bp::list result;
    for (float v : GetGameTask()->GetMatch()->GetShadowCommands(left_team ? 0 : 1)) result.append(v);
    return result;
  }
  // rl_project (2026-12-06): read-only AI internals per player (oracle test), Match::GetOracle.
  bp::list get_oracle_python(bool left_team) {
    ContextHolder c(this);
    bp::list result;
    for (float v : GetGameTask()->GetMatch()->GetOracle(left_team ? 0 : 1)) result.append(v);
    return result;
  }
  void set_shadow_mode_python(int mode) {
    ContextHolder c(this);
    GetGameTask()->GetMatch()->SetShadowMode(mode);
  }

  // rl_project (2026-12-03): team tactics override, see Match::SetTeamTactic.
  bool set_team_tactic_python(bool left_team, std::string name, float value) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->SetTeamTactic(left_team ? 0 : 1, name, value);
  }

  // rl_project (2026-12-07): per-player marking orders, see
  // TeamAIController::SetMarkingOverride.
  bool set_marking_python(bool left_team, int player, int opponent) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetMarkingOverride(player, opponent);
  }

  // rl_project (2026-12-08): named attacking runner, see
  // TeamAIController::SetRunnerOverride.
  bool set_runner_python(bool left_team, int player) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetRunnerOverride(player);
  }

  // rl_project (2026-12-08): per-player formation offsets, see
  // TeamAIController::SetPositionOffset.
  bool set_position_offset_python(bool left_team, int player, float att_dx,
                                  float att_dy, float def_dx, float def_dy) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetPositionOffset(player, att_dx, att_dy, def_dx, def_dy);
  }

  // rl_project (2026-12-08): per-player mindset, see
  // TeamAIController::SetMindSet.
  bool set_mindset_python(bool left_team, int player, float value) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetMindSet(player, value);
  }

  // rl_project (2026-12-08): pressing and stepping out, see
  // TeamAIController::SetPress / SetStepOut.
  bool set_press_python(bool left_team, int chasers, float line_m, float push_m) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetPress(chasers, line_m, push_m);
  }

  bool set_press_cover_python(bool left_team, float shift) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetPressCover(shift);
  }

  bool set_high_line_python(bool left_team, float hold_m, float fallback, float length_m) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetHighLine(hold_m, fallback, length_m);
  }

  bool set_press_window_python(bool left_team, float window_s) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetPressWindow(window_s);
  }

  bool set_position_roles_python(bool left_team, bool on) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetPositionRoles(on);
  }

  bool set_mindset_positioning_python(bool left_team, bool on) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetMindSetPositioning(on);
  }

  bool set_press_slide_python(bool left_team, bool on) {
    ContextHolder c(this);
    GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()->SetPressSlide(on);
    return true;
  }

  bool set_counter_python(bool left_team, int player, float window_s) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetCounter(player, window_s);
  }

  void set_open_goal_shot_python(bool left_team, bool on) {
    ContextHolder c(this);
    GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()->SetOpenGoalShot(on);
  }

  bool set_jockey_python(bool left_team, int player, bool on) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetJockey(player, on);
  }

  bool set_step_out_python(bool left_team, int player, float range_m) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetStepOut(player, range_m);
  }

  // rl_project (2026-12-08): on-ball role, see TeamAIController::SetOnBallStyle.
  bool set_on_ball_style_python(bool left_team, int player, int style) {
    ContextHolder c(this);
    return GetGameTask()->GetMatch()->GetTeam(left_team ? 0 : 1)->GetController()
        ->SetOnBallStyle(player, style);
  }

  void step_python() {
    ContextHolder c(this);
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    step();
    Py_BLOCK_THREADS;
  }

  void render_python(bool swap_buffer) {
    ContextHolder c(this);
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    render(swap_buffer);
    Py_BLOCK_THREADS;
  }

  void reset_python(ScenarioConfig& game_config, bool init_animation) {
    ContextHolder c(this);
    context->step = -1;
    PyThreadState* _save = NULL;
    Py_UNBLOCK_THREADS;
    GetTracker()->setDisabled(true);
    reset(game_config, init_animation);
    GetTracker()->setDisabled(false);
    Py_BLOCK_THREADS;
  }
};

BOOST_PYTHON_MODULE(_gameplayfootball) {
  class_<std::vector<float> >("FloatVec")
      .def(vector_indexing_suite<std::vector<float> >());

  class_<std::vector<int> >("IntVec")
      .def(vector_indexing_suite<std::vector<int> >());

  class_<std::vector<PlayerInfo> >("PlayerInfoVec")
      .def(vector_indexing_suite<std::vector<PlayerInfo> >());

  class_<StringVector>("StringVector")
      .def(boost::python::vector_indexing_suite<StringVector>());

  class_<Position>("Position")
      .def("__getitem__", &Position::env_coord)
      .def("__str__", &Position::debug);

  class_<PlayerInfo>("PlayerInfo")
      .def_readonly("position", &PlayerInfo::player_position)
      .def_readonly("direction", &PlayerInfo::player_direction)
      .def_readonly("tired_factor", &PlayerInfo::tired_factor)
      .def_readonly("has_card", &PlayerInfo::has_card)
      .def_readonly("is_active", &PlayerInfo::is_active)
      .def_readonly("role", &PlayerInfo::role)
      .def_readonly("designated_player", &PlayerInfo::designated_player);

  class_<ControllerInfo>("ControllerInfo", init<int>())
      .add_property("controlled_player", &ControllerInfo::controlled_player);

  class_<std::vector<ControllerInfo> >("ControllerInfoVec").def(
      vector_indexing_suite<std::vector<ControllerInfo> >());

  class_<SharedInfo>("SharedInfo")
      .def_readonly("ball_position", &SharedInfo::ball_position)
      .def_readonly("ball_rotation", &SharedInfo::ball_rotation)
      .def_readonly("ball_direction", &SharedInfo::ball_direction)
      .def_readonly("left_team", &SharedInfo::left_team)
      .def_readonly("right_team", &SharedInfo::right_team)
      .def_readonly("left_goals", &SharedInfo::left_goals)
      .def_readonly("right_goals", &SharedInfo::right_goals)
      .def_readonly("is_in_play", &SharedInfo::is_in_play)
      .def_readonly("ball_owned_team", &SharedInfo::ball_owned_team)
      .def_readonly("ball_owned_player", &SharedInfo::ball_owned_player)
      .add_property("left_controllers", &SharedInfo::left_controllers)
      .add_property("right_controllers", &SharedInfo::right_controllers)
      .def_readonly("game_mode", &SharedInfo::game_mode)
      .def_readonly("step", &SharedInfo::step);

  enum_<GameState>("GameState")
      .value("game_created", GameState::game_created)
      .value("game_initiated", GameState::game_initiated)
      .value("game_running", GameState::game_running)
      .value("game_done", GameState::game_done);

  class_<GameEnv_Python>("GameEnv")
      .def("start_game", &GameEnv_Python::start_game)
      .def("get_info", &GameEnv_Python::get_info)
      .def("get_player_attributes",
           &GameEnv_Python::get_player_attributes_python)
      .def("launch_ball", &GameEnv_Python::launch_ball_python)
      .def("set_player_stats", &GameEnv_Python::set_player_stats_python)
      .def("set_team_tactic", &GameEnv_Python::set_team_tactic_python)
      .def("set_marking", &GameEnv_Python::set_marking_python)
      .def("set_runner", &GameEnv_Python::set_runner_python)
      .def("set_position_offset", &GameEnv_Python::set_position_offset_python)
      .def("set_mindset", &GameEnv_Python::set_mindset_python)
      .def("set_press", &GameEnv_Python::set_press_python)
      .def("set_on_ball_style", &GameEnv_Python::set_on_ball_style_python)
      .def("set_step_out", &GameEnv_Python::set_step_out_python)
      .def("set_jockey", &GameEnv_Python::set_jockey_python)
      .def("set_open_goal_shot", &GameEnv_Python::set_open_goal_shot_python)
      .def("set_press_cover", &GameEnv_Python::set_press_cover_python)
      .def("set_high_line", &GameEnv_Python::set_high_line_python)
      .def("set_press_window", &GameEnv_Python::set_press_window_python)
      .def("set_position_roles", &GameEnv_Python::set_position_roles_python)
      .def("set_mindset_positioning", &GameEnv_Python::set_mindset_positioning_python)
      .def("set_press_slide", &GameEnv_Python::set_press_slide_python)
      .def("set_counter", &GameEnv_Python::set_counter_python)
      .def("get_last_commands", &GameEnv_Python::get_last_commands_python)
      .def("get_shadow_commands", &GameEnv_Python::get_shadow_commands_python)
      .def("get_oracle", &GameEnv_Python::get_oracle_python)
      .def("set_shadow_mode", &GameEnv_Python::set_shadow_mode_python)
      .def("get_frame", &GameEnv_Python::get_frame_python)
      .def("perform_action", &GameEnv_Python::action)
      .def("set_kick_power", &GameEnv_Python::set_kick_power)
      .def("set_direction", &GameEnv_Python::set_direction)
      .def("set_switch_direction", &GameEnv_Python::set_switch_direction)
      .def("sticky_action_state", &GameEnv_Python::sticky_action_state)
      .def("step", &GameEnv_Python::step_python)
      .def("get_state", &GameEnv_Python::get_state_python)
      .def("set_state", &GameEnv_Python::set_state_python)
      .def("reset", &GameEnv_Python::reset_python)
      .def("render", &GameEnv_Python::render_python)
      .def_readwrite("config", &GameEnv_Python::scenario_config)
      .def_readwrite("game_config", &GameEnv_Python::game_config)
      .def_readwrite("state", &GameEnv_Python::state)
      .def_readwrite("waiting_for_game_count",
                     &GameEnv_Python::waiting_for_game_count)
      .def("tracker_setup", &GameEnv::tracker_setup);

  class_<Vector3>("Vector3", init<float, float, float>())
     .def("__getitem__", &Vector3::GetEnvCoord)
     .def("__setitem__", &Vector3::SetEnvCoord);

  class_<GameConfig, SHARED_PTR<GameConfig>, boost::noncopyable>("GameConfig", no_init)
      .def("make", &GameConfig::make)
      .staticmethod("make")
      .def_readwrite("render", &GameConfig::render)
      .def_readwrite("physics_steps_per_frame",
                     &GameConfig::physics_steps_per_frame)
      .def_readwrite("render_resolution_x",
                     &GameConfig::render_resolution_x)
      .def_readwrite("render_resolution_y",
                     &GameConfig::render_resolution_y);

  class_<ScenarioConfig, SHARED_PTR<ScenarioConfig>, boost::noncopyable>(
      "ScenarioConfig", no_init)
      .def("make", &ScenarioConfig::make)
      .staticmethod("make")
      .def_readwrite("ball_position", &ScenarioConfig::ball_position)
      .def_readwrite("left_team", &ScenarioConfig::left_team)
      .def_readwrite("right_team", &ScenarioConfig::right_team)
      .def_readwrite("left_agents", &ScenarioConfig::left_agents)
      .def_readwrite("right_agents", &ScenarioConfig::right_agents)
      .def_readwrite("use_magnet", &ScenarioConfig::use_magnet)
      .def_readwrite("game_engine_random_seed",
                     &ScenarioConfig::game_engine_random_seed)
      .def_readwrite("reverse_team_processing",
                     &ScenarioConfig::reverse_team_processing)
      .def_readwrite("offsides", &ScenarioConfig::offsides)
      .def_readwrite("real_time", &ScenarioConfig::real_time)
      .def_readwrite("left_team_difficulty",
                     &ScenarioConfig::left_team_difficulty)
      .def_readwrite("right_team_difficulty",
                     &ScenarioConfig::right_team_difficulty)
      .def_readwrite("realistic_player_physics",
                     &ScenarioConfig::realistic_player_physics)
      .def_readwrite("realistic_ball_physics",
                     &ScenarioConfig::realistic_ball_physics)
      .def_readwrite("pitch_condition", &ScenarioConfig::pitch_condition)
      .def_readwrite("ball_pace", &ScenarioConfig::ball_pace)
      .def_readwrite("kick_power_control", &ScenarioConfig::kick_power_control)
      .def_readwrite("pass_direction_assist", &ScenarioConfig::pass_direction_assist)
      .def_readwrite("pass_power_assist", &ScenarioConfig::pass_power_assist)
      .def_readwrite("situational_accuracy", &ScenarioConfig::situational_accuracy)
      .def_readwrite("kick_windup_speed", &ScenarioConfig::kick_windup_speed)
      .def_readwrite("injury_time", &ScenarioConfig::injury_time)
      .def_readwrite("pass_reach_assist", &ScenarioConfig::pass_reach_assist)
      .def_readwrite("shot_power_floor", &ScenarioConfig::shot_power_floor)
      .def_readwrite("defend_auto_switch", &ScenarioConfig::defend_auto_switch)
      .def_readwrite("switch_to_ball", &ScenarioConfig::switch_to_ball)
      .def_readwrite("jockey", &ScenarioConfig::jockey)
      .def_readwrite("auto_receive", &ScenarioConfig::auto_receive)
      .def_readwrite("air_ball_switch", &ScenarioConfig::air_ball_switch)
      .def_readwrite("landing_marker", &ScenarioConfig::landing_marker)
      .def_readwrite("selection_ring", &ScenarioConfig::selection_ring)
      .def_readwrite("keeper_auto_save", &ScenarioConfig::keeper_auto_save)
      .def_readwrite("ball_magnet", &ScenarioConfig::ball_magnet)
      .def_readwrite("stall_breaker", &ScenarioConfig::stall_breaker)
      .def_readwrite("skill_stats", &ScenarioConfig::skill_stats)
      .def_readwrite("left_team_name", &ScenarioConfig::left_team_name)
      .def_readwrite("right_team_name", &ScenarioConfig::right_team_name)
      .def_readwrite("left_team_short_name", &ScenarioConfig::left_team_short_name)
      .def_readwrite("left_team_kit", &ScenarioConfig::left_team_kit)
      .def_readwrite("right_team_kit", &ScenarioConfig::right_team_kit)
      .def_readwrite("right_team_short_name", &ScenarioConfig::right_team_short_name)
      .def_readwrite("deterministic", &ScenarioConfig::deterministic)
      .def_readwrite("end_episode_on_score",
                     &ScenarioConfig::end_episode_on_score)
      .def_readwrite("end_episode_on_possession_change",
                     &ScenarioConfig::end_episode_on_possession_change)
      .def_readwrite("end_episode_on_out_of_play",
                     &ScenarioConfig::end_episode_on_out_of_play)
      .def_readwrite("game_duration", &ScenarioConfig::game_duration)
      .def_readwrite("second_half", &ScenarioConfig::second_half)
      .def_readwrite("control_all_players",
                     &ScenarioConfig::control_all_players)
      .def_readonly("dynamic_player_selection",
                    &ScenarioConfig::DynamicPlayerSelection)
      .def_readonly("controllable_left_players",
                    &ScenarioConfig::ControllableLeftPlayers)
      .def_readonly("controllable_right_players",
                    &ScenarioConfig::ControllableRightPlayers);

  class_<std::vector<FormationEntry> >("FormationEntryVec").def(
      vector_indexing_suite<std::vector<FormationEntry> >());

  class_<FormationEntry>("FormationEntry",
                         init<float, float, e_PlayerRole, bool, bool>())
      .def_readonly("role", &FormationEntry::role)
      .add_property("position", &FormationEntry::position_env)
      .def_readwrite("lazy", &FormationEntry::lazy)
      .def_readwrite("controllable", &FormationEntry::controllable)
      .def_readwrite("height", &FormationEntry::height)
      .def_readwrite("preferred_foot", &FormationEntry::preferred_foot)
      .def_readwrite("name", &FormationEntry::name)
      .def_readwrite("skin", &FormationEntry::skin)
      .def_readwrite("hair_style", &FormationEntry::hair_style)
      .def_readwrite("hair_color", &FormationEntry::hair_color)
      .def("set_stat", &FormationEntry::SetStatOverride)
      .def("get_stat", &FormationEntry::GetStatOverride);

  enum_<PlayerStat>("e_PlayerStat")
      .value("physical_balance", physical_balance)
      .value("physical_reaction", physical_reaction)
      .value("physical_acceleration", physical_acceleration)
      .value("physical_velocity", physical_velocity)
      .value("physical_stamina", physical_stamina)
      .value("physical_agility", physical_agility)
      .value("physical_shotpower", physical_shotpower)
      .value("technical_standingtackle", technical_standingtackle)
      .value("technical_slidingtackle", technical_slidingtackle)
      .value("technical_ballcontrol", technical_ballcontrol)
      .value("technical_dribble", technical_dribble)
      .value("technical_shortpass", technical_shortpass)
      .value("technical_highpass", technical_highpass)
      .value("technical_header", technical_header)
      .value("technical_shot", technical_shot)
      .value("technical_volley", technical_volley)
      .value("mental_calmness", mental_calmness)
      .value("mental_workrate", mental_workrate)
      .value("mental_resilience", mental_resilience)
      .value("mental_defensivepositioning", mental_defensivepositioning)
      .value("mental_offensivepositioning", mental_offensivepositioning)
      .value("mental_vision", mental_vision);

  enum_<e_PlayerRole>("e_PlayerRole")
      .value("e_PlayerRole_GK", e_PlayerRole::e_PlayerRole_GK)
      .value("e_PlayerRole_CB", e_PlayerRole::e_PlayerRole_CB)
      .value("e_PlayerRole_LB", e_PlayerRole::e_PlayerRole_LB)
      .value("e_PlayerRole_RB", e_PlayerRole::e_PlayerRole_RB)
      .value("e_PlayerRole_DM", e_PlayerRole::e_PlayerRole_DM)
      .value("e_PlayerRole_CM", e_PlayerRole::e_PlayerRole_CM)
      .value("e_PlayerRole_LM", e_PlayerRole::e_PlayerRole_LM)
      .value("e_PlayerRole_RM", e_PlayerRole::e_PlayerRole_RM)
      .value("e_PlayerRole_AM", e_PlayerRole::e_PlayerRole_AM)
      .value("e_PlayerRole_CF", e_PlayerRole::e_PlayerRole_CF);

  enum_<e_RenderingMode>("e_RenderingMode")
      .value("e_Disabled", e_RenderingMode::e_Disabled)
      .value("e_Onscreen", e_RenderingMode::e_Onscreen)
      .value("e_Offscreen", e_RenderingMode::e_Offscreen);

  enum_<e_GameMode>("e_GameMode")
      .value("e_GameMode_Normal", e_GameMode::e_GameMode_Normal)
      .value("e_GameMode_KickOff", e_GameMode::e_GameMode_KickOff)
      .value("e_GameMode_GoalKick", e_GameMode::e_GameMode_GoalKick)
      .value("e_GameMode_FreeKick", e_GameMode::e_GameMode_FreeKick)
      .value("e_GameMode_Corner", e_GameMode::e_GameMode_Corner)
      .value("e_GameMode_ThrowIn", e_GameMode::e_GameMode_ThrowIn)
      .value("e_GameMode_Penalty", e_GameMode::e_GameMode_Penalty);

  enum_<Action>("e_BackendAction")
    .value("idle", Action::game_idle)
    .value("left", Action::game_left)
    .value("top_left", Action::game_top_left)
    .value("top", Action::game_top)
    .value("top_right", Action::game_top_right)
    .value("right", Action::game_right)
    .value("bottom_right", Action::game_bottom_right)
    .value("bottom", Action::game_bottom)
    .value("bottom_left", Action::game_bottom_left)
    .value("long_pass", Action::game_long_pass)
    .value("high_pass", Action::game_high_pass)
    .value("short_pass", Action::game_short_pass)
    .value("shot", Action::game_shot)
    .value("keeper_rush", Action::game_keeper_rush)
    .value("sliding", Action::game_sliding)
    .value("pressure", Action::game_pressure)
    .value("team_pressure", Action::game_team_pressure)
    .value("switch", Action::game_switch)
    .value("sprint", Action::game_sprint)
    .value("dribble", Action::game_dribble)
    .value("release_direction", Action::game_release_direction)
    .value("release_long_pass", Action::game_release_long_pass)
    .value("release_high_pass", Action::game_release_high_pass)
    .value("release_short_pass", Action::game_release_short_pass)
    .value("release_shot", Action::game_release_shot)
    .value("release_keeper_rush", Action::game_release_keeper_rush)
    .value("release_sliding", Action::game_release_sliding)
    .value("release_pressure", Action::game_release_pressure)
    .value("release_team_pressure", Action::game_release_team_pressure)
    .value("release_switch", Action::game_release_switch)
    .value("release_sprint", Action::game_release_sprint)
    .value("release_dribble", Action::game_release_dribble)
    .value("builtin_ai", Action::game_builtin_ai)
    .value("curl_shot", Action::game_curl_shot)
    .value("chip", Action::game_chip)
    .value("through_ball", Action::game_through_ball);

  enum_<e_Team>("e_Team")
      .value("e_Left", e_Team::e_Left)
      .value("e_Right", e_Team::e_Right);
}
