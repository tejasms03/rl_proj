# rl_project goalkeeper training drill: a through ball has just been played.
# The ball is loose behind our back four, ~13-14 m from our goal; their striker
# sprints for it from level with our line (~16 m away). Keeper gets there first
# = he claims it; striker first = he's through on goal. Our 4 defenders should
# stand still (train/eval with --others idle), so the only moving player of
# ours is the keeper. Not part of upstream GRF.

from . import *


def build_scenario(builder):
  builder.config().game_duration = 100  # 10 s: the race plus a finish
  builder.config().deterministic = False
  builder.config().offsides = False
  builder.config().end_episode_on_score = True
  builder.config().end_episode_on_out_of_play = True
  builder.config().end_episode_on_possession_change = True
  builder.SetBallPosition(-0.76, 0.0)  # loose, behind our line (our frame): ~13 m from our goal

  builder.SetTeam(Team.e_Left)
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)    # our keeper
  builder.AddPlayer(-0.5, -0.15, e_PlayerRole_CB)  # our back four, level at x = -0.5
  builder.AddPlayer(-0.5, -0.05, e_PlayerRole_CB)
  builder.AddPlayer(-0.5, 0.05, e_PlayerRole_CB)
  builder.AddPlayer(-0.5, 0.15, e_PlayerRole_CB)

  builder.SetTeam(Team.e_Right)
  # Right team is placed in its own frame: our (x, y) is their (-x, -y).
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK, lazy=True)  # their keeper, far away in their goal
  # v2: the striker starts just PAST our line, in the gap between the two middle
  # defenders. Level with the line (v1) the game's AI stopped short of our
  # defenders and never ran in behind. Now it's a fair race: striker ~12.5 m
  # from the ball, keeper ~13 m.
  builder.AddPlayer(0.53, 0.0, e_PlayerRole_CF)             # our (-0.53, 0.0)
