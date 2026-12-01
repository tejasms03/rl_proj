# rl_project goalkeeper training drill: a cross. Their winger has the ball wide
# on our right, near our byline (~25 m out to the side, ~8 m up from the goal
# line); two of their attackers wait in our box, unmarked. The keeper reads the
# ball into the box: come out and claim it, or stay and cover the goal. Our team
# is only the keeper. Not part of upstream GRF.

from . import *


def build_scenario(builder):
  builder.config().game_duration = 100  # 10 s: the cross and the finish
  builder.config().deterministic = False
  builder.config().offsides = False
  builder.config().end_episode_on_score = True
  builder.config().end_episode_on_out_of_play = True
  builder.config().end_episode_on_possession_change = True
  builder.SetBallPosition(-0.85, 0.30)  # at the winger's feet (our frame)

  builder.SetTeam(Team.e_Left)
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)  # our keeper, the only player we control

  builder.SetTeam(Team.e_Right)
  # Right team is placed in its own frame: our (x, y) is their (-x, -y).
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK, lazy=True)  # their keeper, far away in their goal
  builder.AddPlayer(0.85, -0.30, e_PlayerRole_RM)  # our (-0.85,  0.30): the winger, on the ball
  builder.AddPlayer(0.88, -0.03, e_PlayerRole_CF)  # our (-0.88,  0.03): near post, in the box
  builder.AddPlayer(0.84, 0.06, e_PlayerRole_CF)   # our (-0.84, -0.06): far post, in the box
