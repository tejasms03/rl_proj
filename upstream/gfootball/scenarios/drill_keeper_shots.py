# rl_project goalkeeper training drill: our team is ONLY the keeper; the game's
# AI attacks our goal with 3 players. No outfield teammates means no random-
# button noise, and every episode is one attack, so the keeper sees a shot
# every few seconds. Train with:
#   PYTHONPATH=. python -m ppo.examples.train_keeper --scenario drill_keeper_shots ...
# Not part of upstream GRF.

from . import *


def build_scenario(builder):
  builder.config().game_duration = 150  # 15 s: plenty for one attack
  builder.config().deterministic = False
  builder.config().offsides = False
  builder.config().end_episode_on_score = True
  builder.config().end_episode_on_out_of_play = True
  builder.config().end_episode_on_possession_change = True  # keeper saves/holds or clears = attack over
  builder.SetBallPosition(-0.77, 0.0)  # at the middle attacker's feet (our frame), ~12 m out

  builder.SetTeam(Team.e_Left)
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK)  # our keeper, the only player we control

  builder.SetTeam(Team.e_Right)
  # Right team is placed in its own frame: our (x, y) is their (-x, -y).
  builder.AddPlayer(-1.0, 0.0, e_PlayerRole_GK, lazy=True)  # their keeper, far away in their goal
  # v2: moved in to the edge of the box (~12-15 m out). From 25 m the AI didn't
  # shoot; it played the ball back toward its own half.
  builder.AddPlayer(0.78, -0.12, e_PlayerRole_CF)  # our (-0.78,  0.12)
  builder.AddPlayer(0.76, 0.00, e_PlayerRole_CF)   # our (-0.76,  0.00), on the ball
  builder.AddPlayer(0.78, 0.12, e_PlayerRole_CF)   # our (-0.78, -0.12)
