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

// written by bastiaan konings schuiling 2008 - 2015
// this work is public domain. the code is undocumented, scruffy, untested, and should generally not be used for anything important.
// i do not offer support, so don't ask. to be used for inspiration :)

#include "../../../main.hpp"

#include "elizacontroller.hpp"

#include <cmath>
#include <cstdlib>
#include <string>

float HabitWeight(int habit, float dflt);  // rl_project: on-ball habit weights (defined below)

#include "../../AIsupport/mentalimage.hpp"
#include "../../AIsupport/AIfunctions.hpp"

#include "../humanoid/humanoid_utils.hpp"

#include "strategies/strategy.hpp"
#include "../playerofficial.hpp"

// rl_project (2026-12-09): offside-aware attacking, per team. RL_OFFSIDE_AWARE bitmask: 1 = left team,
// 2 = right team, 0 (default) = upstream. Barca's 30 offsides in Tejas's 7 recorded matches: in 18 our
// line was stepping up, 23 of 30 runners were not running in behind (< 2 m/s toward goal), and the passer
// picked them anyway. With it on: (1) the passer skips a mate standing beyond the line, (2) a runner
// holds 1.5 m onside instead of 0.08 m.
static bool OffsideAware(Team *team) {
  static const int mask = getenv("RL_OFFSIDE_AWARE") ? atoi(getenv("RL_OFFSIDE_AWARE")) : 0;
  return (mask >> team->GetID()) & 1;
}

// rl_project (2026-12-10): weaker run-direction pull on AI shots in the box, team bitmask RL_SHOT_PULL.
static bool ShotPull(Team *team) {
  static const int mask = getenv("RL_SHOT_PULL") ? atoi(getenv("RL_SHOT_PULL")) : 0;
  return (mask >> team->GetID()) & 1;
}

// rl_project (2026-12-10): no shot while running away from goal, team bitmask RL_SHOT_TURN.
static bool ShotTurn(Team *team) {
  static const int mask = getenv("RL_SHOT_TURN") ? atoi(getenv("RL_SHOT_TURN")) : 0;
  return (mask >> team->GetID()) & 1;
}

// rl_project (2026-12-10): no aim error for attackers' shots, team bitmask RL_SHOT_NOISE.
static bool ShotNoiseOff(Team *team) {
  static const int mask = getenv("RL_SHOT_NOISE") ? atoi(getenv("RL_SHOT_NOISE")) : 0;
  return (mask >> team->GetID()) & 1;
}

// rl_project (2026-12-10): AI shot post target 2.6 m from the centre instead of 3.5 m, team bitmask RL_SHOT_TARGET.
// Shot log, 12 bot matches: every Barca shot aimed at a post (3.5 m; posts 3.66 m) and the aim error (up to
// +-0.58 m) put 46 of 112 aims outside the post before the run-direction pull.
static bool ShotTarget(Team *team) {
  static const int mask = getenv("RL_SHOT_TARGET") ? atoi(getenv("RL_SHOT_TARGET")) : 0;
  return (mask >> team->GetID()) & 1;
}

// rl_project (2026-12-09) finishing, team bitmask RL_AI_FINISH (off by default; 2 = right team).
// v3 (v1 failed the drill: aiming nearer the centre gave the keeper more saves, docs/ai_finish/RESULT_v1.md;
// the run-direction changes were dropped: in Tejas's games shots running across goal scored most, 42%).
// With it on: (a) an open-goal shot is never backed by a pass (if the shot cannot start this tick the
// carrier keeps the ball), (b) penalties aim within +-3.0 m instead of +-5 m (27% of planned penalties
// were outside the posts). Nothing else changes.
static bool AiFinish(Team *team) {
  static const int mask = getenv("RL_AI_FINISH") ? atoi(getenv("RL_AI_FINISH")) : 0;
  return (mask >> team->GetID()) & 1;
}

ElizaController::ElizaController(Match *match, bool lazyPlayer)
    : PlayerController(match), lazyPlayer(lazyPlayer) {
  DO_VALIDATION;
}

ElizaController::~ElizaController() { DO_VALIDATION; }

void ElizaController::RequestCommand(PlayerCommandQueue &commandQueue) {
  DO_VALIDATION;
  auto _mentalImage = match->GetMentalImage(_mentalImageTime);
  lastSwitchTimeDuration_ms = 0;
  lastSwitchTime_ms = 0;

  CastPlayer()->SetDesiredTimeToBall_ms(0);

  _CalculateSituation();

  _Preprocess(); // calculate some variables


  FormationEntry entry = CastPlayer()->GetDynamicFormationEntry();
  float mindSet = AI_GetPlayerMindSet(CastPlayer());


  // input

  Vector3 rawInputDirection = player->GetDirectionVec();
  float rawInputVelocityFloat = idleVelocity;
  Vector3 manualMovementDirection = player->GetDirectionVec();
  float manualMovementVelocityFloat = idleVelocity;

  bool manualMovement = false;
  bool extraHaste = false;


  // celebrate good times come on!

  if (!match->IsInPlay() && match->IsGoalScored()) {
    DO_VALIDATION;
    _AddCelebration(commandQueue);
    return;
  }

  // look at referee

  else if (!match->IsInPlay() &&
           match->GetReferee()->GetBuffer().active == true &&
           (match->GetReferee()->GetCurrentFoulType() == 2 ||
            match->GetReferee()->GetCurrentFoulType() == 3) &&
           match->GetReferee()->GetBuffer().stopTime <
               match->GetActualTime_ms() - 1000 &&
           match->GetReferee()->GetBuffer().prepareTime >
               match->GetActualTime_ms()) {
    DO_VALIDATION;

    // look at referee
    PlayerCommand command;
    command.desiredFunctionType = e_FunctionType_Movement;
    command.useDesiredMovement = true;
    command.useDesiredLookAt = true;
    command.desiredDirection = CastPlayer()->GetDirectionVec();
    assert(command.desiredDirection.coords[2] == 0.0f);
    command.desiredVelocityFloat = idleVelocity;
    command.desiredLookAt = match->GetOfficials()->GetReferee()->GetPosition();
    commandQueue.push_back(command);

    return;
  }

  // stand still
  else if (!match->IsInPlay() || lazyPlayer) {
    DO_VALIDATION;  // this whole if/then/else structure is ugly and unclear

    PlayerCommand command;
    command.desiredFunctionType = e_FunctionType_Movement;
    command.useDesiredMovement = true;
    if (match->GetBallRetainer() == player) {
      DO_VALIDATION;
      command.desiredDirection = (Vector3(0) - player->GetPosition()).GetNormalized(player->GetDirectionVec());
    } else {
      command.desiredDirection = player->GetDirectionVec();
    }
    command.desiredVelocityFloat = idleVelocity;
    // if (!match->IsInSetPiece()) { DO_VALIDATION;
    command.desiredDirection =
        (player->GetDirectionVec() * 0.6f +
         (Vector3(0) - player->GetPosition())
                 .GetNormalized(player->GetDirectionVec()) *
             0.4f)
            .GetNormalized(player->GetDirectionVec());
    command.desiredVelocityFloat = ClampVelocity(
        player->GetFloatVelocity() * 0.95f - boostrandom(0.0f, 3.2f));
    //}
    command.useDesiredLookAt = true;
    command.desiredLookAt =
        player->GetPosition() +
        (match->GetBall()->Predict(0).Get2D() - player->GetPosition())
                .GetNormalized(command.desiredDirection) *
            10.0f;
    commandQueue.push_back(command);

    return;
  }

  // set piece taking

  else if ((match->IsInSetPiece() &&
            team->GetController()->GetPieceTaker() == player) ||
           match->GetBallRetainer() == player) {
    DO_VALIDATION;

    PlayerCommand actionCommand;

    if (team->GetController()->GetSetPieceType() == e_GameMode_Penalty) {
      DO_VALIDATION;

      actionCommand.desiredFunctionType = e_FunctionType_Shot;
      actionCommand.useDesiredMovement = false;
      actionCommand.useDesiredLookAt = false;
      actionCommand.touchInfo.desiredDirection =
          (Vector3(-team->GetDynamicSide() * pitchHalfW,
                   AiFinish(team) ? boostrandom(-3.0f, 3.0f) : boostrandom(-5, 5),
                   0) -
           CastPlayer()->GetPosition())
              .GetNormalized(Vector3(-team->GetDynamicSide(), 0, 0));
      actionCommand.touchInfo.desiredPower = boostrandom(0.4f, 1.0f);
      commandQueue.push_back(actionCommand);

    } else {
      actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
      actionCommand.useDesiredMovement = false;
      actionCommand.useDesiredLookAt = false;
      actionCommand.touchInfo.inputDirection = player->GetDirectionVec();
      actionCommand.touchInfo.inputPower = 0.5f;
      actionCommand.touchInfo.autoDirectionBias = 1.0f;
      actionCommand.touchInfo.autoPowerBias = 1.0f;

      actionCommand.touchInfo.forcedTargetPlayer = 0;

      Vector3 desiredTargetPosition;
      bool doCommand = true;

      if (team->GetController()->GetSetPieceType() == e_GameMode_GoalKick) {
        DO_VALIDATION;
        if (boostrandom(0.0f, 1.0f) > 0.4f && team->GetHumanGamerCount() == 0) {
          DO_VALIDATION;
          actionCommand.desiredFunctionType = e_FunctionType_HighPass;
          desiredTargetPosition =
              Vector3((pitchHalfW * -team->GetDynamicSide()) * 0.2f,
                      boostrandom(-pitchHalfH, pitchHalfH), 0.0f);
        } else {
          actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
          desiredTargetPosition =
              Vector3(player->GetPosition().coords[0] * 0.9f,
                      boostrandom(-pitchHalfH, pitchHalfH), 0.0f);
        }

      } else if (team->GetController()->GetSetPieceType() ==
                 e_GameMode_KickOff) {
        DO_VALIDATION;
        actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
        desiredTargetPosition = player->GetPosition() + player->GetDirectionVec() * 1.0f;

      } else if (team->GetController()->GetSetPieceType() ==
                 e_GameMode_FreeKick) {
        DO_VALIDATION;
        if (boostrandom(0.0f, 1.0f) > 0.5f) {
          DO_VALIDATION;
          actionCommand.desiredFunctionType = e_FunctionType_HighPass;
          desiredTargetPosition = Vector3(pitchHalfW * -team->GetDynamicSide(),
                                          boostrandom(-10.0f, 10.0f), 0.0f);
        } else {
          actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
          desiredTargetPosition =
              player->GetPosition() + Vector3(-team->GetDynamicSide() * 10.0f,
                                              boostrandom(-10.0f, 10.0f), 0.0f);
        }

      } else if (team->GetController()->GetSetPieceType() ==
                 e_GameMode_Corner) {
        DO_VALIDATION;
        if (boostrandom(0.0f, 1.0f) > 0.3f) {
          DO_VALIDATION;
          actionCommand.desiredFunctionType = e_FunctionType_HighPass;
          desiredTargetPosition =
              Vector3((pitchHalfW * -team->GetDynamicSide()) *
                          (0.99f - boostrandom(0.0f, 0.12f)),
                      boostrandom(-10.0f, 10.0f), 0.0f);
        } else {
          actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
          desiredTargetPosition =
              Vector3((pitchHalfW * -team->GetDynamicSide()) * 0.8f,
                      player->GetPosition().coords[1] * 0.8f, 0.0f);
        }

      } else if (team->GetController()->GetSetPieceType() ==
                 e_GameMode_ThrowIn) {
        DO_VALIDATION;
        actionCommand.desiredFunctionType = e_FunctionType_ShortPass;
        desiredTargetPosition = player->GetPosition(); // closest to player

      } else if (match->GetBallRetainer() == player) {
        DO_VALIDATION;  // keeper fetched ball, probably
        actionCommand.desiredFunctionType = e_FunctionType_HighPass;
        desiredTargetPosition =
            Vector3(pitchHalfW * team->GetDynamicSide(),
                    boostrandom(-pitchHalfH, pitchHalfH), 0.0f);
        Player *targetPlayer = AI_GetClosestPlayer(team, desiredTargetPosition, false, CastPlayer());

        if (targetPlayer) {
          DO_VALIDATION;
          // check if this player is away from opponents, before throwing ball to him
          Player *closestOpp = AI_GetClosestPlayer(match->GetTeam(abs(team->GetID() - 1)), targetPlayer->GetPosition(), false, 0);
          if (closestOpp) {
            DO_VALIDATION;
            if (((closestOpp->GetPosition() +
                  closestOpp->GetMovement() * 0.1f) -
                 targetPlayer->GetPosition())
                        .GetLength() > 10.0f ||
                CastPlayer()->GetPossessionDuration_ms() > 4000) {
              DO_VALIDATION;  // last touch bias is maximum so he won't hold
                              // forever
              actionCommand.touchInfo.forcedTargetPlayer = targetPlayer;
            } else {
              doCommand = false;
            }
          }
        }
      }

      if (doCommand) {
        DO_VALIDATION;
        if (actionCommand.touchInfo.forcedTargetPlayer == 0) actionCommand.touchInfo.forcedTargetPlayer = AI_GetClosestPlayer(team, desiredTargetPosition, false, CastPlayer());
        AI_GetPass(CastPlayer(), actionCommand.desiredFunctionType, actionCommand.touchInfo.inputDirection, actionCommand.touchInfo.inputPower, actionCommand.touchInfo.autoDirectionBias, actionCommand.touchInfo.autoPowerBias, actionCommand.touchInfo.desiredDirection, actionCommand.touchInfo.desiredPower, actionCommand.touchInfo.targetPlayer, actionCommand.touchInfo.forcedTargetPlayer);
        commandQueue.push_back(actionCommand);
      }
    }

    // remember, we are still in the 'set piece / ballretainer' if{}

    if (match->GetBallRetainer() != player) {
      DO_VALIDATION;  // must be set piece taker, then
      PlayerCommand command;
      command.desiredFunctionType = e_FunctionType_Movement;
      command.useDesiredMovement = true;
      command.useDesiredLookAt = true;

      AI_GetBallControlMovement(
          _mentalImage, CastPlayer(), player->GetDirectionVec(),
          walkVelocity, command.desiredDirection, command.desiredVelocityFloat,
          command.desiredLookAt);
      assert(command.desiredDirection.coords[2] == 0.0f);

      commandQueue.push_back(command);
      return;
    } else {  // must be ball retainer
      PlayerCommand command;
      command.desiredFunctionType = e_FunctionType_Movement;
      command.useDesiredMovement = true;
      command.desiredDirection = (actionCommand.touchInfo.desiredDirection.GetLength() > 0.0f) ? actionCommand.touchInfo.desiredDirection.Get2D().GetNormalized(player->GetDirectionVec()) : (Vector3(0) - player->GetPosition()).GetNormalized(player->GetDirectionVec());
      command.desiredVelocityFloat = idleVelocity;
      command.useDesiredLookAt = true;
      command.desiredLookAt = player->GetPosition() + command.desiredDirection * 10.0f;
      commandQueue.push_back(command);
      if (team->GetController()->GetSetPieceType() == e_GameMode_ThrowIn) {
        DO_VALIDATION;
        //printf("elizacontroller throw in doCommand (green pilon == target)\n");
        //SetGreenDebugPilon(command.desiredLookAt);
      }
      return;
    }

  }

  // default strategies for defensively, midfielders and offensively positioned
  // players

  else if (match->IsInPlay() && !match->IsInSetPiece() &&
           match->GetBallRetainer() != player &&
           match->GetDesignatedPossessionPlayer() != player &&
           CastPlayer()->GetFormationEntry().role != e_PlayerRole_GK) {
    DO_VALIDATION;  //(match->GetDesignatedPossessionPlayer() != player ||
                    //(CastPlayer()->GetFormationEntry().role == e_PlayerRole_GK
                    //&& !CastPlayer()->HasPossession()))) { DO_VALIDATION;
    e_PlayerRole realRole = team->GetController()->RealRole(CastPlayer()->GetFormationEntry());  // rl_project: RealRole
    if (realRole == e_PlayerRole_LB ||
        realRole == e_PlayerRole_CB ||
        realRole == e_PlayerRole_RB) {
      DO_VALIDATION;
      defenseStrategy.RequestInput(this, _mentalImage, rawInputDirection,
                                   rawInputVelocityFloat);
    } else if (realRole == e_PlayerRole_DM ||
               realRole == e_PlayerRole_LM ||
               realRole == e_PlayerRole_CM ||
               realRole == e_PlayerRole_RM ||
               realRole == e_PlayerRole_AM) {
      DO_VALIDATION;
      midfieldStrategy.RequestInput(this, _mentalImage, rawInputDirection,
                                    rawInputVelocityFloat);
    } else if (realRole == e_PlayerRole_CF) {
      DO_VALIDATION;
      offenseStrategy.RequestInput(this, _mentalImage, rawInputDirection,
                                   rawInputVelocityFloat);
    }

  }

  // dribble, pass, etcetera
  else if (match->IsInPlay() && !match->IsInSetPiece() &&
           match->GetDesignatedPossessionPlayer() == player &&
           (team->GetHumanGamerCount() == 0 ||
           (!CastPlayer()->ExternalControllerActive() && CastPlayer()->ExternalController())) &&
           CastPlayer()->GetFormationEntry().role != e_PlayerRole_GK) {
    DO_VALIDATION;
    if (CastPlayer()->GetTimeNeededToGetToBall_ms() < 1000) {
      DO_VALIDATION;
      GetOnTheBallCommands(commandQueue, rawInputDirection, rawInputVelocityFloat);
    }
    extraHaste = false;
  }

  else if (match->IsInPlay() && !match->IsInSetPiece() &&
           CastPlayer()->GetFormationEntry().role == e_PlayerRole_GK) {
    DO_VALIDATION;
    // keeper's mental image for deflections is near-instant; let's just call it premonition ;)
    goalieStrategy.CalculateIfBallIsBoundForGoal(this, _mentalImage);
    bool boundForGoal = goalieStrategy.IsBallBoundForGoal();
    if (boundForGoal) manualMovement = true;
    if (CastPlayer() != match->GetDesignatedPossessionPlayer()) manualMovement = true;
    goalieStrategy.RequestInput(this, _mentalImage,
                                manualMovementDirection,
                                manualMovementVelocityFloat);

    //if (boundForGoal && hasUniquePossession) printf("has unique possession, so no deflect anims (poss: %f)\n", possessionAmount);
    if (!hasUniquePossession || possessionAmount < 3.4f) {
      DO_VALIDATION;
      bool onlyPickupAnims = false;
      if (!boundForGoal && possessionAmount > 1.3f) onlyPickupAnims = true;
      _KeeperDeflectCommand(commandQueue, onlyPickupAnims);
    }

    if (CastPlayer()->GetTimeNeededToGetToBall_ms() < 1000 &&
        match->GetDesignatedPossessionPlayer() == player) {
      DO_VALIDATION;
      GetOnTheBallCommands(commandQueue, rawInputDirection, rawInputVelocityFloat);
    }
  }

  bool forceMagnet = false;

  // team pressure
  float ballDistance = _mentalImage->GetBallPrediction(0).Get2D().GetDistance(player->GetPosition());
  if (match->IsInPlay() && !match->IsInSetPiece() &&
      ((team->GetController()->GetEndApplyTeamPressure_ms() > match->GetActualTime_ms() && team->GetController()
                                                                                                   ->GetTeamPressurePlayer() ==
                                                                                               player) /*|| (player == team->GetDesignatedTeamPossessionPlayer() && ballDistance < 8.0f && CastPlayer()->GetManMarkingID() == -1) */) &&
      !teamHasBestPossession &&
      match->GetDesignatedPossessionPlayer() != player &&
      CastPlayer()->GetFormationEntry().role != e_PlayerRole_GK) {
    DO_VALIDATION;
    forceMagnet = true;
  }

  _SetInput(rawInputDirection, rawInputVelocityFloat);
  if (rawInputDirection.GetLength() != 0) lastDesiredDirection = rawInputDirection; else
                                          lastDesiredDirection = player->GetDirectionVec();
  lastDesiredVelocity = rawInputVelocityFloat;

  if (match->IsInPlay() && !match->IsInSetPiece()) {
    DO_VALIDATION;

    // ball control?
    _BallControlCommand(commandQueue, false, false, false); // last param true == enable sticky run direction.

    // trap?
    _TrapCommand(commandQueue);

    // interfere?
    bool byAnyMeans = false;
    // rl_project (2026-12-08): pressing / stepping-out duty
    Player *dutyCarrier = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
    bool duty = oppTeamHasPossession && dutyCarrier &&
                (team->GetController()->PressRank(CastPlayer()) == 0 ||
                 team->GetController()->StepsOut(CastPlayer(), dutyCarrier));
    _InterfereCommand(commandQueue, byAnyMeans, duty);

    // sliding?
    _SlidingCommand(commandQueue);

    // rl_project (2026-12-08): a pressing / stepping-out duty player commits: slide for the
    // ball when it is 0.6-1.8 m away and their player has it (the upstream slide also needs a
    // clear angle and a slow carrier; a standing challenge rarely reaches a shielded ball).
    // rl_project (2026-12-08): with set_press_slide(false) the press chaser does not slide
    // (standing tackle only); a defender stepping out still may.
    bool slideDuty = duty && (team->GetController()->PressSlide() ||
                              team->GetController()->StepsOut(CastPlayer(), dutyCarrier));
    if (slideDuty && match->GetBallRetainer() == 0) {
      Vector3 ballPos = match->GetMentalImage(20)->GetBallPrediction(200);
      Vector3 playerPos = player->GetPosition() + player->GetMovement() * 0.2;
      float ballDist = (playerPos - ballPos).GetLength();
      if (ballDist > 0.6f && ballDist < 1.8f) {
        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_Sliding;
        command.useDesiredMovement = true;
        command.desiredDirection = (ballPos.Get2D() - playerPos)
                                       .GetNormalized(Vector3(-team->GetDynamicSide(), 0, 0));
        command.desiredVelocityFloat = sprintVelocity;
        command.useDesiredLookAt = true;
        command.desiredLookAt = CastPlayer()->GetPosition() + CastPlayer()->GetMovement() * 0.1f +
                                command.desiredDirection * 10.0f;
        commandQueue.push_back(command);
      }
    }
  }

  // movement
  if (!manualMovement && match->IsInPlay() && !match->IsInSetPiece()) {
    DO_VALIDATION;

    Player *opp = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();

    if (CastPlayer() != match->GetDesignatedPossessionPlayer()) {
      DO_VALIDATION;

      float mindSet = AI_GetPlayerMindSet(CastPlayer());
      float huntDistanceThreshold = 10.0f + (1.0f - mindSet) * 10.0f; // 10 + .. * 10
      huntDistanceThreshold *= 0.5f * CastPlayer()->GetFatigueFactorInv() +
                               0.5f * (1.0f - NormalizedClamp(CastPlayer()->GetAverageVelocity(10), idleVelocity, sprintVelocity));
      huntDistanceThreshold *=
          0.3f + CastPlayer()->GetTeam()->GetAiDifficulty() * 0.7f;
      huntDistanceThreshold *=  // rl_project: 1 unless set from Python
          CastPlayer()->GetTeam()->GetController()->GetPressScale();

      if (forceMagnet) {
        DO_VALIDATION;

        // make sure the movement command magnets get the best input (which is then used as 'hint' for the 'toball' functions)

        inputDirection = Vector3(team->GetDynamicSide() * pitchHalfW, 0, 0) -
                         CastPlayer()->GetPosition();
        inputVelocityFloat = idleVelocity;
        inputDirection.Normalize(CastPlayer()->GetDirectionVec());

      } else if (oppTeamHasPossession &&
                 team->GetController()->JockeyNow(CastPlayer(), opp)) {
        DO_VALIDATION;
        // rl_project (2026-12-09) jockey, the same rule as the human jockey
        // (humancontroller.cpp): hold 2 m goal-side of the ball, close at a matching pace.
        const Vector3 ballNow = match->GetBall()->Predict(0).Get2D();
        const Vector3 ownGoal(team->GetDynamicSide() * pitchHalfW, 0, 0);
        const Vector3 spot = ballNow + (ownGoal - ballNow).GetNormalized(0) * 2.0f;
        const Vector3 toSpot = spot - CastPlayer()->GetPosition();
        const float distance = toSpot.GetLength();
        if (distance < 0.4f) {
          inputDirection = (ballNow - CastPlayer()->GetPosition()).GetNormalized(CastPlayer()->GetDirectionVec());
          inputVelocityFloat = idleVelocity;
        } else {
          inputDirection = toSpot.GetNormalized(CastPlayer()->GetDirectionVec());
          inputVelocityFloat = distance > 6.0f ? sprintVelocity
                               : distance > 2.0f ? walkVelocity : dribbleVelocity;
        }
      } else if (oppTeamHasPossession &&
                 (team->GetController()->PressRank(CastPlayer()) == 0 ||
                  team->GetController()->StepsOut(CastPlayer(), opp))) {
        DO_VALIDATION;
        // rl_project (2026-12-08): first presser or a defender stepping out engages the
        // carrier straight (upstream never steps straight forward: NeedDefendingMovement).
        forceMagnet = true;
        extraHaste = true;
        inputDirection = (opp->GetPosition() + opp->GetMovement() * 0.2f -
                          CastPlayer()->GetPosition())
                             .GetNormalized(CastPlayer()->GetDirectionVec());
        inputVelocityFloat = sprintVelocity;
      } else if (oppTeamHasPossession &&
                 team->GetController()->PressRank(CastPlayer()) > 0) {
        DO_VALIDATION;
        // rl_project (2026-12-08): supporting presser closes the carrier's goal-side angle,
        // straight forward if needed.
        Vector3 defendPosition = GetDefendPosition(opp);
        inputDirection = (defendPosition - CastPlayer()->GetPosition())
                             .GetNormalized(CastPlayer()->GetDirectionVec());
        inputVelocityFloat = clamp(
            (defendPosition - CastPlayer()->GetPosition()).GetLength() *
                distanceToVelocityMultiplier,
            0.0f, sprintVelocity);
        forceMagnet = true;
      } else if (GetScenarioConfig().stall_breaker && !teamHasBestPossession &&
                 CastPlayer()->GetManMarking() == opp &&
                 opp->GetPossessionDuration_ms() > 3000 &&
                 opp->GetAverageVelocity(2.0f) < idleDribbleSwitch &&
                 ((opp->GetPosition() + opp->GetMovement() * 0.12f) -
                  (CastPlayer()->GetPosition() +
                   CastPlayer()->GetMovement() * 0.04f))
                         .GetLength() < huntDistanceThreshold) {
        DO_VALIDATION;
        // rl_project stall breaker (ScenarioConfig::stall_breaker, v2):
        // the marker of a carrier who has stood on the ball > 3 s goes to win
        // it, as the team-pressure player does (ball magnet, haste). Upstream
        // never lets a marker hunt, and its hunt never steps straight forward
        // (NeedDefendingMovement), so such a carrier is never challenged.
        forceMagnet = true;
        extraHaste = true;
        inputDirection = (opp->GetPosition() - CastPlayer()->GetPosition())
                             .GetNormalized(CastPlayer()->GetDirectionVec());
        inputVelocityFloat = sprintVelocity;
      } else if (!teamHasBestPossession && !CastPlayer()->GetManMarking() &&
                 ((opp->GetPosition() + opp->GetMovement() * 0.12f) -
                  (CastPlayer()->GetPosition() +
                   CastPlayer()->GetMovement() * 0.04f))
                         .GetLength() < huntDistanceThreshold) {
        DO_VALIDATION;  // defend player

        if (player == team->GetDesignatedTeamPossessionPlayer() &&
            possessionAmount > 0.8f) {
          DO_VALIDATION;
          forceMagnet = true;  // don't give up battles too easily
          extraHaste = true;
        }

        // or, defend an opponent, if we don't have anything better to do anyway

        Player *opp = match->GetTeam(abs(team->GetID() - 1))
                          ->GetDesignatedTeamPossessionPlayer();

        int huntingPlayersNum =
            2;  // remember, this includes players with man marking id that are
                // not controlled by this hunting code
        std::vector<Player *> closestPlayers;
        AI_GetClosestPlayers(team,
                             opp->GetPosition() + opp->GetMovement() * 0.1f,
                             false, closestPlayers, huntingPlayersNum);
        bool close = false;
        for (unsigned int i = 0; i < closestPlayers.size(); i++) {
          DO_VALIDATION;
          if (closestPlayers[i] == player) {
            DO_VALIDATION;
            close = true;
            break;
          }
        }

        if (close) {
          DO_VALIDATION;

          /*
          // 'easy off' method
          Vector3 defendPosition_easy = CastPlayer()->GetPosition();
          AddDefensiveComponent(defendPosition_easy, 1.0f, opp->GetID());
          inputDirection = (defendPosition -
          CastPlayer()->GetPosition()).GetNormalized(inputDirection);
          inputVelocityFloat = clamp((defendPosition -
          CastPlayer()->GetPosition()).GetLength() *
          distanceToVelocityMultiplier, 0.0f, sprintVelocity);
          //forceMagnet = true; // more aggressive!
          */

          // more 'hunting' method
          Vector3 defendPosition = GetDefendPosition(opp);
          if (NeedDefendingMovement(team->GetDynamicSide(),
                                    player->GetPosition(), defendPosition)) {
            DO_VALIDATION;
            inputDirection = (defendPosition - CastPlayer()->GetPosition())
                                 .GetNormalized(inputDirection);
            inputVelocityFloat = clamp(
                (defendPosition - CastPlayer()->GetPosition()).GetLength() *
                    distanceToVelocityMultiplier,
                0.0f, sprintVelocity);
            forceMagnet = true;  // more aggressive!
          }

        }  // close

      }  // else (!forceMagnet)

    }  // !designated

    inputVelocityFloat = RangeVelocity(inputVelocityFloat); // emulate controller quantization

    _MovementCommand(commandQueue, forceMagnet, extraHaste);

  } else {  // keeper?

    PlayerCommand command;
    command.desiredFunctionType = e_FunctionType_Movement;
    command.useDesiredMovement = true;
    command.desiredDirection = manualMovementDirection;
    assert(command.desiredDirection.coords[2] == 0.0f);
    command.desiredVelocityFloat = manualMovementVelocityFloat;
    command.useDesiredLookAt = true;
    command.desiredLookAt = player->GetPosition() + (_mentalImage->GetBallPrediction(40).Get2D() - player->GetPosition()).GetNormalized(0) * 10.0f;
    commandQueue.push_back(command);
  }
}

void ElizaController::Process() {
  DO_VALIDATION;
  PlayerController::Process();
}

Vector3 ElizaController::GetDirection() {
  DO_VALIDATION;
  return lastDesiredDirection;
}

float ElizaController::GetFloatVelocity() {
  DO_VALIDATION;
  return lastDesiredVelocity;
}

float ElizaController::GetLazyVelocity(float desiredVelocityFloat) {
  DO_VALIDATION;

  // input is unclamped! use large values (less lazy, apparently we are more off-position)
  float adaptedDesiredVelocityFloat = desiredVelocityFloat;
  // don't use full overflow though
  if (adaptedDesiredVelocityFloat > sprintVelocity) adaptedDesiredVelocityFloat = sprintVelocity + (adaptedDesiredVelocityFloat - sprintVelocity) * 0.1f;

  float startLazinessDistance = 20.0f * (CastPlayer()->GetFatigueFactorInv() * 0.8f + 0.2f);
  float endLazinessDistance = 65.0f * (CastPlayer()->GetFatigueFactorInv() * 0.5f + 0.5f);

  Vector3 oppPos = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer()->GetPosition();
  float actionDistance = (player->GetPosition() - oppPos).GetLength();
  float teamPossession = clamp(GetFadingTeamPossessionAmount() - 0.5f, 0.0f, 1.0f);
  float mindSet = AI_GetPlayerMindSet(CastPlayer());

  // if mindSet is high (offensive), be lazy when teamPossession is low. and the other way round for defenders.
  // (midfielders are always half-lazy by role this way; pow() them a bit if this is undesired; this will of course wear them out more than backs and strikers)
  float lazinessByRole = mindSet + teamPossession * (1.0f - mindSet * 2.0f);
  float lazinessByPosition = NormalizedClamp(actionDistance, startLazinessDistance, endLazinessDistance);

  float lazyFactor = lazinessByPosition * (0.5f + lazinessByRole * 0.5f);
  float resultingVelocityFloat = adaptedDesiredVelocityFloat * (1.0f - lazyFactor);

  bool clampToDribble = false;
  if (desiredVelocityFloat >= dribbleVelocity) clampToDribble = true; // no standing still when initially undesired; it would get us further and further away from our desired position *edit: no longer true with the unclamped input
  if (clampToDribble && resultingVelocityFloat < dribbleVelocity) resultingVelocityFloat = dribbleVelocity;

  // short term fatigue/work rate shortage ;)
  // does not heed dribble clamp above, as to simulate players having to stop to catch their breath
  float breathLeftFactor = 1.0f - NormalizedClamp(CastPlayer()->GetAverageVelocity(10), idleVelocity, sprintVelocity);
  float workRate = CastPlayer()->GetStat(mental_workrate);
  breathLeftFactor = std::pow(breathLeftFactor, 0.8f - workRate * 0.2f);
  breathLeftFactor = clamp(breathLeftFactor * 1.2f, 0.0f, 1.0f); // make sure beginning of sprint is full speed
  breathLeftFactor = breathLeftFactor * lazyFactor + 1.0f * (1.0f - lazyFactor); // sometimes, we really need to force it
  resultingVelocityFloat = std::min(resultingVelocityFloat, sprintVelocity * breathLeftFactor);

  return resultingVelocityFloat;
}

Vector3 ElizaController::GetSupportPosition_ForceField(
    const MentalImage *mentalImage, const Vector3 &basePosition, bool makeRun) {
  DO_VALIDATION;
  auto _mentalImage = match->GetMentalImage(_mentalImageTime);
  Player *designatedPlayer = team->GetDesignatedTeamPossessionPlayer();

  Vector3 currentPos = player->GetPosition() + CastPlayer()->GetMovement() * 0.1f; //basePosition;
  Vector3 mainManPos = designatedPlayer->GetPosition() + designatedPlayer->GetMovement() * 0.1f;

  std::vector<ForceSpot> forceField;


  // support position

  float dynamicMindSet = AI_GetPlayerMindSet(CastPlayer());
  float ballDistance = (match->GetBall()->Predict(250).Get2D() - player->GetPosition()).GetLength();
  float ballDistanceX = fabs(match->GetBall()->Predict(250).coords[0] - player->GetPosition().coords[0]);

  bool forceNoOffside = true;

  float basePositionWeight = 0.7f;
  float overallWeight = 1.0f;
  float opponentRepelWeight = 0.3f * overallWeight;
  float teammateRepelWeight = 0.4f * overallWeight;
  float ballRepelWeight = 1.0f * overallWeight;
  float runWeight = 1.0f * overallWeight;
  float flockToPossessionPlayerWeight = 0.45f * overallWeight;

  float webScale = 0.75f;

  switch (team->GetController()->RealRole(CastPlayer()->GetDynamicFormationEntry())) {  // rl_project: RealRole
    DO_VALIDATION;
    case e_PlayerRole_CB:
    case e_PlayerRole_LB:
    case e_PlayerRole_RB:
      opponentRepelWeight *= 2.2f;
      break;
    case e_PlayerRole_DM:
      opponentRepelWeight *= 2.0f;
      break;
    case e_PlayerRole_CM:
    case e_PlayerRole_LM:
    case e_PlayerRole_RM:
      opponentRepelWeight *= 1.6f;
      break;
    case e_PlayerRole_AM:
      opponentRepelWeight *= 1.2f;
      break;
    case e_PlayerRole_CF:
      opponentRepelWeight *= 1.0f;
      break;
    default:
      break;
  }

  float offsideX =
      AI_GetOffsideLine(match, _mentalImage, abs(team->GetID() - 1), 240);
  float adaptedMakeRun = makeRun;

  // actual base position
  {
    ForceSpot spot;
    spot.origin = basePosition;

    // let left and right flank flow forwards and backwards every period_sec seconds, for some dynamics
    // except for one close player, who should always run forward for support
    Player *forwardSupportPlayer = team->GetController()->GetForwardSupportPlayer();
    if (player == forwardSupportPlayer) {
      DO_VALIDATION;
      spot.origin.coords[0] +=
          -team->GetDynamicSide() * (0.3f + 0.7f * dynamicMindSet) * 12.0f;
    } else {
      /* sine version
      float amount = 8.0f;//14.0f;//8.0f;
      float period_sec = 7.0f;
      float phase_offset = NormalizedClamp(currentPos.coords[1], -pitchHalfH, pitchHalfH);
      amount *= sin(match->GetActualTime_ms() * 0.001f * ((1.0f / period_sec) * 2.0f * pi) + (phase_offset * 2.0f * pi)) * 0.5f + 0.5f;
      float delta = -team->GetSide() * curve(dynamicMindSet, 0.5f) * (1.0f - pow(NormalizedClamp(ballDistanceX, 1.0f, 30.0f), 1.5f)) * amount; // offensive crew
      spot.origin.coords[0] += delta;
      */
      // lane version
      float amount = 22.0f;
      float laneY = -signSide(mainManPos.coords[1]) * 8.0f;
      amount *= curve(1.0f - NormalizedClamp(fabs(laneY - currentPos.coords[1]), 0.0f, 30.0f), 1.0f);
      float delta =
          -team->GetDynamicSide() * std::pow(dynamicMindSet, 1.5f) * amount;
      spot.origin.coords[0] += delta;
    }

    spot.magnetType = e_MagnetType_Attract;
    spot.decayType = e_DecayType_Constant;
    spot.power = 1.0f * basePositionWeight;
    // the farther away from this position, the more we are attracted to it
    spot.power *= 0.3f + 0.7f * NormalizedClamp((spot.origin - currentPos).GetLength(), 0.0f, 20.0f);
    forceField.push_back(spot);
  }

  if (adaptedMakeRun) {
    DO_VALIDATION;
    ForceSpot spot;
    spot.origin = Vector3(-team->GetDynamicSide() * pitchHalfW,
                          currentPos.coords[1] * 0.5f,
                          0.0f);  // player->GetDirectionVec() * 100.0f;// /
                                  // distanceToVelocityMultiplier;
    spot.magnetType = e_MagnetType_Attract;
    spot.decayType = e_DecayType_Constant;
    spot.power = 2.0f * runWeight;
    forceField.push_back(spot);
  }

  // stay away from opponents
  std::vector<Player*> opponents;
  AI_GetClosestPlayers(match->GetTeam(abs(team->GetID() - 1)), mainManPos * 0.3f + currentPos + 0.7f, false, opponents, 3);
  for (unsigned int i = 0; i < opponents.size(); i++) {
    DO_VALIDATION;
    const PlayerImage &oppImg = mentalImage->GetPlayerImage(opponents[i]);
    ForceSpot spot;
    Vector3 oppPos = oppImg.position + oppImg.movement * 0.1f;
    spot.origin = oppPos + (oppPos - mainManPos).GetNormalized(0) * 2.0f; // anti-magnet behind opponent, because the pass-way must be cleared
    spot.magnetType = e_MagnetType_Repel;
    spot.decayType = e_DecayType_Variable;
    spot.power = 1.0f * opponentRepelWeight;
    spot.scale = 5.0f;
    if (adaptedMakeRun) {
      DO_VALIDATION;
      spot.scale = 2.0f;
      spot.power *= 0.5f;
    }
    spot.exp = 0.7f;
    forceField.push_back(spot);
  }

  // stay away from teammates
  if (team->GetFadingTeamPossessionAmount() >= 1.02f) {
    DO_VALIDATION;
    std::vector<Player*> players;
    AI_GetClosestPlayers(team, currentPos, false, players, 6);
    for (unsigned int i = 0; i < players.size(); i++) {
      DO_VALIDATION;
      if (players[i] != CastPlayer()) {
        DO_VALIDATION;
        const PlayerImage &mateImg = mentalImage->GetPlayerImage(players[i]);
        ForceSpot spot;
        spot.origin = mateImg.position + mateImg.movement * 0.1f;
        spot.magnetType = e_MagnetType_Repel;
        spot.decayType = e_DecayType_Variable;
        spot.power = 1.0f * teammateRepelWeight;
        spot.scale = 14.0f * webScale;
        spot.exp = 1.0f;
        forceField.push_back(spot);
      }
    }
  }

  // stay away from ball (to not get in the way of passes and possessionplayer)
  if (CastPlayer() != designatedPlayer &&
      team->GetFadingTeamPossessionAmount() >= 1.06f) {
    DO_VALIDATION;
    ForceSpot spot;
    spot.magnetType = e_MagnetType_Repel;
    spot.decayType = e_DecayType_Variable;
    spot.power = 1.0f * ballRepelWeight;
    spot.scale = 2.0f;
    spot.exp = 0.5f;
    spot.origin = mentalImage->GetBallPrediction(200).Get2D();
    forceField.push_back(spot);
    spot.origin = mentalImage->GetBallPrediction(350).Get2D();
    forceField.push_back(spot);
    spot.origin = mentalImage->GetBallPrediction(500).Get2D();
    forceField.push_back(spot);
    spot.origin = mentalImage->GetBallPrediction(650).Get2D();
    forceField.push_back(spot);
  }

  if (CastPlayer() != designatedPlayer) {
    DO_VALIDATION;

    // attract to teammate in possession
    {
      ForceSpot spot;
      spot.origin = mainManPos;
      spot.magnetType = e_MagnetType_Attract;
      spot.decayType = e_DecayType_Variable;
      spot.power = 1.0f * flockToPossessionPlayerWeight;
      spot.scale = 28.0f * webScale;
      spot.exp = 1.0f;
      forceField.push_back(spot);
    }

    // ..yet not too close
    {
      ForceSpot spot;
      spot.origin = mainManPos;
      spot.magnetType = e_MagnetType_Repel;
      spot.decayType = e_DecayType_Variable;
      spot.power = 1.0f * flockToPossessionPlayerWeight;
      spot.scale = 16.0f * webScale;
      spot.exp = 1.0f;
      forceField.push_back(spot);
    }
  }

  Vector3 forceFieldPosition = currentPos + AI_GetForceFieldMovement(forceField, currentPos, 7);//8);

  float margin = OffsideAware(team) ? 1.5f : 0.08f;  // rl_project: see OffsideAware
  if (forceNoOffside)
    if (forceFieldPosition.coords[0] * -team->GetDynamicSide() >
        (offsideX * -team->GetDynamicSide()) - margin)
      forceFieldPosition.coords[0] =
          offsideX - (margin * -team->GetDynamicSide());

  forceFieldPosition.coords[0] = clamp(forceFieldPosition.coords[0], -pitchHalfW, pitchHalfW);
  forceFieldPosition.coords[1] = clamp(forceFieldPosition.coords[1], -pitchHalfH, pitchHalfH);

  return forceFieldPosition;
}

void ElizaController::Reset() {
  DO_VALIDATION;
  lastDesiredDirection = Vector3(0);
  lastDesiredVelocity = 0;
}

void ElizaController::ProcessState(EnvState *state) {
  DO_VALIDATION;
  ProcessPlayerController(state);
  goalieStrategy.ProcessState(state);
  state->process(lastDesiredDirection);
  state->process(lastDesiredVelocity);
}

void ElizaController::GetOnTheBallCommands(
    std::vector<PlayerCommand> &commandQueue, Vector3 &rawInputDirection,
    float &rawInputVelocityFloat) {
  DO_VALIDATION;
  auto _mentalImage = match->GetMentalImage(_mentalImageTime);
  float oneTouchIsHard = 0.0f;
  float movementDiff = NormalizedClamp((match->GetBall()->GetMovement() - CastPlayer()->GetMovement()).GetLength(), 0.0f, 10.0f);
  oneTouchIsHard = movementDiff - CastPlayer()->GetStat(technical_shortpass) * movementDiff * 0.8f;

  auto opponentPlayerImages = _mentalImage->GetTeamPlayerImages(abs(team->GetID() - 1));


  // DECIDE WHAT TO DO

  float longPossessionFactor = pow(NormalizedClamp(CastPlayer()->GetPossessionDuration_ms(), 0, 5000), 2.0f);

  // first selection
  float forwardSpaceWeight = 0.4f;
  float spaceWeight = 0.3f;
  float forwardWeight = 2.0f + AI_GetPlayerMindSet(CastPlayer()) * 6.0f;

  float totalWeight1 = forwardSpaceWeight + spaceWeight + forwardWeight;
  float tacticalImprovementThreshold = 0.06f * (1.0f - AI_GetPlayerMindSet(CastPlayer())); // only go on with pass selection if recipient has this much tactical advantage over current player

  // second selection
  float tacticalDiffWeight =
      1.0f +
      std::pow(AI_GetPlayerMindSet(CastPlayer()),
               2.0f) *
          10.0f;
  float passWeight = 1.0f;
  float passMinimum = 0.2f * (1.0f - AI_GetPlayerMindSet(CastPlayer())) - longPossessionFactor * 0.1f;

  float totalWeight2 = tacticalDiffWeight + passWeight;

  // name says it all
  float passThreshold = 0.1f - longPossessionFactor * 0.05f;

  // self rating
  const TacticalPlayerSituation &sit = CastPlayer()->GetTacticalSituation();
  float tacticalRating = sit.forwardSpaceRating * forwardSpaceWeight +
                         sit.spaceRating * spaceWeight +
                         sit.forwardRating * forwardWeight;

  tacticalRating /= totalWeight1;

  // collect pass target candidates
  std::vector<Player*> mates;
  team->GetActivePlayers(mates);

  struct MateRating {
    Player *player;
    float tacticalRating = 0.0f;
    float tacticalDiffRating = 0.0f;
    float passRating = 0.0f;
    float proximityRating = 0.0f;
    e_FunctionType passType;
  };

  float bestTotalRating = 0.0f;
  MateRating bestMateRating;
  TacticalPlayerSituation bestMateSit;
  bestMateRating.player = 0;
  bestMateRating.passRating = 0.0f;
  bestMateRating.passType = e_FunctionType_ShortPass;
  for (unsigned int i = 0; i < mates.size(); i++) {
    DO_VALIDATION;

    if (mates[i] != CastPlayer()) {
      DO_VALIDATION;

      if (OffsideAware(team)) {  // rl_project: never pick a mate standing in an offside position
        float att = -team->GetDynamicSide();
        float lineX = AI_GetOffsideLine(match, _mentalImage, abs(team->GetID() - 1), 0) * att;
        if (mates[i]->GetPosition().coords[0] * att > lineX - 0.3f) continue;
      }

      const TacticalPlayerSituation &mateSit = mates[i]->GetTacticalSituation();

      float mateTacticalRating = mateSit.forwardSpaceRating * forwardSpaceWeight +
                                 mateSit.spaceRating * spaceWeight +
                                 mateSit.forwardRating * forwardWeight;

      mateTacticalRating /= totalWeight1;
      if (mates[i]->GetFormationEntry().role == e_PlayerRole_GK) mateTacticalRating *= 0.7f; // don't like playing back to goalie

      MateRating mateRating;
      mateRating.player = mates[i];
      mateRating.tacticalRating = mateTacticalRating;

      // rl_project (2026-12-08, habits v2): the crosser's box target and the through ball's runner
      // are considered even when the engine's tactical filter would drop them (v1 screen: the
      // habit bonus never applied because these mates were filtered out first).
      bool habitPick = false;
      {
        int hbf = team->GetController()->GetOnBallStyle(CastPlayer());
        float attf = -team->GetDynamicSide();
        Vector3 mef = CastPlayer()->GetPosition(), tof = mates[i]->GetPosition();
        if (hbf == 6) {
          habitPick = std::fabs(mef.coords[1]) > 14.0f && mef.coords[0] * attf > pitchHalfW - 35.0f &&
                      tof.coords[0] * attf > pitchHalfW - 16.5f && std::fabs(tof.coords[1]) < 20.0f;
        } else if (hbf == 8) {
          float linef = -pitchHalfW;
          std::vector<Player *> oppf;
          match->GetTeam(abs(team->GetID() - 1))->GetActivePlayers(oppf);
          for (Player *o : oppf)
            if (o->GetFormationEntry().role != e_PlayerRole_GK)
              linef = std::max(linef, o->GetPosition().coords[0] * attf);
          habitPick = (tof + mates[i]->GetMovement() * 1.0f).coords[0] * attf > linef &&
                      mates[i]->GetMovement().coords[0] * attf > 2.0f;
        }
      }
      if (habitPick || mateTacticalRating > tacticalRating + tacticalImprovementThreshold) {
        DO_VALIDATION;

        float tacticalDiffRating = mateRating.tacticalRating - tacticalRating;

        mateRating.tacticalDiffRating = tacticalDiffRating;
        float passingOddsShort = _GetPassingOdds(mates[i], e_FunctionType_ShortPass, opponentPlayerImages);
        float passingOddsLong  = _GetPassingOdds(mates[i], e_FunctionType_LongPass,  opponentPlayerImages);
        float passingOddsHigh  = _GetPassingOdds(mates[i], e_FunctionType_HighPass,  opponentPlayerImages);
        if ((team->GetController()->GetOnBallStyle(CastPlayer()) == 2 ||  // rl_project ball-player
             team->GetController()->GetOnBallStyle(CastPlayer()) == 4) &&  // and short-passer habit
            passingOddsShort >= 0.6f * std::max(passingOddsLong, passingOddsHigh)) {
          mateRating.passRating = passingOddsShort;
          mateRating.passType = e_FunctionType_ShortPass;
        } else if (team->GetController()->GetOnBallStyle(CastPlayer()) == 3 &&  // rl_project long-baller
                   std::max(passingOddsLong, passingOddsHigh) >= 0.6f * passingOddsShort) {
          bool lng = passingOddsLong >= passingOddsHigh;
          mateRating.passRating = lng ? passingOddsLong : passingOddsHigh;
          mateRating.passType = lng ? e_FunctionType_LongPass : e_FunctionType_HighPass;
        } else if (passingOddsShort >= passingOddsLong &&
            passingOddsShort >= passingOddsHigh) {
          DO_VALIDATION;
          mateRating.passRating = passingOddsShort;
          mateRating.passType = e_FunctionType_ShortPass;
        } else if (passingOddsLong >= passingOddsHigh) {
          DO_VALIDATION;
          mateRating.passRating = passingOddsLong;
          mateRating.passType = e_FunctionType_LongPass;
        } else {
          mateRating.passRating = passingOddsHigh;
          mateRating.passType = e_FunctionType_HighPass;
        }

        float totalRating = mateRating.tacticalDiffRating * tacticalDiffWeight +
                            mateRating.passRating * passWeight -
                            oneTouchIsHard;

        totalRating /= totalWeight2;
        {  // rl_project (2026-12-08): human habits pick the TARGET by distance, not only the pass type
          int hb = team->GetController()->GetOnBallStyle(CastPlayer());
          if (hb == 3 || hb == 4) {
            float far = NormalizedClamp((mates[i]->GetPosition() - CastPlayer()->GetPosition()).GetLength(), 10.0f, 40.0f);
            // weights from the signature screens (runs/habit_check): long ball 0.2 (v2), short passer 0.6 (v3)
            totalRating += (hb == 3 ? 0.2f : -0.6f) * far;
          }
          // rl_project (2026-12-08): habits v1; weights RL_HABIT_W5..8 (screen only, default below)
          float att = -team->GetDynamicSide();  // +1 toward the goal we attack
          Vector3 me = CastPlayer()->GetPosition(), to = mates[i]->GetPosition();
          if (hb == 5) {  // dribbler: a pass has to be much better than carrying on
            totalRating -= HabitWeight(5, 0.3f);
          } else if (hb == 6) {  // crosser: wide in the final third -> the box, in the air
            bool wide = std::fabs(me.coords[1]) > 14.0f && me.coords[0] * att > pitchHalfW - 35.0f;
            bool box = to.coords[0] * att > pitchHalfW - 16.5f && std::fabs(to.coords[1]) < 20.0f;
            if (wide && box) {
              totalRating += HabitWeight(6, 0.6f);
              mateRating.passType = e_FunctionType_HighPass;
            }
          } else if (hb == 7) {  // quick counter: forward targets for 5 s after winning the ball
            if (team->GetController()->HabitSinceRegain_ms() < 5000UL)
              totalRating += HabitWeight(7, 0.4f) * NormalizedClamp((to.coords[0] - me.coords[0]) * att, 0.0f, 30.0f);
          } else if (hb == 8) {  // through ball: runners heading past their last outfield defender
            float line = -pitchHalfW;  // their deepest outfield player, along our attack
            std::vector<Player *> opp;
            match->GetTeam(abs(team->GetID() - 1))->GetActivePlayers(opp);
            for (Player *o : opp)
              if (o->GetFormationEntry().role != e_PlayerRole_GK)
                line = std::max(line, o->GetPosition().coords[0] * att);
            float ahead = (to + mates[i]->GetMovement() * 1.0f).coords[0] * att;
            if (ahead > line && (mates[i]->GetMovement().coords[0] * att) > 2.0f) {
              totalRating += HabitWeight(8, 0.6f);
              mateRating.passType = e_FunctionType_LongPass;
            }
          }
        }

        if (!team->GetController()->OutletHardRule() &&
            totalRating > passThreshold && mateRating.passRating > passMinimum &&
            mateRating.passType == e_FunctionType_ShortPass &&
            team->GetController()->PreferFirstPassOutlet(CastPlayer(), mateRating.player)) {
          totalRating += 0.15f;
        }

        if (totalRating > bestTotalRating && totalRating > passThreshold &&
            mateRating.passRating > passMinimum) {
          DO_VALIDATION;
          bestTotalRating = totalRating;
          bestMateRating = mateRating;
          bestMateSit = mateSit;
        }
      }

    }  // !self
  }

  // rl_project (2026-12-08): on-ball roles. Stopper: in our half, opponent within 6 m -> clear
  // long first. Ball-player: never panic-clears.
  int onBallStyle = team->GetController()->GetOnBallStyle(CastPlayer());
  if (onBallStyle == 1 &&
      CastPlayer()->GetPosition().coords[0] * team->GetDynamicSide() > 0.0f) {
    Player *nearOpp = AI_GetClosestPlayer(match->GetTeam(abs(team->GetID() - 1)),
                                          CastPlayer()->GetPosition(), false);
    if (nearOpp && (nearOpp->GetPosition() - CastPlayer()->GetPosition()).GetLength() < 6.0f)
      _AddPanicPass(commandQueue);
  }

  // panic
  float mindSet = AI_GetPlayerMindSet(CastPlayer());
  if (mindSet < 0.25f && onBallStyle == 0) {
    DO_VALIDATION;
    float panicProneness = 1.0f - mindSet * 2.0f;
    // rl_project (2026-12-08): a player given a mindset from Python (a duty) panic-clears over
    // his whole defensive third (35 m from his goal), not only the last 16 m; mindset >= 0.25
    // never panics (unchanged). No mindset set = upstream behaviour.
    float panicRange = 16.0f;
    float overrideMindSet;
    if (CastPlayer()->GetTeam()->GetController()->GetMindSetOverride(CastPlayer(), overrideMindSet))
      panicRange = 35.0f;
    float goalCloseness =
        1.0f -
        NormalizedClamp(
            (CastPlayer()->GetPosition() -
             Vector3(pitchHalfW * CastPlayer()->GetTeam()->GetDynamicSide(), 0,
                     0))
                .GetLength(),
            2.0f, panicRange);  // 8.0f, 32.0f);
    if (CastPlayer()->GetDynamicFormationEntry().role != e_PlayerRole_GK) {
      DO_VALIDATION;
      if ((bestMateRating.player == 0 ||
           bestMateRating.passRating < panicProneness * goalCloseness) &&
          possessionAmount < 0.9f + panicProneness * goalCloseness * 0.8f) {
        DO_VALIDATION;
        _AddPanicPass(commandQueue);
      }
    } else {  // keeper
      if (possessionAmount < 3.0f) {
        DO_VALIDATION;
        _AddPanicPass(commandQueue);
      }
    }
  }

  // rl_project (2026-12-08, crosser v3): v1/v2 only added a bonus and the cross still lost to other
  // targets or to the pass minimum (crosses attempted -0.29 +- 0.51 vs none, runs/habit_check). Now a
  // hard rule: carrier wide in the final third with a team-mate in the box -> high ball to the box
  // team-mate with the best high-pass odds. RL_CROSS_V3=0 turns the rule off (v2 behaviour).
  if (team->GetController()->GetOnBallStyle(CastPlayer()) == 6 && HabitWeight(6, 0.6f) > 0.0f) {
    static int v3 = getenv("RL_CROSS_V3") ? atoi(getenv("RL_CROSS_V3")) : 1;
    float att = -team->GetDynamicSide();
    Vector3 me = CastPlayer()->GetPosition();
    if (v3 && std::fabs(me.coords[1]) > 14.0f && me.coords[0] * att > pitchHalfW - 35.0f) {
      Player *boxMate = 0;
      float bestOdds = -1.0f;
      for (unsigned int i = 0; i < mates.size(); i++) {
        if (mates[i] == CastPlayer() || mates[i]->GetFormationEntry().role == e_PlayerRole_GK) continue;
        Vector3 to = mates[i]->GetPosition();
        if (to.coords[0] * att > pitchHalfW - 16.5f && std::fabs(to.coords[1]) < 20.0f) {
          float odds = _GetPassingOdds(mates[i], e_FunctionType_HighPass, opponentPlayerImages);
          if (odds > bestOdds) { bestOdds = odds; boxMate = mates[i]; }
        }
      }
      if (boxMate) {
        bestMateRating.player = boxMate;
        bestMateRating.passType = e_FunctionType_HighPass;
      }
    }
  }

  // rl_project (2026-12-08, outlet preference 2): hard rule after the filters. Within 2 s of a deep
  // regain, the regain carrier plays a short pass to the designated outlet if he is ahead, within
  // 24 m and the short pass is at least 50% safe by the engine's odds. GRF_OUTLET_LOG=1 prints
  // OUTLET_PICK / OUTLET_SKIP to stderr so a smoke can prove the rule bites.
  if (team->GetController()->OutletHardRule()) {
    for (unsigned int i = 0; i < mates.size(); i++) {
      if (mates[i] == CastPlayer() || !team->GetController()->PreferFirstPassOutlet(CastPlayer(), mates[i])) continue;
      float odds = _GetPassingOdds(mates[i], e_FunctionType_ShortPass, opponentPlayerImages);
      static bool outletLog = getenv("GRF_OUTLET_LOG") != 0;
      if (outletLog) fprintf(stderr, "%s odds=%.2f engine_choice=%s\n", odds >= 0.5f ? "OUTLET_PICK" : "OUTLET_SKIP", odds,
                             bestMateRating.player == mates[i] ? "outlet" : (bestMateRating.player ? "other" : "none"));
      if (odds >= 0.5f) {
        bestMateRating.player = mates[i];
        bestMateRating.passType = e_FunctionType_ShortPass;
      }
    }
  }

  bool openShotQueued = false;  // rl_project finishing (a)
  // rl_project (2026-12-09) open goal: shoot first when nobody is between the ball and the goal.
  if (team->GetController()->OpenGoalShot()) {
    const float att = -team->GetDynamicSide();
    const Vector3 me = CastPlayer()->GetPosition();
    const Vector3 goal(pitchHalfW * att, 0, 0);
    if ((goal - me).GetLength() < 30.0f && me.coords[0] * att > 0.0f) {
      // triangle ball -> posts, widened 1 m (posts at y = +-3.66 m)
      const Vector3 p1(pitchHalfW * att, 4.7f, 0), p2(pitchHalfW * att, -4.7f, 0);
      auto sideOf = [](const Vector3 &a, const Vector3 &b, const Vector3 &c) {
        return (a.coords[0] - c.coords[0]) * (b.coords[1] - c.coords[1]) -
               (b.coords[0] - c.coords[0]) * (a.coords[1] - c.coords[1]);
      };
      std::vector<Player *> opps;
      match->GetTeam(abs(team->GetID() - 1))->GetActivePlayers(opps);
      bool open = true;
      for (Player *o : opps) {
        Vector3 q = o->GetPosition();
        float d1 = sideOf(q, me, p1), d2 = sideOf(q, p1, p2), d3 = sideOf(q, p2, me);
        bool neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
        if (!(neg && pos)) { open = false; break; }
      }
      {
        static const int logShot = getenv("GRF_LOG_SHOT") ? 1 : 0;  // rl_project: shot diagnostics
        if (logShot) fprintf(stderr, "OPEN_GOAL t=%lu team=%d id=%d open=%d poss=%d x_from_line=%.1f y=%.1f\n",
                             (unsigned long)match->GetActualTime_ms(), team->GetID(), CastPlayer()->GetStableID(), open ? 1 : 0,
                             CastPlayer()->HasPossession() ? 1 : 0, pitchHalfW - me.coords[0] * att, me.coords[1] * att);
      }
      if (open) {
        // rl_project (2026-12-09, open goal v2): carry the ball in first when nobody can get to the
        // run before the carrier does. Spot: 9 m out, central (|y| <= 3 m). Safe = every opponent
        // is 6+ m away now and, at four points along the run, farther from that point than the
        // carrier is plus 3 m (a diving / sliding / catching opponent gets 6 m of credit: he has
        // to get up first). Otherwise, or once at the spot, shoot as v1 did.
        const Vector3 spot((pitchHalfW - 9.0f) * att, clamp(me.coords[1], -3.0f, 3.0f), 0);
        const float myDist = (spot - me).GetLength();
        bool carry = myDist > 2.0f && me.coords[0] * att < spot.coords[0] * att;
        for (Player *o : opps) {
          if (!carry) break;
          const Vector3 q = o->GetPosition();
          const e_FunctionType ft = o->GetCurrentFunctionType();
          const float down = (ft == e_FunctionType_Sliding || ft == e_FunctionType_Interfere ||
                              ft == e_FunctionType_Catch || ft == e_FunctionType_Deflect) ? 6.0f : 0.0f;
          if ((q - me).GetLength() + down < 6.0f) carry = false;
          for (int s = 1; s <= 4 && carry; s++) {
            const float f = s / 4.0f;
            const Vector3 c = me + (spot - me) * f;
            if ((q - c).GetLength() + down < myDist * f + 3.0f) carry = false;
          }
        }
        if (carry) {
          rawInputDirection = (spot - me).GetNormalized(Vector3(att, 0, 0));
          rawInputVelocityFloat = sprintVelocity;
          return;
        }
        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_Shot;
        command.useDesiredMovement = false;
        command.useDesiredLookAt = false;
        command.desiredVelocityFloat = rawInputVelocityFloat;
        command.touchInfo.desiredDirection =
            (Vector3((pitchHalfW + 1.0f) * att, 0, 0) - (me + CastPlayer()->GetMovement() * 0.2f))
                .GetNormalized(Vector3(att, 0, 0));
        command.touchInfo.autoDirectionBias = 1.0f;
        float goalDistN = NormalizedClamp((goal - me).GetLength(), 0.0f, 32.0f);
        command.touchInfo.desiredPower = 0.6f + goalDistN * 0.4f;
        commandQueue.push_back(command);
        openShotQueued = AiFinish(team);
      }
    }
  }

  if (bestMateRating.player != 0 && !openShotQueued) {
    DO_VALIDATION;
    _AddPass(commandQueue, bestMateRating.player, bestMateRating.passType);
  }

  // shoot?
  float goalDist =
      NormalizedClamp((Vector3(pitchHalfW * -team->GetDynamicSide(), 0, 0) -
                       player->GetPosition())
                          .GetLength(),
                      0.0f, 32.0f);
  float idealShotPosFactor =
      1.0f - NormalizedClamp(
                 (Vector3((pitchHalfW - 7.0f) * -team->GetDynamicSide(), 0, 0) -
                  player->GetPosition())
                     .GetLength(),
                 0.0f, 16.0f);
  idealShotPosFactor = curve(idealShotPosFactor, 1.0f);
  if (idealShotPosFactor > 0.1f) {
    DO_VALIDATION;
    float odds1 = _GetPassingOdds(
        Vector3((pitchHalfW + 1.0f) * -team->GetDynamicSide(), -3.6f, 0),
        e_FunctionType_Shot, opponentPlayerImages, 3.0f);
    float odds2 = _GetPassingOdds(
        Vector3((pitchHalfW + 1.0f) * -team->GetDynamicSide(), 0.0f, 0),
        e_FunctionType_Shot, opponentPlayerImages, 3.0f);
    float odds3 = _GetPassingOdds(
        Vector3((pitchHalfW + 1.0f) * -team->GetDynamicSide(), 3.6f, 0),
        e_FunctionType_Shot, opponentPlayerImages, 3.0f);
    float odds = odds2; float y = 0.0f;
    if (odds1 > odds) {
      DO_VALIDATION;
      odds = odds1;
      y = ShotTarget(team) ? -2.6f : -3.5f;  // rl_project RL_SHOT_TARGET
    }
    if (odds3 > odds) {
      DO_VALIDATION;
      odds = odds3;
      y = ShotTarget(team) ? 2.6f : 3.5f;  // rl_project RL_SHOT_TARGET
    }

    odds = std::pow(odds, 0.5f);

    // rl_project (2026-12-10) RL_SHOT_TURN: no shot while running away from goal (> 90 deg, > 1 m/s); he keeps the
    // ball and the roll comes again once he faces goal. The random number is drawn first either way.
    bool runningAway = false;
    if (ShotTurn(team)) {
      const Vector3 mv = CastPlayer()->GetMovement();
      const Vector3 tg = Vector3((pitchHalfW + 1.0f) * -team->GetDynamicSide(), 0, 0) - CastPlayer()->GetPosition();
      runningAway = mv.GetLength() > 1.0f && mv.coords[0] * tg.coords[0] + mv.coords[1] * tg.coords[1] < 0.0f;
    }
    if (odds + boostrandom(0.0f, 0.5f) > 0.5f && !runningAway) {
      DO_VALIDATION;
      PlayerCommand command;
      command.desiredFunctionType = e_FunctionType_Shot;
      command.useDesiredMovement = false;
      command.useDesiredLookAt = false;
      command.desiredVelocityFloat = rawInputVelocityFloat; // this is so we can use sprint/dribble buttons as shot modifiers
      // rl_project (2026-12-09): the aim noise is drawn into a variable (same call, same order) so the
      // GRF_LOG_SHOT diagnostics below can report it; play is unchanged.
      float aimNoise = boostrandom(-1.0f + player->GetStat(technical_shot),
                                   1.0f - player->GetStat(technical_shot));
      // rl_project (2026-12-10) RL_SHOT_NOISE team bitmask (off by default; 2 = right team): attackers
      // (formation role CF, AM, LM, RM) shoot with no aim error. Still drawn above, so the random sequence is unchanged.
      if (ShotNoiseOff(team)) {
        const e_PlayerRole r = CastPlayer()->GetFormationEntry().role;
        if (r == e_PlayerRole_CF || r == e_PlayerRole_AM || r == e_PlayerRole_LM || r == e_PlayerRole_RM) aimNoise = 0.0f;
      }
      command.touchInfo.desiredDirection =
          (Vector3((pitchHalfW + 1.0f) * -team->GetDynamicSide(),
                   y + aimNoise,
                   0) -
           (CastPlayer()->GetPosition() + CastPlayer()->GetMovement() * 0.2f))
              .GetNormalized(Vector3(-team->GetDynamicSide(), 0, 0));
      const Vector3 aimDir = command.touchInfo.desiredDirection;
      // rl_project (2026-12-10) RL_SHOT_PULL team bitmask (off by default; 2 = right team): inside the box
      // (16.5 m from the line) the pull toward the shooter's facing is 0.1 instead of 0.3. Off: the stock line below.
      if (ShotPull(team) &&
          pitchHalfW - CastPlayer()->GetPosition().coords[0] * -team->GetDynamicSide() < 16.5f) {
        command.touchInfo.desiredDirection = (command.touchInfo.desiredDirection * 0.9f + -CastPlayer()->GetDirectionVec() * (CastPlayer()->GetFloatVelocity() / sprintVelocity) * 0.1f).GetNormalized();
      } else {
        command.touchInfo.desiredDirection = (command.touchInfo.desiredDirection * 0.7f + -CastPlayer()->GetDirectionVec() * (CastPlayer()->GetFloatVelocity() / sprintVelocity) * 0.3f).GetNormalized();
      }
      command.touchInfo.autoDirectionBias = 1.0f;
      command.touchInfo.desiredPower = boostrandom(
          0.7f * (0.6f + goalDist * 0.4f), 1.0f * (0.6f + goalDist * 0.4f));
      {
        static const int logShot = getenv("GRF_LOG_SHOT") ? 1 : 0;  // rl_project: shot diagnostics
        if (logShot) {
          const float att = -team->GetDynamicSide();
          const Vector3 me = CastPlayer()->GetPosition();
          auto crossY = [&](const Vector3 &d) {  // y where a ball along d crosses their goal line (999: never)
            if (d.coords[0] * att <= 0.001f) return 999.0f;
            return me.coords[1] + (pitchHalfW * att - me.coords[0]) / d.coords[0] * d.coords[1];
          };
          fprintf(stderr, "SHOT_PLAN t=%lu team=%d id=%d x_from_line=%.1f y=%.1f target_y=%.1f noise=%.2f stat=%.2f "
                  "aim_cross=%.2f final_cross=%.2f speed_frac=%.2f power=%.2f odds=%.2f\n",
                  (unsigned long)match->GetActualTime_ms(), team->GetID(), CastPlayer()->GetStableID(),
                  pitchHalfW - me.coords[0] * att, me.coords[1] * att, y * att, aimNoise * att,
                  player->GetStat(technical_shot), crossY(aimDir) * att,
                  crossY(command.touchInfo.desiredDirection) * att,
                  CastPlayer()->GetFloatVelocity() / sprintVelocity, command.touchInfo.desiredPower, odds);
        }
      }
      commandQueue.push_back(command);
    }
  }

  e_Velocity enumVelocity = e_Velocity_Idle;
  AI_GetBestDribbleMovement(match, player, _mentalImage,
                            rawInputDirection, rawInputVelocityFloat,
                            team->GetTeamData()->GetTactics());

  // rl_project (2026-12-08, crosser v4): v3's cross rule needs the carrier wide in the final third,
  // and he rarely got there (crosses attempted +0.75 +- 0.49, runs/habit_check/cross_attempts.md).
  // A crosser carrying the ball in the attacking half and not yet wide (|y| < 18 m) steers toward his
  // near touchline while moving forward. RL_CROSS_V4=0 turns it off. Only on-ball style 6 is affected.
  if (team->GetController()->GetOnBallStyle(CastPlayer()) == 6 && rawInputVelocityFloat > 0.0f) {
    static int v4 = getenv("RL_CROSS_V4") ? atoi(getenv("RL_CROSS_V4")) : 1;
    float att = -team->GetDynamicSide();
    Vector3 me = CastPlayer()->GetPosition();
    if (v4 && me.coords[0] * att > 0.0f && std::fabs(me.coords[1]) < 18.0f) {
      float side = me.coords[1] >= 0.0f ? 1.0f : -1.0f;
      Vector3 wing(me.coords[0] + att * 6.0f, side * (pitchHalfH - 8.0f), 0.0f);
      Vector3 dir = (wing - me).GetNormalized(Vector3(att, 0, 0));
      rawInputDirection = (rawInputDirection * 0.4f + dir * 0.6f).GetNormalized(dir);
    }
  }
}

float HabitWeight(int habit, float dflt) {  // rl_project: RL_HABIT_W<n> overrides, read once
  static float w[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
  static bool init = false;
  if (!init) {
    for (int k = 5; k <= 8; k++) {
      std::string n = "RL_HABIT_W" + std::to_string(k);
      const char *v = getenv(n.c_str());
      if (v) w[k] = (float)atof(v);
    }
    init = true;
  }
  return w[habit] >= 0.0f ? w[habit] : dflt;
}

void ElizaController::_AddPass(std::vector<PlayerCommand> &commandQueue,
                               Player *target, e_FunctionType passType) {
  DO_VALIDATION;
  PlayerCommand command;
  command.desiredFunctionType = passType;
  command.useDesiredMovement = false;
  command.useDesiredLookAt = false;
  command.touchInfo.targetPlayer = 0;
  command.touchInfo.forcedTargetPlayer = target;
  command.touchInfo.inputDirection = Vector3(0);
  command.touchInfo.inputPower = 0;
  command.touchInfo.autoDirectionBias = 1.0f;
  command.touchInfo.autoPowerBias = 1.0f;
  AI_GetPass(CastPlayer(), passType, command.touchInfo.inputDirection, command.touchInfo.inputPower, command.touchInfo.autoDirectionBias, command.touchInfo.autoPowerBias, command.touchInfo.desiredDirection, command.touchInfo.desiredPower, command.touchInfo.targetPlayer, command.touchInfo.forcedTargetPlayer);
  commandQueue.push_back(command);
}

void ElizaController::_AddPanicPass(std::vector<PlayerCommand> &commandQueue) {
  DO_VALIDATION;

  int yside = signSide(player->GetDirectionVec().coords[1]); // > 0 ? 1 : -1;
  Vector3 sensibleAwayDir =
      ((player->GetDirectionVec() * Vector3(0.8f, 1.0f, 0.0f)).GetNormalized() +
       Vector3(-team->GetDynamicSide() * 0.7f, yside * 0.5f, 0))
          .GetNormalized(0) +
      Vector3(0, 0, 0.3f);
  sensibleAwayDir.Normalize(player->GetDirectionVec());

  PlayerCommand command;
  command.useDesiredMovement = false;
  command.useDesiredLookAt = false;

  command.touchInfo.inputDirection = sensibleAwayDir;
  command.touchInfo.desiredDirection = sensibleAwayDir;
  command.touchInfo.autoDirectionBias = 0.0f;
  command.touchInfo.autoPowerBias = 0.0f;

  command.desiredFunctionType = e_FunctionType_HighPass;
  command.touchInfo.inputPower = 0.7f;
  command.touchInfo.desiredPower = 0.7f;
  commandQueue.push_back(command);

  command.desiredFunctionType = e_FunctionType_Shot;
  command.touchInfo.inputPower = 0.6f;
  command.touchInfo.desiredPower = 0.6f;
  commandQueue.push_back(command);

  command.desiredFunctionType = e_FunctionType_LongPass;
  command.touchInfo.inputPower = 0.8f;
  command.touchInfo.desiredPower = 0.8f;
  commandQueue.push_back(command);
}

float ElizaController::_GetPassingOdds(
    Player *targetPlayer, e_FunctionType passType,
    const std::vector<PlayerImagePosition> &opponentPlayerImages,
    float ballVelocityMultiplier) {
  DO_VALIDATION;

  float initialTargetDistance = (targetPlayer->GetPosition() - player->GetPosition()).GetLength();
  if (passType == e_FunctionType_HighPass && initialTargetDistance < 10.0f) return 0.0f;
  float estimatedTime_sec = 0.7f + initialTargetDistance * 0.03f;

  Vector3 target = targetPlayer->GetPosition() + targetPlayer->GetMovement() * clamp(estimatedTime_sec, 0.0f, 0.5f); // time needed to brake
  if (passType == e_FunctionType_LongPass)
    target +=
        Vector3(-team->GetDynamicSide() * initialTargetDistance * 0.2f, 0, 0);

  return _GetPassingOdds(target, passType, opponentPlayerImages, ballVelocityMultiplier);
}

float ElizaController::_GetPassingOdds(
    const Vector3 &target, e_FunctionType passType,
    const std::vector<PlayerImagePosition> &opponentPlayerImages,
    float ballVelocityMultiplier) {
  DO_VALIDATION;

  float secondScale = 1.0f; // how many seconds of range to measure danger in

  Vector3 origin = player->GetPosition() + player->GetMovement() * 0.12f;

  // draw imaginary line between this and target player
  Line line(origin, target);

  float danger = 0.0f;
  for (unsigned int opp = 0; opp < opponentPlayerImages.size(); opp++) {
    DO_VALIDATION;
    Vector3 oppPos = opponentPlayerImages.at(opp).position + opponentPlayerImages.at(opp).movement * 0.2f; // + time needed to brake
    float u = 0.0f; // % of line opp is closest to (0 .. 1)
    float oppDistance = 0.0f;
    oppDistance = line.GetDistanceToPoint(oppPos, u);

    if (u >= 0.0f && u <= 1.0f + 0.2f) {
      DO_VALIDATION;  // opp is dangerous in the first place
      if ((passType == e_FunctionType_HighPass && (u < 0.2f || u > 0.65f)) ||
          passType != e_FunctionType_HighPass) {
        DO_VALIDATION;
        float clampedU = clamp(u, 0.0f, 1.0f);
        Vector3 intersect = origin * (1.0f - clampedU) + target * clampedU; // where opp is most likely to intercept ball

        float oppToIntersect_sec = (oppDistance + 1.0f) / sprintVelocity; // add some distance to correct for acceleration

        Vector3 originToBallPos = (intersect - origin);
        float penaltyTime = (passType == e_FunctionType_HighPass && u > 0.5f) ? 2.5f : 0.0f; // trapping high balls takes time
        float ballToIntersect_sec = 0.7f + originToBallPos.GetLength() * u * 0.03f + penaltyTime;
        ballToIntersect_sec *= 1.0f / ballVelocityMultiplier;

        danger += clamp(ballToIntersect_sec - oppToIntersect_sec + (secondScale * 0.5f), 0.0f, secondScale); // add some seconds because 0 seconds doesn't mean 0 danger
      }
    }
  }

  if (passType == e_FunctionType_HighPass) danger += 0.4f; // just don't prefer high passing when low passing is applicable as well

  danger = NormalizedClamp(danger, 0.0f, secondScale); // 1 super dangerous dude is basically the same as 100% danger
  float odds = 1.0f - danger;

  return odds;
}

void ElizaController::_AddCelebration(
    std::vector<PlayerCommand> &commandQueue) {
  DO_VALIDATION;

  signed int xSide = (match->GetBall()->Predict(0).Get2D().coords[0] > 0) ? 1 : -1;
  signed int ySide = team->GetDynamicSide();
  if (team->GetLastTouchPlayer()) ySide = (team->GetLastTouchPlayer()->GetPosition().coords[1] > 0) ? 1 : -1;
  Vector3 celebrationPosition = Vector3(pitchHalfW * xSide, pitchHalfH * ySide, 0);

  Vector3 desiredDirection = (celebrationPosition - player->GetPosition()).GetNormalized();
  float desiredVelocityFloat = ClampVelocity((celebrationPosition - player->GetPosition()).GetLength() / 4.0f);
  Vector3 desiredLookAt = player->GetPosition() + player->GetDirectionVec() * 1000;

  int celebrationType = 1;
  if (match->GetLastGoalTeam() != team) {
    DO_VALIDATION;
    celebrationType = 2;
    desiredVelocityFloat = idleVelocity;
  } else {
    celebrationType = 1;
  }

  int madeGoal = 1;
  if (celebrationType == 1) {
    DO_VALIDATION;
    if (team->GetLastTouchPlayer() == player) {
      DO_VALIDATION;
      madeGoal = 2;
      desiredVelocityFloat = sprintVelocity;
    } else {
      madeGoal = 1;
      if (team->GetLastTouchPlayer() != 0) {
        DO_VALIDATION;
        if ((team->GetLastTouchPlayer()->GetPosition() - player->GetPosition())
                .GetLength() < 20) {
          DO_VALIDATION;
          celebrationPosition = team->GetLastTouchPlayer()->GetPosition();
          desiredDirection = ((team->GetLastTouchPlayer()->GetPosition() * 0.5 + celebrationPosition * 0.5) - player->GetPosition()).GetNormalized();
          desiredVelocityFloat = ClampVelocity((team->GetLastTouchPlayer()->GetPosition() - player->GetPosition()).GetLength() / 2.0);
        } else {
          desiredVelocityFloat = idleVelocity;
        }
        desiredLookAt = player->GetPosition() + team->GetLastTouchPlayer()->GetDirectionVec() * 100;
      }
    }
  }

  // celebration

  if (match->GetActualTime_ms() - match->GetReferee()->GetBuffer().stopTime >
          2000 &&
      match->GetActualTime_ms() - match->GetReferee()->GetBuffer().stopTime <
          4000) {
    DO_VALIDATION;
    PlayerCommand command;
    command.desiredFunctionType = e_FunctionType_Special;
    command.useSpecialVar1 = true;
    command.specialVar1 = celebrationType;
    command.useSpecialVar2 = true;
    command.specialVar2 = madeGoal;
    command.useDesiredMovement = false;
    command.useDesiredLookAt = false;
    commandQueue.push_back(command);
  }

  // movement

  {
    PlayerCommand command;
    command.desiredFunctionType = e_FunctionType_Movement;
    command.useDesiredMovement = true;
    command.desiredDirection = desiredDirection;
    command.desiredVelocityFloat = desiredVelocityFloat;
    command.useDesiredLookAt = true;
    command.desiredLookAt = desiredLookAt;
    commandQueue.push_back(command);
  }
}
