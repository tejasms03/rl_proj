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

#include "humancontroller.hpp"
#include <math.h>
#include <cmath>

#include "../../AIsupport/AIfunctions.hpp"

#include "../../../main.hpp"

HumanController::HumanController(Match *match, AIControlledKeyboard *hid)
    : PlayerController(match), hid(hid) {
  DO_VALIDATION;
  Reset();
}

HumanController::~HumanController() { DO_VALIDATION; }

void HumanController::SetPlayer(PlayerBase *player) {
  DO_VALIDATION;
  lastSwitchTime_ms = match->GetActualTime_ms();

  PlayerController::SetPlayer(player);
}

void HumanController::RequestCommand(PlayerCommandQueue &commandQueue) {
  DO_VALIDATION;
  auto _mentalImage = match->GetMentalImage(_mentalImageTime);
  CastPlayer()->SetDesiredTimeToBall_ms(0);

  _Preprocess(); // calculate some variables


  // human input

  Vector3 rawInputDirection;
  float rawInputVelocityFloat = 0;
  _GetHidInput(rawInputDirection, rawInputVelocityFloat);
  _SetInput(rawInputDirection, rawInputVelocityFloat);


  // clear buffer?

  e_FunctionType functionType = CastPlayer()->GetCurrentFunctionType();
  if (actionMode == 2 &&
      (functionType == e_FunctionType_ShortPass ||
       functionType == e_FunctionType_LongPass ||
       functionType == e_FunctionType_HighPass ||
       functionType == e_FunctionType_Shot) &&
      !CastPlayer()->TouchPending()) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  if (actionMode == 1 &&
      (functionType == e_FunctionType_Sliding ||
       functionType == e_FunctionType_Interfere) &&
      !CastPlayer()->TouchPending()) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  // cancels

  // shot cancel
  if (actionMode == 2 && actionButton == e_ButtonFunction_Shot &&
      hid->GetButton(e_ButtonFunction_ShortPass) && !match->IsInSetPiece()) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  // high pass cancel
  if (actionMode == 2 && actionButton == e_ButtonFunction_HighPass &&
      hid->GetButton(e_ButtonFunction_ShortPass) && !match->IsInSetPiece()) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  // cancel action buffer
  if (actionMode == 2 && !match->IsInSetPiece() &&
      (actionBufferTime_ms > 2000 ||
       CastPlayer()->GetTimeNeededToGetToBall_ms() >
           CastPlayer()->GetTimeNeededToGetToBall_previous_ms() + 700 ||
       (CastPlayer()->GetCurrentFunctionType() == e_FunctionType_Interfere))) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  // cancel pressure and such
  if (actionMode == 1 && actionBufferTime_ms > 1000) {
    DO_VALIDATION;
    actionMode = 0;
    gauge_ms = 0;
    actionBufferTime_ms = 0;
  }

  // execute buffer?

  if (actionMode == 2) {
    DO_VALIDATION;

    if (!hid->GetButton(actionButton) ||
        (hid->GetButton(actionButton) &&
         gauge_ms >
             500) ||  // allow anim to kick in before queue is complete (before
                      // button is released), it will usually touch ball after
                      // the remaining time anyway, so we still have time to add
                      // more power, yet still respond as fast as possible
        (!CastPlayer()->HasPossession() && !match->IsInSetPiece() &&
         actionBufferTime_ms > 0)) {
      DO_VALIDATION;

      int baseTime_ms = 60; // substract a little because we can't really press a button shorter than this
      float gaugeFactor = (gauge_ms - baseTime_ms) * (1.0f / float(1000 - baseTime_ms));
      gaugeFactor = clamp(gaugeFactor, 0.0f, 1.0f);

      // rl_project phase 0: agent kick power and pass assists.
      const ScenarioConfig &scenario = GetScenarioConfig();
      const bool powerControl = scenario.kick_power_control;
      const float agentPower = hid->GetKickPower();
      auto kickPower = [&](float gaugeExponent) {
        if (powerControl && agentPower >= 0.0f) return clamp(agentPower, 0.0f, 1.0f);
        return clamp(std::pow(gaugeFactor, gaugeExponent), 0.01f, 1.0f);
      };

      // action button released!

      // force set piece methods
      if (match->IsInSetPiece() &&
          team->GetController()->GetPieceTaker() == player &&
          team->GetController()->GetSetPieceType() == e_GameMode_KickOff) {
        DO_VALIDATION;

        PlayerCommand command;

        command.desiredFunctionType = e_FunctionType_ShortPass;
        command.touchInfo.autoDirectionBias = 1.0f;
        command.touchInfo.autoPowerBias = 1.0f;
        command.touchInfo.inputDirection = player->GetDirectionVec(); // dud
        command.touchInfo.inputPower = 0.1f; // dud

        Vector3 desiredTargetPosition = player->GetPosition() + player->GetDirectionVec() * 1.0f;
        command.touchInfo.forcedTargetPlayer = AI_GetClosestPlayer(team, desiredTargetPosition, false, CastPlayer());

        AI_GetPass(CastPlayer(), command.desiredFunctionType, command.touchInfo.inputDirection, command.touchInfo.inputPower, command.touchInfo.autoDirectionBias, command.touchInfo.autoPowerBias, command.touchInfo.desiredDirection, command.touchInfo.desiredPower, command.touchInfo.targetPlayer, command.touchInfo.forcedTargetPlayer);

        commandQueue.push_back(command);

      } else if (actionButton == e_ButtonFunction_ShortPass) {
        DO_VALIDATION;

        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_ShortPass;
        command.useDesiredMovement = false;
        command.useDesiredLookAt = false;

        float inputPower = kickPower(0.7f);
        command.touchInfo.kickVariant = hid->GetKickVariant();  // through ball
        command.touchInfo.inputDirection = inputDirection;
        command.touchInfo.inputPower = inputPower;
        command.touchInfo.autoDirectionBias = GetConfiguration()->GetReal("gameplay_shortpass_autodirection", _default_ShortPass_AutoDirection);
        command.touchInfo.autoPowerBias = GetConfiguration()->GetReal("gameplay_shortpass_autopower", _default_ShortPass_AutoPower);
        if (powerControl) {
          command.touchInfo.autoDirectionBias = scenario.pass_direction_assist;
          command.touchInfo.autoPowerBias = scenario.pass_power_assist;
        }
        AI_GetPass(CastPlayer(), command.desiredFunctionType, command.touchInfo.inputDirection, command.touchInfo.inputPower, command.touchInfo.autoDirectionBias, command.touchInfo.autoPowerBias, command.touchInfo.desiredDirection, command.touchInfo.desiredPower, command.touchInfo.targetPlayer);

        if (command.touchInfo.kickVariant == e_KickVariant_ThroughBall) {
          AI_ApplyThroughBall(CastPlayer(), command.touchInfo.targetPlayer,
                              command.touchInfo.desiredDirection, command.touchInfo.desiredPower);
        }

        commandQueue.push_back(command);

      } else if (actionButton == e_ButtonFunction_LongPass) {
        DO_VALIDATION;

        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_LongPass;
        command.useDesiredMovement = false;
        command.useDesiredLookAt = false;

        float inputPower = kickPower(0.65f);
        command.touchInfo.inputDirection = inputDirection;
        command.touchInfo.inputPower = inputPower;
        command.touchInfo.autoDirectionBias = GetConfiguration()->GetReal("gameplay_throughpass_autodirection", _default_ThroughPass_AutoDirection);
        command.touchInfo.autoPowerBias = GetConfiguration()->GetReal("gameplay_throughpass_autopower", _default_ThroughPass_AutoPower);
        if (powerControl) {
          command.touchInfo.autoDirectionBias = scenario.pass_direction_assist;
          command.touchInfo.autoPowerBias = scenario.pass_power_assist;
        }
        AI_GetPass(CastPlayer(), command.desiredFunctionType, command.touchInfo.inputDirection, command.touchInfo.inputPower, command.touchInfo.autoDirectionBias, command.touchInfo.autoPowerBias, command.touchInfo.desiredDirection, command.touchInfo.desiredPower, command.touchInfo.targetPlayer);

        commandQueue.push_back(command);

      } else if (actionButton == e_ButtonFunction_HighPass) {
        DO_VALIDATION;

        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_HighPass;
        command.useDesiredMovement = false;
        command.useDesiredLookAt = false;

        float inputPower = kickPower(0.55f);
        command.touchInfo.inputDirection = inputDirection;
        command.touchInfo.inputPower = inputPower;
        command.touchInfo.autoDirectionBias = GetConfiguration()->GetReal("gameplay_highpass_autodirection", _default_HighPass_AutoDirection);
        command.touchInfo.autoPowerBias = GetConfiguration()->GetReal("gameplay_highpass_autopower", _default_HighPass_AutoPower);
        if (powerControl) {
          command.touchInfo.autoDirectionBias = scenario.pass_direction_assist;
          command.touchInfo.autoPowerBias = scenario.pass_power_assist;
        }
        AI_GetPass(CastPlayer(), command.desiredFunctionType, command.touchInfo.inputDirection, command.touchInfo.inputPower, command.touchInfo.autoDirectionBias, command.touchInfo.autoPowerBias, command.touchInfo.desiredDirection, command.touchInfo.desiredPower, command.touchInfo.targetPlayer);

        commandQueue.push_back(command);

      } else if (actionButton == e_ButtonFunction_Shot) {
        DO_VALIDATION;

        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_Shot;
        command.useDesiredMovement = false;
        command.useDesiredLookAt = false;
        command.desiredVelocityFloat = inputVelocityFloat; // this is so we can use sprint/dribble buttons as shot modifiers
        command.touchInfo.inputDirection = inputDirection;
        command.touchInfo.autoDirectionBias = GetConfiguration()->GetReal("gameplay_shot_autodirection", _default_Shot_AutoDirection);
        command.touchInfo.autoDirectionBias = 1.0f;
        command.touchInfo.desiredDirection = AI_GetShotDirection(CastPlayer(), command.touchInfo.inputDirection, command.touchInfo.autoDirectionBias);
        command.touchInfo.desiredPower = kickPower(0.6f);
        if (!(powerControl && agentPower >= 0.0f)) {  // rl_project: FIFA-like tap shot
          const float floor = clamp(scenario.shot_power_floor, 0.0f, 0.9f);
          command.touchInfo.desiredPower = floor + (1.0f - floor) * command.touchInfo.desiredPower;
        }
        command.touchInfo.kickVariant = hid->GetKickVariant();  // curl / chip

        commandQueue.push_back(command);
      }
    }

  } else if (actionMode == 1) {
    DO_VALIDATION;

    // rl_project (2026-12-09): sliding is not a sticky button, so the engine saw a slide press for one
    // step and dropped it unless the running animation happened to end in that step. An accepted slide
    // press is now kept for 300 ms (RL_SLIDE_LATCH_MS, 0 = upstream) or until the slide starts.
    static const int slideLatch = getenv("RL_SLIDE_LATCH_MS") ? atoi(getenv("RL_SLIDE_LATCH_MS")) : 0;  // play_gamepad sets 300
    const bool slideHeld = actionButton == e_ButtonFunction_Sliding && actionBufferTime_ms < slideLatch;
    if (hid->GetButton(actionButton) || slideHeld) {
      DO_VALIDATION;

      if (actionButton == e_ButtonFunction_Sliding) {
        DO_VALIDATION;
        {
          static int logSlide = getenv("GRF_LOG_SLIDE") ? 1 : 0;  // rl_project diagnostics
          if (logSlide) fprintf(stderr, "SLIDE_CMD t=%lu fn=%d\n", (unsigned long)match->GetActualTime_ms(),
                                (int)CastPlayer()->GetCurrentFunctionType());
        }

        PlayerCommand command;
        command.desiredFunctionType = e_FunctionType_Sliding;
        command.useDesiredMovement = true;
        command.desiredDirection = inputDirection;
        command.desiredVelocityFloat = inputVelocityFloat;
        command.useDesiredLookAt = true;
        command.desiredLookAt = CastPlayer()->GetPosition() + CastPlayer()->GetMovement() * 0.1f + command.desiredDirection * 10.0f;
        commandQueue.push_back(command);
      }

      if (actionButton == e_ButtonFunction_TeamPressure) {
        DO_VALIDATION;

        team->GetController()->ApplyTeamPressure();
      }

      if (actionButton == e_ButtonFunction_KeeperRush) {
        DO_VALIDATION;

        team->GetController()->ApplyKeeperRush();
      }

    } else {
      // action button released!
      actionMode = 0;
    }
  }

  // set piece?
  if ((match->IsInSetPiece() &&
       team->GetController()->GetPieceTaker() == player &&
       (actionMode != 2 || (actionMode == 2 && hid->GetButton(actionButton)) ||
        match->GetBallRetainer() == player)) ||
      (match->IsInSetPiece() &&
       team->GetController()->GetPieceTaker() != player &&
       match->GetBallRetainer() == 0)) {
    DO_VALIDATION;
    _SetPieceCommand(commandQueue);
    //if (team->GetController()->GetPieceTaker() == player) printf("waiting to take set piece!\n");
    //if (team->GetController()->GetPieceTaker() != player) printf("waiting for teammate to take set piece!\n");
    return;
  }

  // delay direction input until we have chosen a steady direction.
  // this is because humans can only move an analog stick so fast, and we don't want requeues to happen mid-analogstick-movement.
  Vector3 inputDirectionSaveNonsteady = inputDirection;
  //SetGreenDebugPilon(player->GetPosition() + inputDirection * (inputVelocityFloat * 0.5f + 0.5f));
  inputDirection = steadyDirection;
  //SetBlueDebugPilon(player->GetPosition() + inputDirection * (inputVelocityFloat * 0.5f + 0.6f));

  // rl_project keeper_auto_save: is a shot on its way into our goal?
  const bool keeperAutoSave = GetScenarioConfig().keeper_auto_save &&
                              CastPlayer()->GetFormationEntry().role == e_PlayerRole_GK &&
                              match->IsInPlay() && !match->IsInSetPiece();
  const bool keeperShotIncoming = keeperAutoSave && _KeeperBallBoundForGoal();

  if (match->IsInPlay() && !match->IsInSetPiece()) {
    DO_VALIDATION;

    bool idleTurnToOpponentGoal = false;
    bool knockOn = false;
    if (hid->GetButton(e_ButtonFunction_Dribble)) idleTurnToOpponentGoal = true;
    if (hid->GetButton(e_ButtonFunction_Dribble) && hid->GetButton(e_ButtonFunction_Sprint)) knockOn = true;

    // special adapted input for ballcontrol and trap, when we have shoot/pass buffers
    Vector3 inputDirectionSave2 = inputDirection;
    float inputVelocitySave2 = inputVelocityFloat;
    if (actionMode == 2) {
      DO_VALIDATION;
      float dot = CastPlayer()->GetDirectionVec().GetDotProduct(inputDirection) * 0.5f + 0.5f;
      if (dot < 0) {
        DO_VALIDATION;
        dot = 0;
      }
      if (CastPlayer()->GetEnumVelocity() != e_Velocity_Idle) {
        DO_VALIDATION;
        inputDirection = (CastPlayer()->GetDirectionVec() * 1.0f + inputDirection * 0.0f).GetNormalized(inputDirection); // want inputdirection to be biggest, so we won't stubbornly fail to do 180s
      }
      dot = std::pow(dot, 1.5f);  // prefer braking, even on slight angles
      dot = dot * 0.8f + 0.2f;
      dot *= 0.9f; // else, <=walk-anims may never work (backheels and such)
      inputVelocityFloat = CastPlayer()->GetFloatVelocity() * dot;
    }

    // rl_project keeper_auto_save: the built-in keeper's dive/catch, queued
    // first so it wins over ball control and movement (as in ElizaController).
    if (keeperAutoSave && (!hasUniquePossession || possessionAmount < 3.4f)) {
      DO_VALIDATION;
      bool onlyPickupAnims = !keeperShotIncoming && possessionAmount > 1.3f;
      _KeeperDeflectCommand(commandQueue, onlyPickupAnims);
    }

    // ball control?
    bool keepCurrentBodyDirection = false;
    // sidestep dribble disabled for now, too quirky: if (hid->GetButton(e_ButtonFunction_Dribble)) keepCurrentBodyDirection = true;
    _BallControlCommand(commandQueue, idleTurnToOpponentGoal, knockOn, true, keepCurrentBodyDirection);

    // trap?
    _TrapCommand(commandQueue, idleTurnToOpponentGoal, knockOn);

    // reload original input
    if (actionMode == 2) {
      DO_VALIDATION;
      inputDirection = inputDirectionSave2;
      inputVelocityFloat = inputVelocitySave2;
    }

    // interfere?
    bool byAnyMeans = false;
    if (hid->GetButton(e_ButtonFunction_Pressure)) byAnyMeans = true;
    _InterfereCommand(commandQueue, byAnyMeans);
  }

  // movement
  bool forceMagnet = false;
  bool extraHaste = false;
  if (actionMode != 2 && hid->GetButton(e_ButtonFunction_Pressure)) {
    DO_VALIDATION;
    forceMagnet = true;
    extraHaste = true;
  }
  if (actionMode == 2) {
    DO_VALIDATION;
    forceMagnet = true;
    extraHaste = true;
  }
  // keeper_auto_save: while a shot is bound for goal the keeper steps into
  // it as the built-in keeper does (the magnet), even with use_magnet off;
  // dives only start from that movement.
  if (keeperShotIncoming) forceMagnet = true;
  _MovementCommand(commandQueue, forceMagnet, extraHaste);

  // rl_project ball_magnet: the magnet stays on for the player the ball
  // belongs to or is coming to, unless the opponent has it.
  const bool ballMagnet = GetScenarioConfig().ball_magnet &&
                          team->GetDesignatedTeamPossessionPlayer() == player &&
                          !oppTeam->HasUniquePossession();

  if (commandQueue.size() > 0) {
    DO_VALIDATION;
    PlayerCommand &command = commandQueue.at(commandQueue.size() - 1);
    assert(command.desiredFunctionType == e_FunctionType_Movement); // make sure this is the movement command (is probably guaranteed, check out _MovementCommand)

    if (!match->GetUseMagnet() && !keeperShotIncoming && !ballMagnet) {
      DO_VALIDATION;
      // no magnet
      command.desiredDirection = inputDirection;
      command.desiredVelocityFloat = inputVelocityFloat;
      if (command.desiredVelocityFloat < idleDribbleSwitch) command.desiredDirection = (_mentalImage->GetBallPrediction(500).Get2D() - player->GetPosition()).GetNormalized(inputDirection);
      //command.desiredLookAt = CastPlayer()->GetPosition() + inputDirection * 10;
      command.desiredLookAt = _mentalImage->GetBallPrediction(500).Get2D();
    }

    // super cancel
    if (match->IsInPlay() && !match->IsInSetPiece() &&
        hid->GetButton(e_ButtonFunction_Dribble) &&
        hid->GetButton(e_ButtonFunction_Sprint)) {
      DO_VALIDATION;
      if (!hasBestPossession) {
        DO_VALIDATION;
        command.desiredDirection = inputDirection;
        command.desiredVelocityFloat = inputVelocityFloat;
      }
    }
  }

  // reload original input
  inputDirection = inputDirectionSaveNonsteady;
}

bool HumanController::_KeeperBallBoundForGoal() {
  DO_VALIDATION;
  const int side = team->GetDynamicSide();
  const float panic = 1.02f + (1.0f - (CastPlayer()->GetStat(mental_defensivepositioning) * 0.6f +
                                       CastPlayer()->GetStat(mental_vision) * 0.4f)) * 0.5f;
  Ball *ball = match->GetBall();
  if (ball->Predict(4000).coords[0] * side <= pitchHalfW) return false;
  if ((CastPlayer()->GetPosition() - ball->Predict(250)).GetLength() >= 32.0f) return false;
  const Vector3 p0 = ball->Predict(0).Get2D();
  const Vector3 p1 = ball->Predict(800).Get2D();
  const float dx = p1.coords[0] - p0.coords[0];
  if (fabs(dx) < 0.0001f) return false;
  const float t = (pitchHalfW * side - p0.coords[0]) / dx;
  const float y = p0.coords[1] + t * (p1.coords[1] - p0.coords[1]);
  return fabs(y) <= 3.7f * panic;
}

void HumanController::Process() {
  DO_VALIDATION;

  // just doesn't work so well (fixes the 'humans can't change stick pos instantly' problem, but introduces too much lag). maybe revisit/update later
  bool enableSteadyDirectionSystem = false;

  PlayerController::Process();
  DO_VALIDATION;

  Vector3 currentDirection;
  float dud = 0.0f;
  _GetHidInput(currentDirection, dud);
  radian angle = fabs(currentDirection.GetAngle2D(previousDirection));
  previousDirection = currentDirection;
  DO_VALIDATION;

  // only set steadydirection if angle is small (= human probably reaching his intended direction)
  // or very large (= maybe the stick has been in deadzone space; humans can't move this fast)
  if (enableSteadyDirectionSystem) {
    DO_VALIDATION;
    if (angle < 0.01f * pi || angle > 0.65f * pi ||
        (match->GetActualTime_ms() - lastSteadyDirectionSnapshotTime_ms) >
            100) {
      DO_VALIDATION;
      steadyDirection = currentDirection;
      lastSteadyDirectionSnapshotTime_ms = match->GetActualTime_ms();
    }
  } else {
    DO_VALIDATION;
    steadyDirection = currentDirection;
    lastSteadyDirectionSnapshotTime_ms = match->GetActualTime_ms();
  }

  _CalculateSituation();

  // action?

  if (actionMode == 0 && (!match->IsInSetPiece() ||
                          team->GetController()->GetPieceTaker() == player)) {
    DO_VALIDATION;



    // what is the context: do we want defend buttons or pass/shot buttons?
    float possessionContext = possessionAmount - 1.0f;
    if (match->GetDesignatedPossessionPlayer() == player) {
      DO_VALIDATION;
      possessionContext = 1.0f; // new (keeper was allowed doing slidings before free kick sometimes lol, sign something was wrong)
    } else {
      // in situations where we aren't the designated player, we sometimes still want to do ball stuff, because we could try to extend our leg to pass, for example
      if (hid->GetButton(e_ButtonFunction_ShortPass)) possessionContext += 0.15f;
      if (hid->GetButton(e_ButtonFunction_LongPass)) possessionContext += 0.15f;
      if (hid->GetButton(e_ButtonFunction_Shot)) possessionContext += 0.15f;

      if (hid->GetButton(e_ButtonFunction_Pressure)) possessionContext -= 0.15f;
      if (hid->GetButton(e_ButtonFunction_Sliding)) possessionContext -= 0.15f;
      if (hid->GetButton(e_ButtonFunction_TeamPressure)) possessionContext -= 0.15f;

      if (match->GetBall()->Predict(0).coords[2] > 1.5f) possessionContext += 0.2f;
    }

    // rl_project (2026-12-09): when an opponent has the ball under control, a slide press is always
    // read as a defensive press (it was refused 3 of 16 times next to the dribbler, when the engine
    // rated us the player "on the ball"). RL_SLIDE_VS_CARRIER=0 restores upstream.
    {
      static const int vsCarrier = getenv("RL_SLIDE_VS_CARRIER") ? atoi(getenv("RL_SLIDE_VS_CARRIER")) : 0;  // play_gamepad sets 1
      Player *carrier = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
      if (vsCarrier && hid->GetButton(e_ButtonFunction_Sliding) && carrier && carrier->HasPossession() &&
          !CastPlayer()->HasPossession())
        possessionContext = std::min(possessionContext, -0.01f);
    }
    {
      static int logSlide = getenv("GRF_LOG_SLIDE") ? 1 : 0;  // rl_project: slide timing diagnostics
      if (logSlide && hid->GetButton(e_ButtonFunction_Sliding) && !hid->GetPreviousButtonState(e_ButtonFunction_Sliding))
        fprintf(stderr, "SLIDE_PRESS t=%lu context=%.2f setpiece=%d\n", (unsigned long)match->GetActualTime_ms(),
                possessionContext, match->IsInSetPiece() ? 1 : 0);
    }
    if (possessionContext < 0.0f) {
      DO_VALIDATION;
      bool allowPressure = true;
      bool allowSliding = true;
      bool allowTeamPressure = true;
      bool allowKeeperRush = true;

      if (match->IsInSetPiece()) {
        DO_VALIDATION;
        allowPressure = false;
        allowSliding = false;
        allowTeamPressure = false;
        allowKeeperRush = false;
      }

      if (hid->GetButton(e_ButtonFunction_Pressure) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_Pressure) &&
          allowPressure) {
        DO_VALIDATION;
        actionMode = 1;
        actionButton = e_ButtonFunction_Pressure;
      }

      if (hid->GetButton(e_ButtonFunction_Sliding) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_Sliding) &&
          allowSliding) {
        DO_VALIDATION;  // we don't want high passes to turn into slidings
        actionMode = 1;
        actionButton = e_ButtonFunction_Sliding;
      }

      if (hid->GetButton(e_ButtonFunction_TeamPressure) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_TeamPressure) &&
          allowTeamPressure) {
        DO_VALIDATION;
        actionMode = 1;
        actionButton = e_ButtonFunction_TeamPressure;
      }

      if (hid->GetButton(e_ButtonFunction_KeeperRush) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_KeeperRush) &&
          allowKeeperRush) {
        DO_VALIDATION;
        actionMode = 1;
        actionButton = e_ButtonFunction_KeeperRush;
      }

    } else {
      bool allowShortPass = true;
      bool allowLongPass = true;
      bool allowHighPass = true;
      bool allowShot = true;

      if (team->GetController()->GetPieceTaker() == player &&
          team->GetController()->GetSetPieceType() == e_GameMode_ThrowIn) {
        DO_VALIDATION;
        allowHighPass = false;
        allowShot = false;
      }

      if (hid->GetButton(e_ButtonFunction_ShortPass) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_ShortPass) &&
          allowShortPass) {
        DO_VALIDATION;
        actionMode = 2;
        actionButton = e_ButtonFunction_ShortPass;
      }

      if (hid->GetButton(e_ButtonFunction_LongPass) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_LongPass) &&
          allowLongPass) {
        DO_VALIDATION;
        actionMode = 2;
        actionButton = e_ButtonFunction_LongPass;
      }

      if (hid->GetButton(e_ButtonFunction_HighPass) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_HighPass) &&
          allowHighPass) {
        DO_VALIDATION;
        actionMode = 2;
        actionButton = e_ButtonFunction_HighPass;
      }

      if (hid->GetButton(e_ButtonFunction_Shot) &&
          !hid->GetPreviousButtonState(e_ButtonFunction_Shot) && allowShot) {
        DO_VALIDATION;
        actionMode = 2;
        actionButton = e_ButtonFunction_Shot;
      }
    }
  }

  if (actionMode == 2) {
    DO_VALIDATION;
    if (hid->GetButton(actionButton)) {
      DO_VALIDATION;
      gauge_ms += 10;
      gauge_ms = clamp(gauge_ms, 10, 1000);
      actionBufferTime_ms = 0;
    } else {
      // button released, stay in this actionMode until actionBufferTime_ms becomes too big
      actionBufferTime_ms += 10;
    }
  }

  if (hid->GetButton(e_ButtonFunction_Switch) && hasPossession) team->GetController()->ApplyAttackingRun();
}

Vector3 HumanController::GetDirection() {
  DO_VALIDATION;
  Vector3 direction = CastPlayer()->GetDirectionVec();
  return hid->GetDirection().GetNormalized(direction);
}

float HumanController::GetFloatVelocity() {
  DO_VALIDATION;
  Vector3 rawInputDirection;
  float rawInputVelocityFloat = 0;
  _GetHidInput(rawInputDirection, rawInputVelocityFloat);
  return rawInputVelocityFloat;
}

int HumanController::GetReactionTime_ms() {
  DO_VALIDATION;
  return IController::GetReactionTime_ms(); // already have human reaction time to contend with
}

void HumanController::Reset() {
  DO_VALIDATION;
  actionMode = 0;
  gauge_ms = 0;
  actionButton = e_ButtonFunction_ShortPass;
  actionBufferTime_ms = 0;

  lastSwitchTime_ms = -10000;
  lastSwitchTimeDuration_ms = 300;

  lastSteadyDirectionSnapshotTime_ms = 0;
  steadyDirection = Vector3(0, -1, 0);
  previousDirection = Vector3(0, -1, 0);

  fadingTeamPossessionAmount = 1.0;
  hid->ResetNotSticky();
}

void HumanController::_GetHidInput(Vector3 &rawInputDirection,
                                   float &rawInputVelocityFloat) {
  DO_VALIDATION;
  rawInputDirection = hid->GetDirection();
  if (CastPlayer()->GetPosition().coords[0] > pitchHalfW) {
    DO_VALIDATION;
    rawInputDirection.coords[0] = std::min(0.0f, rawInputDirection.coords[0]);
  }
  if (CastPlayer()->GetPosition().coords[0] < -pitchHalfW) {
    DO_VALIDATION;
    rawInputDirection.coords[0] = std::max(0.0f, rawInputDirection.coords[0]);
  }
  if (CastPlayer()->GetPosition().coords[1] > pitchHalfH) {
    DO_VALIDATION;
    rawInputDirection.coords[1] = std::min(0.0f, rawInputDirection.coords[1]);
  }
  if (CastPlayer()->GetPosition().coords[1] < -pitchHalfH) {
    DO_VALIDATION;
    rawInputDirection.coords[1] = std::max(0.0f, rawInputDirection.coords[1]);
  }
  const ScenarioConfig &scenario = GetScenarioConfig();
  const bool stickIdle = rawInputDirection.GetLength() < analogStickDeadzone;
  const Vector3 ballPos = match->GetBall()->Predict(0).Get2D();
  const Vector3 playerPos = CastPlayer()->GetPosition();
  // rl_project jockey: hold dribble without the ball and the stick idle to
  // stay goal-side of the ball, about 2 m off, closing at a matching pace.
  if (scenario.jockey && stickIdle && hid->GetButton(e_ButtonFunction_Dribble) &&
      !team->HasPossession() && match->IsInPlay() && !match->IsInSetPiece()) {
    DO_VALIDATION;
    const Vector3 ownGoal(team->GetDynamicSide() * pitchHalfW, 0, 0);
    const Vector3 spot = ballPos + (ownGoal - ballPos).GetNormalized(0) * 2.0f;
    const Vector3 toSpot = spot - playerPos;
    const float distance = toSpot.GetLength();
    if (distance < 0.4f) {
      rawInputDirection = (ballPos - playerPos).GetNormalized(CastPlayer()->GetDirectionVec());
      rawInputVelocityFloat = idleVelocity;
    } else {
      rawInputDirection = toSpot.GetNormalized(0);
      rawInputVelocityFloat = distance > 6.0f ? sprintVelocity
                              : distance > 2.0f ? walkVelocity : dribbleVelocity;
    }
    return;
  }
  // rl_project auto_receive: stick idle while a teammate's pass is on its
  // way to this player -> run to where the ball can be met.
  if (scenario.auto_receive && stickIdle && match->IsInPlay() &&
      match->GetBallRetainer() == 0 && !CastPlayer()->HasPossession() &&
      match->GetLastTouchTeamID() == team->GetID() &&
      team->GetDesignatedTeamPossessionPlayer() == CastPlayer()) {
    DO_VALIDATION;
    const Vector3 meet = match->GetBall()->Predict(CastPlayer()->GetTimeNeededToGetToBall_ms()).Get2D();
    const Vector3 toMeet = meet - playerPos;
    if (toMeet.GetLength() > 0.5f) {
      rawInputDirection = toMeet.GetNormalized(0);
      rawInputVelocityFloat = toMeet.GetLength() > 3.0f ? sprintVelocity : walkVelocity;
      return;
    }
  }
  if (stickIdle) {
    DO_VALIDATION;
    rawInputDirection = CastPlayer()->GetDirectionVec();
    rawInputVelocityFloat = idleVelocity;
  } else {
    DO_VALIDATION;
    if (hid->GetButton(e_ButtonFunction_Sprint)) rawInputVelocityFloat = sprintVelocity;
    else if (hid->GetButton(e_ButtonFunction_Dribble)) rawInputVelocityFloat = dribbleVelocity;
    else if (hid->GetButton(e_ButtonFunction_Switch) && match->GetDesignatedPossessionPlayer() == CastPlayer()) rawInputVelocityFloat = idleVelocity;
    else rawInputVelocityFloat = walkVelocity;
    assert(rawInputDirection.GetLength() > 0.001f);
    rawInputDirection.Normalize(); // hid should do this, but still
  }

  if (GetLastSwitchBias() > 0.0f) {
    DO_VALIDATION;
    float switchInfluence = 0.5f;
    float switchBias = std::pow(GetLastSwitchBias(), 0.7f);
    Vector3 currentMovement = player->GetDirectionVec() * player->GetFloatVelocity();
    Vector3 manualMovement = rawInputDirection * rawInputVelocityFloat;
    Vector3 resultMovement = currentMovement * switchBias * switchInfluence +
                             manualMovement * (1.0f - switchBias * switchInfluence);
    rawInputDirection = resultMovement.GetNormalized(rawInputDirection);
    rawInputVelocityFloat = resultMovement.GetLength();
  }
}
