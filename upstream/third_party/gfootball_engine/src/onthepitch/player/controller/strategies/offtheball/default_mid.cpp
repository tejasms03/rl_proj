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

#include "default_mid.hpp"
#include <cmath>
#include "../strategy.hpp"

#include "../../../../../main.hpp"

void DefaultMidfieldStrategy::RequestInput(ElizaController *controller,
                                           const MentalImage *mentalImage,
                                           Vector3 &direction,
                                           float &velocity) {
  DO_VALIDATION;

  bool offensiveComponents = true;
  bool defensiveComponents = true;
  bool laziness = true;
  // rl_project (2026-12-08): a player with a marking order from Python runs to his man at full
  // effort and is not pulled onto the offside line (no order = upstream).
  bool ordered_marker = controller->GetTeam()->GetController()->HasMarkingOverride(
      static_cast<Player*>(controller->GetPlayer()));

  // rl_project (2026-12-08, offset v2): a player with a position offset plays exactly as his
  // un-offset self (formation spot, support field computed from his un-offset place, defensive
  // component, offside trap, laziness), shifted by the full offset at the end. Offset v1 put the
  // offset only into the formation spot, which the support field diluted (65-90% reached,
  // runs/situations/offset); adding it after a field centred on his real position fed back
  // (about 2x overshoot). No offset = upstream.
  Player *self_ = static_cast<Player*>(controller->GetPlayer());
  TeamAIController *tac_ = controller->GetTeam()->GetController();
  bool offset_player = tac_->HasPositionOffset(self_);
  Vector3 desiredPosition_static = tac_->GetAdaptedFormationPosition(self_, false, !offset_player);
  Vector3 desiredPosition_dynamic = tac_->GetAdaptedFormationPosition(self_, true, !offset_player);
  // rl_project (offset v2): distances from his un-offset place (shiftEst = his formation offset)
  Vector3 shiftEst(0);
  if (offset_player) shiftEst = tac_->GetAdaptedFormationPosition(self_, false, true) - desiredPosition_static;
  float actionDistance = NormalizedClamp((controller->GetPlayer()->GetPosition() - shiftEst).GetDistance(controller->GetMatch()->GetDesignatedPossessionPlayer()->GetPosition()), 15.0f, 20.0f);
  float staticPositionBias = curve(0.9f * actionDistance, 1.0f); // lower values = swap position with other players' formation positions more easily
  Vector3 desiredPosition = desiredPosition_static * staticPositionBias + desiredPosition_dynamic * (1.0f - staticPositionBias);
  Vector3 offsetVec(0);
  if (offset_player) {
    offsetVec = tac_->GetAdaptedFormationPosition(self_, false, true) * staticPositionBias +
                tac_->GetAdaptedFormationPosition(self_, true, true) * (1.0f - staticPositionBias) -
                desiredPosition;
  }

  if (offensiveComponents) {
    DO_VALIDATION;
    // support position
    float attackBias = NormalizedClamp((controller->GetFadingTeamPossessionAmount() - 0.5f) * 1.0f, 0.1f, 0.7f);
    bool makeRun = false;
    if (attackBias > 0.9f) {
      DO_VALIDATION;
      if (controller->GetTeam()->GetController()->GetEndApplyAttackingRun_ms() >
              controller->GetMatch()->GetActualTime_ms() &&
          controller->GetTeam()->GetController()->GetAttackingRunPlayer() ==
              controller->GetPlayer()) {
        DO_VALIDATION;
        makeRun = true;
      }
    }
    Vector3 supportPosition = controller->GetSupportPosition_ForceField(mentalImage, desiredPosition, makeRun, offsetVec);
    desiredPosition = desiredPosition * (1.0f - attackBias) + supportPosition * attackBias;
  }

  if (defensiveComponents) {
    DO_VALIDATION;

    float mindset = AI_GetPlayerMindSet(static_cast<Player*>(controller->GetPlayer()));
    controller->AddDefensiveComponent(
        desiredPosition,
        std::pow(
            clamp(1.5f - mindset - controller->GetFadingTeamPossessionAmount(),
                  0.0f, 1.0f),
            0.7f));

    // offside trap (used to be applied before AddDefensiveComponent)
    if (!ordered_marker) controller->GetTeam()->GetController()->ApplyOffsideTrap(desiredPosition);
  }

  if (offset_player) {  // rl_project (offset v2): the full offset, on top of the usual target
    desiredPosition += offsetVec;
    desiredPosition.coords[0] = clamp(desiredPosition.coords[0], -pitchHalfW, pitchHalfW);
    desiredPosition.coords[1] = clamp(desiredPosition.coords[1], -pitchHalfH, pitchHalfH);
  }

  direction = (desiredPosition - controller->GetPlayer()->GetPosition()).GetNormalized(controller->GetPlayer()->GetDirectionVec());
  float desiredVelocity = (desiredPosition - controller->GetPlayer()->GetPosition()).GetLength() * distanceToVelocityMultiplier;

  // laziness
  if (laziness && !ordered_marker) desiredVelocity = controller->GetLazyVelocity(desiredVelocity, offsetVec);

  desiredVelocity = clamp(desiredVelocity, 0, sprintVelocity);

  {  // rl_project (2026-12-08): counter run (set_counter) overrides the movement
    Vector3 counterTarget;
    if (controller->GetTeam()->GetController()->CounterTarget(
            static_cast<Player *>(controller->GetPlayer()), counterTarget)) {
      direction = (counterTarget - controller->GetPlayer()->GetPosition())
                      .GetNormalized(controller->GetPlayer()->GetDirectionVec());
      desiredVelocity = sprintVelocity;
    }
  }

  velocity = desiredVelocity;
}
