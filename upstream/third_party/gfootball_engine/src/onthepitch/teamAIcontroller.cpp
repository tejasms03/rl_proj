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

#include "teamAIcontroller.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "AIsupport/AIfunctions.hpp"

#include "team.hpp"
#include "match.hpp"

#include "../misc/hungarian.h"

#include "../main.hpp"

bool ReverseSortTacticalOpponentInfo(const TacticalOpponentInfo &a,
                                     const TacticalOpponentInfo &b) {
  DO_VALIDATION;
  return a.dangerFactor > b.dangerFactor;
}

TeamAIController::TeamAIController(Team *team) : team(team) {
  DO_VALIDATION;
  match = team->GetMatch();
  taker = 0;

  depth = 0.45f;
  width = 0.95f;

  setPieceType = e_GameMode_Normal;

  offsideTrapX = 0;

  endApplyAttackingRun_ms = 0;
  attackingRunPlayer = 0;
  endApplyTeamPressure_ms = 0;
  teamPressurePlayer = 0;
  endApplyKeeperRush_ms = 0;
  forwardSupportPlayer = 0;

  baseTeamTactics.Set("position_offense_depth_factor", 0.9f);
  baseTeamTactics.Set("position_defense_depth_factor", 0.75f);
  baseTeamTactics.Set("position_offense_width_factor", 0.9f);
  baseTeamTactics.Set("position_defense_width_factor", 0.8f);
  baseTeamTactics.Set("position_offense_ownhalf_factor", 0.52f);
  baseTeamTactics.Set("position_defense_ownhalf_factor", 0.54f);
  baseTeamTactics.Set("position_offense_midfieldfocus", 0.6f);
  baseTeamTactics.Set("position_defense_midfieldfocus", 0.5f);
  baseTeamTactics.Set("position_offense_midfieldfocus_strength", 0.35f);
  baseTeamTactics.Set("position_defense_midfieldfocus_strength", 0.35f);
  baseTeamTactics.Set("position_offense_sidefocus_strength", 0.1f); // take possession factor more seriously (high) or ball position (low)
  baseTeamTactics.Set("position_defense_sidefocus_strength", 0.4f);
  baseTeamTactics.Set("position_offense_microfocus_strength", 0.7f);
  baseTeamTactics.Set("position_defense_microfocus_strength", 0.8f);

  // how much [-1 * this value .. +1 * this value] offset we can add to the above tactics.
  teamTacticsModMultipliers.Set("position_offense_depth_factor", 0.1f);
  teamTacticsModMultipliers.Set("position_defense_depth_factor", 0.1f);
  teamTacticsModMultipliers.Set("position_offense_width_factor", 0.1f);
  teamTacticsModMultipliers.Set("position_defense_width_factor", 0.1f);
  teamTacticsModMultipliers.Set("position_offense_midfieldfocus", 0.3f);
  teamTacticsModMultipliers.Set("position_defense_midfieldfocus", 0.3f);
  teamTacticsModMultipliers.Set("position_offense_sidefocus_strength", 0.1f);
  teamTacticsModMultipliers.Set("position_defense_sidefocus_strength", 0.1f);
  teamTacticsModMultipliers.Set("position_offense_microfocus_strength", 0.15f);
  teamTacticsModMultipliers.Set("position_defense_microfocus_strength", 0.15f);

  offensivenessBias = 0.5f;

  UpdateTactics();
}

TeamAIController::~TeamAIController() { DO_VALIDATION; }

static void ObservationOrder(Team *t, std::vector<Player *> &out) {
  // As Match::GetTeamState: all players, humanoids only.
  std::vector<Player *> all;
  t->GetAllPlayers(all);
  out.clear();
  for (auto p : all) {
    if (p->CastHumanoid() != NULL) out.push_back(p);
  }
}

Player *SelectAttackingRunPlayer(Team *team) {
  DO_VALIDATION;
  Player *possessionPlayer = team->GetDesignatedTeamPossessionPlayer();

  Vector3 offenseFocusPos = possessionPlayer->GetPosition() +
                            Vector3(-team->GetDynamicSide() * 26.0f, 0, 0);

  Player *attackingRunPlayer = AI_GetClosestPlayer(team, offenseFocusPos, true, possessionPlayer);
  return attackingRunPlayer;
}

void TeamAIController::Process() {
  DO_VALIDATION;

  if (match->GetActualTime_ms() % 1000 == 0) UpdateTactics();

  if (pressWindow > 0.0f) {  // rl_project: counter-press clock (when they won the ball from us)
    bool us = team->HasPossession();
    bool them = match->GetTeam(abs(team->GetID() - 1))->HasPossession();
    if (them && !us) {
      if (pressLastPoss == 0)
        pressLost_ms = (match->IsInPlay() && !match->IsInSetPiece()) ? match->GetActualTime_ms() : 0;
      pressLastPoss = 1;
    } else if (us && !them) {
      pressLastPoss = 0;
    }
  }

  if (!onBallStyle.empty()) {  // rl_project: habit regain clock (quick-counter habit)
    bool us = team->HasPossession();
    bool them = match->GetTeam(abs(team->GetID() - 1))->HasPossession();
    if (us && !them) {
      if (habitLastPoss == 1 && match->IsInPlay() && !match->IsInSetPiece()) {
        habitRegain_ms = match->GetActualTime_ms();
        habitRegainSeen = true;
      }
      habitLastPoss = 0;
    } else if (them && !us) {
      habitLastPoss = 1;
    }
  }

  if (!counterWindow.empty()) {  // rl_project: counter-run clock (who won the ball, when)
    bool us = team->HasPossession();
    bool them = match->GetTeam(abs(team->GetID() - 1))->HasPossession();
    if (us && !them) {
      if (counterLastPoss == 1 && match->IsInPlay() && !match->IsInSetPiece()) {
        counterStart_ms = match->GetActualTime_ms();
        counterStarted = true;
        StartFirstPassOutlet();
      } else if (firstPassCarrier && team->GetDesignatedTeamPossessionPlayer() != firstPassCarrier) {
        firstPassCarrier = nullptr;
      }
      counterLastPoss = 0;
    } else if (them && !us) {
      counterLastPoss = 1;
      firstPassCarrier = nullptr;
    }
  }

  CalculateSituation();

  float startDistance = 30.0f + 20.0f * offensivenessBias; // distance from goal where we start holding the opponents (but are likely to fallback somewhat)
  // rl_project: high line, released once the ball is within 35 m of our goal (it got past us)
  bool highLineOn = highLineHold > 0.0f &&
      match->GetBall()->Predict(0).coords[0] * team->GetDynamicSide() < pitchHalfW - 35.0f;
  if (highLineOn) startDistance = highLineHold;
  float forceDistance = 6.0f; // minimum distance from goal - try to 'hold' the opp there

  float deepestDanger = (pitchHalfW - startDistance) * team->GetDynamicSide();

  // ball as max
  float adaptedBallX = match->GetBall()->Predict(0).coords[0];
  // when far away from our goal (startDistance), drop back more easily. closer to forceDistance, don't buckle.
  adaptedBallX *=
      team->GetDynamicSide();  // > 0 == on our half (easier to work with)
  float offsetX = (20.0f + 10.0f * (1.0f - offensivenessBias)) * (highLineOn ? highLineFallback : 1.0f); // rl_project: * fallback. when ball is this distance away from startDistance, we start falling back more towards forceDistance.
  float startToForcedBias = NormalizedClamp(adaptedBallX, pitchHalfW - startDistance - offsetX, pitchHalfW - forceDistance); // where, between startDistance and forceDistance, is the ball? 0 .. 1
  adaptedBallX += offsetX * (1.0f - startToForcedBias); // the fall back intensity gradually diminishes when getting closer to forceDistance
  adaptedBallX *= team->GetDynamicSide();  // back to absolute space
  if (adaptedBallX * team->GetDynamicSide() >
      deepestDanger * team->GetDynamicSide())
    deepestDanger = adaptedBallX;

  // ballfuture as max
  if (match->GetBall()->Predict(700).coords[0] * team->GetDynamicSide() >
      deepestDanger * team->GetDynamicSide())
    deepestDanger = match->GetBall()->Predict(700).coords[0];

  // opp as max
  Player *opp = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
  float cautionDistance = 4.0f * team->GetDynamicSide();
  if ((opp->GetPosition().coords[0] + opp->GetMovement().coords[0] * 0.15f +
       cautionDistance) *
          team->GetDynamicSide() >
      deepestDanger * team->GetDynamicSide())
    deepestDanger = opp->GetPosition().coords[0] +
                    opp->GetMovement().coords[0] * 0.1f + cautionDistance;

  // slacking teammate as max
  float lineX = AI_GetOffsideLine(match, match->GetMentalImage(0),
                                  abs(team->GetID()));
  float allowSlackDistance = 4.0f; // despite teammates slacking behind line this much, just hold the line
  if (lineX * team->GetDynamicSide() - allowSlackDistance >
      deepestDanger * team->GetDynamicSide()) {
    DO_VALIDATION;
    deepestDanger = lineX - allowSlackDistance * team->GetDynamicSide();
  }

  offsideTrapX = deepestDanger;
  // disable
  //offsideTrapX = pitchHalfW * team->GetSide();


  // calculate who's dangerous

  std::vector<Player*> players;
  match->GetActiveTeamPlayers(abs(team->GetID() - 1), players);

  Vector3 mostDangerousPos =
      Vector3((pitchHalfW - 2.0) * team->GetDynamicSide(), 0, 0);
  mostDangerousPos = mostDangerousPos * 0.8f + match->GetBall()->Predict(100).Get2D() * 0.2f;

  tacticalOpponentInfo.clear();

  for (unsigned int i = 0; i < players.size(); i++) {
    DO_VALIDATION;
    TacticalOpponentInfo info;
    info.player = players[i];

    info.dangerFactor = 1.0 - NormalizedClamp((players[i]->GetPosition() - mostDangerousPos).GetLength(), 0, pitchHalfW * 2);

    // player on ball is most dangerous
    info.dangerFactor *= 0.95f;
    if (players[i] == match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer()) info.dangerFactor += 0.05f;

    tacticalOpponentInfo.push_back(info);
  }

  // sort list
  std::sort(tacticalOpponentInfo.begin(), tacticalOpponentInfo.end(), ReverseSortTacticalOpponentInfo);


  // team pressure

  /* DISABLED, interferes with other defense AI code for now
    if (team->GetHumanGamerCount() == 0) { DO_VALIDATION;
      if (match->GetBestPossessionTeamID() != team->GetID()) { DO_VALIDATION;

        bool opponentFreeRun = false;
        Player *opp = match->GetTeam(abs(team->GetID() -
    1))->GetDesignatedTeamPossessionPlayer(); Vector3 dangerPos =
    Vector3(pitchHalfW * team->GetSide(), opp->GetPosition().coords[1] * 0.5,
    0); float oppDangerDistance = (opp->GetPosition() - dangerPos).GetLength();
        Vector3 adaptedGoalPos = Vector3(pitchHalfW * team->GetSide(), 0, 0) *
    0.5 + opp->GetPosition() * 0.5; float oppGoalDistance = (opp->GetPosition()
    - adaptedGoalPos).GetLength(); Player *p = AI_GetClosestPlayer(team,
    adaptedGoalPos, false); float usGoalDistance = (p->GetPosition() -
    adaptedGoalPos).GetLength(); if (usGoalDistance > oppGoalDistance - 3.2)
    opponentFreeRun = true;

        bool closeEnemy = false;
        if (oppDangerDistance < 20) closeEnemy = true;

        if (opponentFreeRun || closeEnemy) { DO_VALIDATION;
          ApplyTeamPressure();
        }
      }
    }
  */

  // trigger attacking runs

  if (match->GetActualTime_ms() % 500 == 0 &&
      endApplyAttackingRun_ms <= match->GetActualTime_ms()) {
    DO_VALIDATION;
    if (team->GetHumanGamerCount() < 2) {
      DO_VALIDATION;  // with >= 2 human players, one can do the running
                      // manually
      if (match->GetBestPossessionTeam() == team) {
        DO_VALIDATION;

        float neededRating = 0.5f;

        // from a certain distance, running is not very useful (can't pass that far)
        Player *runner = SelectAttackingRunPlayer(team);
        Player *named = 0;  // rl_project: named runner, see SetRunnerOverride
        if (runnerOverride >= 0) {
          std::vector<Player *> ours;
          ObservationOrder(team, ours);
          if (runnerOverride < (int)ours.size()) {
            Player *q = ours[runnerOverride];
            if (q->IsActive() && !q->ExternalControllerActive() &&
                q != team->GetDesignatedTeamPossessionPlayer()) {
              named = q;
              runner = q;
            }
          }
        }
        if (runner) {
          DO_VALIDATION;
          float distance = (runner->GetPosition() - team->GetDesignatedTeamPossessionPlayer()->GetPosition()).GetLength();
          float distanceRating =
              std::pow(1.0f - NormalizedClamp(distance, 0, 40), 0.5f);

          // more likely to run when there's less defenders in front
          std::vector<Player*> opponents;
          Vector3 spot = runner->GetPosition() * Vector3(1.0f, 0.8f, 0.0f) +
                         Vector3(team->GetDynamicSide() * 10.0f, 0, 0);
          AI_GetClosestPlayers(team->GetMatch()->GetTeam(abs(team->GetID() - 1)), spot, false, opponents, 4);
          float oppDensityRating = 1.0f;
          for (unsigned int i = 0; i < opponents.size(); i++) {
            DO_VALIDATION;
            float oppDistance = (opponents[i]->GetPosition() - spot).GetLength();
            float oppDistanceRatingInv = std::pow(
                curve(1.0f - NormalizedClamp(oppDistance, 0, 15), 1.0f), 0.5f);
            oppDensityRating -= oppDistanceRatingInv * 0.3f; // subtractive!
          }

          float runConditionsRating = distanceRating * oppDensityRating;

          if (runConditionsRating >= neededRating) {
            DO_VALIDATION;
            ApplyAttackingRun(named);  // named == 0: upstream path
          }
        }
      }
    }
  }

  if (match->GetActualTime_ms() % 1500 == 0) {
    DO_VALIDATION;
    forwardSupportPlayer = AI_GetClosestPlayer(
        team,
        team->GetDesignatedTeamPossessionPlayer()->GetPosition() *
                Vector3(1.0f, 1.0f, 0.0f) +
            Vector3(-team->GetDynamicSide() * 1.5f, 0, 0),
        false, team->GetDesignatedTeamPossessionPlayer());
  }
}

float mixup(float base, const std::string &varname, e_PlayerRole role) {
  DO_VALIDATION;

  float value = -100.0f;

  if (role == e_PlayerRole_CB) {
    DO_VALIDATION;
    if (varname.compare("position_offense_width_factor") == 0) value = 0.2f; // wider defense
  }

  if (role == e_PlayerRole_LB || role == e_PlayerRole_RB) {
    DO_VALIDATION;
    if (varname.compare("position_defense_ownhalf_factor") == 0) value = -0.075f; // go forward
    if (varname.compare("position_offense_width_factor") == 0) value = 0.2f; // wider defense
    if (varname.compare("position_offense_ownhalf_factor") == 0) value = -0.1f; // go forward
  }

  if (role == e_PlayerRole_LM || role == e_PlayerRole_RM) {
    DO_VALIDATION;
    // wingers stay high up to offer counter-attack support
    if (varname.compare("position_defense_ownhalf_factor") == 0) value = -0.05f;
    if (varname.compare("position_offense_ownhalf_factor") == 0) value = -0.1f; // go forward
  }

  if (role == e_PlayerRole_AM) {
    DO_VALIDATION;
    // attackers stay high up to offer counter-attack support
    if (varname.compare("position_defense_depth_factor") == 0) value = 0.125f;
  }

  if (role == e_PlayerRole_CF) {
    DO_VALIDATION;
    // strikers stay high up to offer counter-attack support
    if (varname.compare("position_defense_depth_factor") == 0) value = 0.125f;
  }

  if (value > -100.0f) {
    DO_VALIDATION;

    // bias version
    //float rolebias = 0.5f;
    //return clamp(value * rolebias + base * (1.0f - rolebias), 0.0f, 1.0f);

    // offset version
    return clamp(base + value, 0.0f, 1.0f);

  } else {
    return base;
  }
}

Vector3 TeamAIController::GetAdaptedFormationPosition(
    Player *player, bool useDynamicFormationPosition) {
  DO_VALIDATION;

  bool toggle_yFocus = true;
  bool toggle_microFocus = true;
  bool toggle_midfieldFocus = true;

  e_PlayerRole role;
  if (useDynamicFormationPosition) role = RealRole(player->GetDynamicFormationEntry());  // rl_project: RealRole
                              else role = RealRole(player->GetFormationEntry());

  Vector3 focalPoint = match->GetDesignatedPossessionPlayer()->GetPosition();
  float urgencyBias = 1.0f - NormalizedClamp((focalPoint - player->GetPosition()).GetLength(), 2.0f, 30.0f);
  float ballX = match->GetBall()->GetAveragePosition(3500 * (1.0f - urgencyBias * 0.7f)).coords[0];
  float ballY = match->GetBall()->GetAveragePosition(4000 * (1.0f - urgencyBias * 0.5f)).coords[1];

  float offense_depthFactor           = mixup( liveTeamTactics.GetReal("position_offense_depth_factor"),        "position_offense_depth_factor", role);
  float defense_depthFactor           = mixup( liveTeamTactics.GetReal("position_defense_depth_factor"),        "position_defense_depth_factor", role);
  float offense_widthFactor           = mixup( liveTeamTactics.GetReal("position_offense_width_factor"),        "position_offense_width_factor", role);
  float defense_widthFactor           = mixup( liveTeamTactics.GetReal("position_defense_width_factor"),        "position_defense_width_factor", role);
  float offense_ownHalfFactor         = mixup( liveTeamTactics.GetReal("position_offense_ownhalf_factor"),      "position_offense_ownhalf_factor", role);
  float defense_ownHalfFactor         = mixup( liveTeamTactics.GetReal("position_defense_ownhalf_factor"),      "position_defense_ownhalf_factor", role);
  float offense_midfieldFocus         = mixup( liveTeamTactics.GetReal("position_offense_midfieldfocus"),       "position_offense_midfieldfocus", role);
  float defense_midfieldFocus         = mixup( liveTeamTactics.GetReal("position_defense_midfieldfocus"),       "position_defense_midfieldfocus", role);
  float offense_midfieldFocusStrength = mixup( liveTeamTactics.GetReal("position_offense_midfieldfocus_strength"), "position_offense_midfieldfocus_strength", role);
  float defense_midfieldFocusStrength = mixup( liveTeamTactics.GetReal("position_defense_midfieldfocus_strength"), "position_defense_midfieldfocus_strength", role);
  float offense_sideFocusStrength     = mixup( liveTeamTactics.GetReal("position_offense_sidefocus_strength"),  "position_offense_sidefocus_strength", role);
  float defense_sideFocusStrength     = mixup( liveTeamTactics.GetReal("position_defense_sidefocus_strength"),  "position_defense_sidefocus_strength", role);
  float offense_microFocusStrength    = mixup( liveTeamTactics.GetReal("position_offense_microfocus_strength"), "position_offense_microfocus_strength", role);
  float defense_microFocusStrength    = mixup( liveTeamTactics.GetReal("position_defense_microfocus_strength"), "position_defense_microfocus_strength", role);

  // rl_project (2026-12-08): with SetMindSetPositioning, a Python mindset drives positioning too.
  float posMindSet = AI_GetMindSet(role);
  float posOverride;
  if (mindSetPositioning && GetMindSetOverride(player, posOverride)) posMindSet = posOverride;
  offense_sideFocusStrength += (-0.5 + posMindSet) * 0.2f;
  defense_sideFocusStrength += ( 0.5 - posMindSet) * 0.2f;
  offense_sideFocusStrength = clamp(offense_sideFocusStrength + -0.3f + (       offensivenessBias) * 0.3f, 0.0f, 1.0f);
  defense_sideFocusStrength = clamp(defense_sideFocusStrength + -0.3f + (1.0f - offensivenessBias) * 0.3f, 0.0f, 1.0f);

  float possessionAmountBias = NormalizedClamp(fadingTeamPossessionAmount - 0.5f, 0.3f, 0.7f);
  // also take the ball's position as part of the possessionBias equation
  float ballBias =
      NormalizedClamp(((ballX / pitchHalfW) * -team->GetDynamicSide()), -0.7f,
                      0.7f);  // 0 == own half, 1 == opponent half
  // if possessionBias is unclear (near 0.5), take ballBias more seriously as
  // indicator of possession.
  float ballBiasBias = 1.0f - fabs(possessionAmountBias * 2.0f - 1.0f); // biasception
  ballBiasBias *= 0.6f; // don't take ballBias too serious - we need defenders to somewhat keep watch when possession team is unclear, even when the ball is forward
  float possessionBias = possessionAmountBias * (1.0f - ballBiasBias) +
                         ballBias * ballBiasBias;

  possessionBias = clamp(possessionBias + (offensivenessBias - 0.5f) * 0.3f, 0.0f, 1.0f);

  // offense can be a bit more relaxed
  focalPoint = (match->GetBall()->GetAveragePosition(3000).Get2D() * 1.0f + focalPoint * 0.0f) * possessionBias +
               (match->GetBall()->GetAveragePosition(2000).Get2D() * 0.5f + focalPoint * 0.5f) * (1.0f - possessionBias);

  float adaptedDepth = depth * (offense_depthFactor * possessionBias +
                                defense_depthFactor * (1.0f - possessionBias));
  float adaptedWidth = width * (offense_widthFactor * possessionBias +
                                defense_widthFactor * (1.0f - possessionBias));

  if (highLineHold > 0.0f &&  // rl_project: high line released in our third -> formation back to upstream height
      match->GetBall()->Predict(0).coords[0] * team->GetDynamicSide() >= pitchHalfW - 35.0f) {
    offense_ownHalfFactor = baseTeamTactics.GetReal("position_offense_ownhalf_factor");
    defense_ownHalfFactor = baseTeamTactics.GetReal("position_defense_ownhalf_factor");
  }
  float offsetX =
      pitchHalfW * team->GetDynamicSide() *
      ((offense_ownHalfFactor * 2.0f - 1.0f) * possessionBias +
       (defense_ownHalfFactor * 2.0f - 1.0f) * (1.0f - possessionBias));

  float sideFocusStrength = (offense_sideFocusStrength * possessionBias +
                             defense_sideFocusStrength * (1.0f - possessionBias));

  float sideFocus = possessionBias * 2.0f - 1.0f; // -1 == own side, 1 == opp side

  float sideX = 0.2f * sideFocus * -team->GetDynamicSide() * pitchHalfW +
                0.8f * -match->GetAveragePossessionSide(6000) * pitchHalfW;
  // exaggerate: sideX = clamp(sideX * 2.0f, -pitchHalfW, pitchHalfW);
  float centerX = clamp((ballX * (1.0f - sideFocusStrength) + sideX * sideFocusStrength) + offsetX, -pitchHalfW, pitchHalfW);

  // center of width
  float centerY = clamp(ballY, -pitchHalfH, pitchHalfH);

  // leave space for actual depth (50% depth on both sides of center)
  float adaptCenterToFitDepthBias = 0.95f; // the lower this value, the more players will move with the centerX, and be clamped to the edges of the pitch
  float adaptCenterToFitWidthBias = 0.9f; // the lower this value, the more players will move with the centerY, and be clamped to the edges of the pitch
  centerX *= ( (1.0f - adaptedDepth) / 1.0f ) * adaptCenterToFitDepthBias + (1.0f - adaptCenterToFitDepthBias);
  centerY *= ( (1.0f - adaptedWidth) / 1.0f ) * adaptCenterToFitWidthBias + (1.0f - adaptCenterToFitWidthBias);

  float backXBound =
      centerX - adaptedDepth * pitchHalfW * -team->GetDynamicSide();
  float frontXBound =
      centerX + adaptedDepth * pitchHalfW * -team->GetDynamicSide();
  float lowYBound = centerY - adaptedWidth * pitchHalfH;
  float highYBound = centerY + adaptedWidth * pitchHalfH;

  // if (player->GetTeam()->GetID() == 0) { DO_VALIDATION;
  //   SetGreenDebugPilon(Vector3(backXBound, 0, 0));
  //   SetBlueDebugPilon(Vector3(frontXBound, 0, 0));
  // }

  // maybe setting offside trap this way doesn't work too well: after all, defensive positioning stuff is done after this, thereby diminishing trap sometimes.
  // on the other hand, maybe this is a good basic trap setup, and we could apply the trap with the applyoffsidetrap function after the defensive positioning as well. (done from the def/mid strategies code)
  if (backXBound * team->GetDynamicSide() >
      GetOffsideTrapX() * team->GetDynamicSide()) {
    backXBound = clamp(GetOffsideTrapX(), -pitchHalfW, pitchHalfW);
  }
  if (highLineHold > 0.0f && highLineLength > 0.0f) {  // rl_project: high line, cap the span
    float att = -team->GetDynamicSide();
    if ((frontXBound - backXBound) * att > highLineLength)
      frontXBound = backXBound + highLineLength * att;
  }
  float xFocus = 0.0f;
  float xFocusStrength = 0.0f;
  float yFocus = ballY * 1.0f;
  float yFocusStrength = 0.5f * possessionBias +
                         0.2f * (1.0f - possessionBias);

  float defendFactor = (1.0f - posMindSet) * (1.0f - possessionBias);  // rl_project: posMindSet
  Vector3 microFocus = focalPoint;// * Vector3(1.0f, 0.8f + (1.0f - defendFactor) * 0.2f, 0.0f); // defenders stay in the middle more
  Vector3 defensiveFocusPos =
      Vector3(clamp(microFocus.coords[0] + team->GetDynamicSide() * 2.0f,
                    -pitchHalfW, backXBound * team->GetDynamicSide()),
              microFocus.coords[1] * 0.9f, 0);
  microFocus =
      (Vector3(clamp(microFocus.coords[0] - team->GetDynamicSide() * 1.0f,
                     -pitchHalfW, pitchHalfW),
               microFocus.coords[1] * 0.9f, 0)) *
          possessionBias +
      (defensiveFocusPos) * (1.0f - possessionBias);
  float microFocusStrength = (offense_microFocusStrength * possessionBias +
                              defense_microFocusStrength * (1.0f - possessionBias));

  // on own half in possession: little microfocus strength. on own half not in possession: lots of microfocus. other half: the other way around.
  float microFocusSideBias =
      NormalizedClamp((ballX / pitchHalfW) * -team->GetDynamicSide(), -0.7f,
                      0.7f);  // ball on own half == lower values
  microFocusSideBias = microFocusSideBias * 0.7f + 0.3f;
  float autoMicroFocusStrength =
      (std::pow(microFocusSideBias, 0.8f) * possessionBias +
       (std::pow(1.0f - microFocusSideBias, 0.6f)) * (1.0f - possessionBias));
  microFocusStrength = microFocusStrength * (0.2f + 0.8f * autoMicroFocusStrength);
  //if (team->GetID() == 0) printf("microfocusstrength: %f\n", microFocusStrength);

  // midfield focus. higher == more on opponent's half
  float manualMidfieldFocus = (offense_midfieldFocus * possessionBias +
                               defense_midfieldFocus * (1.0f - possessionBias));
  float autoMidfieldFocus =
      NormalizedClamp((ballX / pitchHalfW) * -team->GetDynamicSide(), -0.8f,
                      0.8f);  // midfield follows ball
  // autoMidfieldFocus *= 0.5f + 0.5f * possessionBias; // auto defensive stance
  // on no possession (deemed too defensive)
  float midfieldFocus = manualMidfieldFocus * 0.7f + autoMidfieldFocus * 0.3f;
  float midfieldFocusStrength = (offense_midfieldFocusStrength * possessionBias +
                                 defense_midfieldFocusStrength * (1.0f - possessionBias));
  if (!toggle_yFocus) yFocusStrength = 0.0f;
  if (!toggle_microFocus) microFocusStrength = 0.0f;
  if (!toggle_midfieldFocus) midfieldFocusStrength = 0.0f;

  Vector3 desiredPos = AI_GetAdaptedFormationPosition(team->GetMatch(), player, backXBound, frontXBound, lowYBound, highYBound, xFocus, xFocusStrength, yFocus, yFocusStrength, microFocus, microFocusStrength, midfieldFocus, midfieldFocusStrength, useDynamicFormationPosition);

  if (pressChasers > 0 && player->GetFormationEntry().role != e_PlayerRole_GK &&
      PressActive()) {  // rl_project: the team pushes up while pressing
    bool back = PressBackLine(player);
    if (!back) desiredPos.coords[0] += pressPush * -team->GetDynamicSide();
    if (pressCover > 0.0f &&
        (back || HoldingMid(player))) {
      // rl_project (2026-12-08): cover. The back line (and DM) do not push up; they shift
      // across toward the carrier's side to close the space the chasers leave.
      Player *carrier = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
      if (carrier)
        desiredPos.coords[1] += (carrier->GetPosition().coords[1] - desiredPos.coords[1]) * pressCover;
    }
  }

  if (!positionOffsets.empty()) {  // rl_project: per-player formation offsets
    auto it = positionOffsets.find(player);
    if (it != positionOffsets.end()) {
      const PositionOffset &o = it->second;
      float dx = o.att_dx * possessionBias + o.def_dx * (1.0f - possessionBias);
      float dy = o.att_dy * possessionBias + o.def_dy * (1.0f - possessionBias);
      float entryY = player->GetFormationEntry().position.coords[1];
      float outward = entryY > 0.0f ? 1.0f : (entryY < 0.0f ? -1.0f : 0.0f);
      desiredPos.coords[0] += dx * -team->GetDynamicSide();
      desiredPos.coords[1] += dy * outward * -team->GetDynamicSide();
    }
  }

  desiredPos.coords[0] = clamp(desiredPos.coords[0], -pitchHalfW, pitchHalfW);
  desiredPos.coords[1] = clamp(desiredPos.coords[1], -pitchHalfH, pitchHalfH);

  return desiredPos;
}

void TeamAIController::CalculateDynamicRoles() {
  DO_VALIDATION;

  std::vector<Player*> players;
  team->GetActivePlayers(players);

  std::vector<Player*>::iterator iter = players.begin();
  while (iter != players.end()) {
    DO_VALIDATION;
    if ((*iter)->GetFormationEntry().role == e_PlayerRole_GK) {
      DO_VALIDATION;
      players.erase(iter);
      break;
    }
  }

  unsigned int playerNum = players.size();

  // collect adapted formation positions
  std::vector<Vector3> adaptedFormationPositions;
  for (unsigned int y = 0; y < playerNum; y++) {
    DO_VALIDATION;
    adaptedFormationPositions.push_back(GetAdaptedFormationPosition(players.at(y), false));
  }

  // first make a sorted list on all possible distances between players and formation targets
  std::vector<int> distances;
  for (unsigned int x = 0; x < playerNum; x++) {
    DO_VALIDATION;
    for (unsigned int y = 0; y < playerNum; y++) {
      DO_VALIDATION;
      const Vector3 &playerPos = players.at(x)->GetPosition() + players.at(x)->GetMovement() * 0.5;
      const Vector3 &formationPos = adaptedFormationPositions.at(y);
      float distance = (playerPos - formationPos).GetLength();
      distances.push_back(int(std::round(distance * 10)));
    }
  }

  std::sort(distances.begin(), distances.end());

  for (unsigned int i = playerNum; i < distances.size(); i += 5) {
    DO_VALIDATION;

    // libhungarian by Cyrill Stachniss, 2004

    hungarian_problem_t p;

#ifdef WIN32
    std::vector<int> r(playerNum * playerNum);
#else
    int r[playerNum * playerNum];
#endif

    for (unsigned int x = 0; x < playerNum; x++) {
      DO_VALIDATION;
      for (unsigned int y = 0; y < playerNum; y++) {
        DO_VALIDATION;
        const Vector3 &playerPos = players.at(x)->GetPosition() + players.at(x)->GetMovement() * 0.5;
        const Vector3 &formationPos = adaptedFormationPositions.at(y);
        float cost = (playerPos - formationPos).GetLength();
        int intCost = int(std::round(cost * 10));
        if (intCost >= distances[i]) intCost = 50000;
        r[x + y * playerNum] = intCost;
      }
    }

#ifdef WIN32
    int** m = array_to_matrix(&r[0], playerNum, playerNum);
#else
    int** m = array_to_matrix(r, playerNum, playerNum);
#endif

    /* initialize the hungarian_problem using the cost matrix*/
    int matrix_size = hungarian_init(&p, m, playerNum, playerNum, HUNGARIAN_MODE_MINIMIZE_COST);

    //fprintf(stderr, "assignment matrix has %d rows and %d columns.\n\n", matrix_size, matrix_size);

    /* some output */
    //fprintf(stderr, "cost-matrix:");
    //hungarian_print_costmatrix(&p);

    /* solve the assignment problem */
    int totalCost = hungarian_solve(&p);

    /* some output */
    //fprintf(stderr, "assignment:");
    //hungarian_print_assignment(&p);

    bool ready = false;
    if (totalCost != -1 && (totalCost < 50000 || i >= distances.size() - 5)) {
      DO_VALIDATION;
      //printf("total cost: %i\n", totalCost);
      // assign dynamic role with best cost
      for (unsigned int x = 0; x < playerNum; x++) {
        DO_VALIDATION;
        for (unsigned int y = 0; y < playerNum; y++) {
          DO_VALIDATION;
          if ((&p)->assignment[y][x] == 1) {
            DO_VALIDATION;
            FormationEntry formationEntry = players.at(y)->GetFormationEntry();
            players.at(x)->SetDynamicFormationEntry(formationEntry);
          }
        }
      }

      ready = true;
    }

    /* free used memory */
    hungarian_free(&p);
    for (unsigned int blah = 0; blah < playerNum; blah++) {
      DO_VALIDATION;
      free(m[blah]);
    }
    free(m);

    if (ready) break;
  }
}

float TeamAIController::CalculateMarkingQuality(Player *player, Player *opp) {
  DO_VALIDATION;



  Vector3 oppPosition = opp->GetPosition() + opp->GetMovement() * 0.1f;
  Vector3 playerPosition = player->GetPosition() + player->GetMovement() * 0.1f;

  // draw virtual line from 'left' to 'right' of player, perpendicular to the goal. anything 'above' this line he can catch up with. well,
  // not if it's too much to the side of this line / closer to goal; there just isn't enough time then to catch up.

  Vector3 goalPos = Vector3(pitchHalfW * team->GetDynamicSide(), 0, 0);
  Vector3 toGoal = goalPos - playerPosition;
  float lineLength = clamp((toGoal).GetLength(), 4.0f, 14.0f);
  Line line;
  Vector3 toGoalNorm =
      toGoal.GetNormalized(Vector3(team->GetDynamicSide(), 0, 0));
  Vector3 safetyVec = -toGoalNorm * 0.5f;
  line.SetVertex(0, playerPosition + safetyVec + toGoalNorm.GetRotated2D(-0.5 * pi) * lineLength); // left of player (seen from goal)
  line.SetVertex(1, playerPosition + safetyVec + toGoalNorm.GetRotated2D( 0.5 * pi) * lineLength); // right of player (seen from goal)

  bool oppIsOnRightSideOfLine = line.WhatSide(oppPosition); // notice the descriptive variable name
  float u = 0.0f; // 'position' on line, v0 == 0 .. v1 == 1
  float oppFromLineDistance = line.GetDistanceToPoint(oppPosition, u);

  float adaptedOppFromLineDistance = oppFromLineDistance;
  if (oppIsOnRightSideOfLine) adaptedOppFromLineDistance = fabs(oppFromLineDistance - 2.0f); // we put the 'best spot' a bit further away from the line

  volatile float oppFromLineDistanceFactor = pow(NormalizedClamp(adaptedOppFromLineDistance, 0.0f, 60.0f), 0.5f);
  float oppOnLineDistanceFactor = pow(clamp( fabs(u * 2.0f - 1.0f) , 0.0f, 1.0f), 0.5f);

  float result = 1.0f;

  // opponent further away from the line == bad (well.. not bad.. but not very useful either. probably, another team mate is there, if not, can always catch up when opp gets closer)
  result -= oppFromLineDistanceFactor * 0.5f;
  // opponent further away on the line == bad
  result -= oppOnLineDistanceFactor * 0.5f;

  result = clamp(result, 0.0f, 1.0f);

  // argh, he's passed us already!
  if (!oppIsOnRightSideOfLine) result *= 0.6f;

  // now add a bit of good old fashioned distancerating so that there'll still be some definition if result is now 0.0f
  float oppDistance = 1.0 - NormalizedClamp((playerPosition - oppPosition).GetLength(), 0.0, pitchHalfW * 2.0f);
  result = result * 0.8f + oppDistance * 0.2f;
  return result;
}

void TeamAIController::CalculateManMarking() {
  DO_VALIDATION;

  // new method

  int numMarkedOpponents = 3;//std::min(match->GetTeam(0)->GetActivePlayerCount(), match->GetTeam(1)->GetActivePlayerCount());

  const std::vector<TacticalOpponentInfo> &oppInfo = GetTacticalOpponentInfo();

  std::vector<Player*> players;
  team->GetActivePlayers(players);

  // reset previous man marking
  for (unsigned int i = 0; i < players.size(); i++) {
    DO_VALIDATION;
    players[i]->SetManMarking(0);
  }

  // most dangerous opponent gets closest player to cover him, and so on
  // (oppInfo is already sorted, most dangerous first. this is done in this->process() which is called earlier from team->process())
  for (unsigned int opp = 0;
       opp <
       (unsigned int)std::min((signed int)oppInfo.size(), numMarkedOpponents);
       opp++) {
    DO_VALIDATION;

    Player *closestPlayer = 0;
    float bestMarkingQuality = -1.0f;
    std::vector<Player*>::iterator closestPlayerIter;
    std::vector<Player*>::iterator iter = players.begin();

    Player *oppPlayer = oppInfo.at(opp).player;

    // find closest player for this opponent
    while (iter != players.end()) {
      DO_VALIDATION;

      if ((*iter)->GetFormationEntry().role != e_PlayerRole_GK) {
        DO_VALIDATION;

        float markingQuality = CalculateMarkingQuality((*iter), oppPlayer);

        if (markingQuality > bestMarkingQuality) {
          DO_VALIDATION;
          closestPlayer = *iter;
          bestMarkingQuality = markingQuality;
          closestPlayerIter = iter;
        }
      }

      iter++;
    }

    if (closestPlayer) {
      DO_VALIDATION;
      closestPlayer->SetManMarking(oppPlayer);
      players.erase(closestPlayerIter);
    }

    if (players.size() == 0) break;
  }
  //printf("\n");
  ApplyMarkingOverrides();  // rl_project: Python marking orders
}

void TeamAIController::ApplyOffsideTrap(Vector3 &position) const {

  // binary 'hard clamp' method
  //if (position.coords[0] * team->GetSide() > offsideTrapX * team->GetSide()) position.coords[0] = offsideTrapX;

  // smooth version

  // area, centered around offsideTrapX, that will be compressed.
  // so the area from [offsideTrapX - areaLength .. offsideTrapX + areaLength] will be compressed into [offsideTrapX .. offsideTrapX + areaLength]
  float areaHalfLength = 2.0f;//4.0f;
  float absPosX = position.coords[0] * team->GetDynamicSide();
  float absOffsideTrapX = offsideTrapX * team->GetDynamicSide();

  if (absPosX > absOffsideTrapX - areaHalfLength) {
    DO_VALIDATION;

    float areaFront = absOffsideTrapX - areaHalfLength;
    float posFromAreaFront = absPosX - areaFront;
    float posFactor = posFromAreaFront / (areaHalfLength * 2.0f);
    posFactor = clamp(posFactor, 0.0f, 1.0f); // 0.0f == most forward, 1.0f == deepest players
    //posFactor = pow(posFactor, 0.5f); // don't impact players on the non-offside side of the offsideline as much as the other way around

    float absResultPosX = areaFront + areaHalfLength * posFactor; // this compresses the 2 * areaHalfLength into 1 * areaHalfLength

    position.coords[0] = absResultPosX * team->GetDynamicSide();
  }
}

void TeamAIController::PrepareSetPiece(e_GameMode setPiece, Team *other_team,
                                       int kickoffTakerTeamId,
                                       int takerTeamID) {
  DO_VALIDATION;
  setPieceType = setPiece;

  if (takerTeamID == -1) assert(setPieceType == e_GameMode_Normal);
  if (setPieceType == e_GameMode_Normal) return;
  std::vector<Player*> players;
  team->GetActivePlayers(players);

  std::vector<Player*>::iterator iter = players.begin();
  while (iter != players.end()) {
    DO_VALIDATION;
    Vector3 focus = match->GetBall()->Predict(0).Get2D();
    if ((*iter)->GetFormationEntry().role == e_PlayerRole_GK) {
      DO_VALIDATION;
      if (setPiece == e_GameMode_KickOff) {
        DO_VALIDATION;
        focus.coords[0] = 0;
        focus.coords[1] = 0;
      }
      (*iter)->ResetPosition(
          Vector3(pitchHalfW * team->GetDynamicSide() * 0.98, 0, 0), focus);
      iter = players.erase(iter);
    } else {
      iter++;
    }
  }

  Match *match = team->GetMatch();

  bool isTakerTeam = takerTeamID == team->GetID() ? true : false;
  Team *takerTeam = isTakerTeam ? team : match->GetTeam(abs(team->GetID() - 1));

  if (isTakerTeam) team->SetFadingTeamPossessionAmount(1.5);
              else team->SetFadingTeamPossessionAmount(0.5);

              switch (setPiece) {
                DO_VALIDATION;

                case e_GameMode_KickOff:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    Vector3 basePos =
                        players[i]->GetFormationEntry().position *
                        Vector3(-team->GetDynamicSide() * pitchHalfW * 0.6,
                                -team->GetDynamicSide() * pitchHalfH * 0.6, 0);
                    basePos.coords[1] +=
                        boostrandom(-2.0f,
                                    2.0f);  // to stop people from bumping into
                                            // each other and such
                    basePos.coords[0] *= 0.5;
                    basePos.coords[0] +=
                        (pitchHalfW * 0.2) * team->GetDynamicSide();
                    if (basePos.coords[0] * team->GetDynamicSide() < 0.5)
                      basePos.coords[0] =
                          0.5 * team->GetDynamicSide();  // not allowed to stand
                                                         // on opp side
                    if (basePos.GetLength() < 9.4) {
                      DO_VALIDATION;  // not allowed to stand in center spot
                      basePos.Normalize(Vector3(team->GetDynamicSide(), 0, 0));
                      basePos *= 9.4;
                    }
                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());

                    // supporting players
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      std::vector<Player *> result;
                      AI_GetClosestPlayers(team, Vector3(0), false, result, 2);
                      for (unsigned int i = 0; i < result.size(); i++) {
                        DO_VALIDATION;
                        result[i]->ResetPosition(
                            Vector3(0, i * 1.4 * team->GetDynamicSide(), 0),
                            match->GetBall()->Predict(0).Get2D());
                      }
                    }
                  }
                  break;

                case e_GameMode_GoalKick:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    float backXBound, frontXBound, lowYBound, highYBound;
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      backXBound = team->GetDynamicSide() * pitchHalfW * 0.5;
                      frontXBound = -team->GetDynamicSide() * pitchHalfW * 0.2;
                    } else {
                      backXBound = team->GetDynamicSide() * pitchHalfW * 0.4;
                      frontXBound = -team->GetDynamicSide() * pitchHalfW * 0.1;
                    }
                    lowYBound = -pitchHalfH * 0.7;
                    highYBound = pitchHalfH * 0.7;
                    Vector3 basePos = AI_GetAdaptedFormationPosition(
                        match, players[i], backXBound, frontXBound, lowYBound,
                        highYBound, 0, 0, 0, 0, 0, 0, 0, 0, false);
                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                  break;

                case e_GameMode_Corner:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    float backXBound, frontXBound, lowYBound, highYBound,
                        xFocus, xFocusStrength, yFocus, yFocusStrength,
                        midfieldFocus, midfieldFocusStrength;
                    Vector3 ballPos = match->GetBall()->Predict(0).Get2D();
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      backXBound = -team->GetDynamicSide() * pitchHalfW * 0.2;
                      frontXBound = -team->GetDynamicSide() * pitchHalfW * 0.96;
                      xFocus = frontXBound * 0.85;
                      xFocusStrength = 0.7f;
                      yFocus = ballPos.coords[1] * 0.1f;
                      yFocusStrength = 0.7f;
                      midfieldFocus = 0.9f;
                      midfieldFocusStrength = 0.5f;
                    } else {
                      backXBound = team->GetDynamicSide() * pitchHalfW * 0.98;
                      frontXBound = team->GetDynamicSide() * pitchHalfW * 0.5;
                      xFocus = backXBound * 0.94;
                      xFocusStrength = 0.8f;
                      yFocus = ballPos.coords[1] * 0.1f;
                      yFocusStrength = 0.9f;
                      midfieldFocus = 0.1f;
                      midfieldFocusStrength = 0.7f;
                    }
                    lowYBound = -pitchHalfH * 0.6;
                    highYBound = pitchHalfH * 0.6;
                    Vector3 basePos = AI_GetAdaptedFormationPosition(
                        match, players[i], backXBound, frontXBound, lowYBound,
                        highYBound, xFocus, xFocusStrength, yFocus,
                        yFocusStrength,
                        Vector3(ballPos.coords[0] * 0.95f,
                                ballPos.coords[1] * 0.1f, 0),
                        0.9, midfieldFocus, midfieldFocusStrength, false);
                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                  break;

                case e_GameMode_ThrowIn:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    float backXBound, frontXBound, lowYBound, highYBound,
                        xFocus, xFocusStrength, yFocus, yFocusStrength;
                    Vector3 ballPos = match->GetBall()->Predict(0).Get2D();
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      backXBound =
                          clamp(ballPos.coords[0] + 30 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(
                          ballPos.coords[0] + 20 * -team->GetDynamicSide(),
                          -pitchHalfW, pitchHalfW);
                      xFocus =
                          clamp(ballPos.coords[0] + 4 * -team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      xFocusStrength = 0.4;
                      yFocus = ballPos.coords[1] * 0.996;
                      yFocusStrength = 0.6;
                    } else {
                      backXBound =
                          clamp(ballPos.coords[0] + 30 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(
                          ballPos.coords[0] + 15 * -team->GetDynamicSide(),
                          -pitchHalfW, pitchHalfW);
                      xFocus =
                          clamp(ballPos.coords[0] + 16 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      xFocusStrength = 0.2;
                      yFocus = ballPos.coords[1] * 0.95;
                      yFocusStrength = 0.5;
                    }
                    lowYBound = -pitchHalfH * 0.75f + ballPos.coords[1] * 0.25f;
                    highYBound = pitchHalfH * 0.75f + ballPos.coords[1] * 0.25f;
                    Vector3 basePos = AI_GetAdaptedFormationPosition(
                        match, players[i], backXBound, frontXBound, lowYBound,
                        highYBound, xFocus, xFocusStrength, yFocus,
                        yFocusStrength, ballPos, 0.7, 0, 0, false);
                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                  break;

                case e_GameMode_FreeKick:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    float backXBound, frontXBound, lowYBound, highYBound,
                        xFocus, xFocusStrength, yFocus, yFocusStrength;
                    Vector3 ballPos = match->GetBall()->Predict(0).Get2D();
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      float xOffset =
                          clamp((ballPos.coords[0] * -team->GetDynamicSide()) /
                                    pitchHalfW,
                                -1.0, 1.0) *
                              0.5 +
                          0.5;  // 0 == close to our goal, 1 == far from our
                                // goal
                      backXBound = clamp(team->GetDynamicSide() * pitchHalfW *
                                             (0.7 - xOffset * 0.7),
                                         -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(team->GetDynamicSide() * pitchHalfW *
                                              (-0.3 - xOffset * 0.7),
                                          -pitchHalfW, pitchHalfW);
                      // printf("fb: %f %f\n", backXBound, frontXBound);
                      xFocus = clamp(
                          ballPos.coords[0] + 10 * -team->GetDynamicSide(),
                          -pitchHalfW, pitchHalfW);
                      xFocusStrength = 0.5 + xOffset * 0.2;
                      yFocus = ballPos.coords[1] * 0.4;
                      yFocusStrength = 0.6 + xOffset * 0.2;
                    } else {
                      float xOffset =
                          clamp((ballPos.coords[0] * -team->GetDynamicSide()) /
                                    pitchHalfW,
                                -1.0, 1.0) *
                              0.5 +
                          0.5;  // 0 == close to our goal, 1 == far from our
                                // goal
                      // xOffset *= 40.0;
                      backXBound = clamp(team->GetDynamicSide() * pitchHalfW *
                                             (1.0 - xOffset * 0.6),
                                         -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(team->GetDynamicSide() * pitchHalfW *
                                              (0.5 - xOffset * 0.8),
                                          -pitchHalfW, pitchHalfW);
                      xFocus =
                          clamp(ballPos.coords[0] + 20 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      xFocusStrength = 0.6 - xOffset * 0.4;
                      yFocus = ballPos.coords[1] * 0.2;
                      yFocusStrength = 0.8 - xOffset * 0.4;
                    }
                    lowYBound = -pitchHalfH * 0.7;
                    highYBound = pitchHalfH * 0.7;
                    Vector3 basePos = AI_GetAdaptedFormationPosition(
                        match, players[i], backXBound, frontXBound, lowYBound,
                        highYBound, xFocus, xFocusStrength, yFocus,
                        yFocusStrength, ballPos, 0.4, 0, 0, false);

                    // keep distance
                    if (!isTakerTeam) {
                      DO_VALIDATION;
                      if ((basePos - match->GetBall()->Predict(0).Get2D())
                              .GetLength() < 9.15) {
                        DO_VALIDATION;
                        basePos =
                            match->GetBall()->Predict(0).Get2D() +
                            (basePos - match->GetBall()->Predict(0).Get2D())
                                    .GetNormalized() *
                                9.15;
                      }
                    }

                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }

                  // wall
                  if (!isTakerTeam &&
                      (match->GetBall()->Predict(0).Get2D() -
                       Vector3(team->GetDynamicSide() * pitchHalfW, 0, 0))
                              .GetLength() < 40.0) {
                    DO_VALIDATION;
                    std::vector<Player *> result;
                    AI_GetClosestPlayers(team,
                                         match->GetBall()->Predict(0).Get2D(),
                                         false, result, 3);
                    for (unsigned int i = 0; i < result.size(); i++) {
                      DO_VALIDATION;
                      Vector3 toGoal =
                          (Vector3(team->GetDynamicSide() * pitchHalfW, 0, 0) -
                           match->GetBall()->Predict(0).Get2D())
                              .GetNormalized(0);
                      toGoal += Vector3(0, 1.0 - i, 0) * 0.07;
                      toGoal.Normalize();
                      result[i]->ResetPosition(
                          match->GetBall()->Predict(0).Get2D() + toGoal * 9.15f,
                          match->GetBall()->Predict(0).Get2D());
                    }
                  }

                  break;

                case e_GameMode_Penalty:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    float backXBound, frontXBound, lowYBound, highYBound,
                        xFocus, xFocusStrength, yFocus, yFocusStrength;
                    Vector3 ballPos = match->GetBall()->Predict(0).Get2D();
                    if (isTakerTeam) {
                      DO_VALIDATION;
                      backXBound =
                          clamp(ballPos.coords[0] + 50 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(
                          ballPos.coords[0] + 10 * -team->GetDynamicSide(),
                          -pitchHalfW, pitchHalfW);
                      xFocus = ballPos.coords[0];
                      xFocusStrength = 0.6;
                      yFocus = 0.0;
                      yFocusStrength = 0.8;
                    } else {
                      backXBound =
                          clamp(ballPos.coords[0] + 11 * team->GetDynamicSide(),
                                -pitchHalfW, pitchHalfW);
                      frontXBound = clamp(
                          ballPos.coords[0] + 20 * -team->GetDynamicSide(),
                          -pitchHalfW, pitchHalfW);
                      xFocus = ballPos.coords[0];
                      xFocusStrength = 1.0;
                      yFocus = 0.0;
                      yFocusStrength = 1.0;
                    }
                    lowYBound = -pitchHalfH * 0.8;
                    highYBound = pitchHalfH * 0.8;
                    Vector3 basePos = AI_GetAdaptedFormationPosition(
                        match, players[i], backXBound, frontXBound, lowYBound,
                        highYBound, xFocus, xFocusStrength, yFocus,
                        yFocusStrength, 0, 0, 0, 0, false);

                    // outside the box
                    signed int penaltySide =
                        (match->GetBall()->Predict(0).coords[0] < 0) ? -1 : 1;
                    if (basePos.coords[0] * penaltySide >
                        pitchHalfW - 16.5 - 0.5)
                      basePos.coords[0] =
                          (pitchHalfW - 16.5 - 0.5) * penaltySide;

                    // outside penalty arc as well
                    if ((basePos - match->GetBall()->Predict(0).Get2D())
                            .GetLength() < 9.15 + 0.5) {
                      DO_VALIDATION;
                      basePos = match->GetBall()->Predict(0).Get2D() +
                                (basePos - match->GetBall()->Predict(0).Get2D())
                                        .GetNormalized() *
                                    (9.15 + 0.5);
                    }

                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                  break;

                default:
                  for (unsigned int i = 0; i < players.size(); i++) {
                    DO_VALIDATION;
                    Vector3 basePos =
                        players[i]->GetFormationEntry().position *
                        Vector3(-team->GetDynamicSide() * pitchHalfW * 0.7,
                                -team->GetDynamicSide() * pitchHalfH * 0.7, 0);

                    players[i]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                  break;
              }

              if (setPiece == e_GameMode_KickOff) {
                DO_VALIDATION;
                auto formation_players = team->GetAllPlayers();
                auto players_to_position = team->GetAllPlayers();
                if (match->GetMatchTime_ms() > 0 &&
                    other_team->GetAllPlayers().size() ==
                        team->GetAllPlayers().size() &&
                    (GetScenarioConfig().LeftTeamOwnsBall() ^
                     kickoffTakerTeamId == 0)) {
                  formation_players = other_team->GetAllPlayers();
                }
                assert(formation_players.size() == players_to_position.size());
                for (int x = 0; x < formation_players.size(); x++) {
                  DO_VALIDATION;
                  if (players_to_position[x]->IsActive()) {
                    DO_VALIDATION;
                    Vector3 basePos =
                        formation_players[x]
                            ->GetFormationEntry()
                            .start_position *
                        Vector3(-team->GetDynamicSide() * pitchHalfW,
                                -team->GetDynamicSide() * pitchHalfH, 0);
                    players_to_position[x]->ResetPosition(
                        basePos, match->GetBall()->Predict(0).Get2D());
                  }
                }
              }

              if (isTakerTeam) {
                DO_VALIDATION;
                auto ball_pos = match->GetBall()->Predict(0).Get2D();
                std::vector<Player *> players;
                AI_GetClosestPlayers(team, match->GetBall()->Predict(0).Get2D(),
                                     false, players, 2);
                taker = players[0];
                if (setPiece == e_GameMode_KickOff) {
                  DO_VALIDATION;
                  // Do nothing
                } else if (setPiece == e_GameMode_ThrowIn) {
                  DO_VALIDATION;
                  players[0]->ResetPosition(
                      ball_pos +
                          match->GetBall()->Predict(0).Get2D().GetNormalized(
                              Vector3(0, -team->GetDynamicSide(), 0)) *
                              0.3f,
                      ball_pos);
                } else if (setPiece == e_GameMode_FreeKick) {
                  DO_VALIDATION;
                  taker->ResetPosition(
                      ball_pos + Vector3(team->GetDynamicSide(), 0, 0) * 2.3f,
                      ball_pos);
                } else {
                  taker->ResetPosition(
                      ball_pos +
                          match->GetBall()->Predict(0).Get2D().GetNormalized(
                              Vector3(0, -team->GetDynamicSide(), 0)) *
                              2.3f,
                      ball_pos);
                }
                if (setPiece == e_GameMode_ThrowIn) {
                  DO_VALIDATION;
                  taker->SelectRetainAnim();
                }
                if (setPiece == e_GameMode_Penalty) {
                  DO_VALIDATION;
                  taker->ResetPosition(
                      ball_pos + Vector3(team->GetDynamicSide(), 0, 0) * 3.0,
                      ball_pos);
                }

              } else
                taker = 0;
}

void TeamAIController::ApplyAttackingRun(Player *manualPlayer) {
  DO_VALIDATION;
  endApplyAttackingRun_ms = match->GetActualTime_ms() + 4000;//1500;

  attackingRunPlayer = manualPlayer ? manualPlayer : SelectAttackingRunPlayer(team);
}

void TeamAIController::ApplyTeamPressure() {
  DO_VALIDATION;
  endApplyTeamPressure_ms = match->GetActualTime_ms() + 500;

  Player *opp = match->GetTeam(abs(team->GetID() - 1))->GetBestPossessionPlayer();
  Vector3 opponentPos = opp->GetPosition() + opp->GetMovement() * 0.24f;

  teamPressurePlayer = AI_GetClosestPlayer(
      team, opponentPos + Vector3(team->GetDynamicSide() * 1.0f, 0, 0), true,
      team->GetGoalie());

  if (teamPressurePlayer) {
    DO_VALIDATION;
    // switch man marking
    teamPressurePlayer->SetManMarking(opp);
  }
}

void TeamAIController::ApplyKeeperRush() {
  DO_VALIDATION;
  endApplyKeeperRush_ms = match->GetActualTime_ms() + 300;
}

void TeamAIController::CalculateSituation() {
  DO_VALIDATION;
  teamHasPossession = team->HasPossession();
  teamHasUniquePossession = team->HasUniquePossession();
  oppTeamHasPossession = match->GetTeam(1 - team->GetID())->HasPossession();
  oppTeamHasUniquePossession = match->GetTeam(1 - team->GetID())->HasUniquePossession();
  teamHasBestPossession = match->GetBestPossessionTeam() == team;
  teamPossessionAmount = team->GetTeamPossessionAmount();
  fadingTeamPossessionAmount = team->GetFadingTeamPossessionAmount();
  timeNeededToGetToBall = team->GetTimeNeededToGetToBall_ms();
  oppTimeNeededToGetToBall = match->GetTeam(1 - team->GetID())->GetTimeNeededToGetToBall_ms();
}

void TeamAIController::UpdateTactics() {
  DO_VALIDATION;
  const TeamTactics &teamTactics = team->GetTeamData()->GetTactics();

  const Properties &userTacticsModifiers = teamTactics.userProperties;

  int goals = match->GetMatchData()->GetGoalCount(team->GetID());
  int oppGoals = match->GetMatchData()->GetGoalCount(1 - team->GetID());

  liveTeamTactics = baseTeamTactics;

  // when trailing, we need goals. when leading, defend lead
  float goalFactor = clamp(0.5 + (oppGoals - goals) * 0.25f, 0.0f, 1.0f);
  // time still to play matters - get more desperate towards the end
  float timeFactor = 0.5f + 0.5f * clamp(match->GetMatchTime_ms() / 6300000.0f, 0.0f, 1.0f);
  //printf("timefactor: %f\n", timeFactor);

  float offenseBias = clamp(0.5f + (goalFactor - 0.5f) * (timeFactor * 1.0f), 0.0f, 1.0f);


  float possessionFactor = match->GetMatchData()->GetPossessionFactor_60seconds();
  float recentPossessionBias;
  DO_VALIDATION;
  if (team->GetID() == 0) {
    recentPossessionBias = 0.5 - possessionFactor * 0.5f;
  } else {
    recentPossessionBias = 0.5 + possessionFactor * 0.5f;
  }

  offensivenessBias = offenseBias * 0.5f + recentPossessionBias * 0.5f;
  //if (team->GetID() == 0) printf("T1 offensivenessBias: %f\n", offensivenessBias);
  //if (team->GetID() == 1) printf("T2 offensivenessBias: %f\n", offensivenessBias);

  //autoBias = clamp(fabs(offenseBias - 0.5f) * 2.0f, 0.0f, 1.0f); // don't use too much autobias when things are calm (= offenseBias being around 0.5)

  const map_Properties *userMods = userTacticsModifiers.GetProperties();
  map_Properties::const_iterator iter = userMods->begin();
  while (iter != userMods->end()) {
    DO_VALIDATION;
    float multiplier = teamTacticsModMultipliers.GetReal(iter->first.c_str(), 0.0f);

    float userOffset = atof(iter->second.c_str());
    float offset = userOffset;

    // feed back to teamdata (todo: hasn't this system been effectively disabled? if so, delete it to avoid confusion)
    //teamTacticsWritable.liveProperties.Set(iter->first.c_str(), offset);

    offset = (offset - 0.5f) * 2.0f * multiplier;

    float baseValue = baseTeamTactics.GetReal(iter->first.c_str(), -1.0f);
    // printf("value: %s\n", iter->first.c_str());
    if (baseValue >= 0.0f) {
      DO_VALIDATION;  // not all user mods from teamdata are used in this class
                      // (for example, individual settings like dribble stuff),
                      // ignore them
      liveTeamTactics.Set(iter->first.c_str(), clamp(baseValue + offset, 0.0f, 1.0f));
    }
    iter++;
  }
  for (const auto &o : tacticOverrides) {  // rl_project: Python overrides
    DO_VALIDATION;
    liveTeamTactics.Set(o.first.c_str(), clamp(o.second, 0.0f, 1.0f));
  }
}

bool TeamAIController::SetTacticOverride(const std::string &name, float value) {
  DO_VALIDATION;
  if (name == "press_scale") {
    pressScale = clamp(value, 0.25f, 2.0f);
    return true;
  }
  if (baseTeamTactics.GetReal(name.c_str(), -1.0f) < 0.0f) return false;
  tacticOverrides[name] = value;
  UpdateTactics();
  return true;
}

void TeamAIController::ClearTacticOverrides() {
  DO_VALIDATION;
  tacticOverrides.clear();
  pressScale = 1.0f;
  UpdateTactics();
}

bool TeamAIController::SetMarkingOverride(int player, int opponent) {
  DO_VALIDATION;
  if (player < 0) {
    if (opponent >= 0) return false;
    markingOverrides.clear();
    return true;
  }
  std::vector<Player *> ours, theirs;
  ObservationOrder(team, ours);
  ObservationOrder(match->GetTeam(abs(team->GetID() - 1)), theirs);
  if (player >= (int)ours.size()) return false;
  if (opponent < 0) {
    markingOverrides.erase(player);
    return true;
  }
  if (opponent >= (int)theirs.size()) return false;
  markingOverrides[player] = opponent;
  ApplyMarkingOverrides();
  return true;
}

bool TeamAIController::SetPositionOffset(int player, float att_dx, float att_dy,
                                         float def_dx, float def_dy) {
  DO_VALIDATION;
  if (player < 0) {
    positionOffsets.clear();
    return true;
  }
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (att_dx == 0.0f && att_dy == 0.0f && def_dx == 0.0f && def_dy == 0.0f) {
    positionOffsets.erase(ours[player]);
  } else {
    positionOffsets[ours[player]] = {att_dx, att_dy, def_dx, def_dy};
  }
  return true;
}

bool TeamAIController::SetPress(int chasers, float line_m, float push_m) {
  DO_VALIDATION;
  if (chasers < 0 || chasers > 10) return false;
  pressChasers = chasers;
  pressLine = line_m;
  pressPush = push_m;
  return true;
}

bool TeamAIController::SetCounter(int player, float window_s) {
  DO_VALIDATION;
  if (player < 0) {
    counterWindow.clear();
    firstPassCarrier = nullptr;
    counterStarted = false;
    counterLastPoss = -1;
    return true;
  }
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (window_s <= 0.0f) {
    counterWindow.erase(ours[player]);
    return true;
  }
  bool first = counterWindow.empty();
  counterWindow[ours[player]] = window_s;
  if (first) {
    // First activation while we already have the ball in open play (e.g. a replay started at
    // the moment we won it): the window starts now. Re-applying the same lever later does not.
    bool us = team->HasPossession();
    bool them = match->GetTeam(abs(team->GetID() - 1))->HasPossession();
    counterLastPoss = us && !them ? 0 : (them && !us ? 1 : -1);
    if (counterLastPoss == 0 && match->IsInPlay() && !match->IsInSetPiece()) {
      counterStart_ms = match->GetActualTime_ms();
      counterStarted = true;
      StartFirstPassOutlet();
    }
  }
  return true;
}

namespace {

enum class OutletMode { Off, Movement, Preference, Preference2 };

OutletMode FirstPassOutletMode() {
  static const OutletMode mode = [] {
    const char *value = std::getenv("GRF_LOW_BLOCK_OUTLET");
    if (value && std::strcmp(value, "movement") == 0) return OutletMode::Movement;
    if (value && std::strcmp(value, "preference") == 0) return OutletMode::Preference;
    if (value && std::strcmp(value, "preference2") == 0) return OutletMode::Preference2;
    return OutletMode::Off;
  }();
  return mode;
}

}  // namespace

void TeamAIController::StartFirstPassOutlet() {
  firstPassCarrier = nullptr;
  firstPassRunner = nullptr;
  if (team->GetID() != 0 || FirstPassOutletMode() == OutletMode::Off) return;  // left team only
  const float forward = -team->GetDynamicSide();
  if (match->GetBall()->Predict(0).coords[0] * forward >= 0.0f) return;

  firstPassCarrier = team->GetDesignatedTeamPossessionPlayer();
  if (!firstPassCarrier) return;
  float best = 1000000.0f;
  // Use active-player order as a stable tie breaker.
  std::vector<Player *> players;
  team->GetActivePlayers(players);
  for (Player *candidate : players) {
    if (candidate == firstPassCarrier || counterWindow.find(candidate) == counterWindow.end()) continue;
    const float distance = (candidate->GetPosition() - firstPassCarrier->GetPosition()).GetLength();
    if (distance < best) {
      best = distance;
      firstPassRunner = candidate;
    }
  }
}

Player *TeamAIController::FirstPassOutlet(Player *carrier) const {
  const unsigned long now = match->GetActualTime_ms();
  if (!firstPassCarrier || carrier != firstPassCarrier ||
      now < counterStart_ms || now - counterStart_ms >= 2000UL ||
      !team->HasPossession() || !match->IsInPlay() || match->IsInSetPiece()) return nullptr;
  return firstPassRunner;
}

// rl_project (2026-12-08, outlet preference 2): the first version added +0.15 only to a target
// that had already passed passThreshold/passMinimum, so the outlet was never reached when those
// floors dropped him (5 of 564 replays changed). Preference2 is a hard rule in elizacontroller.cpp.
bool TeamAIController::OutletHardRule() const { return FirstPassOutletMode() == OutletMode::Preference2; }

bool TeamAIController::PreferFirstPassOutlet(Player *carrier, Player *mate) const {
  if (mate != FirstPassOutlet(carrier)) return false;
  if (FirstPassOutletMode() != OutletMode::Preference && FirstPassOutletMode() != OutletMode::Preference2) return false;
  const float forward = -team->GetDynamicSide();
  const Vector3 delta = mate->GetPosition() - carrier->GetPosition();
  return delta.coords[0] * forward > 0.0f && delta.GetLength() < 24.0f;
}

bool TeamAIController::CounterTarget(Player *player, Vector3 &target) {
  if (counterWindow.empty() || !counterStarted) return false;
  auto it = counterWindow.find(player);
  if (it == counterWindow.end()) return false;
  if (!match->IsInPlay() || match->IsInSetPiece()) return false;
  if (!team->HasPossession()) return false;
  Player *carrier = team->GetDesignatedTeamPossessionPlayer();
  if (player == FirstPassOutlet(carrier)) {
    const Vector3 from = carrier->GetPosition();
    const float forward = -team->GetDynamicSide();
    const float flank = player->GetPosition().coords[1] < from.coords[1] ? -1.0f : 1.0f;
    const float y = clamp(from.coords[1] + flank * 8.0f, -pitchHalfH + 2.0f, pitchHalfH - 2.0f);
    std::vector<Player *> opponents;
    match->GetTeam(1 - team->GetID())->GetActivePlayers(opponents);
    float lastDefender = -pitchHalfW;
    for (Player *opponent : opponents) {
      if (opponent->GetFormationEntry().role != e_PlayerRole_GK) {
        lastDefender = std::max(lastDefender, opponent->GetPosition().coords[0] * forward);
      }
    }
    const float onside = std::max(0.0f, std::max(lastDefender, match->GetBall()->Predict(0).coords[0] * forward));
    const float x = std::min(from.coords[0] * forward + 10.0f, onside - 1.0f);
    target = Vector3(x * forward, y, 0.0f);
    return true;
  }
  // rl_project (2026-12-08, counter v3): runs start only once we have held the ball 1 s (a
  // diagnosis of v2 found 6 of 21 trigger moments lost again within 1 s), then last window_s.
  const unsigned long hold_ms = 1000;
  if (match->GetActualTime_ms() < counterStart_ms + hold_ms) return false;
  if (match->GetActualTime_ms() > counterStart_ms + hold_ms + (unsigned long)(it->second * 1000.0f)) return false;
  if (player == team->GetDesignatedTeamPossessionPlayer()) return false;
  float fwd = -team->GetDynamicSide();  // our attacking direction along x
  float lastDef = -pitchHalfW;
  std::vector<Player *> opps;
  match->GetTeam(abs(team->GetID() - 1))->GetActivePlayers(opps);
  for (unsigned int i = 0; i < opps.size(); i++) {
    if (opps[i]->GetFormationEntry().role == e_PlayerRole_GK) continue;
    lastDef = std::max(lastDef, opps[i]->GetPosition().coords[0] * fwd);
  }
  // rl_project (2026-12-08, counter v2): stay onside. Until the ball is played forward, wait on
  // the shoulder of their last defender (or level with the ball if it is further forward); once
  // the ball is loose and travelling forward, sprint in behind. (v1 ran straight in behind:
  // 21 of 32 extra free kicks were offside against us, runs/situations/counter.)
  Ball *ball = match->GetBall();
  float ballX = ball->Predict(0).coords[0] * fwd;
  float ballVx = ball->GetMovement().coords[0] * fwd;
  bool forwardBall = match->GetBallRetainer() == 0 && ballVx > 5.0f;
  float onsideLine = std::max(lastDef, ballX);
  // v3: wait 2 m onside (0.7 m was caught offside by 0.2-1.5 m when drifting into a gap at a
  // sprint: 3 of 4 smoke free kicks, seeds 6006-6008).
  float tx = forwardBall ? lastDef + 4.0f : onsideLine - 2.0f;
  tx = clamp(tx, -pitchHalfW + 1.0f, pitchHalfW - 3.0f);
  // rl_project (2026-12-08, counter v3): run into the gap. v2 ran straight up the runner's own
  // channel, so a defender usually stood on the line from the ball (an open lane in 5% of carrier
  // time). Aim at the middle of the widest gap in their back line (outfield players within 12 m of
  // their last defender, touchlines as edges), preferring gaps near the runner's own y.
  std::vector<float> ys;
  for (unsigned int i = 0; i < opps.size(); i++) {
    if (opps[i]->GetFormationEntry().role == e_PlayerRole_GK) continue;
    if (opps[i]->GetPosition().coords[0] * fwd < lastDef - 12.0f) continue;
    ys.push_back(opps[i]->GetPosition().coords[1]);
  }
  const float edge = pitchHalfH - 5.0f;
  ys.push_back(-edge);
  ys.push_back(edge);
  std::sort(ys.begin(), ys.end());
  float py = player->GetPosition().coords[1];
  float ty = py, best = -1e9f;
  for (unsigned int i = 0; i + 1 < ys.size(); i++) {
    float lo = clamp(ys[i], -edge, edge), hi = clamp(ys[i + 1], -edge, edge);
    if (hi - lo < 0.5f) continue;
    float mid = 0.5f * (lo + hi);
    float score = (hi - lo) - 0.5f * fabs(mid - py);
    if (score > best) { best = score; ty = mid; }
  }
  target = Vector3(tx * fwd, ty, 0);
  return true;
}

bool TeamAIController::SetPressWindow(float window_s) {
  DO_VALIDATION;
  if (window_s < 0.0f) return false;
  pressWindow = window_s;
  pressLost_ms = 0;
  pressLastPoss = -1;
  return true;
}

bool TeamAIController::SetHighLine(float hold_m, float fallback, float length_m) {
  DO_VALIDATION;
  if (hold_m < 0.0f || hold_m > 100.0f || fallback < 0.0f || fallback > 1.0f || length_m < 0.0f) return false;
  highLineHold = hold_m;
  highLineFallback = fallback;
  highLineLength = length_m;
  return true;
}

bool TeamAIController::SetPressCover(float shift) {
  DO_VALIDATION;
  if (getenv("GRF_LOG_FORMATION")) {  // rl_project diagnostics: formation spot per player
    std::vector<Player *> ours;
    ObservationOrder(team, ours);
    for (unsigned int i = 0; i < ours.size(); i++)
      fprintf(stderr, "FORMATION team=%d slot=%u role=%d x=%.3f y=%.3f back=%d hold=%d\n", team->GetID(), i,
              (int)ours[i]->GetFormationEntry().role, ours[i]->GetFormationEntry().position.coords[0],
              ours[i]->GetFormationEntry().position.coords[1],
              (int)(ours[i]->GetFormationEntry().role != e_PlayerRole_GK && ours[i]->GetFormationEntry().position.coords[0] < -0.5f),
              (int)HoldingMid(ours[i]));
  }
  if (shift < 0.0f || shift > 1.0f) return false;
  pressCover = shift;
  return true;
}

e_PlayerRole TeamAIController::RealRole(const FormationEntry &entry) const {
  // rl_project (2026-12-08): role of the formation spot (x: own goal -1 .. +1; y as stored).
  if (!positionRoles || entry.role == e_PlayerRole_GK) return entry.role;
  float x = entry.position.coords[0], y = entry.position.coords[1];
  bool wide = std::fabs(y) > 0.6f;
  if (x < -0.5f) return wide ? (y > 0.0f ? e_PlayerRole_RB : e_PlayerRole_LB) : e_PlayerRole_CB;
  if (x < -0.05f) return e_PlayerRole_DM;
  if (x < 0.3f) return wide ? (y > 0.0f ? e_PlayerRole_RM : e_PlayerRole_LM) : e_PlayerRole_CM;
  if (x < 0.8f) return wide ? (y > 0.0f ? e_PlayerRole_RM : e_PlayerRole_LM) : e_PlayerRole_AM;
  return e_PlayerRole_CF;
}

bool TeamAIController::HoldingMid(Player *player) {
  // rl_project (2026-12-08, slot fix): the holding midfielder by formation spot (-0.5 .. -0.05);
  // the scenario labels no player DM.
  float x = player->GetFormationEntry().position.coords[0];
  return player->GetFormationEntry().role != e_PlayerRole_GK && x >= -0.5f && x < -0.05f;
}

bool TeamAIController::PressBackLine(Player *player) {
  if (pressCover <= 0.0f) return false;
  // rl_project (2026-12-08, slot fix): by where he plays, not his role label. The scenario's
  // role labels do not match the formation spots (spots come from the built-in 4-3-3 by list
  // order: the back four are slots 1-4, labelled RM, CF, LB, CB). Back line = formation spot
  // deeper than -0.5 (back four about -0.74 / -1.0; holding midfielder -0.12; midfield 0).
  return player->GetFormationEntry().role != e_PlayerRole_GK &&
         player->GetFormationEntry().position.coords[0] < -0.5f;
}

bool TeamAIController::SetStepOut(int player, float range_m) {
  DO_VALIDATION;
  if (player < 0) {
    stepOutRange.clear();
    return true;
  }
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (range_m <= 0.0f) {
    stepOutRange.erase(ours[player]);
  } else {
    stepOutRange[ours[player]] = range_m;
  }
  return true;
}

bool TeamAIController::SetOnBallStyle(int player, int style) {
  DO_VALIDATION;
  if (player < 0) {
    onBallStyle.clear();
    return true;
  }
  if (style < 0 || style > 8) return false;  // rl_project habits: 3 long-baller, 4 short-passer, 5 dribbler, 6 crosser, 7 quick counter, 8 through ball
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (style == 0) onBallStyle.erase(ours[player]); else onBallStyle[ours[player]] = style;
  return true;
}

unsigned long TeamAIController::HabitSinceRegain_ms() {
  if (!habitRegainSeen) return 1000000000UL;
  return match->GetActualTime_ms() - habitRegain_ms;
}

int TeamAIController::GetOnBallStyle(Player *player) {
  if (onBallStyle.empty()) return 0;
  auto it = onBallStyle.find(player);
  return it == onBallStyle.end() ? 0 : it->second;
}

bool TeamAIController::PressActive() {
  if (pressChasers <= 0) return false;
  if (!match->IsInPlay() || match->IsInSetPiece()) return false;
  if (!match->GetTeam(abs(team->GetID() - 1))->HasPossession()) return false;
  if (pressWindow > 0.0f &&  // rl_project: counter-press only just after losing it
      match->GetActualTime_ms() > pressLost_ms + (unsigned long)(pressWindow * 1000.0f)) return false;
  Player *carrier = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
  if (!carrier) return false;
  Vector3 ourGoal = Vector3(pitchHalfW * team->GetDynamicSide(), 0, 0);
  return (carrier->GetPosition() - ourGoal).GetLength() > pressLine;
}

int TeamAIController::PressRank(Player *player) {
  if (pressChasers <= 0 || !PressActive()) return -1;
  Player *carrier = match->GetTeam(abs(team->GetID() - 1))->GetDesignatedTeamPossessionPlayer();
  std::vector<Player *> closest;
  AI_GetClosestPlayers(team, carrier->GetPosition() + carrier->GetMovement() * 0.1f, false,
                       closest, pressChasers + 1 + (pressCover > 0.0f ? 5 : 0));
  int rank = 0;
  for (unsigned int i = 0; i < closest.size() && rank < pressChasers; i++) {
    if (closest[i]->GetFormationEntry().role == e_PlayerRole_GK) continue;
    if (PressBackLine(closest[i])) continue;  // rl_project: with cover, the back line never chases
    if (closest[i] == player) return rank;
    rank++;
  }
  return -1;
}

bool TeamAIController::SetJockey(int player, bool on) {
  DO_VALIDATION;
  if (player < 0) {
    jockeyOn.clear();
    return true;
  }
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (on) {
    jockeyOn[ours[player]] = true;
  } else {
    jockeyOn.erase(ours[player]);
  }
  return true;
}

bool TeamAIController::JockeyNow(Player *player, Player *carrier) {
  if (jockeyOn.empty() || !carrier || !Jockeys(player)) return false;
  if (!carrier->HasPossession()) return false;
  // in our half only (our goal is at x = side * pitchHalfW)
  if (carrier->GetPosition().coords[0] * team->GetDynamicSide() <= 0.0f) return false;
  float myDist = (carrier->GetPosition() - player->GetPosition()).GetLength();
  if (myDist > 12.0f) return false;
  std::vector<Player *> mates;
  team->GetActivePlayers(mates);
  for (Player *m : mates) {
    if (m == player || m->GetFormationEntry().role == e_PlayerRole_GK) continue;
    float d = (carrier->GetPosition() - m->GetPosition()).GetLength();
    if (d < myDist) return false;  // someone else is closer: he deals with it
    if (d < 3.0f) return false;    // support has arrived: engage as normal
  }
  return true;
}

bool TeamAIController::StepsOut(Player *player, Player *carrier) {
  if (stepOutRange.empty() || !carrier) return false;
  auto it = stepOutRange.find(player);
  if (it == stepOutRange.end()) return false;
  if (!match->GetTeam(abs(team->GetID() - 1))->HasPossession()) return false;
  // rl_project (2026-12-08): with the press cover on, nobody steps out while the press is on
  // (the back line holds behind the chasers); stepping out works as before otherwise.
  if (pressCover > 0.0f && PressActive()) return false;
  Vector3 d = carrier->GetPosition() - player->GetPosition();
  if (d.GetLength() > it->second) return false;
  if (d.coords[0] * -team->GetDynamicSide() <= -1.0f) return false;  // carrier behind him
  // rl_project (2026-12-09, double-team v2): the screen showed the dribbler beating the two men and
  // carrying through the middle they left (runs/addon_screen/diagnose.md). Now: only the closest
  // step-out player goes, and only with a team-mate (not stepping out, not the keeper) goal-side of
  // the carrier within 12 m of his line. RL_STEPOUT_COVER=0 restores the old rule.
  static int cover = getenv("RL_STEPOUT_COVER") ? atoi(getenv("RL_STEPOUT_COVER")) : 1;
  if (!cover) return true;
  float att = -team->GetDynamicSide(), myDist = d.GetLength();
  std::vector<Player *> mates;
  team->GetActivePlayers(mates);
  bool covered = false;
  for (Player *m : mates) {
    if (m == player || m->GetFormationEntry().role == e_PlayerRole_GK) continue;
    Vector3 dm = carrier->GetPosition() - m->GetPosition();
    auto o = stepOutRange.find(m);
    if (o != stepOutRange.end()) {  // another step-out player closer to the carrier goes instead
      if (dm.GetLength() < myDist && dm.GetLength() <= o->second) return false;
      continue;
    }
    if (dm.coords[0] * att > 0.5f && std::fabs(dm.coords[1]) < 12.0f) covered = true;
  }
  return covered;
}

bool TeamAIController::HasMarkingOverride(Player *player) {
  if (markingOverrides.empty()) return false;
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  for (const auto &kv : markingOverrides) {
    if (kv.first >= 0 && kv.first < (int)ours.size() && ours[kv.first] == player) return true;
  }
  return false;
}

bool TeamAIController::SetMindSet(int player, float value) {
  DO_VALIDATION;
  if (player < 0) {
    mindSetOverrides.clear();
    return true;
  }
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  if (value < 0.0f) {
    mindSetOverrides.erase(ours[player]);
  } else {
    mindSetOverrides[ours[player]] = clamp(value, 0.0f, 1.0f);
  }
  return true;
}

bool TeamAIController::GetMindSetOverride(Player *player, float &value) const {
  if (mindSetOverrides.empty()) return false;
  auto it = mindSetOverrides.find(player);
  if (it == mindSetOverrides.end()) return false;
  value = it->second;
  return true;
}

bool TeamAIController::SetRunnerOverride(int player) {
  DO_VALIDATION;
  std::vector<Player *> ours;
  ObservationOrder(team, ours);
  if (player >= (int)ours.size()) return false;
  runnerOverride = player < 0 ? -1 : player;
  return true;
}

void TeamAIController::ApplyMarkingOverrides() {
  DO_VALIDATION;
  if (markingOverrides.empty()) return;
  std::vector<Player *> ours, theirs;
  ObservationOrder(team, ours);
  ObservationOrder(match->GetTeam(abs(team->GetID() - 1)), theirs);
  for (const auto &o : markingOverrides) {
    DO_VALIDATION;
    if (o.first >= (int)ours.size() || o.second >= (int)theirs.size()) continue;
    Player *p = ours[o.first];
    Player *target = theirs[o.second];
    if (!p->IsActive() || !target->IsActive() || p->ExternalControllerActive()) continue;
    Player *previous = p->GetManMarking();
    if (previous == target) continue;
    // Whoever the AI had on this opponent takes the ordered player's old
    // target (a swap), unless he has an order of his own.
    for (int k = 0; k < (int)ours.size(); k++) {
      DO_VALIDATION;
      Player *q = ours[k];
      if (q != p && q->GetManMarking() == target && !markingOverrides.count(k) &&
          !q->ExternalControllerActive()) {
        q->SetManMarking(previous);
      }
    }
    p->SetManMarking(target);
  }
}

void TeamAIController::Reset() {
  DO_VALIDATION;
  taker = 0;

  setPieceType = e_GameMode_Normal;

  offsideTrapX = 0;

  endApplyAttackingRun_ms = 0;
  attackingRunPlayer = 0;
  endApplyTeamPressure_ms = 0;
  teamPressurePlayer = 0;
  endApplyKeeperRush_ms = 0;

  teamHasPossession = false;
  teamHasUniquePossession = false;
  oppTeamHasPossession = false;
  oppTeamHasUniquePossession = false;
  teamHasBestPossession = false;
  teamPossessionAmount = 1.0f;
  fadingTeamPossessionAmount = 1.0f;
  timeNeededToGetToBall = 100;
  oppTimeNeededToGetToBall = 100;
}

void TeamAIController::ProcessState(EnvState *state) {
  DO_VALIDATION;
  state->process(taker);
  state->process(setPieceType);
  baseTeamTactics.ProcessState(state);
  liveTeamTactics.ProcessState(state);
  state->process(offensivenessBias);
  state->process(teamHasPossession);
  state->process(teamHasUniquePossession);
  state->process(oppTeamHasPossession);
  state->process(oppTeamHasUniquePossession);
  state->process(teamHasBestPossession);
  state->process(teamPossessionAmount);
  state->process(fadingTeamPossessionAmount);
  state->process(timeNeededToGetToBall);
  state->process(oppTimeNeededToGetToBall);
  state->process(depth);
  state->process(width);
  state->process(offsideTrapX);
  state->process(endApplyAttackingRun_ms);
  state->process(attackingRunPlayer);
  state->process(endApplyTeamPressure_ms);
  state->process(teamPressurePlayer);
  state->process(endApplyKeeperRush_ms);
  state->process(forwardSupportPlayer);
  int size = tacticalOpponentInfo.size();
  state->process(size);
  tacticalOpponentInfo.resize(size);
  for (auto &a : tacticalOpponentInfo) {
    DO_VALIDATION;
    a.ProcessState(state);
  }
}
