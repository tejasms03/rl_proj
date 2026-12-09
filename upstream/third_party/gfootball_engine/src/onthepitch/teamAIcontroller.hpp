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

#ifndef _HPP_TEAM_AICONTROLLER
#define _HPP_TEAM_AICONTROLLER

#include "../gamedefines.hpp"

#include "../base/properties.hpp"

class Match;
class Team;

struct TacticalOpponentInfo {
  Player *player;
  float dangerFactor = 0.0f;
  void ProcessState(EnvState* state) { DO_VALIDATION;
    state->process(player);
    state->process(dangerFactor);
  }
};

class TeamAIController {

  public:
    TeamAIController(Team *team);
    virtual ~TeamAIController();

    void Process();

    Vector3 GetAdaptedFormationPosition(Player *player, bool useDynamicFormationPosition = true);
    void CalculateDynamicRoles();
    float CalculateMarkingQuality(Player *player, Player *opp);
    void CalculateManMarking();
    void ApplyOffsideTrap(Vector3 &position) const;
    float GetOffsideTrapX() const { return offsideTrapX; }
    void PrepareSetPiece(e_GameMode setPiece, Team* other_team,
                         int kickoffTakerTeamId, int takerTeamID);
    Player *GetPieceTaker() { DO_VALIDATION; return taker; }
    e_GameMode GetSetPieceType() { DO_VALIDATION; return setPieceType; }
    void ApplyAttackingRun(Player *manualPlayer = 0);
    void ApplyTeamPressure();
    void ApplyKeeperRush();
    void CalculateSituation();

    void UpdateTactics();

    // rl_project (2026-12-03): team tactics set from Python. An override
    // replaces the live value of one baseTeamTactics entry (0..1, after the
    // usual user/score adjustments); "press_scale" multiplies how far
    // players hunt the ball (1 = upstream). None set = upstream behaviour.
    bool SetTacticOverride(const std::string &name, float value);
    void ClearTacticOverrides();
    float GetPressScale() const { return pressScale; }

    // rl_project (2026-12-07): per-player marking orders set from Python.
    // player / opponent are observation-order indices (own team / other
    // team). Orders are applied after CalculateManMarking (and when set),
    // only to active players the game AI controls. opponent -1 removes the
    // player's order; player -1, opponent -1 removes all. None set =
    // upstream behaviour.
    bool SetMarkingOverride(int player, int opponent);
    void ApplyMarkingOverrides();

    // rl_project (2026-12-08): named attacking runner set from Python. When
    // the AI decides to trigger a run (same timing and same go/no-go rating,
    // rated for the named player), the named player makes it instead of the
    // AI's pick. Ignored while he is inactive, agent-driven or on the ball.
    // -1 = none = upstream behaviour.
    bool SetRunnerOverride(int player);

    // rl_project (2026-12-08): per-player formation offsets set from Python,
    // in metres in the team's frame: dx > 0 toward the opponent's goal, dy > 0
    // wider (toward the player's own touchline; players whose formation spot
    // is on the centre line get no dy). The attack offset applies with the
    // ball, the defend offset without it, mixed by the AI's own possession
    // estimate. Added to the player's adapted formation position (static and
    // dynamic). player -1 clears all. None set = upstream behaviour.
    // rl_project (2026-12-08): per-player mindset (0 defender .. 1 striker)
    // replacing the role's value in on-ball and off-ball decisions (not in
    // formation positioning: that is SetPositionOffset). value < 0 removes
    // it; player -1 clears all. None set = upstream behaviour.
    bool SetMindSet(int player, float value);
    // rl_project (2026-12-08): true if this player's marking was ordered from Python.
    bool HasMarkingOverride(Player *player);

    // rl_project (2026-12-08): pressing and stepping out, set from Python. Off = upstream.
    // Press: when they have the ball more than line_m from our goal, the closest outfield
    // player engages the carrier straight, the next (chasers - 1) close his goal-side angle,
    // everyone else (not the keeper) stands push_m higher. chasers 0 = off.
    bool SetPress(int chasers, float line_m, float push_m);
    bool SetPressCover(float shift);
    // rl_project (2026-12-08): high line. hold_m > 0: the back line may hold up to hold_m from
    // our goal (upstream 30-50 m), the drop-back behind the ball is scaled by fallback (1 =
    // upstream), and length_m > 0 caps the formation's back-to-front span. hold_m = 0: off.
    bool SetHighLine(float hold_m, float fallback, float length_m);
    // rl_project (2026-12-08): counter-press window. window_s > 0: the press acts only for
    // window_s seconds after they win the ball from us in open play, then the team drops into
    // its shape (gegenpressing). 0 = off (press whenever they have it, as before).
    bool SetPressWindow(float window_s);
    // rl_project (2026-12-08, roles by position): the scenario's role labels do not match the
    // formation spots (slot 2 plays centre-back with the CF label). on: every role-driven rule
    // (off-the-ball routine, default mindset, positioning role tweaks, opponent repel) uses the
    // role of the player's formation spot. off = upstream (label).
    bool SetPositionRoles(bool on) { positionRoles = on; return true; }
    e_PlayerRole RealRole(const FormationEntry &entry) const;
    // rl_project (2026-12-08): on: a Python mindset (set_mindset) also drives positioning (how far
    // he drops when we lose it, side focus), not only his on-ball and running choices. off = upstream.
    bool SetMindSetPositioning(bool on) { mindSetPositioning = on; return true; }
    // rl_project (2026-12-08): counter runs. For window_s after we win the ball in open play,
    // a listed player sprints to a spot beyond their last outfield defender, in his own lane.
    bool SetCounter(int player, float window_s);
    bool CounterTarget(Player *player, Vector3 &target);
    Player *FirstPassOutlet(Player *carrier) const;
    bool PreferFirstPassOutlet(Player *carrier, Player *mate) const;
    bool OutletHardRule() const;
    void SetPressSlide(bool on) { pressSlide = on; }  // rl_project
    bool PressSlide() { return pressSlide; }  // rl_project: back line holds and shifts while pressing
    // Step out: if their carrier is in front of this player and within range_m, he engages
    // him straight. range_m <= 0 removes it; player -1 clears all.
    bool SetStepOut(int player, float range_m);
    // rl_project (2026-12-09): jockey. A listed outfield player who is our closest to their
    // carrier (in our half, within 12 m, no team-mate within 3 m of the carrier) holds a spot
    // 2 m goal-side of the ball and slows as he closes, instead of diving in. A listed keeper
    // stops 2 m short of the ball when he comes out (not 0.5 m) and slows the same way.
    // on=false removes; player -1 clears all.
    bool SetJockey(int player, bool on);
    bool Jockeys(Player *player) const { return jockeyOn.count(player) > 0; }
    bool JockeyNow(Player *player, Player *carrier);
    // rl_project (2026-12-09): open goal. With it on, our AI carrier shoots first (before any
    // pass) when the goal is within 30 m and no opponent, keeper included, is between the ball
    // and the goal mouth. Upstream queues the pass first and only weighs a shot near the spot.
    void SetOpenGoalShot(bool on) { openGoalShot = on; }
    bool OpenGoalShot() const { return openGoalShot; }
    bool PressActive();
    // rl_project (2026-12-08): on-ball role. 1 stopper: in our half with an opponent within
    // 6 m he clears long first. 2 ball-player: never clears; prefers the short pass when its
    // odds are >= 60% of the best long one. 0 removes; player -1 clears all.
    bool SetOnBallStyle(int player, int style);
    int GetOnBallStyle(Player *player);
    // rl_project (2026-12-08): ms since this team last won the ball in open play (habit clock,
    // runs only while an on-ball style is set); large if never.
    unsigned long HabitSinceRegain_ms();
    int PressRank(Player *player);   // 0 engages, 1.. supports, -1 not a chaser
    bool StepsOut(Player *player, Player *carrier);
    bool GetMindSetOverride(Player *player, float &value) const;

    bool SetPositionOffset(int player, float att_dx, float att_dy,
                           float def_dx, float def_dy);

    unsigned long GetEndApplyAttackingRun_ms() { DO_VALIDATION; return endApplyAttackingRun_ms; }
    Player *GetAttackingRunPlayer() { DO_VALIDATION; return attackingRunPlayer; }

    unsigned long GetEndApplyTeamPressure_ms() { DO_VALIDATION; return endApplyTeamPressure_ms; }
    Player *GetTeamPressurePlayer() { DO_VALIDATION; return teamPressurePlayer; }

    Player *GetForwardSupportPlayer() { DO_VALIDATION; return forwardSupportPlayer; }

    unsigned long GetEndApplyKeeperRush_ms() { DO_VALIDATION; return endApplyKeeperRush_ms; }

    const std::vector<TacticalOpponentInfo> &GetTacticalOpponentInfo() { DO_VALIDATION; return tacticalOpponentInfo; }

    void Reset();
    void ProcessState(EnvState* state);

  protected:

    Match *match;
    Team *team;
    Player *taker;
    e_GameMode setPieceType;

    Properties baseTeamTactics;
    Properties teamTacticsModMultipliers;
    Properties liveTeamTactics;
    std::map<std::string, float> tacticOverrides;
    float pressScale = 1.0f;
    std::map<int, int> markingOverrides;  // rl_project: our slot -> their slot
    int runnerOverride = -1;  // rl_project: our slot, -1 = AI's choice
    struct PositionOffset { float att_dx, att_dy, def_dx, def_dy; };
    std::map<Player *, PositionOffset> positionOffsets;  // rl_project
    std::map<Player *, float> mindSetOverrides;  // rl_project
    int pressChasers = 0;      // rl_project
    float pressWindow = 0.0f;  // rl_project: counter-press window in s, 0 = always
    unsigned long pressLost_ms = 0;  // rl_project: when they last won the ball in open play
    int pressLastPoss = -1;    // rl_project: 0 us, 1 them, -1 unknown
    float pressLine = 50.0f;   // rl_project
    float pressPush = 10.0f;   // rl_project
    float pressCover = 0.0f;
    float highLineHold = 0.0f;      // rl_project: 0 = off
    float highLineFallback = 1.0f;  // rl_project
    float highLineLength = 0.0f;    // rl_project: 0 = no cap
    bool pressSlide = true;
    std::map<Player *, float> counterWindow;   // rl_project: counter runners, window in s
    Player *firstPassCarrier = nullptr;
    Player *firstPassRunner = nullptr;
    void StartFirstPassOutlet();
    unsigned long counterStart_ms = 0;          // rl_project: when we last won the ball
    bool counterStarted = false;
    int counterLastPoss = -1;                   // rl_project: 0 us, 1 them, -1 unknown    // rl_project: press chaser may commit to a slide   // rl_project: 0 = off; else lateral shift toward the carrier
    bool PressBackLine(Player *player);
    bool HoldingMid(Player *player);  // rl_project: by formation spot
    bool positionRoles = false;       // rl_project
    bool mindSetPositioning = false;  // rl_project
    std::map<Player *, float> stepOutRange;  // rl_project
    std::map<Player *, bool> jockeyOn;       // rl_project (2026-12-09)
    bool openGoalShot = false;               // rl_project (2026-12-09)
    std::map<Player *, int> onBallStyle;  // rl_project
    int habitLastPoss = -1;               // rl_project: habit regain clock, 0 us, 1 them
    bool habitRegainSeen = false;
    unsigned long habitRegain_ms = 0;

    float offensivenessBias = 0.0f;

    bool teamHasPossession = false;
    bool teamHasUniquePossession = false;
    bool oppTeamHasPossession = false;
    bool oppTeamHasUniquePossession = false;
    bool teamHasBestPossession = false;
    float teamPossessionAmount = 0.0f;
    float fadingTeamPossessionAmount = 0.0f;
    int timeNeededToGetToBall = 0;
    int oppTimeNeededToGetToBall = 0;

    float depth = 0.0f;
    float width = 0.0f;

    float offsideTrapX = 0.0f;

    unsigned long endApplyAttackingRun_ms = 0;
    Player *attackingRunPlayer;
    unsigned long endApplyTeamPressure_ms = 0;
    Player *teamPressurePlayer;
    unsigned long endApplyKeeperRush_ms = 0;

    Player *forwardSupportPlayer; // sort of like the attacking run player, but more for a forward offset for a player close to the action, to support the player in possession

    std::vector<TacticalOpponentInfo> tacticalOpponentInfo;

};

#endif
