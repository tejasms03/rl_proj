"""One place that defines each playstyle as engine setter calls (2026-12-08). Owned by Tejas's side;
the manager imports it and never edits it. Interface (pinned, see docs/handoff/manager-v1/brief.md §2):

    from manager.style_registry import STYLES, apply_style, clear_style
    apply_style(core, "gegen")   # core = OutfieldEnv(...)._env.unwrapped, after reset()
    clear_style(core)            # every setter back to the engine default (no style)

apply_style always clears first, so switching mid-match leaves nothing of the previous style behind
(checked by manager/style_switch_check.py). Setters are not part of get_state/set_state: after a
set_state, call apply_style again.
Each style reproduces the setters used by the frozen tests and screens:
  gegen       = manager/gegenpress_test.py / low_block_test._run (UP + high line + press + cover + no slide)
  lowblock    = manager/low_block_test.py (DEEP + marking 2->9 + counter runs + 15 m offsets on 8-10)
  lowblock_cp = manager/lb_counterpress_screen.py (lowblock + 4 s counter-press, push 0)
  gegen2      = gegen + second balls (slot 6 10 m deeper, 5 and 7 5 m deeper without the ball);
                runs/second_ball_screen: xG against -0.15 +- 0.04 (n=240), points never 🔴 (2026-12-09)
  gegen2_keep = gegen2 + every outfield player on-ball "short_passer" (keep the ball; for when ahead)
  gegen2_chase= gegen2 + on-ball "through_ball" on 1-10 + full-backs 10 m higher in attack (for when behind)
  gegen2_last = gegen2 + "last man": the other centre-back (slot 4) 10 m deeper without the ball, to stay goal-side
                for second balls after a block (Tejas's rebound goals, 2026-12-09). Play-test only, untested.
  gegen2_rest = gegen2_last + rest defence (Tejas, 2026-12-10): the last man (slot 4) also 20 m deeper while
                we have the ball. His logs: with Barca on the ball the deepest outfielder stood 61-63 m from our goal,
                so a ball won by Madrid left 40+ m of space behind; his goals were long carries into it. Play-test only.
  gegen2_wing = gegen2 + wing play: wingers (8, 10) and full-backs (1, 4) on-ball "crosser" (wide in the final
                third -> high ball to the box) + full-backs 10 m higher in attack (overlap). Defence = gegen2.
                Screen: docs/gegen2_wing/PREREGISTERED.md (2026-12-09).
  wing        = wing play as a style of its own (no press, the engine's own mid block): team width in
                attack 1.0 (engine default 0.9) + wingers and full-backs on-ball "crosser" + full-backs 10 m higher in attack.
                Screen: docs/gegen2_wing/PREREGISTERED.md addendum (2026-12-09).
  wing_cover  = wing + rest defence, as City/Barca do it (Rodri covering Cancelo): while we have the ball the
                holding mid (6) drops 12 m into the back line and the centre-backs (2, 3) split 8 m wider into the
                full-back channels, so a back three stays behind the overlapping full-backs (Tejas, 2026-12-09)
  wing_cp     = wing + counter-press as in lowblock_cp: for 4 s after losing the ball the 3 nearest press,
                then the team drops into wing's shape (Tejas, 2026-12-09: "wing play with press as soon as we lose")
  bait        = "Bait and Break" (Tejas, 2026-12-10): mid block, compact; win it in midfield, break before they recover.
                Out of possession: own-half factor 0.6 (between UP 0.30 and DEEP 0.95), back line held at most 35 m from
                goal (45 m since addendum 1), team at most 25 m long; striker 5 m deeper (addendum 1); wingers (8, 10) 10 m higher as counter outlets, their flanks covered by
                mids 5 and 7 sliding 5 m wider; holding mid (6) 10 m deeper as a screen; centre-back 3 10 m deeper as
                last man (goal-side for rebounds and balls in behind). Lose it: the 3 nearest press for 4 s
                (as lowblock_cp). Win it: 8, 10 and 7 counter runs (4 s), 5/6/7 on-ball quick_counter, centre-backs
                ball_player. In possession: full-backs 10 m deeper (rest defence: back four + 6 stay behind the ball).
                Every number is a proposal. Shape check: docs/v3/BAIT_SHAPE.md.
  lb_trap     = lowblock + the front three press only in their third (set_press(3, 75, 0)); screen
                runs/v2prep_screen part C decides whether it replaces lowblock_cp in manager v2
"""
from __future__ import annotations

UP = {"position_defense_ownhalf_factor": 0.30, "position_offense_ownhalf_factor": 0.35}
DEEP = {"position_defense_ownhalf_factor": 0.95, "position_defense_depth_factor": 0.45}
STYLES = ("default", "gegen", "lowblock", "lowblock_cp", "gegen2", "lb_trap", "gegen2_keep", "gegen2_chase", "gegen2_last", "gegen2_rest", "gegen2_wing", "wing", "wing_cover", "wing_cp", "bait", "r1_compact", "r1_press_high")


def clear_style(core, side: str = "left") -> None:
    core.set_team_tactics(side, {})
    core.set_high_line(side, 0.0)
    core.set_press(side, 0)
    core.set_press_cover(side, 0.0)
    core.set_press_slide(side, True)
    core.set_press_window(side, 0.0)
    core.clear_marking(side)
    core.set_counter(side, -1, 0.0)
    core.set_step_out(side, -1, 0.0)
    core.set_runner(side, -1)
    for s in range(1, 11):
        core.set_position_offset(side, s, (0.0, 0.0), (0.0, 0.0))
        core.set_on_ball_style(side, s, "none")   # 2026-12-09: styles may now set our on-ball styles
    core.set_mindset(side, -1, 0.0)


def _lowblock(core, side):
    core.set_team_tactics(side, DEEP)
    core.set_marking(side, 2, 9)
    for s in (8, 9, 10):
        core.set_counter(side, s, 4.0)
        core.set_position_offset(side, s, defend=(15.0, 0.0))


def apply_style(core, name: str, side: str = "left", clear: bool = True) -> None:
    if name not in STYLES:
        raise ValueError(f"unknown style {name!r}; known: {STYLES}")
    if clear:
        clear_style(core, side)
    if name == "gegen":
        core.set_team_tactics(side, UP)
        core.set_high_line(side, 65.0, 0.25, 22.0)
        core.set_press(side, 3, 50.0, 10.0)
        core.set_press_cover(side, 0.3)
        core.set_press_slide(side, False)
    elif name == "gegen2":
        apply_style(core, "gegen", side)
        core.set_position_offset(side, 6, defend=(-10.0, 0.0))
        for s in (5, 7):
            core.set_position_offset(side, s, defend=(-5.0, 0.0))
    elif name == "gegen2_last":
        apply_style(core, "gegen2", side)
        core.set_position_offset(side, 4, defend=(-10.0, 0.0))
    elif name == "gegen2_rest":     # gegen2_last + the last man also stays back while we have the ball
        apply_style(core, "gegen2_last", side)
        core.set_position_offset(side, 4, attack=(-20.0, 0.0), defend=(-10.0, 0.0))
    elif name == "r1_compact":      # round 1's best shape (manager/style_counter.py): team dials only
        core.set_team_tactics(side, {"position_defense_ownhalf_factor": 0.85, "position_offense_ownhalf_factor": 0.85})
    elif name == "r1_press_high":   # round 1's pressing option: team dial only
        core.set_team_tactics(side, {"press_scale": 1.6})
    elif name == "bait":
        from manager.slots import WINGERS, MIDS, HOLDING_MID, CB_B, CENTRE_BACKS, FULLBACKS
        core.set_team_tactics(side, {"position_defense_ownhalf_factor": 0.6})
        core.set_high_line(side, 45.0, 1.0, 25.0)
        core.set_position_offset(side, 9, defend=(-5.0, 0.0))   # striker 5 m in: keeps the team short
        core.set_press(side, 3, 50.0, 0.0)
        core.set_press_window(side, 4.0)
        core.set_press_cover(side, 0.3)
        core.set_press_slide(side, False)
        for s_ in WINGERS:
            core.set_position_offset(side, s_, defend=(10.0, 0.0))
        for s_ in MIDS:
            core.set_position_offset(side, s_, defend=(0.0, 5.0))
        core.set_position_offset(side, HOLDING_MID, defend=(-10.0, 0.0))
        core.set_position_offset(side, CB_B, defend=(-10.0, 0.0))
        for s_ in FULLBACKS:
            core.set_position_offset(side, s_, attack=(-10.0, 0.0))
        for s_ in WINGERS + (7,):
            core.set_counter(side, s_, 4.0)
        for s_ in MIDS + (HOLDING_MID,):
            core.set_on_ball_style(side, s_, "quick_counter")
        for s_ in CENTRE_BACKS:
            core.set_on_ball_style(side, s_, "ball_player")
    elif name == "wing_cp":
        apply_style(core, "wing", side)
        core.set_press(side, 3, 50.0, 0.0)
        core.set_press_window(side, 4.0)
    elif name == "wing_cover":
        from manager.slots import HOLDING_MID, CENTRE_BACKS
        apply_style(core, "wing", side)
        core.set_position_offset(side, HOLDING_MID, attack=(-12.0, 0.0), defend=(0.0, 0.0))
        for s in CENTRE_BACKS:
            core.set_position_offset(side, s, attack=(0.0, 8.0), defend=(0.0, 0.0))
    elif name in ("gegen2_wing", "wing"):
        from manager.slots import WINGERS, FULLBACKS
        if name == "gegen2_wing":
            apply_style(core, "gegen2", side)
        else:
            core.set_team_tactics(side, {"position_offense_width_factor": 1.0})
        for s in WINGERS + FULLBACKS:
            core.set_on_ball_style(side, s, "crosser")
        for s in FULLBACKS:
            core.set_position_offset(side, s, attack=(10.0, 0.0), defend=(0.0, 0.0))
    elif name in ("gegen2_keep", "gegen2_chase"):
        apply_style(core, "gegen2", side)
        for s in range(1, 11):
            core.set_on_ball_style(side, s, "short_passer" if name == "gegen2_keep" else "through_ball")
        if name == "gegen2_chase":
            for s in (1, 4):
                core.set_position_offset(side, s, attack=(10.0, 0.0), defend=(0.0, 0.0))
    elif name == "lb_trap":
        _lowblock(core, side)
        core.set_press(side, 3, 75.0, 0.0)
        core.set_press_window(side, 0.0)
        core.set_press_cover(side, 0.3)
        core.set_press_slide(side, False)
    elif name == "lowblock":
        _lowblock(core, side)
    elif name == "lowblock_cp":
        _lowblock(core, side)
        core.set_press(side, 3, 50.0, 0.0)
        core.set_press_window(side, 4.0)
        core.set_press_cover(side, 0.3)
        core.set_press_slide(side, False)
