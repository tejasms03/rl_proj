import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

out = sys.argv[1]
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10, leading=14,
                      spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=9, leading=12, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22,
                    alignment=0, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=13, leading=16,
                    spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#1F3A5F"))
h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10.5,
                    leading=13, spaceBefore=6, spaceAfter=3)
code = ParagraphStyle("c", fontName="Courier", fontSize=8.3, leading=10.5,
                      backColor=colors.HexColor("#F3F4F6"), borderPadding=5, leftIndent=4,
                      spaceBefore=3, spaceAfter=8)
bullet = ParagraphStyle("bl", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)


def P(t, s=body):
    return Paragraph(t, s)


def B(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def C(t):
    return Preformatted(t.strip("\n"), code)


def T(rows, widths):
    t = Table([[Paragraph(c, small) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5E9F0")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


s = []
s.append(P("Engine patches: what they do and how they might help", h1))
s.append(P("Three changes I made to the game engine while working on the manager, written up in "
           "case any of them saves you time. Nothing here is a task: use whatever fits what "
           "you're doing and ignore the rest. Branch <font face='Courier'>ppo</font>, "
           "December 2026. Every number below comes from a real run.", small))

s.append(P("The short version", h2))
s.append(T([
    ["Patch", "What it gives you", "Might help"],
    ["1. Team tactics", "Change how the game's AI team plays (deep, wide, narrow, pressing) "
     "from Python, before or during a match", "Varied, strong opponents for drills, keeper "
     "training, scouting tests, evaluation"],
    ["2. Command labels", "What the AI chose for every player at every step (run this way, pass, "
     "shoot, slide)", "Copying the AI (imitation), checking what the AI does in a situation"],
    ["3. Shadow AI", "What the AI <i>would</i> choose for a player <i>your network</i> is "
     "controlling, without changing the game", "Fixing a copy that drifts (DAgger); an "
     "'agrees with the AI' score for any trained policy"],
], [32 * mm, 72 * mm, 66 * mm]))
s.append(Spacer(1, 4))
s.append(P("All three are <b>off unless you switch them on</b>. With nothing set, the engine "
           "plays exactly as before: positions were identical to the pre-patch engine in all 4 "
           "reference cases (<font face='Courier'>grf_tools/engine_ref.py</font>)."))

s.append(P("Getting them (about 5 minutes)", h2))
s.append(C("""
git fetch origin
git merge origin/ppo          # into your branch
./build.sh                    # rebuilds the engine into the grf env (35 s on my Mac)
PYTHONPATH=upstream:. python -c "import gfootball_engine as e; \\
  print([n for n in dir(e.GameEnv) if 'shadow' in n or 'last' in n or 'tactic' in n])"
"""))
s.append(P("You should see <font face='Courier'>get_last_commands, get_shadow_commands, "
           "set_shadow_mode, set_team_tactic</font>. If the list is empty, the engine wasn't "
           "rebuilt: the Python files come from <font face='Courier'>upstream/</font> but the "
           "C++ engine comes from the installed package, so the two can be out of step without "
           "any error. Rolando: <font face='Courier'>mappo-of</font> has two small merge "
           "conflicts with <font face='Courier'>ppo</font>. The fix is written out in "
           "<font face='Courier'>docs/handoff/imitation/brief.md</font> section 2.0, and your "
           "tests pass after it."))

s.append(P("Before anything: difficulty also changes player stats", h2))
s.append(P("Not a patch, but it affects everyone's evaluations. The engine's 'AI difficulty' "
           "doesn't only set how smart the AI is. It scales <b>every player's stats on that "
           "team</b> by 0.3 + 0.7 x difficulty, including players our networks control. The "
           "defaults are left 1.0 and right 0.6, so leaving them unset quietly gives the left "
           "team better players."))
s += B(["Our rule-based team vs the hard AI: -1.74 goals per match with our side at 0.6, and "
        "-1.18 +/- 0.09 at equal 0.95 (192 matches). About half a goal was player quality, not "
        "play.",
        "For fair comparisons set both: <font face='Courier'>config={'left_team_difficulty': "
        "0.95, 'right_team_difficulty': 0.95}</font>. The AI vs itself at equal stats then "
        "comes out at +0.00 +/- 0.22 (32 matches), so there's no left-side bias in the "
        "wrapper."])

s.append(P("Patch 1: team tactics for the game's AI", h2))
s.append(P("<b>What it does.</b> The game's AI team has tactic settings (how high the line is, "
           "how wide, how far players hunt the ball) that were hard-coded per team. You can now "
           "set them from Python, per side, at the start or mid-match. It only affects players "
           "the AI controls."))
s.append(P("How to use it", h3))
s.append(C("""
from outfield.env import OutfieldEnv
env = OutfieldEnv("11_vs_11_stochastic", seed=1, sampler=None, config={
    "left_team_difficulty": 0.95, "right_team_difficulty": 0.95,
    "right_team_tactics": {"position_defense_width_factor": 1.0,    # wide
                           "position_offense_width_factor": 1.0}})
# mid-match, either side; {} clears back to the default
env._env.unwrapped.set_team_tactics("right", {"press_scale": 1.6})
"""))
s.append(P("Names (all 0 to 1, except <font face='Courier'>press_scale</font> 0.25 to 2): "
           "<font face='Courier' size='8'>position_{offense,defense}_{depth_factor, width_factor, "
           "ownhalf_factor, midfieldfocus, midfieldfocus_strength, sidefocus_strength, "
           "microfocus_strength}, press_scale</font>. The full list is "
           "<font face='Courier'>FootballEnvCore.TEAM_TACTICS</font>.", small))
s.append(P("What it measurably changes", h3))
s.append(T([
    ["Setting", "Measured effect (AI vs untouched AI, both 0.95)"],
    ["narrow (width 0.45/0.5) vs wide (1.0)", "defending width 23 m vs 45 m (8 matches each)"],
    ["press_scale 0.6 vs 1.6", "distance to the opposing ball carrier differs by 0.76 +/- 0.18 m"],
    ["deep block: defense ownhalf 0.95 + depth 0.45", "line 36 m from own goal (default 44), "
     "team 13.6 m long (default 30), no loss of strength (6 matches)"],
], [62 * mm, 108 * mm]))
s.append(Spacer(1, 4))
s.append(P("<b>Trap:</b> <font face='Courier'>ownhalf_factor</font> works opposite to its name. "
           "0.15 pushes the team <i>up</i> and stretches it (it lost by 2.4 goals per match); "
           "high values make it compact. Use the deep-block numbers above."))
s.append(P("Where it might help", h3))
s += B(["<b>Drills (Rodrigo):</b> opponents that defend differently (deep block, high press, "
        "narrow), so finishing and passing rewards aren't tuned against one way of defending.",
        "<b>Keeper (Bernard):</b> wide vs narrow attacking settings should change how many "
        "crosses vs central shots the keeper faces. That's untested; I haven't measured it.",
        "<b>Scouting (Aniketh):</b> opponents with a known, real style that also play "
        "<i>well</i>, for a readability test against a strong team instead of our scripted "
        "one.",
        "<b>Evaluation (anyone):</b> test a trained team against several strong styles "
        "instead of one."])

s.append(P("Patch 2: command labels (what the AI chose)", h2))
s.append(P("<b>What it does.</b> For every player at every step, the engine reports the last "
           "command its controller chose: the action type, direction, speed, and a counter that "
           "goes up when a new choice is made (about every 2.4 steps per player)."))
s.append(C("""
cmd = env._env.unwrapped.get_last_commands("left")     # float32 [11, 7], observation order
# columns: function_type, use_movement, dir_x, dir_y, velocity, n_choices, external
# function_type indexes FootballEnvCore.FUNCTION_TYPES:
#   none, movement, ball_control, trap, short_pass, long_pass, high_pass,
#   header, shot, deflect, catch, interfere, trip, sliding, special
# external = 1 when an agent controlled the player, 0 when the AI chose
"""))
s.append(P("Checked on a full AI-vs-AI match: every one of 57 kick commands by the player on "
           "the ball was followed by the ball leaving him within 1.5 s. Speeds cluster at 0, "
           "3.5, 5 and 8 (idle, dribble, walk, sprint).", small))
s.append(P("<b>Trap (frames):</b> for the left team the engine's direction is (x, y) with y "
           "<i>up</i>. Raw observations have y down: raw = (dir_x, -dir_y). The right team is "
           "mirrored. Our move head is y-up, so left-team labels go in as they are.", small))
s.append(P("Where it might help", h3))
s += B(["<b>Outfield (Rolando):</b> copy the AI into the MAPPO actor first, then fine-tune with "
        "MAPPO. Our scripted team loses the ball in its own half 12-20 times a match; the AI "
        "does it 3-8 times. The full plan, traps and suggested pass marks are in "
        "<font face='Courier'>docs/handoff/imitation/</font>. It's a proposal, open for "
        "discussion.",
        "<b>Keeper (Bernard):</b> slot 0 (the AI keeper) is in the output too, so the AI keeper "
        "could be copied as a warm start. The earlier keeper copy (attempt F) copied one narrow "
        "rule, and it hurt shot saves because the rule fired on shots too. Copying the whole AI "
        "keeper is a different thing, but the same check applies: test on shots and crosses.",
        "<b>Rewards (Rodrigo):</b> a reference for what sensible play looks like in a situation "
        "(how often the AI passes vs carries in the final third), to sanity-check what a reward "
        "is pushing toward."])

s.append(P("Patch 3: shadow AI (what the AI would do for your player)", h2))
s.append(P("<b>What it does.</b> Patch 2 only reports what the AI did for players the AI was "
           "playing. Patch 3 answers a different question: for a player <i>your network</i> is "
           "playing, what would the AI have chosen right now? At each of that player's choice "
           "moments, the engine makes a throwaway copy of the AI, asks it, records its top "
           "choice, and discards the copy. The AI's random numbers and the one value it writes "
           "on the player are saved before and restored after, so the game doesn't change."))
s.append(C("""
env = OutfieldEnv(..., config={..., "shadow_commands": 1})  # 0 off (default)
                                                           # 1 players your network controls
                                                           # 2 every player (self-test only)
ans = env._env.unwrapped.get_shadow_commands("left")      # float32 [11, 9]
# columns: function_type, use_movement, dir_x, dir_y, velocity, n_choices,
#          external, checks, agree   (first six exactly as in patch 2)
"""))
s.append(T([
    ["Check (2 seeds, 500 steps; grf_tools/shadow_check.py)", "Result"],
    ["Shadow on: any position changed? (AI players, and random agent players)", "none"],
    ["Copy's whole answer list = the real AI's list", "18,706 of 18,706"],
    ["Its top choice = what the AI then executed", "86-88% (kicks 95-100%, direction cos "
     "median 1.00)"],
], [118 * mm, 52 * mm]))
s.append(Spacer(1, 4))
s.append(P("Most differences are 'wanted to tackle or control the ball, ran instead (no "
           "animation fitted)', in the same direction. They're harmless for our action heads.",
           small))
s.append(P("Where it might help", h3))
s += B(["<b>Fixing drift in a copied team (DAgger):</b> a network trained only on the AI's own "
        "games never sees the situations its own mistakes lead to. Let it play with shadow on, "
        "label its states with the AI's answers, add them to the training data, retrain, and "
        "repeat 2-3 rounds. Only needed if a copy predicts the AI well but plays badly.",
        "<b>A behaviour score for any trained policy (anyone):</b> the share of your network's "
        "choices that match what the AI would have done. It tells you whether a reward is "
        "pushing play somewhere odd, without watching replays. It's a description, not a "
        "target: beating the AI may mean disagreeing with it.",
        "<b>Keeper (Bernard):</b> with <font face='Courier'>keeper=\"agent\"</font> and "
        "<font face='Courier'>shadow_commands: 1</font>, slot 0 also gets the AI keeper's "
        "answer, so you can see how your keeper's choices differ from the AI keeper's."])

s.append(P("Traps in one place", h2))
s += B(["Set both difficulties (0.95) every time; the defaults favour the left team.",
        "Rebuild after merging (<font face='Courier'>./build.sh</font>). An old engine fails "
        "quietly on some paths.",
        "Directions: left team y-up; raw observations y-down; right team mirrored.",
        "A label is the <i>last</i> choice and stays until the next one. Use the "
        "<font face='Courier'>n_choices</font> counter to find new choices; don't count the "
        "same pass twice.",
        "Pair the observation <i>before</i> a choice with that choice. One step late leaks the "
        "answer (the player is already moving that way).",
        "Linux and macOS games aren't bit-identical. Compare averages with error bars, not "
        "single matches.",
        "<font face='Courier'>ownhalf_factor</font> works backwards (see patch 1)."])

s.append(P("Where things are", h2))
s.append(T([
    ["What", "Where (branch ppo)"],
    ["Engine code", "upstream/third_party/gfootball_engine: ai.cpp, src/onthepitch/match.cpp/.hpp, "
     "teamAIcontroller.cpp, player/humanoid/humanoid.cpp, humanoidbase.hpp, player.hpp, "
     "player/controller/elizacontroller.cpp"],
    ["Python side", "upstream/gfootball/env/football_env_core.py, football_env.py"],
    ["Checks you can run", "grf_tools/engine_ref.py (unchanged play), grf_tools/command_check.py "
     "(labels), grf_tools/shadow_check.py (shadow AI), tests/test_shadow_commands.py"],
    ["Every decision and number", "docs/DECISIONS.md"],
    ["Imitation proposal for the MAPPO actor", "docs/handoff/imitation/ (brief, one-page "
     "summary, step plan)"],
], [48 * mm, 122 * mm]))
s.append(Spacer(1, 6))
s.append(P("If something here would help you and doesn't work on your machine, tell me. Happy "
           "to walk through any of it.", body))

SimpleDocTemplate(out, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm,
                  bottomMargin=16 * mm, title="Engine patches", author="M1").build(s)
print("ok", out)
