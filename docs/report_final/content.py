# Report content, one source for report.tex (IEEE, for Overleaf) and the PDF preview.
# Block kinds: ("h", title) section, ("h2", title) subsection, ("p", text), ("todo", text) = a part a
# teammate fills (yellow in the preview, \todo{} in LaTeX), ("table", caption, header, rows, widths),
# ("fig", path, caption). Every number names its source in docs/handoff/report-final/OUTLINE.md.

TITLE = "Touchline: A Coach AI for 11-a-Side Football"
AUTHORS = "Project 7: Tejas Sriganesh, Aniketh [surname], Rolando [surname], Rodrigo [surname], Bernard [surname], [other members]"
REPO = "https://github.com/tejasms03/rl_proj"

ABSTRACT = (
    "We set out to build a coach AI for football: a manager that watches an 11-a-side match and changes "
    "its team's tactics while the match is played. We patched Google Research Football (GRF) so that the "
    "game's own team AI can be steered from Python, player by player, through small switches we call "
    "levers. Combinations of levers make whole-team styles such as gegenpress and low block. A manager "
    "trained with PPO picks the style during the match. Every change was tested on paired matches with "
    "pass marks written before the run. Our pressing style gegen2 beats GRF's own hard AI (111 wins, "
    "75 draws, 14 losses in 200 matches; +0.78 ± 0.11 points per match over the unchanged AI). Both "
    "managers we trained learned to play one style all match: with the styles we have, one style is best "
    "against every opponent we built, so switching gains nothing. Code: " + REPO + "."
)

BODY = [
    ("h", "Introduction"),
    ("p", "Football coaches change their team's plan during a match: they push the team higher when "
          "chasing a goal, drop deeper to protect a lead, or change how they press when the opponent "
          "finds a weakness. We wanted to know whether an AI coach can learn to do the same. Our research "
          "question was: does a manager that changes its team's instructions mid-match beat the best fixed "
          "tactic?"),
    ("p", "We work in Google Research Football (GRF) [1], an open football game made for AI research, "
          "with 11 players a side. We changed the game in three ways. First, we made it more realistic "
          "(player and ball physics, offside, an El Clásico presentation). Second, we made the game's own "
          "team AI controllable from Python through levers: one function per behaviour, such as how high "
          "the back line stands, how many players press the ball, or how far one player stands from his "
          "usual spot. Third, we built team styles from these levers and a manager that picks the style "
          "during a match."),
    ("p", "The original plan (November) was different: reinforcement-learning players that each carry out "
          "duties the manager gives them. We tested that plan step by step and changed course when the "
          "results said so (Section IV-F). The live demo shows the final system: one person plays Real "
          "Madrid with a controller against our Barcelona, coached by the manager's chosen style."),
    ("p", "Our contributions are: (1) a patched GRF engine whose team AI can be steered per player, with "
          "every lever checked to change nothing when it is off; (2) team styles built from levers and "
          "tested against GRF's own AI with pass marks written before each run; (3) a manager trained with "
          "PPO, and the finding that with these styles a manager has nothing to gain by switching."),

    ("h", "AI and Society"),
    ("todo", "DRAFT, to be rewritten from the class readings (owner: [name]). Keep the three examples from "
             "our own project; they are verified."),
    ("p", "Positive uses. A coach AI could give small clubs and amateur coaches tactical analysis that "
          "today only rich clubs can afford. A training partner that adapts to a player can help people "
          "learn tactics. Game AI that behaves like real teams makes football games better to learn from."),
    ("p", "Negative uses and risks. Systems like ours rely on tracking data about players, which raises "
          "questions of consent and ownership. Models used for scouting or contracts can copy the biases "
          "of their data. Match prediction can feed betting and match-fixing. Coaches and analysts may "
          "trust a model's advice more than it deserves, and some analyst jobs may be replaced."),
    ("p", "Issues we met ourselves. (1) Results that look good by luck: an 8-match result of +0.75 goals "
          "was luck, and a 10-match screen in favour of one of our styles (+1.40 ± 0.59 goals) disappeared "
          "at 40 matches. (2) A proxy metric can mislead: in our game expected goals (xG) is close to a "
          "shot count and missed why the low block wins (it lets in 28% of the shots it faces, against "
          "34-41% for most other tactics). (3) A model of a person is partial: our bot copies one player's "
          "habits on 12 of 13 measures but scores far less than he does (0.23 against 0.80 goals per "
          "match)."),
    ("p", "Remedies. Write pass marks before running tests and report failed tests; keep a person in the "
          "loop for decisions; collect only the tracking data a task needs, with consent; publish code so "
          "others can check claims (our repository is public)."),

    ("h", "Related Work"),
    ("todo", "Citations below must be checked (authors, year, venue) before submission. Each teammate "
             "adds one or two references for their part."),
    ("p", "GRF [1] provides the game and the team AI we steer. Most GRF work trains the players "
          "themselves, often with multi-agent PPO [3]; we instead keep the game's AI as the players and "
          "learn at the coach level. Our manager is trained with Proximal Policy Optimization (PPO) [2]. "
          "Choosing among whole-team styles is close to hierarchical reinforcement learning with options "
          "[5], where a high-level policy picks a sub-behaviour that runs for a while. We tried to copy "
          "the game's AI into a neural network with imitation learning in the style of DAgger [4]; this "
          "turned out to be a dead end at our inputs. Expected goals (xG) models from football analytics "
          "[6] gave us a shot-quality measure, which we fitted in our own game."),
    ("p", "Links to the course: agents and environments (the manager as an agent over a match), "
          "rule-based behaviour against learning (the game AI against PPO), reward design and its pitfalls "
          "(points against xG), and evaluating AI systems with sound statistics."),

    ("h", "Methodology"),
    ("h2", "The game and the match setup"),
    ("p", "All runs use our patched GRF engine with full 11 v 11 matches (3000 engine steps; 10 steps are "
          "one second of play). GRF's 'difficulty' setting scales every player's skill on that side by "
          "0.3 + 0.7 × difficulty, and its defaults are unequal (left 1.0, right 0.6), so we always set "
          "both sides explicitly; 0.95 is GRF's 'hard' level. The keeper is the engine's built-in keeper."),
    ("h2", "Levers"),
    ("p", "A lever is one function that changes one behaviour of the game's team AI, for the whole team "
          "or for one player: the formation dials, back-line height, pressing (how many players chase and "
          "from where), a player's position offset (metres forward and wider, with and without the ball), "
          "marking, counter-runs, on-ball habits, jockeying instead of diving in, and offside-aware passing. "
          "Every lever is off by default. Before a lever is used we check that, when off, a match is "
          "identical step for step to the unpatched engine (an 'inert' check over 2 × 1500 steps)."),
    ("h2", "Team styles"),
    ("p", "A style is a fixed set of levers. Gegenpress pushes the team up, holds a high line, and sends "
          "the three nearest players to press. Gegen2 adds a holding midfielder 10 m deeper and two "
          "midfielders 5 m deeper without the ball, to win second balls. The demo style, gegenpress V2, "
          "is gegen2 with the second centre-back 10 m deeper without the ball, as a last man. Low block "
          "sits deep, marks the striker and counters with the front three; low block CP adds a 4-second "
          "counter-press. Compact uses the formation dials only."),
    ("h2", "Opponents"),
    ("p", "The demo opponent is one person controlling one player, while the rest of his team keeps the "
          "game AI's default shape. In simulation we model this as the game AI with one on-ball habit for "
          "all outfield players: short passer, long ball, dribbler, quick counter, through ball or crosser, "
          "each checked to change the behaviour it names. We also built a bot fitted to one team member's "
          "recorded games; it matches his play on 12 of 13 measures (pass length, carries, sprinting, "
          "pressing and others) but scores less than he does."),
    ("h2", "The manager"),
    ("p", "The manager is a small neural network (two layers of 64) trained with PPO. It decides when "
          "something happens (a goal, a shot against, the ball won or lost in a dangerous area) or after "
          "30 s without an event, about 18 decisions per match. It sees 13 to 15 numbers read from play: "
          "score difference, time, current style, and signals of how the opponent plays (carries and "
          "passes per spell, forward passes, through balls, possession, shots, and in v2 pass length and "
          "crosses). It never sees the opponent's habit name or strength. Manager v1 chose among default, "
          "gegenpress and low block CP and was rewarded with match points at full time (3000 training "
          "matches). Manager v2 replaced gegenpress with gegen2, added the crosser habit and random team "
          "strengths, and tried a dense reward (net xG); we also built a habit reader with a style table "
          "as a non-RL alternative."),
    ("h2", "How we tested"),
    ("p", "Every comparison uses paired matches: both versions play the same seeds. We report the mean ± "
          "standard error (SE) over matches. A result counts only if its pass mark was written, dated and "
          "committed before the run, on fresh seeds (a 'frozen' test); runs on spare seeds are 'screens' "
          "that only pick candidates. We call a difference real only beyond 2 SE."),
    ("h2", "How the design changed"),
    ("p", "We first tested the original plan with a rule-based team that carried out duties; tactics "
          "changed its shape but not its results (0 of 15 pairs beyond 2 SE). Copying the game's AI into "
          "a network by imitation was a dead end at our inputs (pre-registered oracle test). We then used "
          "the game's AI itself as our team and the manager switches its style (decided 7 December)."),
    ("h2", "Other parts of the project"),
    ("todo", "One paragraph each, from the owner's hand-over; say whether the part is in the final system: "
             "outfield network / MAPPO and imitation (O1); moment policies and set pieces (Rolando, "
             "Rodrigo); goalkeeper network (G); sweeper keeper (Bernard); scout (Aniketh)."),

    ("h", "Experiments and Results"),
    ("table", "Frozen (pre-registered) tests. Mean ± SE over matches; paired by seed.",
     ["Test", "n", "Result", "Verdict"],
     [["Gegenpress vs the default AI", "40", "back line +7.97 ± 1.16 m; regains in their half +7.68 ± 1.05; xG against −0.38 ± 0.12", "Pass"],
      ["Gegen2 vs GRF hard AI (unchanged AI = baseline)", "200", "points +0.78 ± 0.11; net xG +0.99 ± 0.08; 111 W / 75 D / 14 L", "Pass"],
      ["Gegenpress vs GRF hard AI", "200", "points +0.66 ± 0.12; net xG +0.82 ± 0.08", "Pass"],
      ["Pick a style per opponent (7 styles)", "–", "no gain over the best fixed style (compact)", "Fail"],
      ["Compact vs gegenpress V2, head to head", "40 × 2", "compact +0.38 ± 0.10 goals per match", "Compact wins"],
      ["Bait and Break vs the bot", "40", "no difference shown (screen's +1.40 ± 0.59 was luck)", "No result"],
      ["AI finishing fix v3", "192 / 40", "open-goal conversion +0.18 ± 0.03; goals per match unchanged", "Pass"],
      ["Four shot fixes vs the bot", "40-80", "no goal gain; aiming 1 m inside the post cut wide shots −0.53 ± 0.26", "Fail"]],
     [0.31, 0.13, 0.42, 0.14]),
    ("fig", "fig_vs_hard_ai.png",
     "Points per match against GRF's hard AI (both sides at 0.95, n = 200 each, mean ± SE). Our styles "
     "beat the unchanged AI by +0.66 (gegenpress) and +0.78 (gegen2) points per match."),
    ("h2", "Styles"),
    ("p", "Gegenpress passed its frozen test against the default AI: the back line stood 8 m higher, the "
          "team won the ball back 7.7 more times in the opponent's half, and the opponent's chances "
          "dropped. Against GRF's own hard AI, gegen2 took 2.04 ± 0.08 points per match against 1.26 ± "
          "0.08 for the unchanged AI. Second balls helped: on the same seeds gegen2 let in fewer chances "
          "than gegenpress (xG against −0.17 ± 0.03)."),
    ("h2", "The manager"),
    ("p", "Manager v1 chose gegenpress at all 1881 of its decisions in its evaluation: it learned to play "
          "one style all match. A control trained on shuffled observations learned the same. That fixed "
          "choice is sound: it beats always-default by +0.41 ± 0.15 points (screen). A hand rule (switch "
          "to low block when ahead after 60 minutes) changed the result in only 2 of 100 matches. For v2, "
          "the dense net-xG reward pointed at the same answer and we stopped it at update 14. The habit "
          "reader identified the opponent's habit 39% of the time overall (chance 17%) and 84-92% after "
          "45 minutes when confident, but the style table chose gegen2 for every habit: across 1080 "
          "matches no style beat gegen2 against any habit at any strength (screen). Score-state styles "
          "(keep the ball when ahead, chase when behind) and four add-ons showed no edge. Manager v2 is "
          "therefore 'always gegen2'."),
    ("h2", "Playing against a person"),
    ("p", "Head to head, compact beat the demo style (+0.38 ± 0.10 goals per match), and in one player's "
          "games the demo style conceded mostly fast counters: 11 of his 12 goals in one session came "
          "within three touches, into the space behind its high line. Shots were the other weakness of "
          "the game AI: it aims at a post and often misses wide. Of four shot fixes we tested on 10 "
          "December, none raised goals; aiming 1 m inside the post cut wide shots by about a quarter. "
          "These results are observations from one person's play and frozen tests against the bot."),
    ("h2", "Results of the other parts"),
    ("todo", "Each owner adds their headline result with its file, or 'explored, not used'."),

    ("h", "Conclusion"),
    ("p", "We built a football engine whose team AI can be steered player by player, and styles that beat "
          "GRF's own hard AI in pre-registered tests. The answer to our research question is: not with the "
          "styles we have. One style is best against every opponent we built, so a manager that switches "
          "has nothing to exploit, and both managers learned to play one style all match. Pre-registered "
          "tests also caught several results that were luck. The next step is to find styles that beat "
          "gegen2 in some situation, for example against fast counters behind a high line, and then teach "
          "the manager when to use them."),
    ("todo", "Add one line per other part (what worked, what did not)."),
]

REFERENCES = [
    "K. Kurach et al., \"Google Research Football: A novel reinforcement learning environment,\" in Proc. AAAI, 2020.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, \"Proximal policy optimization algorithms,\" arXiv:1707.06347, 2017.",
    "C. Yu et al., \"The surprising effectiveness of PPO in cooperative multi-agent games,\" in Proc. NeurIPS Datasets and Benchmarks, 2022.",
    "S. Ross, G. Gordon, and D. Bagnell, \"A reduction of imitation learning and structured prediction to no-regret online learning,\" in Proc. AISTATS, 2011.",
    "R. S. Sutton, D. Precup, and S. Singh, \"Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning,\" Artificial Intelligence, vol. 112, 1999.",
    "[xG reference to choose and check, e.g. A. Rathke, \"An examination of expected goals and shot efficiency in soccer,\" J. Human Sport and Exercise, 2017.]",
]
