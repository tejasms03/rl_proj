# Report content, one source for report.tex (IEEE, for Overleaf) and the PDF preview.
# Block kinds: ("h", title) section, ("h2", title) subsection, ("p", text), ("todo", text) = a part a
# teammate fills (yellow in the preview, \todo{} in LaTeX), ("table", caption, header, rows, widths),
# ("fig", path, caption). Every number names its source in docs/handoff/report-final/OUTLINE.md.

TITLE = "Touchline: A Coach AI for 11-a-Side Football"
AUTHORS = "Project 7: Tejas Sriganesh, Aniketh [surname], Rolando [surname], Rodrigo [surname], Bernard [surname], [other members]"
REPO = "https://github.com/tejasms03/rl_proj"

ABSTRACT = (
    "We built a coach AI for 11-a-side football: a manager that watches a match and changes its team's "
    "style of play while the match goes on. We patched Google Research Football (GRF) so that the game's "
    "own team AI can be steered from Python, player by player, through switches we call levers, and we "
    "combined levers into whole-team styles such as gegenpress and low block. The manager is a small "
    "network trained with Proximal Policy Optimization (PPO): at each event of the match (a goal, a shot "
    "against, the ball won or lost in a dangerous area) it reads 13 to 15 numbers about the score, the "
    "time and how the opponent plays, and picks the style. Every step was tested on paired matches with "
    "pass marks written before the run. Our style gegen2 beats GRF's own hard AI (111 wins, 75 draws, "
    "14 losses in 200 matches; +0.78 ± 0.11 points per match over the unchanged AI). Both managers we "
    "trained learned to play one style all match, and a non-learning alternative chose the same: with "
    "the styles we have, one style is best against every opponent we built, so switching gains nothing. "
    "Code: " + REPO + "."
)

BODY = [
    ("h", "Introduction"),
    ("p", "Football coaches change their team's plan during a match: they push higher when chasing a goal, "
          "drop deeper to protect a lead, or change how they defend once the opponent shows a weakness. We "
          "asked whether an AI coach can learn to do the same. Our research question was: does a manager "
          "that changes its team's instructions mid-match beat the best fixed tactic?"),
    ("p", "We work in Google Research Football (GRF) [1], an open football game for AI research with 11 "
          "players a side. A manager needs a team that follows instructions, and GRF's team AI follows "
          "none: its behaviour is fixed in the engine. So we built the manager in four layers, each tested "
          "before the next was built: (1) a patched engine in which the team AI can be steered from Python; "
          "(2) levers, one per behaviour, each checked to change nothing when off; (3) styles, fixed sets "
          "of levers, tested against GRF's own AI; (4) the manager, trained with PPO [2] to pick the style "
          "during a match."),
    ("p", "The demo shows the final system: one person plays Real Madrid with a controller against our "
          "Barcelona, whose style the manager picks. In simulation we model that person as the game AI with "
          "one on-ball habit (for example, a dribbler or a long-ball player), so the manager must read the "
          "habit from play and answer it."),
    ("p", "Our contributions are: (1) a GRF engine whose team AI can be steered per player, with every "
          "lever and every style switch checked to leave no trace; (2) styles that beat GRF's hard AI in "
          "pre-registered tests; (3) a manager framed as an event-driven reinforcement-learning problem, "
          "trained in two versions, and the finding, supported by a learning and a non-learning manager, "
          "that with these styles switching has nothing to gain."),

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
          "learn only at the coach level, a much smaller problem (about 18 decisions per match instead of "
          "one action per player every 0.1 s). Our manager is trained with PPO [2]. Choosing among "
          "whole-team styles that then run for a while is close to hierarchical reinforcement learning "
          "with options [5]: the styles are fixed options and the manager is the policy over options. "
          "Before this design we tried to copy the game's AI into a network by imitation learning in the "
          "style of DAgger [4], which was a dead end at our inputs. Expected-goals (xG) models from "
          "football analytics [6] gave us a shot-quality measure, which we fitted in our own game."),
    ("p", "Links to the course: agents and environments (the manager as an agent whose environment is a "
          "whole match), rule-based behaviour against learning (the game AI against PPO), reward design "
          "and its pitfalls (sparse points against dense xG), and evaluating AI systems with sound "
          "statistics."),

    ("h", "Methodology"),
    ("fig", "fig_system.png", 0.42,
     "The system. The manager reads numbers from play and picks a style; a style is a set of levers; "
     "levers steer the game's own team AI in our patched engine."),
    ("h2", "The game and the match setup"),
    ("p", "All runs use our patched GRF engine in full 11 v 11 matches of 3000 engine steps (10 steps are "
          "one second of play). Our team plays on the left and is the game AI on all ten outfield players "
          "plus the engine's built-in keeper. While testing we found that GRF's 'difficulty' does not only "
          "make the AI smarter: it scales every player's skill on that side by 0.3 + 0.7 × difficulty, and "
          "its defaults are unequal (left 1.0, right 0.6). With both sides at 0.95 (GRF's 'hard' level) the "
          "AI against itself comes out level (+0.00 ± 0.22 goals, n = 32), so we always set and check both "
          "sides."),
    ("h2", "Step 1: levers"),
    ("p", "A lever is one engine function, called from Python, that changes one behaviour of the team AI "
          "for the whole team or one player: the formation dials, how high the back line holds and how "
          "long the team may stretch, how many players press and from where, a player's position offset "
          "(metres forward and wider, with and without the ball), marking, counter-runs after a regain, "
          "an on-ball habit, jockeying instead of diving in, and offside-aware passing. Every lever is off "
          "by default. Before use, each lever passes an inert check: with the lever off, a match is "
          "identical step for step to the unpatched engine. A lever is then checked to do the move it "
          "names (for example, the pressing players really chase)."),
    ("h2", "Step 2: styles"),
    ("p", "A style is a fixed set of levers (Table I). Because the manager switches styles mid-match, a "
          "switch must leave nothing of the old style behind. Every style is applied by one function that "
          "first clears all levers, and a switch check compares a match switched from style A to B with a "
          "match that played B from the start: all 12 switches among four styles were identical, and a "
          "control that skips the clearing step differed, which shows the check can see leftovers."),
    ("table", "Styles the manager can pick (exact definitions in manager/style_registry.py).",
     ["Style", "Definition"],
     [["Default", "the game AI untouched"],
      ["Gegenpress", "team pushed up; back line holds about 65 m from own goal, team at most 22 m long; 3 nearest players press; no sliding tackles in the press"],
      ["Gegen2", "gegenpress + without the ball the holding midfielder 10 m deeper and two midfielders 5 m deeper, to win second balls"],
      ["Gegenpress V2 (demo)", "gegen2 + one centre-back 10 m deeper without the ball, as a last man"],
      ["Low block", "deep formation; a centre-back marks the striker; front three counter-run for 4 s after a regain"],
      ["Low block CP", "low block + a 4 s counter-press after losing the ball"],
      ["Compact", "formation dials only (round 1)"]],
     [0.30, 0.70]),
    ("h2", "Step 3: opponents"),
    ("p", "The demo opponent is one person controlling one player while his team keeps the default shape, "
          "so opponents differ in how they play on the ball, not in shape. In training the opponent is the "
          "game AI with one on-ball habit on all its outfield players. Each habit was checked to change the "
          "behaviour it names, against the plain AI on 24 seeds (Table II). For the demo we also built a "
          "rule-based bot fitted to one team member's recorded games (10 games), with a rush-then-jockey "
          "defending rule; frozen in advance, it matched his play on 12 of 13 measures."),
    ("table", "Opponent habits and their checks (habit minus plain AI, n = 24, screen).",
     ["Habit", "Rule in the engine", "Check"],
     [["Short passer", "prefers short passes to near players", "pass length −1.55 ± 0.37 m"],
      ["Long ball", "prefers long and high balls", "pass length +1.36 ± 0.46 m"],
      ["Dribbler", "passes only if much better than carrying", "carry per spell +11.7 ± 1.2 m"],
      ["Quick counter", "forward passes for 5 s after a regain", "forward share +0.13 ± 0.04"],
      ["Through ball", "passes to runners past our last defender", "received behind our line +1.75 ± 0.71"],
      ["Crosser", "goes wide; high balls into the box", "crosses +2.33 ± 0.59"]],
     [0.22, 0.50, 0.28]),
    ("h2", "Step 4: the manager as a learning problem"),
    ("p", "Actions. The manager picks one style from a short list: v1 chose among default, gegenpress and "
          "low block CP; v2 replaced gegenpress with gegen2. The chosen style stays on until the next "
          "decision."),
    ("p", "When it decides. Decisions are triggered by events: a goal for either side, a shot against, or "
          "the ball won or lost in open play in our third or theirs, at least 5 s after the last decision; "
          "otherwise after 30 s. This gives about 18 decisions per match. A first version that decided "
          "every 10 s was stopped at update 2, before any result, when we moved to events."),
    ("p", "What it sees. 13 numbers in v1: goal difference, time, the current style (3), and signals of "
          "how the opponent plays, measured from play since kick-off: metres carried and passes per spell "
          "on the ball, share of quick forward passes, through passes, possession of both sides and shots "
          "of both sides. v2 adds the opponent's mean pass length and crosses (15 numbers). It never sees "
          "the habit's name, the teams' strength or the seed, so it must infer the opponent from play."),
    ("p", "Reward. Match points at full time (win 3, draw 1, loss 0), the outcome a coach is judged on. "
          "Each decision's return is gamma to the power of (steps to the end) × points, with gamma = 0.9997 per engine step, so a "
          "decision at kick-off keeps 0.41 of the final reward and later decisions keep more."),
    ("p", "Learning. PPO [2] with separate policy and value networks of two layers of 64 units (tanh), "
          "learning rate 0.0003, clip 0.2, entropy bonus 0.01. v1 trained for 100 updates of 30 matches "
          "(3000 matches) against 5 habits at 3 strength gaps (ours weaker, equal, stronger). v2 drew both "
          "teams' strengths at random in [0.4, 1.0] each match, added the crosser habit, and in half the "
          "matches gave one opponent player a random skill level to stand in for the human."),
    ("p", "Alternatives in v2. Because v1's sparse reward gave little signal per decision, v2 first tried a "
          "dense reward (net xG during each style spell). We also built a manager without reinforcement "
          "learning: a habit reader (softmax regression from the same observations to the habit name) and "
          "a style table giving the best style per habit from 1080 simulated matches. The table's rule was "
          "written before the run: replace gegen2 for a habit only if another style is better by more "
          "than 1 SE."),
    ("h2", "How we tested"),
    ("p", "Every comparison uses paired matches: both versions play the same seeds. We report mean ± "
          "standard error (SE) over matches, never over steps. A result counts only if its pass mark was "
          "written, dated and committed before the run, on fresh seeds (a 'frozen' test); runs on spare "
          "seeds are 'screens' that only pick candidates. A difference is real only beyond 2 SE. Each "
          "manager has a control: v1 was also trained on shuffled observations, which should learn "
          "nothing from what it sees."),
    ("h2", "How the design got here"),
    ("p", "The November plan had reinforcement-learning players carrying out per-player duties set by the "
          "manager. We tested its premise first with a rule-based team that carried out duties: six "
          "tactics changed the team's shape but not its results (0 of 15 pairs beyond 2 SE, all within "
          "±0.19 goals). Copying the game AI's moves into a network by imitation was a dead end at our "
          "inputs (pre-registered oracle test). On 7 December we decided to use the game AI itself as our "
          "players and let the manager switch its style, which is the system described here."),
    ("h2", "Other parts of the project"),
    ("todo", "Outfield and goalkeeper paragraphs below are drafted from report_memory/04 and 05 and "
             "docs/DECISIONS_keeper.md (branch goalkeeper); owners please check. Moment policies "
             "(Rolando, Rodrigo), sweeper keeper (Bernard) and scout (Aniketh) still to add."),
    ("p", "Outfield network. Under the November plan, one network shared by all 10 outfield players "
          "would learn to play and to carry out the manager's duties. The outfield group built the "
          "interface every network trains on: a 960-number observation per player and a 2,016-number "
          "state for the critic, five action heads turned into one game command per player, action "
          "masks, and duty checks that say every step whether a player is doing his job. They wrote a "
          "MAPPO trainer following Yu et al. [3] (shared actor and critic, value normalisation, clip "
          "0.2, GAE λ = 0.95), with small-sided games (2 to 5 a side) to check code before 11 v 11, "
          "and staged rewards from goals to duty bonuses. Full MAPPO was judged too costly to beat the "
          "game AI in our time, so on 5 December the group tried DAgger [4], with GRF's hardest AI as "
          "the teacher."),
    ("p", "Goalkeeper network. The keeper is a separate network (960 inputs, two layers of 256, five "
          "action heads and a critic) trained with PPO in drills where the game AI attacks: shots, "
          "through balls and crosses. Its reward pays for standing on the line from ball to goal "
          "centre when a shot starts, for winning the ball and for passes that reach a teammate, and "
          "penalises goals. Two engine findings came first: a network-controlled keeper could not "
          "save at all, because the game's dive and catch logic ran only for its own AI keeper (fixed "
          "with a keeper_auto_save switch: 20 of 20 shots conceded became 0 of 20), and the 'keeper "
          "rush' button only works for the AI keeper, so it was masked off."),

    ("h", "Experiments and Results"),
    ("table", "Frozen (pre-registered) tests. Mean ± SE over matches, paired by seed.",
     ["Test", "n", "Result", "Verdict"],
     [["Gegenpress vs default AI", "40", "back line +7.97 ± 1.16 m; regains in their half +7.68 ± 1.05; xG against −0.38 ± 0.12", "Pass"],
      ["Gegen2 vs GRF hard AI", "200", "points +0.78 ± 0.11; net xG +0.99 ± 0.08", "Pass"],
      ["Gegenpress vs GRF hard AI", "200", "points +0.66 ± 0.12; net xG +0.82 ± 0.08", "Pass"],
      ["Pick a style per opponent (7 styles, AI vs AI)", "–", "no gain over the best fixed style (compact)", "Fail"],
      ["Manager v2 = always gegen2", "–", "no style beats gegen2 for any habit", "Frozen"],
      ["Gegenpress V2 (demo) − compact, vs plain AI", "40", "goal difference −0.48 ± 0.18", "Fail"],
      ["Compact vs gegenpress V2 (demo), head to head", "40×2", "compact +0.38 ± 0.10 goals per match", "Compact"],
      ["Bait and Break vs the bot", "40", "+1.40 ± 0.59 screen did not hold", "No result"],
      ["AI finishing fix", "192", "open-goal conversion +0.18 ± 0.03", "Pass"],
      ["Four shot fixes vs the bot", "40-80", "no goal gain", "Fail"]],
     [0.33, 0.11, 0.42, 0.14]),
    ("h2", "Styles work"),
    ("p", "Gegenpress passed its frozen test against the default AI: the back line stood 8 m higher, the "
          "team won the ball back 7.7 more times per match in the opponent's half, and the opponent's xG "
          "dropped. Against GRF's own hard AI (Fig. 2), gegen2 took 2.04 ± 0.08 points per match against "
          "1.26 ± 0.08 for the unchanged AI (111 wins, 75 draws, 14 losses), and a plain-against-plain "
          "control was level (−0.06 ± 0.08 goals). On a screen of 240 pairs, gegen2's deeper midfield let "
          "in less xG than gegenpress (−0.15 ± 0.04) without losing points."),
    ("fig", "fig_vs_hard_ai.png", 0.62,
     "Points per match against GRF's hard AI (both sides 0.95, n = 200 each, mean ± SE)."),
    ("h2", "Manager v1: it learned one style"),
    ("p", "After 3000 training matches the manager chose gegenpress at all 1881 of its decisions on 100 "
          "held-out matches, at checkpoints 50 and 100. Its choice did not change with score, time, "
          "strength or habit: it learned only the average ranking gegenpress > low block CP > default. The "
          "shuffled-observation control drifted to the same choice, which confirms that the observations "
          "added nothing the policy used. The fixed choice is sound: always-gegenpress beats "
          "always-default by +0.41 ± 0.15 points and always-low-block-CP by +0.19 ± 0.14 (screen). A hand "
          "rule (low block when ahead after 60 minutes) played in about half the matches but changed the "
          "result in only 2 of 100 (+0.04 ± 0.03 points). Two explanations fit: points at full time are a "
          "thin signal for 18 decisions, or there is little to gain by switching. Manager v2 tested both."),
    ("h2", "Manager v2: a denser reward and a reader"),
    ("p", "The dense net-xG reward pointed at the same answer, since low block always loses net xG to "
          "gegen2, so we stopped it at update 14. The habit reader does read the opponent: 39% correct "
          "on held-out matches against 17% by chance, and 84-92% after 45 minutes when it is confident. "
          "But the style table, from 1080 matches of every style against every habit at every strength, "
          "chose gegen2 for every habit: against each habit the other styles lost between 0.07 and 0.68 "
          "points per match. When weaker, low block let in less xG (−0.17 ± 0.05) but still lost points "
          "(−0.29 ± 0.12). We also screened styles for score states (keep the ball when ahead, chase when "
          "behind) and four add-ons aimed at each habit's weak spot; none of the promising cells held on "
          "fresh seeds. Manager v2 is therefore frozen as always gegen2: a learning and a non-learning "
          "manager agree."),
    ("h2", "Why switching gains nothing"),
    ("p", "A manager can only gain if different styles win against different opponents. In our styles one "
          "style dominates. Which style dominates depends on the opponent, not on the manager's choices: "
          "against the plain AI, round 1's compact beat gegenpress V2 (demo) by 0.48 ± 0.18 goals per "
          "match (Fig. 3), conceding 0.12 against 0.43, and compact also won head to head (+0.38 ± 0.10). "
          "Against our habit opponents gegen2 won everywhere. So the answer to the research question is "
          "'not with these styles'; a manager needs styles that each beat the others somewhere."),
    ("fig", "fig_action_space.png", 0.62,
     "Goal difference per match against the plain AI (0.95 v 0.95, n = 40 paired, mean ± SE)."),
    ("h2", "The demo team against a person"),
    ("p", "For the demo we tuned the team's finishing and passing. An open-goal fix raised open-goal "
          "conversion from 0.78 to 0.96 (+0.18 ± 0.03, 192 attempts) and offside-aware passing cut "
          "Barcelona's offsides from 2.45 to 0.28 per match (screen, n = 40), neither changing goals per "
          "match. Four fixes to how the AI aims its shots raised no goals against the bot. In five full "
          "games of one team member at equal strength, Barcelona scored 1.8 ± 0.6 and he scored 1.4 ± 0.4; "
          "11 of his 12 goals in one session came within three touches, on fast counters behind the high "
          "line. These are one person's games, not a frozen test."),
    ("h2", "Results of the other parts"),
    ("p", "Goalkeeper. Goals conceded per drill attack fell from 42% untrained to 17% (v1) and 11% "
          "(v2, after removing credit for standing inside the net). On shots v2 matched the game's own "
          "keeper (19% against 19%, 100 seeds); v3, also trained on through balls and crosses, "
          "conceded 16% / 7% / 13% against the game keeper's 19% / 2% / 6%. A reward for winning the "
          "ball (v4, v4b) did not change his behaviour. Over 100 full matches at 0.95 v 0.95, v3 "
          "conceded 0.75 goals per match against 0.68 for the best trial (−0.07 ± 0.13, within 2 SE), "
          "so v3 is the keeper of record. The drills ran at GRF's default difficulty, which favours "
          "the keeper's side, so the rates compare keepers fairly but are easier than equal-strength "
          "play. The manager's matches use the engine's own keeper."),
    ("p", "Outfield. DAgger gave no gain over the reward-trained network (6 December). The group "
          "found that the game AI's decisions cannot be read from what a player sees over four frames "
          "(players ran to their formation target in only 17% of cases), so single-step labels could "
          "not teach its pressing, kick timing or off-the-ball turns. This is one reason the final "
          "system uses the game AI itself as the players."),
    ("todo", "Moment policies, sweeper keeper and scout: headline result with its file, or 'explored, not used'."),

    ("h", "Discussion and Limitations"),
    ("p", "The layered method paid off: because levers and switches were checked to leave no trace, a "
          "manager result can be trusted to come from the style, not from a bug. Pre-registration caught "
          "several lucky results. The limits are: our opponents are the game AI with one habit or a bot "
          "fitted to one person, not many real players; the keeper is the engine's own; and the manager "
          "chooses among a handful of styles, so a negative result says nothing about richer actions."),

    ("h", "Conclusion"),
    ("p", "We built a football engine whose team AI can be steered player by player, styles that beat GRF's "
          "own hard AI in pre-registered tests, and a manager trained with PPO to switch styles from "
          "events in the match. Both managers, and a non-learning reader with a style table, chose one "
          "style all match, because one style is best against every opponent we built. The next step is "
          "to find styles that beat gegen2 in some situation, for example against fast counters behind a "
          "high line, and then let the manager learn when to call them. Alongside, a learned keeper "
          "matched the game's keeper on shots, and copying the game AI into an outfield network did not work."),
]

REFERENCES = [
    "K. Kurach et al., \"Google Research Football: A novel reinforcement learning environment,\" in Proc. AAAI, 2020.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, \"Proximal policy optimization algorithms,\" arXiv:1707.06347, 2017.",
    "C. Yu et al., \"The surprising effectiveness of PPO in cooperative multi-agent games,\" in Proc. NeurIPS Datasets and Benchmarks, 2022.",
    "S. Ross, G. Gordon, and D. Bagnell, \"A reduction of imitation learning and structured prediction to no-regret online learning,\" in Proc. AISTATS, 2011.",
    "R. S. Sutton, D. Precup, and S. Singh, \"Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning,\" Artificial Intelligence, vol. 112, 1999.",
    "[xG reference to choose and check, e.g. A. Rathke, \"An examination of expected goals and shot efficiency in soccer,\" J. Human Sport and Exercise, 2017.]",
]
