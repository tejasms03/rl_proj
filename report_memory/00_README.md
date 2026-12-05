# Report memory pack: Project 7 ("Touchline"), preliminary report 2

*Written 2026-12-02 from the repository (all branches), commit history and measured results. Covers the project to date, with the week of 2026-11-24 → 2026-12-02 in most detail.*

**How to use:** load every file in this folder into your Claude project / memory as background, then ask it to draft the report. Every number in here was measured by the team. Anything not measured is labelled "planned" or "not yet measured". Don't let a draft turn a plan into a result.

**Rule for the report:** no per-person credit. Work is described by **subteam** (manager group, outfield group, goalkeeper group) or as "the team".

## What the report must contain (course brief, pasted)

- Second preliminary report: a **skeleton of the final report**, **≤ 4 pages, IEEE format**. A rough draft; "almost no results yet" is acceptable.
- Sections:
  1. Introduction (goals of the project)
  2. AI & Society: positive and negative impacts, potential issues, remedies (based on class readings and discussion)
  3. Related work, and how the project relates to topics seen in class
  4. Methodology
  5. Experiments and results
  6. Conclusion

## Files, and which report section they feed

| File | Contents | Feeds section |
|---|---|---|
| `01_project_goals.md` | What the project is, the research question, hypotheses, success criteria | 1 Introduction, 6 Conclusion |
| `02_system_overview.md` | Full architecture: game, env wrapper, observation, actions, networks, training stages | 4 Methodology |
| `03_engine_and_tools.md` | The patched game engine, its switches, and the measurements behind them | 4 Methodology, 5 Experiments |
| `04_outfield_group.md` | Env wrapper, duty checks, small-sided games, MAPPO trainer | 4, 5 |
| `05_goalkeeper_group.md` | Keeper network, reward, drills, keeper v1-v3 and the later training experiments | 4, 5 |
| `06_manager_group.md` | Manager design, PPO core, ball-magnet fix, 3-attacker experiment, match statistics tool | 4, 5 |
| `07_results_tables.md` | **Every measured number in one place**, ready to turn into IEEE tables | 5 Experiments and results |
| `08_related_work.md` | Papers and systems we build on, and links to class topics | 3 Related work |
| `09_ai_and_society.md` | Raw material for the AI & Society section | 2 AI & Society |
| `10_status_problems_next.md` | What is done, open problems, next steps, honest limitations | 5 (discussion), 6 Conclusion |
| `11_glossary.md` | Plain definitions of every term used | all |

## Team structure (no individual credit)

Five members in three subteams (split agreed 2026-11-20):

| Subteam | Size | Focus |
|---|---|---|
| **Manager group** | 2 | The "coach" AI; tactic and duty definitions; the shared PPO training core; engine work; evaluation tools |
| **Outfield group** | 2 | The shared network for the 10 outfield players; the environment wrapper everyone trains on; duty checks; the MAPPO trainer |
| **Goalkeeper group** | 1 | A separate keeper network: drills, reward, training, evaluation |

Subteams cooperated heavily across boundaries this week (for example, keeper training runs used the manager group's PPO core and engine fixes), so treat results as team results.
