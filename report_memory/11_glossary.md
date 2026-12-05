# 11: Glossary (plain definitions)

| Term | Meaning |
|---|---|
| GRF | Google Research Football: the open-source football game for AI research we use |
| Reinforcement learning (RL) | Learning by trial and error: the agent acts, gets rewards, and improves to collect more reward |
| Agent | An AI that makes decisions (a player, the keeper, or the manager) |
| Policy / actor | The neural network that chooses the agent's actions |
| Critic / value function | A second network that estimates how good a situation is; used only during training |
| PPO | Proximal Policy Optimization: a standard RL algorithm that improves the policy in small, safe steps |
| GAE | Generalized Advantage Estimation: how PPO judges whether an action was better than expected |
| MAPPO | PPO for many agents: one shared policy for similar agents, a critic that sees the whole game during training |
| Centralised training, decentralised execution | The critic sees everything while training; in a match each player uses only its own view |
| Parameter sharing | All outfield players use the same network weights |
| Duty | A simple job given to a player (press, mark, give width, ...) |
| Duty check | A function that says, each step, whether the player is doing his duty |
| Instruction block | The 91 numbers in each player's input that describe his role, duties, targets and team dials |
| Team dials | Six 0-1 settings for the whole team: line height, press trigger, width, tempo, risk, compactness |
| Reward shaping | Extra small rewards that guide early learning (e.g. for moving the ball toward goal) |
| Potential-based shaping | A form of shaping (Ng et al. 1999) that provably doesn't change which policy is best |
| Fade | Reducing shaping rewards to zero over training, so the final team is judged on results |
| Curriculum | Training from easy to hard: drills → small games → 11v11, easy → hard opponents |
| Self-play | Training against copies of our own team |
| Behaviour cloning | Training a network to copy a teacher's actions (supervised), before or instead of RL |
| Semi-MDP | Decisions that last different amounts of time (the manager decides every ~10 s) |
| Action mask | A filter that blocks impossible actions (e.g. shooting without the ball) |
| Overridden step | A step where our choice didn't reach the game (the game's AI controlled the player); left out of policy training |
| Seed | A number that fixes the game's randomness; same seed = same match |
| Drill | A short training scene for one skill (e.g. shots at the keeper) |
| Save % | Saves ÷ (saves + goals conceded), counting shots on target |
| Claim | The keeper takes the ball when the opponent or nobody had it last (e.g. catching a cross) |
| On the angle | The keeper stands on the line between the ball and the centre of the goal when a shot starts |
| Magnet (GRF) | A game feature that pulls the ball to a player's feet; we turned it off and added `ball_magnet` (only for the intended receiver) |
| `keeper_auto_save` | Our engine switch that lets a network-controlled keeper use the game's dive/catch logic |
| Archetype | A player profile (target man, sweeper keeper, ...) with its own stat strengths |
| Rule-based team | A team run by hand-written scripts (duty-lab scripts + the game's AI on the ball) |
| xG | Expected goals: how likely a shot was to score |
| Update | One round of PPO: collect play, then improve the network once |
