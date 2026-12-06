# 08: Related work and links to class topics

Verify every citation's exact details before putting it in the IEEE reference list.

## Works we build on directly

| Work | What it is | How we use it |
|---|---|---|
| Kurach et al., "Google Research Football: A Novel Reinforcement Learning Environment", AAAI 2020 | The GRF game, academy scenarios, the "checkpoint" shaping reward, PPO/IMPALA/DQN baselines | Our environment (patched); checkpoint reward; `academy_3_vs_1_with_keeper` test |
| Schulman et al., "Proximal Policy Optimization Algorithms", 2017 | PPO | Core learning algorithm for players, keeper and manager |
| Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", ICLR 2016 | GAE | Advantage estimation (extended to uneven time gaps) |
| Yu et al., "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (MAPPO), NeurIPS 2022 Datasets & Benchmarks | MAPPO; recommendations on value normalisation, critic inputs, epochs, clipping, death masking; GRF results | Outfield trainer follows it point by point |
| Ng, Harada, Russell, "Policy Invariance Under Reward Transformations", ICML 1999 | Potential-based reward shaping | Why we fade shaping terms; potential-based variants for the keeper approach reward and duty ablation |
| Sutton, Precup, Singh, "Between MDPs and Semi-MDPs" (options), AIJ 1999 | Temporally extended actions | Manager decides every ~10 s: semi-MDP with γ^Δt |
| Lowe et al., MADDPG, NeurIPS 2017; Foerster et al., COMA, AAAI 2018 | Centralised training, decentralised execution | Critic sees the whole match; actor sees only its own view |
| Huang et al., "CleanRL", JMLR 2022, and "The 37 Implementation Details of PPO" (ICLR blog track 2022) | Reference PPO settings | CartPole sanity settings (entropy 0.01, value clipping) |
| Ross et al., DAgger, AISTATS 2011; behaviour cloning generally | Imitation learning | Planned warm start from scripted duties; one keeper attempt (failed, see 05) |

## Other related work to mention briefly

- **Hierarchical RL / feudal networks** (Dayan & Hinton 1993; Vezhnevets et al., FeUdal Networks, ICML 2017): a manager setting goals for workers ≈ our manager setting duties for players.
- **Instruction-following / goal-conditioned policies** (Schaul et al., Universal Value Function Approximators, ICML 2015): our instruction block conditions one policy on a duty.
- **Football AI:** DeepMind's work on football with simulated humanoids (Liu et al., "From motor control to team play in simulated humanoid football", Science Robotics 2022); RoboCup simulation league; GRF Kaggle competition (2020) winners (e.g. WeKick) that used self-play and imitation; TiKick (Huang et al. 2021) offline multi-agent RL on GRF.
- **Self-play / league training:** AlphaStar (Vinyals et al., Nature 2019), OpenAI Five (2019): planned stage 1b.
- **Real sports analytics:** expected goals (xG), pressing metrics: our shaping terms and match statistics borrow these ideas.

## How the project relates to class topics (fill in exact lecture names)

| Class topic | Where it appears |
|---|---|
| MDPs, policies, value functions | Each player and the manager are RL agents; critic = value function |
| Policy-gradient methods, actor-critic, PPO | Core algorithm for all agents |
| Reward design / reward shaping | Staged rewards with fade; potential-based shaping; reward hacking risks seen in practice (keeper earning reward for standing in the net before the fix) |
| Exploration and sparse rewards | Goals are rare → checkpoint rewards, drills, curriculum |
| Multi-agent RL | Parameter sharing, centralised critic, cooperative team reward |
| Hierarchical RL / temporal abstraction | Manager over players; semi-MDP |
| Imitation learning | Behaviour cloning from scripted duties |
| Curriculum learning | Drills → small-sided → 11v11, easy → hard opponents |
| AI & Society | See 09 |
