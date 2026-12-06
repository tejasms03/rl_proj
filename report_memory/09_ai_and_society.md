# 09: Raw material for the AI & Society section

The brief asks for this section "based on what we read and discussed in class". The class readings aren't in the repository, so **tie each point below to the actual readings yourself**. These are the project-specific angles.

## Positive impacts

- **Coaching and analysis tools:** an AI that proposes and tests tactical changes could help coaches, especially at amateur and youth levels with no analytics staff (democratises expertise).
- **Interpretable multi-agent AI:** because players follow named duties, you can read why a player did something ("he was told to mark #9"). A step toward explainable team AI, unlike end-to-end black-box policies.
- **Human-AI teaming research:** a manager directing agents by instructions is a small model of humans directing AI teams (robot swarms, warehouse robots, disaster response).
- **Games and entertainment:** smarter, more realistic opponents and teammates in sports games; adjustable styles for training players.
- **Education:** an open, reproducible platform for teaching RL and multi-agent coordination.

## Negative impacts and issues

| Issue | Explanation | Possible remedies |
|---|---|---|
| **Competitive integrity / unfair advantage** | Clubs with money and data get better AI tactics; widens gaps between rich and poor teams. Real-time AI advice during matches may break rules. | Open-source tools; governing-body rules on in-game AI use (as with electronic devices on the bench) |
| **Player surveillance and data privacy** | Real deployment needs tracking data on real players (position, fatigue, biometrics). Players may not consent to how it's used (contracts, transfers, selection). | Consent, data minimisation, player unions' involvement, GDPR-style rules |
| **Over-reliance / deskilling** | Coaches may defer to the AI and stop developing judgement; automation bias. | Keep humans in the loop; AI as advisor with explanations, not decision-maker |
| **Sim-to-real gap and false confidence** | Our agents learn in a simplified game against a rule-based AI; tactics that work there may fail with real humans. Our own trials hint at it: a keeper that matched the game's keeper in drills still conceded ~3.5× more in full matches (exploratory, 9 matches). | Validate on varied opponents; report limitations; never present simulated wins as real-world evidence |
| **Reward hacking / specification gaming** | Agents exploit badly specified rewards. Observed in this project: the first keeper reward paid for standing inside the net; a copied rule taught the keeper to charge at shooters. In high-stakes domains this is dangerous. | Careful reward design, potential-based shaping, measuring outcomes separately from rewards, watching behaviour (videos), not only numbers |
| **Dual use of multi-agent coordination** | Techniques for coordinating many agents under a commander transfer to military swarms and surveillance. | Responsible publication norms; focus on civil applications |
| **Gambling and match manipulation** | Accurate match models could be used to exploit betting markets or to fix matches. | Regulation, monitoring |
| **Energy and compute cost** | RL training is compute-hungry (we budget ~300 GPU hours; the game runs on CPUs). | Small networks, drills before full matches, reuse of trained models, reporting compute used |
| **Bias in "what good football is"** | The reward and duties encode one view of football (European tactical vocabulary, the game's AI as the standard). | Varied opponents and styles; stating assumptions |

## Project-specific honesty points (good for the report)

- Until the "game's AI plays the ball" shortcut is switched off, some of our team's goals are really the game AI's; we must say so when reporting.
- Small evaluation samples (e.g. 9 matches for 11v11 keeper numbers) are noisy; claims must state sample sizes.
- AI coding assistants were used in development; check the course's disclosure policy and state it if required.
