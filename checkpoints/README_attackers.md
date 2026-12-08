# Attacker checkpoints (Ro, 2026-12-08)

Trained from the 1v0 finishing drill (finish_close). Attack drills, no defenders, keeper at full
difficulty. 100 games per scene, greedy, one seed.

| Name | Run | 1v0 goals | 2v0 goals | 2v0 games with a completed pass |
|---|---|---|---|---|
| messi | runs/B_2v0_shot/20261208_122204_s62 | 92% | 98% | 0% |
| assist | runs/B_2v0_shot/20261208_110314_s55 | 0% (tries to pass to nobody) | 60% | 100% (~1.9 completed per game) |

The game's AI on the ball from the same starts: 21% (1v0), 22% (2v0).

Presets: B_2v0, B_2v0_shot (mappo/presets.py). New reward: pass_shot (outfield/env/rewards.py):
passes are paid only when a shot from within range follows.

Video:  python watch_policy.py --checkpoint checkpoints/messi/checkpoint.pt --episodes 5
Test:   python -m mappo.evaluate --checkpoint checkpoints/assist/checkpoint.pt --greedy --episodes 100 --scene ss_2v0_attack
