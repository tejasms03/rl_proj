"""MAPPO for the shared outfield network (docs/mappo_plan.md).

    python -m mappo.run --preset 3v3_attack --seed 1 [--set ppo.clip=0.1 ...]

Modules:
    config        dataclasses, --set overrides          presets       starting points (§7)
    model         actor (shared player encoders), critic distributions  masked heads + Beta power
    valuenorm     running value normaliser (§5.1)       buffer        rollout storage and GAE
    ppo           the update                            rewards_mix   weights, stages, fade
    runner        rollout loop, logging, checkpoints    evaluate      fixed-seed evaluation
    mock_env      a fast learnable stand-in for VecEnv  run / ablate  command lines
"""
