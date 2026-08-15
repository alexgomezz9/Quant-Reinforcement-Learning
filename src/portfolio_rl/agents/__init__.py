"""RL agent wrappers (PPO primary; SAC optional after the core pipeline)."""

from portfolio_rl.agents.ppo import (
    PPOHyperparameters,
    create_ppo_model,
    evaluate_policy_deterministic,
    fold_episode_bounds,
    make_fold_env,
    model_parameters_are_finite,
    trajectory_diagnostics,
    trajectory_metrics,
    train_ppo,
)

__all__ = [
    "PPOHyperparameters",
    "create_ppo_model",
    "evaluate_policy_deterministic",
    "fold_episode_bounds",
    "make_fold_env",
    "model_parameters_are_finite",
    "train_ppo",
    "trajectory_diagnostics",
    "trajectory_metrics",
]
