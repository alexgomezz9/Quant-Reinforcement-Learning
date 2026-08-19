"""Fast tests for the Stable-Baselines3 PPO integration layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
from stable_baselines3 import PPO

from portfolio_rl.agents import (
    PPOHyperparameters,
    create_ppo_model,
    evaluate_policy_deterministic,
    fold_episode_bounds,
    make_fold_env,
    model_parameters_are_finite,
)
from portfolio_rl.evaluation import WalkForwardFold
from portfolio_rl.evaluation.reward_scale import weights_to_action
from portfolio_rl.env import logits_to_weights


def make_returns() -> pd.DataFrame:
    dates = pd.date_range("2020-01-02", periods=100, freq="B", name="Date")
    base = np.linspace(-0.01, 0.012, len(dates))
    return pd.DataFrame(
        {f"A{asset}": np.roll(base, asset) for asset in range(8)},
        index=dates,
    )


def make_fold(dates: pd.DatetimeIndex) -> WalkForwardFold:
    return WalkForwardFold(
        fold=0,
        train_start=dates[0],
        train_end=dates[69],
        validation_context_start=dates[10],
        validation_start=dates[70],
        validation_end=dates[79],
        test_context_start=dates[20],
        test_start=dates[80],
        test_end=dates[89],
        n_train=70,
        n_validation=10,
        n_test=10,
    )


def tiny_hyperparameters() -> PPOHyperparameters:
    return PPOHyperparameters(
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        policy_net_arch=(8,),
        device="cpu",
    )


def test_model_creation_and_short_sb3_learning_are_compatible() -> None:
    returns = make_returns()
    env = make_fold_env(returns, make_fold(returns.index), "train")
    model = create_ppo_model(env, seed=7, hyperparameters=tiny_hyperparameters())
    model.learn(total_timesteps=8)
    assert model_parameters_are_finite(model)
    observation, _ = env.reset(seed=7)
    action, _ = model.predict(observation, deterministic=True)
    assert env.action_space.contains(action.astype(np.float32))


def test_fixed_seed_reproduces_initial_policy_action() -> None:
    returns = make_returns()
    fold = make_fold(returns.index)
    env_one = make_fold_env(returns, fold, "train")
    env_two = make_fold_env(returns, fold, "train")
    model_one = create_ppo_model(
        env_one, seed=11, hyperparameters=tiny_hyperparameters()
    )
    model_two = create_ppo_model(
        env_two, seed=11, hyperparameters=tiny_hyperparameters()
    )
    observation = env_one.reset(seed=11)[0]
    action_one = model_one.predict(observation, deterministic=True)[0]
    action_two = model_two.predict(observation, deterministic=True)[0]
    np.testing.assert_array_equal(action_one, action_two)


def test_deterministic_evaluation_is_exactly_reproducible() -> None:
    returns = make_returns()
    fold = make_fold(returns.index)
    train_env = make_fold_env(returns, fold, "train")
    model = create_ppo_model(
        train_env, seed=13, hyperparameters=tiny_hyperparameters()
    )
    first = evaluate_policy_deterministic(
        model,
        make_fold_env(returns, fold, "validation"),
        seed=13,
    )
    second = evaluate_policy_deterministic(
        model,
        make_fold_env(returns, fold, "validation"),
        seed=13,
    )
    pdt.assert_frame_equal(first, second, check_exact=True)


def test_model_serialization_preserves_deterministic_prediction(
    tmp_path: Path,
) -> None:
    returns = make_returns()
    fold = make_fold(returns.index)
    env = make_fold_env(returns, fold, "train")
    model = create_ppo_model(env, seed=17, hyperparameters=tiny_hyperparameters())
    path = tmp_path / "ppo_test_model"
    model.save(path)
    loaded = PPO.load(path, env=env, device="cpu")
    observation = env.reset(seed=17)[0]
    expected = model.predict(observation, deterministic=True)[0]
    actual = loaded.predict(observation, deterministic=True)[0]
    np.testing.assert_array_equal(actual, expected)


def test_train_validation_and_test_bounds_are_strictly_separated() -> None:
    returns = make_returns()
    fold = make_fold(returns.index)
    train_start, train_end = fold_episode_bounds(returns.index, fold, "train")
    validation_start, validation_end = fold_episode_bounds(
        returns.index, fold, "validation"
    )
    test_start, _ = fold_episode_bounds(returns.index, fold, "test")
    assert train_start == returns.index[60]
    assert train_end < validation_start <= validation_end < test_start

    train_env = make_fold_env(returns, fold, "train")
    validation_env = make_fold_env(returns, fold, "validation")
    assert train_env.reset()[1]["date"] == returns.index[59]
    assert validation_env.reset()[1]["date"] == returns.index[69]


def test_reasonable_weights_round_trip_through_environment_softmax() -> None:
    weights = np.array([0.25, 0.05, 0.15, 0.15, 0.10, 0.05, 0.05, 0.20])
    action = weights_to_action(weights, action_logit_scale=5.0)
    recovered = logits_to_weights(action * 5.0)
    np.testing.assert_allclose(recovered, weights, atol=1e-8, rtol=0.0)
