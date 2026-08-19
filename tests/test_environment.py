"""Causality, accounting and Gymnasium-contract tests for PortfolioEnv."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from portfolio_rl.env import PortfolioEnv, logits_to_weights
from portfolio_rl.metrics.risk import portfolio_cvar_historical
from portfolio_rl.portfolio import (
    market_drift_weights,
    portfolio_turnover,
    transaction_cost,
    update_wealth,
)


def make_returns(n_rows: int = 75, n_assets: int = 8) -> pd.DataFrame:
    index = pd.date_range("2020-01-02", periods=n_rows, freq="B", name="Date")
    base = np.linspace(-0.012, 0.015, n_rows)
    values = {
        f"A{asset}": np.roll(base, asset) * (1.0 - 0.03 * asset)
        for asset in range(n_assets)
    }
    return pd.DataFrame(values, index=index)


def make_env(
    returns: pd.DataFrame | None = None,
    **kwargs: object,
) -> PortfolioEnv:
    data = make_returns() if returns is None else returns
    parameters: dict[str, object] = {
        "episode_start": data.index[60],
        "episode_end": data.index[64],
    }
    parameters.update(kwargs)
    return PortfolioEnv(data, **parameters)


def test_observation_and_action_shapes_are_exact() -> None:
    env = make_env()
    observation, _ = env.reset()
    assert observation.shape == (40,)
    assert env.observation_space.shape == (40,)
    assert env.action_space.shape == (8,)
    assert observation.dtype == np.float32


def test_logits_softmax_is_stable_and_on_simplex() -> None:
    weights = logits_to_weights(np.array([1_000.0, -1_000.0, 0.0]))
    assert (weights >= 0.0).all()
    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] == pytest.approx(1.0)


def test_step_target_weights_are_long_only_and_fully_invested() -> None:
    env = make_env()
    env.reset()
    _, _, _, _, info = env.step(np.linspace(-1.0, 1.0, 8, dtype=np.float32))
    target = info["target_weights"]
    assert (target >= 0.0).all()
    assert target.sum() == pytest.approx(1.0)
    assert info["turnover"] == 0.0
    assert info["transaction_cost"] == 0.0


def test_future_changes_do_not_change_reset_observation() -> None:
    returns = make_returns()
    decision_date = returns.index[59]
    altered = returns.copy()
    altered.loc[altered.index > decision_date] = 0.80
    original_observation, _ = make_env(returns).reset()
    altered_observation, _ = make_env(altered).reset()
    np.testing.assert_array_equal(original_observation, altered_observation)


def test_transition_realises_only_t_to_t_plus_one() -> None:
    returns = make_returns()
    env = make_env(returns)
    env.reset()
    _, _, _, _, info = env.step(np.zeros(8, dtype=np.float32))
    expected_next = returns.iloc[60]
    assert info["period_start"] == returns.index[59]
    assert info["period_end"] == returns.index[60]
    assert info["gross_return"] == pytest.approx(expected_next.mean())
    assert info["turnover"] == 0.0
    assert info["transaction_cost"] == 0.0


def test_second_step_cost_matches_shared_kernel() -> None:
    env = make_env()
    env.reset()
    env.step(np.linspace(-1.0, 1.0, 8, dtype=np.float32))
    _, _, _, _, info = env.step(np.linspace(1.0, -1.0, 8, dtype=np.float32))
    expected_turnover = portfolio_turnover(
        info["target_weights"], info["pre_trade_weights"]
    )
    assert info["turnover"] == pytest.approx(expected_turnover)
    assert info["transaction_cost"] == pytest.approx(
        transaction_cost(expected_turnover, 0.0005)
    )


def test_wealth_matches_shared_kernel() -> None:
    env = make_env()
    env.reset()
    _, _, _, _, first = env.step(np.zeros(8, dtype=np.float32))
    old_wealth = first["wealth"]
    _, _, _, _, second = env.step(np.ones(8, dtype=np.float32))
    expected = update_wealth(
        old_wealth, second["gross_return"], second["transaction_cost"]
    )
    assert second["wealth"] == pytest.approx(expected)


def test_post_market_weights_match_shared_kernel() -> None:
    returns = make_returns()
    env = make_env(returns)
    env.reset()
    _, _, _, _, info = env.step(np.linspace(-1.0, 1.0, 8, dtype=np.float32))
    expected = market_drift_weights(info["target_weights"], returns.iloc[60])
    np.testing.assert_allclose(info["post_market_weights"], expected)


def test_cvar_uses_exactly_past_sixty_returns() -> None:
    returns = make_returns()
    env = make_env(returns)
    env.reset()
    _, _, _, _, info = env.step(np.zeros(8, dtype=np.float32))
    expected = portfolio_cvar_historical(
        returns.iloc[:60], info["target_weights"], alpha=0.05
    )
    assert info["cvar"] == pytest.approx(expected)
    assert info["cvar_window_start"] == returns.index[0]
    assert info["cvar_window_end"] == returns.index[59]


def test_baseline_reward_equals_net_return() -> None:
    env = make_env(reward_mode="baseline", cvar_lambda=9.0)
    env.reset()
    _, reward, _, _, info = env.step(np.zeros(8, dtype=np.float32))
    assert reward == pytest.approx(info["net_return"])


def test_risk_aware_reward_penalises_cvar() -> None:
    env = make_env(reward_mode="risk_aware", cvar_lambda=0.5)
    env.reset()
    _, reward, _, _, info = env.step(np.zeros(8, dtype=np.float32))
    assert reward == pytest.approx(info["net_return"] - 0.5 * info["cvar"])


def test_zero_lambda_reproduces_baseline_exactly() -> None:
    baseline = make_env(reward_mode="baseline", cvar_lambda=0.0)
    risk_aware = make_env(reward_mode="risk_aware", cvar_lambda=0.0)
    baseline.reset()
    risk_aware.reset()
    action = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    baseline_step = baseline.step(action)
    risk_aware_step = risk_aware.step(action)
    assert baseline_step[1] == risk_aware_step[1]
    assert baseline_step[4]["net_return"] == risk_aware_step[4]["net_return"]


def test_future_return_cannot_affect_current_cvar() -> None:
    returns = make_returns()
    altered = returns.copy()
    altered.iloc[60] = -0.90
    original = make_env(returns, reward_mode="risk_aware")
    future_changed = make_env(altered, reward_mode="risk_aware")
    original.reset()
    future_changed.reset()
    action = np.zeros(8, dtype=np.float32)
    original_info = original.step(action)[4]
    altered_info = future_changed.step(action)[4]
    assert original_info["cvar"] == altered_info["cvar"]
    assert original_info["gross_return"] != altered_info["gross_return"]


def test_complete_sixty_return_warmup_is_required() -> None:
    returns = make_returns()
    with pytest.raises(ValueError, match="60 historical"):
        PortfolioEnv(
            returns,
            episode_start=returns.index[59],
            episode_end=returns.index[63],
        )
    env = make_env(returns)
    assert env.reset()[0].shape == (40,)


def test_episode_terminates_after_last_valid_transition() -> None:
    returns = make_returns()
    env = PortfolioEnv(
        returns,
        episode_start=returns.index[60],
        episode_end=returns.index[60],
    )
    env.reset()
    _, _, terminated, truncated, _ = env.step(np.zeros(8, dtype=np.float32))
    assert terminated is True
    assert truncated is False
    with pytest.raises(RuntimeError, match="after episode termination"):
        env.step(np.zeros(8, dtype=np.float32))


def test_reset_is_reproducible() -> None:
    env = make_env()
    initial_observation, initial_info = env.reset(seed=42)
    env.step(np.linspace(-1.0, 1.0, 8, dtype=np.float32))
    reset_observation, reset_info = env.reset(seed=42)
    np.testing.assert_array_equal(initial_observation, reset_observation)
    np.testing.assert_array_equal(
        initial_info["pre_trade_weights"], reset_info["pre_trade_weights"]
    )
    assert reset_info["wealth"] == 1.0


def test_gymnasium_environment_checker() -> None:
    check_env(make_env(), skip_render_check=True)


def test_episode_bounds_are_exact_scored_return_dates() -> None:
    returns = make_returns()
    scored_start = returns.index[60]
    scored_end = returns.index[64]
    env = PortfolioEnv(
        returns,
        episode_start=scored_start,
        episode_end=scored_end,
    )
    reset_info = env.reset()[1]
    assert reset_info["date"] == returns.index[59]

    scored_dates = []
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(np.zeros(8, dtype=np.float32))
        scored_dates.append(info["period_end"])

    assert scored_dates == returns.loc[scored_start:scored_end].index.tolist()
