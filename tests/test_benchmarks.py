"""Tests for causal benchmark execution and common portfolio accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from portfolio_rl.benchmarks import (
    buy_and_hold_equal_weight,
    daily_equal_weight,
    daily_static_allocation,
)
from portfolio_rl.evaluation import benchmark_metrics


@pytest.fixture
def asset_returns() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "A": [0.10, 0.00, -0.02, 0.03],
            "B": [0.00, 0.10, 0.01, -0.01],
        },
        index=pd.date_range("2024-01-03", periods=4, freq="B", name="Date"),
    )


def test_daily_equal_weight_restores_target(asset_returns: pd.DataFrame) -> None:
    result = daily_equal_weight(asset_returns)
    assert np.allclose(result[["weight_A", "weight_B"]], 0.5)
    assert result["turnover"].iloc[0] == 0.0
    assert result["turnover"].iloc[1] > 0.0


def test_buy_and_hold_never_trades_and_weights_drift(
    asset_returns: pd.DataFrame,
) -> None:
    result = buy_and_hold_equal_weight(asset_returns)
    assert (result["turnover"] == 0.0).all()
    assert (result["cost_amount"] == 0.0).all()
    assert result["weight_A"].iloc[1] == pytest.approx(1.1 / 2.1)
    assert result["weight_B"].iloc[1] == pytest.approx(1.0 / 2.1)


def test_static_allocation_uses_labeled_weights(asset_returns: pd.DataFrame) -> None:
    weights = pd.Series({"B": 0.25, "A": 0.75})
    result = daily_static_allocation(asset_returns, weights)
    assert np.allclose(result["weight_A"], 0.75)
    assert np.allclose(result["weight_B"], 0.25)
    assert result["gross_return"].iloc[0] == pytest.approx(0.075)


def test_costs_reduce_wealth_under_same_gross_path(
    asset_returns: pd.DataFrame,
) -> None:
    result = daily_equal_weight(asset_returns, transaction_cost_rate=0.0005)
    assert result["wealth"].iloc[-1] < result["wealth_without_costs"].iloc[-1]
    assert result["cost_amount"].sum() > 0.0


def test_first_return_uses_initial_weights_without_retroactive_trade() -> None:
    returns = pd.DataFrame(
        {"A": [0.20], "B": [0.00]},
        index=pd.to_datetime(["2024-01-03"]),
    )
    result = daily_static_allocation(returns, [0.75, 0.25])
    assert result["gross_return"].iloc[0] == pytest.approx(0.15)
    assert result["turnover"].iloc[0] == 0.0
    assert result["cost_fraction"].iloc[0] == 0.0


def test_future_changes_cannot_change_past_results(
    asset_returns: pd.DataFrame,
) -> None:
    prefix = asset_returns.iloc[:3]
    altered = asset_returns.copy()
    altered.iloc[-1] = [-0.80, 0.70]
    expected = daily_equal_weight(prefix)
    full = daily_equal_weight(altered)
    pdt.assert_frame_equal(expected, full.iloc[:3])


def test_invalid_static_labels_are_rejected(asset_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="labels"):
        daily_static_allocation(asset_returns, pd.Series({"A": 0.5, "C": 0.5}))


def test_all_strategy_weights_remain_on_long_only_simplex(
    asset_returns: pd.DataFrame,
) -> None:
    results = [
        daily_equal_weight(asset_returns),
        buy_and_hold_equal_weight(asset_returns),
        daily_static_allocation(asset_returns, [0.75, 0.25]),
    ]
    for result in results:
        weights = result[["weight_A", "weight_B"]]
        assert (weights >= 0.0).all().all()
        assert np.allclose(weights.sum(axis=1), 1.0)


def test_benchmark_metrics_use_positive_loss_cvar() -> None:
    returns = pd.DataFrame(
        {"A": [-0.20] + [0.0] * 19, "B": [-0.20] + [0.0] * 19},
        index=pd.date_range("2024-01-02", periods=20, freq="B"),
    )
    metrics = benchmark_metrics(buy_and_hold_equal_weight(returns), alpha=0.05)
    assert metrics["observations"] == 20
    assert metrics["cvar_loss_top_k"] == pytest.approx(0.20)
