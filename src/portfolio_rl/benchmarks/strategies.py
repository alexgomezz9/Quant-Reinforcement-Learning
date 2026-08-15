"""Deterministic long-only benchmark strategies with common accounting.

Temporal convention
-------------------
A return row dated ``t+1`` is ``P(t+1) / P(t) - 1``. Target weights for that
row are selected at the close of ``t``; any rebalance cost is charged then,
before the return from ``t`` to ``t+1`` is realised. The first allocation is
free. This module never reads a row beyond the one currently being realised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_rl.portfolio import (
    market_drift_weights,
    net_portfolio_return,
    portfolio_gross_return,
    portfolio_turnover,
    transaction_cost,
    update_wealth,
    validate_weights,
)


def daily_equal_weight(
    asset_returns: pd.DataFrame,
    *,
    transaction_cost_rate: float = 0.0005,
) -> pd.DataFrame:
    """Run a daily-rebalanced equal-weight portfolio."""
    n_assets = _validate_asset_returns(asset_returns)
    weights = np.full(n_assets, 1.0 / n_assets)
    return run_benchmark(
        asset_returns,
        initial_weights=weights,
        daily_target_weights=weights,
        transaction_cost_rate=transaction_cost_rate,
    )


def buy_and_hold_equal_weight(
    asset_returns: pd.DataFrame,
    *,
    transaction_cost_rate: float = 0.0005,
) -> pd.DataFrame:
    """Run an initially equal-weight portfolio without later rebalancing."""
    n_assets = _validate_asset_returns(asset_returns)
    weights = np.full(n_assets, 1.0 / n_assets)
    return run_benchmark(
        asset_returns,
        initial_weights=weights,
        daily_target_weights=None,
        transaction_cost_rate=transaction_cost_rate,
    )


def daily_static_allocation(
    asset_returns: pd.DataFrame,
    weights: pd.Series | np.ndarray | list[float],
    *,
    transaction_cost_rate: float = 0.0005,
) -> pd.DataFrame:
    """Run a daily-rebalanced portfolio at explicitly supplied weights."""
    target = _aligned_weights(weights, asset_returns.columns)
    return run_benchmark(
        asset_returns,
        initial_weights=target,
        daily_target_weights=target,
        transaction_cost_rate=transaction_cost_rate,
    )


def run_benchmark(
    asset_returns: pd.DataFrame,
    *,
    initial_weights: pd.Series | np.ndarray | list[float],
    daily_target_weights: pd.Series | np.ndarray | list[float] | None,
    transaction_cost_rate: float = 0.0005,
) -> pd.DataFrame:
    """Run a fixed-rule benchmark and return a complete daily audit trail.

    If ``daily_target_weights`` is ``None``, holdings drift with the market and
    are never traded after the free initial allocation. Otherwise, the supplied
    target is restored before every return except the first.
    """
    _validate_asset_returns(asset_returns)
    initial = _aligned_weights(initial_weights, asset_returns.columns)
    daily_target = (
        None
        if daily_target_weights is None
        else _aligned_weights(daily_target_weights, asset_returns.columns)
    )
    rate = float(transaction_cost_rate)
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError("transaction_cost_rate must be finite and non-negative.")

    wealth = 1.0
    wealth_without_costs = 1.0
    pre_trade = initial.copy()
    rows: list[dict[str, float]] = []

    for position, (_, return_row) in enumerate(asset_returns.iterrows()):
        target = pre_trade if daily_target is None else daily_target
        turnover = 0.0 if position == 0 else portfolio_turnover(target, pre_trade)
        cost_fraction = transaction_cost(turnover, rate)
        cost_amount = wealth * cost_fraction
        gross_return = portfolio_gross_return(return_row.to_numpy(), target)
        net_return = net_portfolio_return(gross_return, cost_fraction)
        wealth = update_wealth(wealth, gross_return, cost_fraction)
        wealth_without_costs *= 1.0 + gross_return

        record = {
            "gross_return": gross_return,
            "net_return": net_return,
            "turnover": turnover,
            "cost_fraction": cost_fraction,
            "cost_amount": cost_amount,
            "wealth": wealth,
            "wealth_without_costs": wealth_without_costs,
        }
        record.update(
            {
                f"weight_{ticker}": float(weight)
                for ticker, weight in zip(
                    asset_returns.columns, target, strict=True
                )
            }
        )
        rows.append(record)
        pre_trade = market_drift_weights(target, return_row.to_numpy())

    result = pd.DataFrame(rows, index=asset_returns.index)
    result.index.name = asset_returns.index.name or "Date"
    running_peak = result["wealth"].cummax().clip(lower=1.0)
    result["drawdown"] = result["wealth"] / running_peak - 1.0
    return result


def _validate_asset_returns(asset_returns: pd.DataFrame) -> int:
    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("asset_returns must be a pandas DataFrame.")
    if asset_returns.empty or asset_returns.shape[1] == 0:
        raise ValueError("asset_returns must be non-empty.")
    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise ValueError("asset_returns index must be a DatetimeIndex.")
    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("asset return dates must be sorted in increasing order.")
    if asset_returns.index.has_duplicates:
        raise ValueError("asset return dates must not contain duplicates.")
    if asset_returns.columns.has_duplicates:
        raise ValueError("asset return columns must not contain duplicates.")
    values = asset_returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("asset_returns must contain only finite values.")
    if np.any(values < -1.0):
        raise ValueError("simple asset returns cannot be below -1.")
    return asset_returns.shape[1]


def _aligned_weights(
    weights: pd.Series | np.ndarray | list[float], columns: pd.Index
) -> np.ndarray:
    if isinstance(weights, pd.Series):
        if weights.index.has_duplicates or set(weights.index) != set(columns):
            raise ValueError("weight labels must match asset return columns exactly.")
        weights = weights.reindex(columns).to_numpy(dtype=float)
    return validate_weights(weights)
