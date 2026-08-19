"""Pure functions for long-only portfolio accounting.

All wealth accounting uses simple returns. Log returns are features/statistical
quantities and must not be passed to these functions as realized asset returns.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

VectorLike = Sequence[float] | np.ndarray | pd.Series

WEIGHT_ATOL: float = 1e-8


def validate_weights(weights: VectorLike, *, atol: float = WEIGHT_ATOL) -> np.ndarray:
    """Validate long-only, fully invested weights and return a float copy."""
    w = _as_vector(weights, "weights")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative (long-only).")
    if not np.isclose(w.sum(), 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"weights must sum to 1, got {w.sum():.12g}.")
    return w.copy()


def normalize_weights(weights: VectorLike) -> np.ndarray:
    """Normalize finite non-negative values onto the long-only simplex."""
    w = _as_vector(weights, "weights")
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative before normalization.")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights must have a strictly positive sum.")
    normalized = w / total
    return validate_weights(normalized)


def portfolio_gross_return(asset_returns: VectorLike, weights: VectorLike) -> float:
    """Return the weighted simple portfolio return before transaction costs."""
    w = validate_weights(weights)
    r = _validate_asset_returns(asset_returns, expected_size=w.size)
    return float(r @ w)


def market_drift_weights(weights: VectorLike, asset_returns: VectorLike) -> np.ndarray:
    """Compute post-market weights before the next rebalance.

    For target weights ``w`` and realized simple returns ``r``:

    ``w'_i = w_i * (1 + r_i) / sum_j(w_j * (1 + r_j))``.
    """
    w = validate_weights(weights)
    r = _validate_asset_returns(asset_returns, expected_size=w.size)
    position_values = w * (1.0 + r)
    total_value = float(position_values.sum())
    if total_value <= 0.0:
        raise ValueError("portfolio value must remain positive after market drift.")
    return validate_weights(position_values / total_value)


def portfolio_turnover(
    target_weights: VectorLike,
    pre_trade_weights: VectorLike,
) -> float:
    """Compute one-way turnover: ``0.5 * sum(abs(target - pre_trade))``."""
    target = validate_weights(target_weights)
    pre_trade = validate_weights(pre_trade_weights)
    if target.size != pre_trade.size:
        raise ValueError("target_weights and pre_trade_weights must have equal size.")
    return float(0.5 * np.abs(target - pre_trade).sum())


def transaction_cost(
    turnover: float,
    transaction_cost_rate: float = 0.0005,
) -> float:
    """Return transaction cost as a wealth fraction.

    The caller passes zero turnover for an initial allocation, which is free by
    methodological decision. Subsequent rebalances use the one-way turnover.
    """
    turnover_value = _finite_scalar(turnover, "turnover")
    rate = _finite_scalar(transaction_cost_rate, "transaction_cost_rate")
    if not 0.0 <= turnover_value <= 1.0 + WEIGHT_ATOL:
        raise ValueError("turnover must lie in [0, 1] for long-only portfolios.")
    if rate < 0.0:
        raise ValueError("transaction_cost_rate must be non-negative.")
    cost = rate * turnover_value
    if cost >= 1.0:
        raise ValueError("transaction cost must be less than total wealth.")
    return float(cost)


def net_portfolio_return(gross_return: float, cost_fraction: float) -> float:
    """Combine a simple gross return and cost using exact compounding."""
    gross = _finite_scalar(gross_return, "gross_return")
    cost = _finite_scalar(cost_fraction, "cost_fraction")
    if gross < -1.0:
        raise ValueError("gross_return cannot be below -1 for simple returns.")
    if not 0.0 <= cost < 1.0:
        raise ValueError("cost_fraction must lie in [0, 1).")
    return float((1.0 - cost) * (1.0 + gross) - 1.0)


def update_wealth(
    old_wealth: float,
    gross_return: float,
    cost_fraction: float,
) -> float:
    """Update wealth as ``W' = W * (1-cost) * (1+gross_return)``."""
    wealth = _finite_scalar(old_wealth, "old_wealth")
    if wealth <= 0.0:
        raise ValueError("old_wealth must be strictly positive.")
    return float(wealth * (1.0 + net_portfolio_return(gross_return, cost_fraction)))


def wealth_path(
    gross_returns: VectorLike,
    cost_fractions: VectorLike,
    *,
    initial_wealth: float = 1.0,
) -> np.ndarray:
    """Build a wealth path; element zero is the initial wealth."""
    gross = _as_vector(gross_returns, "gross_returns")
    costs = _as_vector(cost_fractions, "cost_fractions")
    if gross.size != costs.size:
        raise ValueError("gross_returns and cost_fractions must have equal size.")

    path = np.empty(gross.size + 1, dtype=float)
    path[0] = _finite_scalar(initial_wealth, "initial_wealth")
    if path[0] <= 0.0:
        raise ValueError("initial_wealth must be strictly positive.")

    for index, (gross_return, cost_fraction) in enumerate(
        zip(gross, costs, strict=True), start=1
    ):
        path[index] = update_wealth(path[index - 1], gross_return, cost_fraction)
    return path


def _as_vector(values: VectorLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_asset_returns(
    asset_returns: VectorLike,
    *,
    expected_size: int,
) -> np.ndarray:
    returns = _as_vector(asset_returns, "asset_returns")
    if returns.size != expected_size:
        raise ValueError("asset_returns and weights must have equal size.")
    if np.any(returns < -1.0):
        raise ValueError("simple asset returns cannot be below -1.")
    return returns


def _finite_scalar(value: float, name: str) -> float:
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar
