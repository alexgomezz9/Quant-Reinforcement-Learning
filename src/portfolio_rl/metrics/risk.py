"""Historical VaR and CVaR under a positive-loss convention.

Inputs are simple returns. They are converted to losses with ``loss = -return``.
``alpha`` is the lower-tail probability, so alpha=0.05 selects the worst 5% of
returns (equivalently, the largest 5% of losses). Larger VaR/CVaR values mean
greater downside risk.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from portfolio_rl.portfolio import VectorLike, validate_weights


def var_historical(returns: pd.Series, alpha: float = 0.05) -> float:
    """Compute historical VaR as a loss at lower-tail probability ``alpha``.

    At least ``ceil(1 / alpha)`` finite observations are required, ensuring
    that the requested tail represents at least one expected observation.
    """
    values = _validated_returns(returns, alpha)
    losses = -values
    return float(np.quantile(losses, 1.0 - alpha))


def cvar_historical(returns: pd.Series, alpha: float = 0.05) -> float:
    """Compute historical CVaR/Expected Shortfall as an average loss.

    The tail contains losses greater than or equal to the historical VaR
    threshold. For a return series with a genuine loss tail, the result is
    positive and grows when those tail losses become more severe.
    """
    values = _validated_returns(returns, alpha)
    losses = -values
    var = float(np.quantile(losses, 1.0 - alpha))
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:  # Defensive: quantile comes from the same sample.
        raise RuntimeError("historical CVaR tail is unexpectedly empty.")
    return float(tail_losses.mean())


def rolling_cvar(
    returns: pd.Series,
    window: int,
    alpha: float = 0.05,
) -> pd.Series:
    """Compute causal rolling CVaR from each trailing historical window.

    The value indexed by t uses the window ending at t. A caller choosing an
    action at t must pass only returns already observable at that time; this
    function never shifts, fetches or appends a future return.
    """
    _validate_alpha(alpha)
    _validate_finite_series(returns)
    minimum = minimum_sample_size(alpha)
    if not isinstance(window, int) or window < minimum:
        raise ValueError(
            f"window must be an integer >= {minimum} for alpha={alpha}."
        )
    if len(returns) < window:
        raise ValueError(
            f"insufficient sample: need at least window={window} observations, "
            f"got {len(returns)}."
        )

    def _cvar_window(values: np.ndarray) -> float:
        losses = -values
        var = np.quantile(losses, 1.0 - alpha)
        return float(losses[losses >= var].mean())

    return returns.rolling(window=window, min_periods=window).apply(
        _cvar_window, raw=True
    )


def portfolio_cvar_historical(
    historical_asset_returns: pd.DataFrame | np.ndarray,
    target_weights: VectorLike,
    alpha: float = 0.05,
) -> float:
    """CVaR of current target weights using only the supplied history.

    This is the reusable mathematical operation for the future reward at time
    t. The caller must supply exactly the historical asset-return rows available
    at t. There is deliberately no argument for the realized t-to-t+1 return.
    """
    weights = validate_weights(target_weights)
    matrix = np.asarray(historical_asset_returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(
            "historical_asset_returns must be a non-empty two-dimensional matrix."
        )
    if matrix.shape[1] != weights.size:
        raise ValueError(
            "historical_asset_returns columns must match target_weights size."
        )
    if not np.isfinite(matrix).all():
        raise ValueError("historical_asset_returns must contain only finite values.")
    if np.any(matrix < -1.0):
        raise ValueError("simple asset returns cannot be below -1.")

    portfolio_returns = pd.Series(matrix @ weights)
    return cvar_historical(portfolio_returns, alpha=alpha)


def minimum_sample_size(alpha: float) -> int:
    """Minimum sample giving at least one expected observation in the tail."""
    _validate_alpha(alpha)
    return ceil(1.0 / alpha)


def _validated_returns(returns: pd.Series, alpha: float) -> np.ndarray:
    _validate_alpha(alpha)
    _validate_finite_series(returns)
    minimum = minimum_sample_size(alpha)
    if len(returns) < minimum:
        raise ValueError(
            f"insufficient sample for alpha={alpha}: need at least {minimum} "
            f"observations, got {len(returns)}."
        )
    values = returns.to_numpy(dtype=float)
    if np.any(values < -1.0):
        raise ValueError("simple returns cannot be below -1.")
    return values


def _validate_finite_series(returns: pd.Series) -> None:
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series.")
    if returns.empty:
        raise ValueError("returns series is empty.")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns must contain only finite values; NaN is not allowed.")


def _validate_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
