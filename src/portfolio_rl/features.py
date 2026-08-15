"""Causal, unnormalised market features for the portfolio environment.

Every output row dated ``t`` uses only simple asset returns whose timestamps
are at or before ``t``. No statistic is fitted on the complete dataset.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

FEATURE_SUFFIXES: tuple[str, ...] = (
    "return_1d",
    "log_return_20d",
    "log_return_60d",
    "volatility_20d",
)


def feature_columns(
    tickers: Sequence[str],
    *,
    cumulative_windows: tuple[int, int] = (20, 60),
    volatility_window: int = 20,
) -> list[str]:
    """Return the stable ticker-major feature-column order."""
    short_window, long_window = cumulative_windows
    suffixes = (
        "return_1d",
        f"log_return_{short_window}d",
        f"log_return_{long_window}d",
        f"volatility_{volatility_window}d",
    )
    return [f"{ticker}__{suffix}" for ticker in tickers for suffix in suffixes]


def build_market_features(
    asset_returns: pd.DataFrame,
    *,
    cumulative_windows: tuple[int, int] = (20, 60),
    volatility_window: int = 20,
) -> pd.DataFrame:
    """Build four causal features per asset from simple daily returns.

    The cumulative features are sums of ``log1p(simple_return)`` over 20 and
    60 observed sessions. Realised volatility is the sample standard deviation
    (``ddof=1``) of simple returns over 20 sessions and is not annualised.
    Rows before the complete 60-session warm-up are omitted.
    """
    _validate_returns(asset_returns)
    short_window, long_window = cumulative_windows
    windows = (short_window, long_window, volatility_window)
    if any(not isinstance(window, int) or window < 2 for window in windows):
        raise ValueError("feature windows must be integers >= 2.")
    if short_window >= long_window:
        raise ValueError("cumulative windows must be strictly increasing.")
    required_history = max(windows)
    if len(asset_returns) < required_history:
        raise ValueError(
            f"at least {required_history} return observations are required."
        )

    log_returns = np.log1p(asset_returns)
    features: dict[str, pd.Series] = {}
    for ticker in asset_returns.columns:
        simple = asset_returns[ticker]
        log = log_returns[ticker]
        features[f"{ticker}__return_1d"] = simple
        features[f"{ticker}__log_return_{short_window}d"] = log.rolling(
            short_window, min_periods=short_window
        ).sum()
        features[f"{ticker}__log_return_{long_window}d"] = log.rolling(
            long_window, min_periods=long_window
        ).sum()
        features[f"{ticker}__volatility_{volatility_window}d"] = simple.rolling(
            volatility_window, min_periods=volatility_window
        ).std(ddof=1)

    result = pd.DataFrame(features, index=asset_returns.index).dropna()
    result.index.name = asset_returns.index.name or "Date"
    expected_columns = feature_columns(
        asset_returns.columns.astype(str),
        cumulative_windows=cumulative_windows,
        volatility_window=volatility_window,
    )
    if result.columns.tolist() != expected_columns:
        raise RuntimeError("feature column order is inconsistent.")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("computed features must contain only finite values.")
    return result


def _validate_returns(asset_returns: pd.DataFrame) -> None:
    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("asset_returns must be a pandas DataFrame.")
    if asset_returns.empty or asset_returns.shape[1] == 0:
        raise ValueError("asset_returns must be non-empty.")
    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise ValueError("asset_returns index must be a DatetimeIndex.")
    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("asset return dates must be sorted in increasing order.")
    if asset_returns.index.has_duplicates or asset_returns.columns.has_duplicates:
        raise ValueError("asset return dates and columns must not contain duplicates.")
    values = asset_returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("asset_returns must contain only finite values.")
    if np.any(values <= -1.0):
        raise ValueError("feature log-returns require simple returns greater than -1.")
