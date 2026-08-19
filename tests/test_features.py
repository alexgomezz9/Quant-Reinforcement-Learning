"""Tests for causal, unnormalised market features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from portfolio_rl.features import build_market_features, feature_columns


def make_returns(n_rows: int = 90) -> pd.DataFrame:
    index = pd.date_range("2020-01-02", periods=n_rows, freq="B", name="Date")
    values = np.linspace(-0.01, 0.02, n_rows)
    return pd.DataFrame({"A": values, "B": values[::-1] / 2.0}, index=index)


def test_feature_shape_and_column_order() -> None:
    returns = make_returns()
    features = build_market_features(returns)
    assert features.shape == (31, 8)
    assert features.index[0] == returns.index[59]
    assert features.columns.tolist() == feature_columns(["A", "B"])


def test_known_feature_values_use_window_ending_at_t() -> None:
    returns = make_returns(60)
    features = build_market_features(returns)
    at_t = features.iloc[0]
    assert at_t["A__return_1d"] == pytest.approx(returns["A"].iloc[-1])
    assert at_t["A__log_return_20d"] == pytest.approx(
        np.log1p(returns["A"].iloc[-20:]).sum()
    )
    assert at_t["A__log_return_60d"] == pytest.approx(
        np.log1p(returns["A"]).sum()
    )
    assert at_t["A__volatility_20d"] == pytest.approx(
        returns["A"].iloc[-20:].std(ddof=1)
    )


def test_future_returns_cannot_change_features_at_t() -> None:
    returns = make_returns()
    at_t = returns.index[70]
    expected = build_market_features(returns).loc[at_t]
    altered = returns.copy()
    altered.loc[altered.index > at_t] = 0.75
    actual = build_market_features(altered).loc[at_t]
    pdt.assert_series_equal(expected, actual)


def test_incomplete_warmup_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 60"):
        build_market_features(make_returns(59))


def test_return_of_minus_one_is_rejected_for_log_features() -> None:
    returns = make_returns()
    returns.iloc[0, 0] = -1.0
    with pytest.raises(ValueError, match="greater than -1"):
        build_market_features(returns)


def test_custom_windows_keep_the_declared_column_order() -> None:
    returns = make_returns()
    features = build_market_features(
        returns,
        cumulative_windows=(10, 30),
        volatility_window=15,
    )
    assert features.columns.tolist() == feature_columns(
        ["A", "B"],
        cumulative_windows=(10, 30),
        volatility_window=15,
    )
