"""Integration checks for locally downloaded market-data artifacts.

Run explicitly after downloading and processing data:

    pytest -o addopts="-v --tb=short" -m integration tests/integration
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PRICES_PATH = REPO_ROOT / "data" / "processed" / "prices.parquet"
RETURNS_PATH = REPO_ROOT / "data" / "processed" / "simple_returns.parquet"
MANIFEST_PATH = REPO_ROOT / "data" / "processed" / "data_manifest.json"

EXPECTED_TICKERS = ["SPY", "EFA", "TLT", "IEF", "GLD", "VNQ", "DBC", "SHV"]
EXPECTED_COMMON_START = pd.Timestamp("2007-01-11")


@pytest.mark.parametrize("ticker", EXPECTED_TICKERS)
def test_raw_artifact_quality(ticker: str) -> None:
    path = RAW_DIR / f"{ticker}.parquet"
    assert path.exists(), f"Missing {path}. Run scripts/download_data.py."
    data = pd.read_parquet(path)
    assert "Adj Close" in data.columns
    assert isinstance(data.index, pd.DatetimeIndex)
    assert not data.index.has_duplicates
    assert data.index.is_monotonic_increasing
    assert data["Adj Close"].notna().all()
    assert (data["Adj Close"] > 0.0).all()


def test_processed_prices_quality() -> None:
    assert PRICES_PATH.exists(), (
        "prices.parquet is missing. Run scripts/build_processed_prices.py."
    )
    prices = pd.read_parquet(PRICES_PATH)
    assert prices.columns.tolist() == EXPECTED_TICKERS
    assert isinstance(prices.index, pd.DatetimeIndex)
    assert prices.index.is_monotonic_increasing
    assert not prices.index.has_duplicates
    assert prices.index[0] >= EXPECTED_COMMON_START
    assert len(prices) >= 4_000
    assert prices.notna().all().all()
    assert (prices > 0.0).all().all()
    raw_indexes = [
        pd.read_parquet(RAW_DIR / f"{ticker}.parquet").index
        for ticker in EXPECTED_TICKERS
    ]
    common_index = raw_indexes[0]
    for index in raw_indexes[1:]:
        common_index = common_index.intersection(index, sort=False)
    assert prices.index.equals(common_index.sort_values())


def test_processed_returns_and_manifest() -> None:
    assert RETURNS_PATH.exists()
    assert MANIFEST_PATH.exists()
    returns = pd.read_parquet(RETURNS_PATH)
    prices = pd.read_parquet(PRICES_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert returns.columns.tolist() == EXPECTED_TICKERS
    assert returns.index.is_monotonic_increasing
    assert not returns.index.has_duplicates
    assert returns.notna().all().all()
    pd.testing.assert_frame_equal(
        returns, prices.pct_change(fill_method=None).dropna()
    )
    assert len(returns) + 1 == manifest["price_observations"]
    assert len(returns) == manifest["return_observations"]
    assert manifest["tickers"] == EXPECTED_TICKERS
    assert manifest["source"] == "Yahoo Finance via yfinance"
    assert manifest["common_period"] == {
        "first_date": prices.index[0].date().isoformat(),
        "last_date": prices.index[-1].date().isoformat(),
    }
    assert manifest["raw_observations"] == {
        ticker: len(pd.read_parquet(RAW_DIR / f"{ticker}.parquet"))
        for ticker in EXPECTED_TICKERS
    }
