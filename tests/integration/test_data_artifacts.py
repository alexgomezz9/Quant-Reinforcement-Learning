"""Integration checks for locally downloaded market-data artifacts.

Run explicitly after downloading and processing data:

    pytest -o addopts="-v --tb=short" -m integration tests/integration
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PRICES_PATH = REPO_ROOT / "data" / "processed" / "prices.parquet"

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
