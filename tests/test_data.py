"""Offline unit tests for data download and processing functions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from portfolio_rl.data.download import download_ticker
from portfolio_rl.data.process import build_prices


def test_download_ticker_with_mocked_yfinance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.date_range("2024-01-02", periods=3, freq="B", tz="UTC")
    columns = pd.MultiIndex.from_product(
        [["Adj Close", "Close", "Volume"], ["SPY"]]
    )
    downloaded = pd.DataFrame(
        [[100.0, 100.5, 1_000.0], [101.0, 101.5, 1_100.0], [102.0, 102.5, 900.0]],
        index=index,
        columns=columns,
    )

    def fake_download(*args: object, **kwargs: object) -> pd.DataFrame:
        return downloaded.copy()

    monkeypatch.setattr("portfolio_rl.data.download.yf.download", fake_download)
    output = download_ticker("SPY", "2024-01-01", "2024-01-10", tmp_path)
    saved = pd.read_parquet(output)

    assert output == tmp_path / "SPY.parquet"
    assert list(saved.columns) == ["Adj Close", "Close", "Volume"]
    assert isinstance(saved.index, pd.DatetimeIndex)
    assert saved.index.tz is None


def test_download_ticker_empty_response_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "portfolio_rl.data.download.yf.download",
        lambda *args, **kwargs: pd.DataFrame(),
    )
    with pytest.raises(ValueError, match="No data returned"):
        download_ticker("BAD", "2024-01-01", "2024-01-10", tmp_path)


def test_build_prices_aligns_common_dates(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    output = tmp_path / "processed" / "prices.parquet"

    a_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    b_dates = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"])
    pd.DataFrame({"Adj Close": [10.0, 11.0, 12.0]}, index=a_dates).to_parquet(
        raw_dir / "A.parquet"
    )
    pd.DataFrame({"Adj Close": [20.0, 21.0, 22.0]}, index=b_dates).to_parquet(
        raw_dir / "B.parquet"
    )

    prices = build_prices(["A", "B"], raw_dir, output)

    expected_dates = list(pd.to_datetime(["2024-01-03", "2024-01-04"]))
    assert prices.index.tolist() == expected_dates
    assert prices.columns.tolist() == ["A", "B"]
    assert prices.to_numpy().tolist() == [[11.0, 20.0], [12.0, 21.0]]
    assert output.exists()


def test_build_prices_missing_ticker_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="MISSING"):
        build_prices(["MISSING"], tmp_path, tmp_path / "prices.parquet")
