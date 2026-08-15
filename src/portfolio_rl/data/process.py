"""
Build the aligned price matrix from individual raw parquet files.

Reads data/raw/<TICKER>.parquet for each ticker, extracts the Adj Close column,
joins them on dates that are common to all tickers (inner join), and saves the
result to data/processed/prices.parquet.

Why inner join?
    In a real portfolio you cannot rebalance on a day where any asset lacks a
    price. Inner join ensures every row is fully populated with no imputation.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Column in the raw parquet that holds the adjusted closing price.
ADJ_CLOSE_COL = "Adj Close"


def build_prices(
    tickers: list[str],
    raw_dir: Path | str,
    output_path: Path | str,
) -> pd.DataFrame:
    """Align Adj Close prices for all tickers and save to parquet.

    Parameters
    ----------
    tickers:
        List of ticker symbols to include, e.g. ["SPY", "GLD", "SHV"].
    raw_dir:
        Directory containing one <TICKER>.parquet file per ticker.
    output_path:
        Destination path for the processed prices.parquet file.

    Returns
    -------
    pd.DataFrame
        DataFrame with shape (n_dates, n_tickers), DatetimeIndex, no NaNs.

    Raises
    ------
    FileNotFoundError
        If a raw parquet file is missing for any ticker.
    ValueError
        If the resulting aligned DataFrame is empty or contains NaNs.
    """
    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.Series] = []

    for ticker in tickers:
        parquet_path = raw_dir / f"{ticker}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Raw data not found for '{ticker}' at {parquet_path}. "
                "Run scripts/download_data.py first."
            )

        df = pd.read_parquet(parquet_path, columns=[ADJ_CLOSE_COL])

        # Flatten MultiIndex columns if present (yfinance artifact)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        series = df[ADJ_CLOSE_COL].rename(ticker)
        series.index = pd.to_datetime(series.index).tz_localize(None)
        _validate_price_series(series, ticker)
        frames.append(series)

        logger.info(
            "Loaded %-4s  %d rows, from %s to %s",
            ticker,
            len(series),
            series.index[0].date(),
            series.index[-1].date(),
        )

    # Inner join: keep only dates present in ALL tickers.
    prices = pd.concat(frames, axis=1, join="inner")
    prices.index.name = "Date"
    prices.sort_index(inplace=True)

    validate_price_matrix(prices, tickers)

    prices.to_parquet(output_path)

    logger.info(
        "Saved prices.parquet → %s | shape: %s | %s → %s",
        output_path,
        prices.shape,
        prices.index[0].date(),
        prices.index[-1].date(),
    )
    return prices


def validate_price_matrix(prices: pd.DataFrame, tickers: list[str]) -> None:
    """Validate ordering, schema and numerical quality of aligned prices."""
    if prices.empty:
        raise ValueError("Aligned price DataFrame is empty. Check date ranges.")
    if prices.columns.tolist() != tickers:
        raise ValueError(
            f"Price columns {prices.columns.tolist()} do not match {tickers}."
        )
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Price index must be a DatetimeIndex.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price dates must be sorted in increasing order.")
    if prices.index.has_duplicates:
        raise ValueError("Price dates must not contain duplicates.")
    if prices.isna().any().any():
        raise ValueError("Aligned prices must not contain NaN values.")
    if not (prices > 0.0).all().all():
        raise ValueError("Aligned prices must be strictly positive.")


def write_data_manifest(
    *,
    tickers: list[str],
    raw_dir: Path | str,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    requested_start: str,
    requested_end_exclusive: str,
    price_field: str,
    output_path: Path | str,
) -> dict[str, object]:
    """Write a compact JSON manifest for the processed dataset."""
    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    raw_rows: dict[str, int] = {}
    modification_times: list[float] = []
    for ticker in tickers:
        raw_path = raw_dir / f"{ticker}.parquet"
        raw_rows[ticker] = len(pd.read_parquet(raw_path, columns=[price_field]))
        modification_times.append(raw_path.stat().st_mtime)

    download_date = datetime.fromtimestamp(
        max(modification_times), tz=timezone.utc
    ).date()
    manifest: dict[str, object] = {
        "schema_version": 1,
        "source": "Yahoo Finance via yfinance",
        "download_date_utc": download_date.isoformat(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": tickers,
        "price_field": price_field,
        "requested_period": {
            "start_inclusive": requested_start,
            "end_exclusive": requested_end_exclusive,
        },
        "common_period": {
            "first_date": prices.index[0].date().isoformat(),
            "last_date": prices.index[-1].date().isoformat(),
        },
        "price_observations": len(prices),
        "return_observations": len(returns),
        "raw_observations": raw_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logger.info("Saved data manifest → %s", output_path)
    return manifest


def _validate_price_series(series: pd.Series, ticker: str) -> None:
    if series.empty:
        raise ValueError(f"{ticker}: adjusted-close series is empty.")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError(f"{ticker}: index must be a DatetimeIndex.")
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"{ticker}: dates must be sorted in increasing order.")
    if series.index.has_duplicates:
        raise ValueError(f"{ticker}: dates must not contain duplicates.")
    if series.isna().any():
        raise ValueError(f"{ticker}: adjusted prices contain NaN values.")
    if not (series > 0.0).all():
        raise ValueError(f"{ticker}: adjusted prices must be strictly positive.")
