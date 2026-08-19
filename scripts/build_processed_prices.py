"""
CLI script: Build data/processed/prices.parquet from raw parquet files.

Usage
-----
    python scripts/build_processed_prices.py

Run from the repository root with the venv activated.
Requires data/raw/<TICKER>.parquet to exist for all tickers in default.yaml.
Run scripts/download_data.py first if needed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.data.process import build_prices, write_data_manifest
from portfolio_rl.metrics.returns import simple_returns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def main() -> None:
    with CONFIG_PATH.open() as f:
        cfg = yaml.safe_load(f)

    tickers: list[str] = cfg["universe"]["tickers"]
    raw_dir = REPO_ROOT / cfg["data"]["raw_dir"]
    output_path = REPO_ROOT / cfg["data"]["processed_dir"] / "prices.parquet"

    prices = build_prices(tickers, raw_dir, output_path)
    returns = simple_returns(prices)
    returns_path = output_path.parent / "simple_returns.parquet"
    returns.to_parquet(returns_path)
    logging.info("Saved simple returns → %s | shape: %s", returns_path, returns.shape)

    write_data_manifest(
        tickers=tickers,
        raw_dir=raw_dir,
        prices=prices,
        returns=returns,
        requested_start=cfg["data"]["start_date"],
        requested_end_exclusive=cfg["data"]["end_date"],
        price_field=cfg["data"]["price_field"],
        output_path=output_path.parent / "data_manifest.json",
    )


if __name__ == "__main__":
    main()
