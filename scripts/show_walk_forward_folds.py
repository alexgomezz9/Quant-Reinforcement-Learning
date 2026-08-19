"""Generate and export the real calendar-based walk-forward fold table."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.evaluation import folds_to_frame, generate_walk_forward_folds

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    returns = pd.read_parquet(
        REPO_ROOT / config["data"]["processed_dir"] / "simple_returns.parquet"
    )
    walk_forward = config["walk_forward"]
    folds = generate_walk_forward_folds(
        returns.index,
        train_years=walk_forward["train_years"],
        validation_years=walk_forward["validation_years"],
        test_years=walk_forward["test_years"],
        slide_years=walk_forward["slide_years"],
        context_window=config["features"]["lookback_window"],
    )
    table = folds_to_frame(folds)
    output_path = REPO_ROOT / "outputs" / "reports" / "walk_forward_folds.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved {len(table)} folds to {output_path}")


if __name__ == "__main__":
    main()
