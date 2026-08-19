"""Analyze PPO reward-term scales using only one fold's training data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.evaluation import generate_walk_forward_folds
from portfolio_rl.evaluation.reward_scale import analyze_reward_scale

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--random-portfolios", type=int, default=None)
    args = parser.parse_args()

    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    seed = config["seed"] if args.seed is None else args.seed
    scale_config = config["rl"]["reward_scale"]
    random_portfolios = (
        scale_config["random_portfolios"]
        if args.random_portfolios is None
        else args.random_portfolios
    )
    returns = pd.read_parquet(
        REPO_ROOT / config["data"]["processed_dir"] / "simple_returns.parquet"
    )
    folds = generate_walk_forward_folds(
        returns.index,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    fold = folds[args.fold]
    samples, summary = analyze_reward_scale(
        returns,
        fold,
        static_weights=pd.Series(config["benchmarks"]["static_weights"], dtype=float),
        seed=seed,
        random_portfolios=random_portfolios,
        dirichlet_concentration=scale_config["dirichlet_concentration"],
        cvar_alpha=config["risk"]["cvar_alpha"],
        cvar_window=config["risk"]["cvar_window"],
        transaction_cost_rate=config["costs"]["baseline_bps"] / 10_000.0,
        action_logit_scale=config["rl"]["action_logit_scale"],
    )
    output_dir = (
        REPO_ROOT
        / "outputs"
        / "smoke"
        / "development"
        / f"fold_{args.fold:02d}"
        / f"reward_scale_seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    samples.to_csv(output_dir / "reward_scale_samples.csv", index=False)
    with (output_dir / "reward_scale_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Saved DEVELOPMENT/SMOKE scale artifacts to {output_dir}")


if __name__ == "__main__":
    main()
