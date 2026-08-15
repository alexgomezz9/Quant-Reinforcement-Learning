"""Train and evaluate one explicitly labelled PPO development smoke run."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Literal

import gymnasium
import pandas as pd
import stable_baselines3
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.agents import (
    PPOHyperparameters,
    create_ppo_model,
    evaluate_policy_deterministic,
    fold_episode_bounds,
    make_fold_env,
    model_parameters_are_finite,
    train_ppo,
    trajectory_diagnostics,
    trajectory_metrics,
)
from portfolio_rl.benchmarks import (
    buy_and_hold_equal_weight,
    daily_equal_weight,
    daily_static_allocation,
)
from portfolio_rl.evaluation import (
    WalkForwardFold,
    benchmark_metrics,
    generate_walk_forward_folds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def main() -> None:
    args = _parse_args()
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    seed = config["seed"] if args.seed is None else args.seed
    total_timesteps = (
        config["rl"]["ppo_smoke"]["total_timesteps"]
        if args.timesteps is None
        else args.timesteps
    )
    if args.evaluation_split == "test" and not args.allow_test_evaluation:
        raise ValueError(
            "test evaluation requires --allow-test-evaluation; never use it "
            "for lambda or hyperparameter selection."
        )

    returns = pd.read_parquet(
        REPO_ROOT / config["data"]["processed_dir"] / "simple_returns.parquet"
    )
    folds = generate_walk_forward_folds(
        returns.index,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    if not 0 <= args.fold < len(folds):
        raise ValueError(f"fold must be between 0 and {len(folds) - 1}.")
    fold = folds[args.fold]
    environment_kwargs = {
        "reward_mode": args.reward_mode,
        "cvar_lambda": args.cvar_lambda,
        "cvar_alpha": config["risk"]["cvar_alpha"],
        "cvar_window": config["risk"]["cvar_window"],
        "transaction_cost_rate": config["costs"]["baseline_bps"] / 10_000.0,
        "action_logit_scale": config["rl"]["action_logit_scale"],
    }
    train_env = make_fold_env(returns, fold, "train", **environment_kwargs)
    ppo_config = config["rl"]["ppo_smoke"]
    hyperparameters = PPOHyperparameters(
        learning_rate=ppo_config["learning_rate"],
        n_steps=ppo_config["n_steps"],
        batch_size=ppo_config["batch_size"],
        n_epochs=ppo_config["n_epochs"],
        gamma=ppo_config["gamma"],
        gae_lambda=ppo_config["gae_lambda"],
        clip_range=ppo_config["clip_range"],
        ent_coef=ppo_config["ent_coef"],
        vf_coef=ppo_config["vf_coef"],
        max_grad_norm=ppo_config["max_grad_norm"],
        policy_net_arch=tuple(ppo_config["policy_net_arch"]),
        device=ppo_config["device"],
    )
    output_dir = _output_directory(
        fold=args.fold,
        reward_mode=args.reward_mode,
        cvar_lambda=args.cvar_lambda,
        seed=seed,
        timesteps=total_timesteps,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model = create_ppo_model(train_env, seed=seed, hyperparameters=hyperparameters)
    training_seconds = train_ppo(model, total_timesteps=total_timesteps)
    if not model_parameters_are_finite(model):
        raise RuntimeError("PPO training produced a non-finite policy parameter.")
    model.save(output_dir / "ppo_model")

    evaluation_env = make_fold_env(
        returns, fold, args.evaluation_split, **environment_kwargs
    )
    trajectory = evaluate_policy_deterministic(model, evaluation_env, seed=seed)
    repeat_env = make_fold_env(returns, fold, args.evaluation_split, **environment_kwargs)
    repeated = evaluate_policy_deterministic(model, repeat_env, seed=seed)
    pd.testing.assert_frame_equal(trajectory, repeated, check_exact=True)
    trajectory.to_csv(output_dir / f"{args.evaluation_split}_trajectory.csv")

    ppo_metrics = trajectory_metrics(
        trajectory,
        alpha=config["risk"]["cvar_alpha"],
    )
    diagnostics = trajectory_diagnostics(trajectory, returns.columns.tolist())
    comparison = _benchmark_comparison(
        returns,
        fold=fold,
        split=args.evaluation_split,
        config=config,
        ppo_metrics=ppo_metrics,
    )
    comparison.to_csv(output_dir / f"{args.evaluation_split}_metrics.csv")
    _write_json(output_dir / "diagnostics.json", diagnostics)

    train_start, train_end = fold_episode_bounds(returns.index, fold, "train")
    evaluation_start, evaluation_end = fold_episode_bounds(
        returns.index, fold, args.evaluation_split
    )
    run_summary = {
        "label": "DEVELOPMENT_SMOKE_NOT_FINAL",
        "versions": {
            "python": platform.python_version(),
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
        },
        "fold": args.fold,
        "reward_mode": args.reward_mode,
        "cvar_lambda": args.cvar_lambda,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "training_seconds": training_seconds,
        "hyperparameters": hyperparameters.to_dict(),
        "train_scored_start": train_start.date().isoformat(),
        "train_scored_end": train_end.date().isoformat(),
        "evaluation_split": args.evaluation_split,
        "evaluation_start": evaluation_start.date().isoformat(),
        "evaluation_end": evaluation_end.date().isoformat(),
        "test_evaluated": args.evaluation_split == "test",
        "selection_data": "validation only",
        "deterministic_evaluation_repeat_exact": True,
        "model_parameters_finite": True,
        "ppo_metrics": ppo_metrics,
        "output_dir": str(output_dir.relative_to(REPO_ROOT)),
    }
    _write_json(output_dir / "run_summary.json", run_summary)
    print(json.dumps(run_summary, indent=2, sort_keys=True))
    print(f"Saved DEVELOPMENT/SMOKE PPO artifacts to {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--reward-mode", choices=["baseline", "risk_aware"], default="baseline"
    )
    parser.add_argument("--cvar-lambda", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument(
        "--evaluation-split",
        choices=["validation", "test"],
        default="validation",
    )
    parser.add_argument("--allow-test-evaluation", action="store_true")
    return parser.parse_args()


def _benchmark_comparison(
    returns: pd.DataFrame,
    *,
    fold: WalkForwardFold,
    split: Literal["validation", "test"],
    config: dict[str, Any],
    ppo_metrics: dict[str, float | int],
) -> pd.DataFrame:
    start, end = fold_episode_bounds(returns.index, fold, split)
    evaluation_returns = returns.loc[start:end]
    rate = config["costs"]["baseline_bps"] / 10_000.0
    static_weights = pd.Series(
        config["benchmarks"]["static_weights"], dtype=float
    )
    results = {
        "ppo": ppo_metrics,
        "equal_weight_daily": benchmark_metrics(
            daily_equal_weight(evaluation_returns, transaction_cost_rate=rate)
        ),
        "buy_and_hold_equal_weight": benchmark_metrics(
            buy_and_hold_equal_weight(evaluation_returns, transaction_cost_rate=rate)
        ),
        "static_allocation_daily": benchmark_metrics(
            daily_static_allocation(
                evaluation_returns,
                static_weights,
                transaction_cost_rate=rate,
            )
        ),
    }
    return pd.DataFrame.from_dict(results, orient="index")


def _output_directory(
    *,
    fold: int,
    reward_mode: str,
    cvar_lambda: float,
    seed: int,
    timesteps: int,
) -> Path:
    lambda_label = format(cvar_lambda, ".6g").replace(".", "p")
    return (
        REPO_ROOT
        / "outputs"
        / "smoke"
        / "development"
        / f"fold_{fold:02d}"
        / f"{reward_mode}_lambda_{lambda_label}_seed_{seed}_steps_{timesteps}"
    )


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
