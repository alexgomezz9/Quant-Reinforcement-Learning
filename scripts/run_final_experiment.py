"""Freeze, execute and summarise the definitive walk-forward PPO experiment.

The manifest is deliberately created in a separate command before this runner
is allowed to load test return values. Completed runs are resumable; a run is
considered complete only when its atomic ``run_summary.json`` exists and
matches the frozen manifest digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
    benchmark_metrics,
    generate_walk_forward_folds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
FINAL_ROOT = REPO_ROOT / "outputs" / "experiments" / "final"
MANIFEST_PATH = FINAL_ROOT / "experiment_manifest.json"
RUN_METRIC_COLUMNS = [
    "cumulative_return",
    "annualised_return",
    "annualised_volatility",
    "sharpe_ratio_rf0",
    "sortino_ratio_rf0",
    "max_drawdown",
    "var_loss",
    "cvar_loss_top_k",
    "total_turnover",
    "total_cost_paid",
    "final_wealth",
    "final_wealth_without_costs",
    "cost_impact_on_final_wealth",
]
IMPLEMENTATION_FILES = [
    "configs/default.yaml",
    "scripts/run_final_experiment.py",
    "src/portfolio_rl/agents/ppo.py",
    "src/portfolio_rl/env/portfolio_env.py",
    "src/portfolio_rl/evaluation/reporting.py",
    "src/portfolio_rl/evaluation/walk_forward.py",
    "src/portfolio_rl/benchmarks/strategies.py",
    "src/portfolio_rl/metrics/returns.py",
    "src/portfolio_rl/metrics/risk.py",
    "src/portfolio_rl/portfolio.py",
]


def main() -> None:
    args = _parse_args()
    if args.freeze_manifest:
        manifest = freeze_manifest()
        _print_frozen_confirmation(manifest)
        return
    if args.run:
        run_experiment(jobs=args.jobs)
        return
    if args.summarize:
        summarize_experiment()
        return
    raise RuntimeError("one operation must be selected")


def freeze_manifest() -> dict[str, Any]:
    """Write the immutable protocol using only the return calendar, not values."""
    config = _load_config()
    final = config["rl"]["ppo_final"]
    _validate_final_config(final)
    # Reading no data columns recovers only the DatetimeIndex. Test outcomes
    # are not loaded or evaluated during protocol freezing.
    dates = pd.read_parquet(_returns_path(config), columns=[]).index
    folds = generate_walk_forward_folds(
        dates,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    if len(folds) != 12:
        raise RuntimeError(f"expected 12 complete folds, found {len(folds)}")

    protocol = {
        "label": "FINAL_OOS_FROZEN_BEFORE_TEST",
        "policy": "MlpPolicy",
        "policy_net_arch": final["policy_net_arch"],
        "learning_rate": final["learning_rate"],
        "n_steps": final["n_steps"],
        "batch_size": final["batch_size"],
        "n_epochs": final["n_epochs"],
        "gamma": final["gamma"],
        "gae_lambda": final["gae_lambda"],
        "clip_range": final["clip_range"],
        "ent_coef": final["ent_coef"],
        "vf_coef": final["vf_coef"],
        "max_grad_norm": final["max_grad_norm"],
        "total_timesteps": final["total_timesteps"],
        "device": final["device"],
        "action_logit_scale": config["rl"]["action_logit_scale"],
        "transaction_cost_bps": config["costs"]["baseline_bps"],
        "cvar_alpha": config["risk"]["cvar_alpha"],
        "cvar_window": config["risk"]["cvar_window"],
        "observation_normalization": final["observation_normalization"],
        "reward_normalization": final["reward_normalization"],
        "seeds": final["seeds"],
        "variants": final["variants"],
        "walk_forward": config["walk_forward"],
        "warmup_sessions": config["features"]["lookback_window"],
        "validation_role": "diagnostic_only_no_selection",
        "test_policy": "deterministic_once_no_selection",
        "cross_fold_initialization": "independent_new_model",
        "benchmark_names": [
            "equal_weight_daily",
            "buy_and_hold_equal_weight",
            "static_allocation_daily",
        ],
        "static_weights": config["benchmarks"]["static_weights"],
    }
    fold_records = [fold.to_record() for fold in folds]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "FROZEN_BEFORE_OOS_TEST",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "test_values_loaded_during_freeze": False,
        "expected_folds": 12,
        "expected_variants": 3,
        "expected_seeds": 3,
        "expected_trainings": 108,
        "protocol": protocol,
        "folds": fold_records,
        "data": {
            "returns_path": str(_returns_path(config).relative_to(REPO_ROOT)),
            "returns_sha256": _sha256_file(_returns_path(config)),
            "calendar_observations": len(dates),
            "calendar_start": dates.min().date().isoformat(),
            "calendar_end": dates.max().date().isoformat(),
        },
        "implementation_sha256": {
            path: _sha256_file(REPO_ROOT / path) for path in IMPLEMENTATION_FILES
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "git_head": _git_head(),
    }
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        existing = _read_json(MANIFEST_PATH)
        if existing != manifest:
            raise RuntimeError(
                "a frozen manifest already exists; refusing to overwrite it"
            )
        return existing
    _write_json_atomic(MANIFEST_PATH, manifest)
    return manifest


def run_experiment(*, jobs: int) -> None:
    """Execute all missing frozen runs, then build definitive summaries."""
    manifest = _load_and_verify_manifest()
    _print_frozen_confirmation(manifest)
    print("Manifest verified. Test-period values may now be loaded.", flush=True)
    config = _load_config()
    returns = pd.read_parquet(_returns_path(config))
    folds = generate_walk_forward_folds(
        returns.index,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    if [fold.to_record() for fold in folds] != manifest["folds"]:
        raise RuntimeError("generated folds differ from the frozen manifest")

    tasks = [
        {
            "fold": fold.fold,
            "variant": variant,
            "seed": seed,
            "manifest_sha256": manifest["manifest_sha256"],
        }
        for fold in folds
        for variant in manifest["protocol"]["variants"]
        for seed in manifest["protocol"]["seeds"]
    ]
    if len(tasks) != manifest["expected_trainings"]:
        raise RuntimeError("run matrix does not contain exactly 108 trainings")

    completed = []
    pending = []
    for task in tasks:
        summary_path = _run_dir(task) / "run_summary.json"
        if summary_path.exists():
            summary = _read_json(summary_path)
            if (
                summary.get("status") == "COMPLETE"
                and summary.get("manifest_sha256") == manifest["manifest_sha256"]
            ):
                completed.append(summary)
                continue
        pending.append(task)

    started = time.perf_counter()
    status = {
        "status": "RUNNING",
        "manifest_sha256": manifest["manifest_sha256"],
        "started_at_utc": datetime.now(UTC).isoformat(),
        "jobs": jobs,
        "completed_before_resume": len(completed),
        "pending_at_start": len(pending),
        "total_expected": len(tasks),
    }
    _write_json_atomic(FINAL_ROOT / "execution_status.json", status)
    print(
        f"Starting/resuming {len(pending)} runs with {jobs} workers "
        f"({len(completed)} already complete).",
        flush=True,
    )
    if jobs == 1:
        for task in pending:
            summary = _execute_one_run(task)
            completed.append(summary)
            _progress(len(completed), len(tasks), summary)
    else:
        context = __import__("multiprocessing").get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as executor:
            futures = {executor.submit(_execute_one_run, task): task for task in pending}
            for future in as_completed(futures):
                summary = future.result()
                completed.append(summary)
                _progress(len(completed), len(tasks), summary)

    elapsed = time.perf_counter() - started
    status.update(
        {
            "status": "TRAININGS_COMPLETE",
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "execution_seconds_this_invocation": elapsed,
            "completed_runs": len(completed),
        }
    )
    _write_json_atomic(FINAL_ROOT / "execution_status.json", status)
    summarize_experiment()


def _execute_one_run(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)
    config = _load_config()
    manifest = _load_and_verify_manifest()
    returns = pd.read_parquet(_returns_path(config))
    folds = generate_walk_forward_folds(
        returns.index,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    fold = folds[int(task["fold"])]
    variant = task["variant"]
    seed = int(task["seed"])
    final = config["rl"]["ppo_final"]
    hyperparameters = PPOHyperparameters(
        learning_rate=final["learning_rate"],
        n_steps=final["n_steps"],
        batch_size=final["batch_size"],
        n_epochs=final["n_epochs"],
        gamma=final["gamma"],
        gae_lambda=final["gae_lambda"],
        clip_range=final["clip_range"],
        ent_coef=final["ent_coef"],
        vf_coef=final["vf_coef"],
        max_grad_norm=final["max_grad_norm"],
        policy_net_arch=tuple(final["policy_net_arch"]),
        device=final["device"],
    )
    env_kwargs = {
        "reward_mode": variant["reward_mode"],
        "cvar_lambda": float(variant["cvar_lambda"]),
        "cvar_alpha": config["risk"]["cvar_alpha"],
        "cvar_window": config["risk"]["cvar_window"],
        "transaction_cost_rate": config["costs"]["baseline_bps"] / 10_000.0,
        "action_logit_scale": config["rl"]["action_logit_scale"],
    }
    output_dir = _run_dir(task)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = create_ppo_model(
        make_fold_env(returns, fold, "train", **env_kwargs),
        seed=seed,
        hyperparameters=hyperparameters,
    )
    training_seconds = train_ppo(model, total_timesteps=final["total_timesteps"])
    if not model_parameters_are_finite(model):
        raise RuntimeError(f"non-finite model parameters for {task}")
    model.save(output_dir / "ppo_model")

    trajectories: dict[str, pd.DataFrame] = {}
    metrics: dict[str, dict[str, float | int]] = {}
    diagnostics: dict[str, dict[str, object]] = {}
    for split in ("validation", "test"):
        env = make_fold_env(returns, fold, split, **env_kwargs)
        trajectory = evaluate_policy_deterministic(model, env, seed=seed)
        trajectory.insert(
            trajectory.columns.get_loc("cvar") + 1,
            "cvar_reward_term",
            float(variant["cvar_lambda"]) * trajectory["cvar"],
        )
        trajectory.to_csv(output_dir / f"{split}_trajectory.csv")
        trajectories[split] = trajectory
        metrics[split] = trajectory_metrics(
            trajectory, alpha=config["risk"]["cvar_alpha"]
        )
        diagnostics[split] = trajectory_diagnostics(
            trajectory, returns.columns.tolist()
        )
    _validate_run_trajectory(trajectories["test"], fold)
    train_start, train_end = fold_episode_bounds(returns.index, fold, "train")
    summary = {
        "status": "COMPLETE",
        "label": "FINAL_OOS_NO_POST_TEST_TUNING",
        "manifest_sha256": manifest["manifest_sha256"],
        "fold": fold.fold,
        "variant": variant["name"],
        "reward_mode": variant["reward_mode"],
        "cvar_lambda": float(variant["cvar_lambda"]),
        "seed": seed,
        "total_timesteps": final["total_timesteps"],
        "training_seconds": training_seconds,
        "train_scored_start": train_start.date().isoformat(),
        "train_scored_end": train_end.date().isoformat(),
        "validation_start": fold.validation_start.date().isoformat(),
        "validation_end": fold.validation_end.date().isoformat(),
        "test_start": fold.test_start.date().isoformat(),
        "test_end": fold.test_end.date().isoformat(),
        "test_evaluation_deterministic": True,
        "model_parameters_finite": True,
        "validation_metrics": metrics["validation"],
        "test_metrics": metrics["test"],
        "validation_diagnostics": diagnostics["validation"],
        "test_diagnostics": diagnostics["test"],
        "output_dir": str(output_dir.relative_to(REPO_ROOT)),
    }
    _write_json_atomic(output_dir / "run_summary.json", summary)
    return summary


def summarize_experiment() -> None:
    """Build all final OOS tables, diagnostics and publication figures."""
    manifest = _load_and_verify_manifest()
    config = _load_config()
    summaries = _load_all_run_summaries(manifest)
    run_metrics = _run_metrics_frame(summaries)
    run_metrics.to_csv(FINAL_ROOT / "run_metrics.csv", index=False)
    fold_summary = _fold_summary(run_metrics)
    fold_summary.to_csv(FINAL_ROOT / "fold_summary.csv", index=False)

    returns = pd.read_parquet(_returns_path(config))
    folds = generate_walk_forward_folds(
        returns.index,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    benchmark_metrics_frame, benchmark_daily, benchmark_weights = _benchmarks(
        returns, folds, config
    )
    benchmark_metrics_frame.to_csv(
        FINAL_ROOT / "benchmark_fold_metrics.csv", index=False
    )

    ppo_daily, weights = _load_ppo_daily_and_weights(summaries)
    daily = pd.concat([ppo_daily, benchmark_daily], ignore_index=True)
    daily = _add_concatenated_wealth(daily)
    daily.to_csv(FINAL_ROOT / "daily_oos_returns.csv", index=False)
    all_weights = pd.concat([weights, benchmark_weights], ignore_index=True)
    all_weights.to_csv(FINAL_ROOT / "portfolio_weights.csv", index=False)

    aggregate = pd.concat(
        [
            _aggregate_fold_distributions(fold_summary),
            _aggregate_benchmark_distributions(benchmark_metrics_frame),
        ],
        ignore_index=True,
    )
    aggregate.to_csv(FINAL_ROOT / "aggregate_summary.csv", index=False)
    concatenated = _concatenated_metrics(daily, config["risk"]["cvar_alpha"])
    concatenated.to_csv(FINAL_ROOT / "concatenated_oos_metrics.csv", index=False)
    pairwise = _pairwise_differences(run_metrics, benchmark_metrics_frame)
    pairwise.to_csv(FINAL_ROOT / "pairwise_differences.csv", index=False)
    allocation = _allocation_summary(all_weights)
    allocation.to_csv(FINAL_ROOT / "allocation_summary.csv", index=False)
    seed_summary = _seed_summary(concatenated)
    seed_summary.to_csv(FINAL_ROOT / "seed_summary.csv", index=False)
    anomalies = _anomaly_report(run_metrics, summaries)
    _write_json_atomic(FINAL_ROOT / "anomaly_report.json", anomalies)
    _write_chart_map()
    _make_figures(daily, run_metrics, benchmark_metrics_frame, concatenated, allocation)

    status_path = FINAL_ROOT / "execution_status.json"
    status = _read_json(status_path) if status_path.exists() else {}
    status.update(
        {
            "status": "COMPLETE",
            "completed_runs": len(summaries),
            "summaries_generated_at_utc": datetime.now(UTC).isoformat(),
            "final_artifact_validation": "pending_external_QA",
        }
    )
    _write_json_atomic(status_path, status)
    print(f"Generated definitive outputs in {FINAL_ROOT}", flush=True)


def _benchmarks(returns: pd.DataFrame, folds: list[Any], config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    weight_frames: list[pd.DataFrame] = []
    rate = config["costs"]["baseline_bps"] / 10_000.0
    static = pd.Series(config["benchmarks"]["static_weights"], dtype=float)
    for fold in folds:
        test_returns = returns.loc[fold.test_start : fold.test_end]
        results = {
            "equal_weight_daily": daily_equal_weight(test_returns, transaction_cost_rate=rate),
            "buy_and_hold_equal_weight": buy_and_hold_equal_weight(test_returns, transaction_cost_rate=rate),
            "static_allocation_daily": daily_static_allocation(test_returns, static, transaction_cost_rate=rate),
        }
        for strategy, trajectory in results.items():
            row = {"fold": fold.fold, "strategy": strategy, "seed": np.nan}
            row.update(benchmark_metrics(trajectory, alpha=config["risk"]["cvar_alpha"]))
            metric_rows.append(row)
            frame = trajectory.reset_index().rename(columns={trajectory.index.name or "index": "period_end"})
            frame.insert(0, "period_start", _period_starts(returns.index, frame["period_end"]))
            frame.insert(0, "fold", fold.fold)
            frame.insert(1, "strategy", strategy)
            frame.insert(2, "seed", np.nan)
            frame["reward"] = frame["net_return"]
            frame["cvar"] = np.nan
            frame["cvar_reward_term"] = np.nan
            daily_frames.append(frame)
            weight_columns = [column for column in frame if column.startswith("weight_")]
            weight_frames.append(frame[["fold", "strategy", "seed", "period_start", "period_end", *weight_columns]])
    return pd.DataFrame(metric_rows), pd.concat(daily_frames, ignore_index=True), pd.concat(weight_frames, ignore_index=True)


def _load_ppo_daily_and_weights(summaries: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_frames: list[pd.DataFrame] = []
    weight_frames: list[pd.DataFrame] = []
    for summary in summaries:
        path = REPO_ROOT / summary["output_dir"] / "test_trajectory.csv"
        frame = pd.read_csv(path, parse_dates=["Date", "period_start"])
        frame = frame.rename(columns={"Date": "period_end"})
        frame.insert(0, "fold", summary["fold"])
        frame.insert(1, "strategy", summary["variant"])
        frame.insert(2, "seed", summary["seed"])
        daily_frames.append(frame)
        weight_columns = [column for column in frame if column.startswith("weight_") and not column.startswith("weight_without")]
        weight_frames.append(frame[["fold", "strategy", "seed", "period_start", "period_end", *weight_columns]])
    return pd.concat(daily_frames, ignore_index=True), pd.concat(weight_frames, ignore_index=True)


def _add_concatenated_wealth(daily: pd.DataFrame) -> pd.DataFrame:
    result = daily.copy()
    result["period_start"] = pd.to_datetime(result["period_start"])
    result["period_end"] = pd.to_datetime(result["period_end"])
    result = result.sort_values(["strategy", "seed", "period_end"], na_position="first").reset_index(drop=True)
    result["oos_wealth"] = np.nan
    result["oos_drawdown"] = np.nan
    group_columns = ["strategy", "seed"]
    for _, index in result.groupby(group_columns, dropna=False, sort=False).groups.items():
        wealth = (1.0 + result.loc[index, "net_return"]).cumprod()
        peak = wealth.cummax().clip(lower=1.0)
        result.loc[index, "oos_wealth"] = wealth.to_numpy()
        result.loc[index, "oos_drawdown"] = (wealth / peak - 1.0).to_numpy()
    return result.sort_values(["period_end", "strategy", "seed"], na_position="last").reset_index(drop=True)


def _concatenated_metrics(daily: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows = []
    for (strategy, seed), frame in daily.groupby(["strategy", "seed"], dropna=False):
        ordered = frame.sort_values("period_end")
        metric_input = ordered.copy()
        metric_input["wealth"] = metric_input["oos_wealth"]
        metric_input["wealth_without_costs"] = (1.0 + metric_input["gross_return"]).cumprod()
        metric_input["cost_amount"] = metric_input["cost_fraction"] * metric_input["wealth"].shift(fill_value=1.0)
        row = {"strategy": strategy, "seed": seed, "observations_oos": len(ordered)}
        row.update(benchmark_metrics(metric_input, alpha=alpha))
        rows.append(row)
    return pd.DataFrame(rows)


def _run_metrics_frame(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for summary in summaries:
        row = {
            "fold": summary["fold"],
            "variant": summary["variant"],
            "reward_mode": summary["reward_mode"],
            "cvar_lambda": summary["cvar_lambda"],
            "seed": summary["seed"],
            "training_seconds": summary["training_seconds"],
            "test_start": summary["test_start"],
            "test_end": summary["test_end"],
        }
        row.update(summary["test_metrics"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["fold", "variant", "seed"]).reset_index(drop=True)


def _fold_summary(run_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fold, variant), group in run_metrics.groupby(["fold", "variant"]):
        row: dict[str, Any] = {"fold": fold, "variant": variant, "n_seeds": len(group)}
        for metric in RUN_METRIC_COLUMNS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["fold", "variant"]).reset_index(drop=True)


def _aggregate_fold_distributions(fold_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, group in fold_summary.groupby("variant"):
        for metric in RUN_METRIC_COLUMNS:
            values = group[f"{metric}_mean"]
            rows.append(_distribution_row(variant, metric, values, "fold_seed_mean"))
    return pd.DataFrame(rows)


def _aggregate_benchmark_distributions(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, group in frame.groupby("strategy"):
        for metric in RUN_METRIC_COLUMNS:
            rows.append(_distribution_row(strategy, metric, group[metric], "fold"))
    return pd.DataFrame(rows)


def _distribution_row(strategy: str, metric: str, values: pd.Series, unit: str) -> dict[str, Any]:
    return {
        "strategy": strategy,
        "metric": metric,
        "aggregation_unit": unit,
        "n": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(ddof=1),
        "min": values.min(),
        "max": values.max(),
    }


def _pairwise_differences(run_metrics: pd.DataFrame, benchmarks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    indexed = run_metrics.set_index(["fold", "variant", "seed"])
    for (fold, variant, seed), candidate in indexed.iterrows():
        comparators: list[tuple[str, pd.Series, float | None]] = []
        if variant != "ppo_baseline":
            comparators.append(("ppo_baseline", indexed.loc[(fold, "ppo_baseline", seed)], seed))
        for name, benchmark in benchmarks[benchmarks["fold"] == fold].set_index("strategy").iterrows():
            comparators.append((name, benchmark, None))
        for comparator_name, comparator, comparator_seed in comparators:
            for metric in RUN_METRIC_COLUMNS:
                rows.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "candidate": variant,
                        "comparator": comparator_name,
                        "comparator_seed": comparator_seed,
                        "metric": metric,
                        "candidate_value": candidate[metric],
                        "comparator_value": comparator[metric],
                        "difference_candidate_minus_comparator": candidate[metric] - comparator[metric],
                    }
                )
    return pd.DataFrame(rows)


def _allocation_summary(weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    weight_columns = [column for column in weights if column.startswith("weight_")]
    for (strategy, seed), group in weights.groupby(["strategy", "seed"], dropna=False):
        for column in weight_columns:
            values = group[column]
            rows.append(
                {
                    "strategy": strategy,
                    "seed": seed,
                    "ticker": column.removeprefix("weight_"),
                    "mean_weight": values.mean(),
                    "std_weight": values.std(ddof=1),
                    "min_weight": values.min(),
                    "max_weight": values.max(),
                }
            )
    return pd.DataFrame(rows)


def _seed_summary(concatenated: pd.DataFrame) -> pd.DataFrame:
    ppo = concatenated[concatenated["seed"].notna()]
    rows = []
    for strategy, group in ppo.groupby("strategy"):
        for metric in RUN_METRIC_COLUMNS:
            rows.append(_distribution_row(strategy, metric, group[metric], "concatenated_seed"))
    return pd.DataFrame(rows)


def _anomaly_report(run_metrics: pd.DataFrame, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    technical = []
    for summary in summaries:
        diagnostics = summary["test_diagnostics"]
        if not diagnostics["all_numeric_finite"] or not diagnostics["wealth_positive"]:
            technical.append({"fold": summary["fold"], "variant": summary["variant"], "seed": summary["seed"], "reason": "non_finite_or_non_positive_wealth"})
        if diagnostics["single_asset_collapse_fraction_ge_0_95"] > 0.0:
            technical.append({"fold": summary["fold"], "variant": summary["variant"], "seed": summary["seed"], "reason": "single_asset_collapse"})
    outliers = []
    for variant, group in run_metrics.groupby("variant"):
        for metric in ["annualised_return", "cvar_loss_top_k", "max_drawdown", "total_turnover"]:
            std = group[metric].std(ddof=1)
            if std <= 0 or not np.isfinite(std):
                continue
            z = (group[metric] - group[metric].mean()) / std
            for index in group.index[np.abs(z) >= 2.0]:
                row = group.loc[index]
                outliers.append({"fold": int(row["fold"]), "variant": variant, "seed": int(row["seed"]), "metric": metric, "value": float(row[metric]), "z_score": float(z.loc[index])})
    return {
        "technical_failures": technical,
        "statistical_flags_rule": "absolute z-score >= 2 within variant across 36 fold-seed runs",
        "statistical_flags": outliers,
    }


def _make_figures(daily: pd.DataFrame, runs: pd.DataFrame, benchmarks: pd.DataFrame, concatenated: pd.DataFrame, allocations: pd.DataFrame) -> None:
    figure_dir = FINAL_ROOT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {"ppo_baseline": "#2457A6", "ppo_cvar_0p079": "#D28B26", "ppo_cvar_0p16": "#7A7F2B", "equal_weight_daily": "#555555", "buy_and_hold_equal_weight": "#999999", "static_allocation_daily": "#A45A7A"}
    labels = {"ppo_baseline": "PPO baseline", "ppo_cvar_0p079": "PPO+CVaR λ=0,079", "ppo_cvar_0p16": "PPO+CVaR λ=0,16", "equal_weight_daily": "Equal Weight", "buy_and_hold_equal_weight": "Buy & Hold EW", "static_allocation_daily": "Static Allocation"}
    _plot_equity_or_drawdown(daily, figure_dir, colors, labels, "oos_wealth", "Equity curve OOS concatenada", "Riqueza acumulada", "01_equity_curve_oos")
    _plot_equity_or_drawdown(daily, figure_dir, colors, labels, "oos_drawdown", "Drawdown OOS concatenado", "Drawdown", "02_drawdown_oos")

    concat_plot = concatenated.copy()
    grouped = concat_plot.groupby("strategy")["cvar_loss_top_k"].agg(["mean", "std"]).reindex(labels)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar([labels[x] for x in grouped.index], grouped["mean"], yerr=grouped["std"].fillna(0), color=[colors[x] for x in grouped.index], edgecolor="#333333", linewidth=0.7, capsize=3)
    _style_axis(ax, "CVaR OOS concatenado por estrategia", "Media entre seeds para PPO; benchmarks deterministas", "CVaR 95 %")
    ax.tick_params(axis="x", rotation=25)
    _save_figure(fig, figure_dir, "03_cvar_by_strategy")

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for strategy, group in concat_plot.groupby("strategy"):
        ax.scatter(group["cvar_loss_top_k"], group["annualised_return"], label=labels[strategy], color=colors[strategy], s=55, marker="o" if group["seed"].notna().any() else "D", edgecolor="#222222", linewidth=0.5)
    _style_axis(ax, "Retorno anualizado frente a CVaR OOS", "Cada punto PPO representa una seed; benchmarks deterministas", "Retorno anualizado")
    ax.set_xlabel("CVaR 95 %")
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, figure_dir, "04_return_vs_cvar")

    fold_plot = pd.concat([runs.groupby(["fold", "variant"])["sharpe_ratio_rf0"].mean().rename("sharpe").reset_index().rename(columns={"variant": "strategy"}), benchmarks[["fold", "strategy", "sharpe_ratio_rf0"]].rename(columns={"sharpe_ratio_rf0": "sharpe"})])
    fig, ax = plt.subplots(figsize=(11, 6))
    for strategy, group in fold_plot.groupby("strategy"):
        ax.plot(group["fold"], group["sharpe"], label=labels[strategy], color=colors[strategy], marker="o", markersize=3, linewidth=1.4, linestyle="-" if strategy.startswith("ppo") else "--")
    _style_axis(ax, "Sharpe OOS por fold", "PPO: media de tres seeds; benchmarks deterministas", "Sharpe")
    ax.set_xlabel("Fold")
    ax.set_xticks(range(12))
    ax.axhline(0, color="#333333", linewidth=0.7)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    _save_figure(fig, figure_dir, "05_sharpe_by_fold")

    cost_plot = concat_plot.groupby("strategy")[["total_turnover", "total_cost_paid"]].mean().reindex(labels)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, metric, ylabel in zip(axes, ["total_turnover", "total_cost_paid"], ["Turnover acumulado", "Coste total pagado"]):
        ax.bar([labels[x] for x in cost_plot.index], cost_plot[metric], color=[colors[x] for x in cost_plot.index], edgecolor="#333333", linewidth=0.7)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.suptitle("Turnover y costes OOS concatenados", fontsize=13, color="#222222")
    fig.text(0.5, 0.93, "Media entre seeds para PPO; benchmarks deterministas", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save_figure(fig, figure_dir, "06_turnover_costs")

    ppo_alloc = allocations[allocations["strategy"].str.startswith("ppo")].groupby(["strategy", "ticker"])["mean_weight"].mean().unstack(0)
    ppo_alloc = ppo_alloc.reindex(["SPY", "EFA", "TLT", "IEF", "GLD", "VNQ", "DBC", "SHV"])
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(ppo_alloc.index)); width = 0.24
    for offset, strategy in enumerate(["ppo_baseline", "ppo_cvar_0p079", "ppo_cvar_0p16"]):
        ax.bar(x + (offset - 1) * width, ppo_alloc[strategy], width, label=labels[strategy], color=colors[strategy], edgecolor="#333333", linewidth=0.5)
    ax.set_xticks(x, ppo_alloc.index)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    _style_axis(ax, "Asignación media OOS por activo", "Media de observaciones, folds y tres seeds", "Peso medio")
    _save_figure(fig, figure_dir, "07_mean_allocation")


def _plot_equity_or_drawdown(daily: pd.DataFrame, directory: Path, colors: dict[str, str], labels: dict[str, str], column: str, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for strategy, group in daily.groupby("strategy"):
        if strategy.startswith("ppo"):
            pivot = group.pivot(index="period_end", columns="seed", values=column).sort_index()
            for seed in pivot:
                ax.plot(pivot.index, pivot[seed], color=colors[strategy], linewidth=0.6, alpha=0.22)
            ax.plot(pivot.index, pivot.mean(axis=1), color=colors[strategy], linewidth=1.8, label=labels[strategy])
        else:
            ordered = group.sort_values("period_end")
            ax.plot(ordered["period_end"], ordered[column], color=colors[strategy], linewidth=1.4, linestyle="--", label=labels[strategy])
    _style_axis(ax, title, "12 tests cronológicos no solapados; PPO muestra seeds tenues y media destacada", ylabel)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    _save_figure(fig, directory, filename)


def _style_axis(ax: Any, title: str, subtitle: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, color="#222222", pad=22)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color="#555555", va="bottom")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def _save_figure(fig: Any, directory: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(directory / f"{filename}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{filename}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_chart_map() -> None:
    chart_map = [
        {"figure": "01_equity_curve_oos", "question": "How does compounded OOS wealth evolve?", "family": "Trend", "data": "daily_oos_returns.csv", "palette": "two-root-plus-neutrals"},
        {"figure": "02_drawdown_oos", "question": "How deep and persistent are OOS losses?", "family": "Trend", "data": "daily_oos_returns.csv", "palette": "two-root-plus-neutrals"},
        {"figure": "03_cvar_by_strategy", "question": "Which condition has lower concatenated OOS CVaR?", "family": "Comparison", "data": "concatenated_oos_metrics.csv", "palette": "multi-category"},
        {"figure": "04_return_vs_cvar", "question": "What return/tail-risk trade-off is observed?", "family": "Relationship", "data": "concatenated_oos_metrics.csv", "palette": "multi-category"},
        {"figure": "05_sharpe_by_fold", "question": "Is risk-adjusted performance consistent across folds?", "family": "Trend", "data": "run_metrics.csv + benchmark_fold_metrics.csv", "palette": "multi-category"},
        {"figure": "06_turnover_costs", "question": "How do trading intensity and costs differ?", "family": "Comparison", "data": "concatenated_oos_metrics.csv", "palette": "multi-category"},
        {"figure": "07_mean_allocation", "question": "How does the CVaR penalty change asset allocation?", "family": "Composition comparison", "data": "allocation_summary.csv", "palette": "three-category"},
    ]
    _write_json_atomic(FINAL_ROOT / "figure_chart_map.json", chart_map)


def _load_all_run_summaries(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    summaries = []
    for fold in range(manifest["expected_folds"]):
        for variant in manifest["protocol"]["variants"]:
            for seed in manifest["protocol"]["seeds"]:
                task = {"fold": fold, "variant": variant, "seed": seed}
                path = _run_dir(task) / "run_summary.json"
                if not path.exists():
                    raise RuntimeError(f"missing completed run: {path}")
                summary = _read_json(path)
                if summary.get("manifest_sha256") != manifest["manifest_sha256"] or summary.get("status") != "COMPLETE":
                    raise RuntimeError(f"invalid completed run: {path}")
                summaries.append(summary)
    if len(summaries) != 108:
        raise RuntimeError(f"expected 108 summaries, found {len(summaries)}")
    return summaries


def _validate_run_trajectory(trajectory: pd.DataFrame, fold: Any) -> None:
    if trajectory.index[0] != fold.test_start or trajectory.index[-1] != fold.test_end:
        raise RuntimeError("test trajectory does not match frozen fold bounds")
    if len(trajectory) != fold.n_test:
        raise RuntimeError("test trajectory length does not match frozen fold")
    if not np.isfinite(trajectory.select_dtypes(include=[np.number])).all().all():
        raise RuntimeError("test trajectory contains NaN or infinity")
    if (trajectory["wealth"] <= 0).any():
        raise RuntimeError("test wealth is not strictly positive")


def _validate_final_config(final: dict[str, Any]) -> None:
    expected_seeds = [20, 7, 2020]
    expected_variants = [("ppo_baseline", "baseline", 0.0), ("ppo_cvar_0p079", "risk_aware", 0.079), ("ppo_cvar_0p16", "risk_aware", 0.16)]
    actual_variants = [(v["name"], v["reward_mode"], float(v["cvar_lambda"])) for v in final["variants"]]
    if final["seeds"] != expected_seeds or actual_variants != expected_variants:
        raise RuntimeError("final seeds or variants differ from the approved protocol")
    if final["total_timesteps"] != 40960 or final["policy_net_arch"] != [64, 64]:
        raise RuntimeError("final PPO budget or architecture differs from approval")
    if final["observation_normalization"] or final["reward_normalization"]:
        raise RuntimeError("normalisation is forbidden in the definitive experiment")


def _load_and_verify_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise RuntimeError("freeze experiment_manifest.json before any OOS run")
    manifest = _read_json(MANIFEST_PATH)
    if manifest.get("status") != "FROZEN_BEFORE_OOS_TEST":
        raise RuntimeError("manifest is not frozen before test")
    if _manifest_digest(manifest) != manifest.get("manifest_sha256"):
        raise RuntimeError("manifest integrity check failed")
    for path, expected in manifest["implementation_sha256"].items():
        if _sha256_file(REPO_ROOT / path) != expected:
            raise RuntimeError(f"frozen implementation changed: {path}")
    if _sha256_file(REPO_ROOT / manifest["data"]["returns_path"]) != manifest["data"]["returns_sha256"]:
        raise RuntimeError("processed return data changed after protocol freeze")
    return manifest


def _manifest_digest(manifest: dict[str, Any]) -> str:
    payload = deepcopy(manifest)
    payload.pop("manifest_sha256", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _run_dir(task: dict[str, Any]) -> Path:
    return FINAL_ROOT / "runs" / f"fold_{int(task['fold']):02d}" / str(task["variant"]["name"]) / f"seed_{int(task['seed'])}"


def _period_starts(calendar: pd.DatetimeIndex, period_ends: pd.Series) -> pd.DatetimeIndex:
    positions = calendar.get_indexer(pd.DatetimeIndex(period_ends))
    if (positions <= 0).any():
        raise RuntimeError("cannot resolve benchmark period starts")
    return calendar[positions - 1]


def _returns_path(config: dict[str, Any]) -> Path:
    return REPO_ROOT / config["data"]["processed_dir"] / "simple_returns.parquet"


def _load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
    temporary.replace(path)


def _print_frozen_confirmation(manifest: dict[str, Any]) -> None:
    protocol = manifest["protocol"]
    confirmation = {
        "status": manifest["status"],
        "manifest_sha256": manifest["manifest_sha256"],
        "folds": manifest["expected_folds"],
        "seeds": protocol["seeds"],
        "variants": protocol["variants"],
        "total_timesteps": protocol["total_timesteps"],
        "expected_trainings": manifest["expected_trainings"],
        "test_policy": protocol["test_policy"],
        "normalization": {"observations": protocol["observation_normalization"], "rewards": protocol["reward_normalization"]},
    }
    print(json.dumps(confirmation, indent=2), flush=True)


def _progress(completed: int, total: int, summary: dict[str, Any]) -> None:
    print(f"[{completed:03d}/{total}] fold={summary['fold']:02d} variant={summary['variant']} seed={summary['seed']} train={summary['training_seconds']:.2f}s", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    operations = parser.add_mutually_exclusive_group(required=True)
    operations.add_argument("--freeze-manifest", action="store_true")
    operations.add_argument("--run", action="store_true")
    operations.add_argument("--summarize", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    return args


if __name__ == "__main__":
    main()
