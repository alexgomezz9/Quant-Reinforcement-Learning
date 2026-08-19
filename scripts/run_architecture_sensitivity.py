"""Run frozen V3/V4 PPO sensitivity experiments and compare V1--V4.

The V1 and V2 roots are discovered by manifest contents and treated as
read-only. Each new condition owns an immutable config snapshot and manifest.
Workers explicitly receive those paths so spawned processes cannot fall back
to the V2 defaults in :mod:`run_final_experiment`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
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

try:
    from scripts import run_final_experiment as base
except ImportError:  # pragma: no cover - direct script invocation
    import run_final_experiment as base

from portfolio_rl.evaluation import generate_walk_forward_folds

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_ROOT = REPO_ROOT / "outputs" / "experiments"
COMPARISON_ROOT = EXPERIMENTS_ROOT / "comparison_v1_v2_v3_v4"
EXPECTED_SEEDS = [20, 7, 2020]
EXPECTED_VARIANTS = [
    {"name": "ppo_baseline", "reward_mode": "baseline", "cvar_lambda": 0.0},
    {"name": "ppo_cvar_0p079", "reward_mode": "risk_aware", "cvar_lambda": 0.079},
    {"name": "ppo_cvar_0p16", "reward_mode": "risk_aware", "cvar_lambda": 0.16},
]
CORE_IMPLEMENTATION_FILES = [
    "scripts/run_architecture_sensitivity.py",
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


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    label: str
    root_name: str
    policy_net_arch: tuple[int, int]
    action_logit_scale: float
    total_timesteps: int

    @property
    def root(self) -> Path:
        return EXPERIMENTS_ROOT / self.root_name

    @property
    def config_path(self) -> Path:
        return self.root / "frozen_config.yaml"

    @property
    def manifest_path(self) -> Path:
        return self.root / "experiment_manifest.json"


V1 = ExperimentSpec("V1", "FINAL_OOS_V1", "manifest_discovered", (64, 64), 5.0, 20480)
V2 = ExperimentSpec("V2", "FINAL_OOS_V2", "manifest_discovered", (64, 64), 3.0, 40960)
V3 = ExperimentSpec("V3", "ARCHITECTURE_SENSITIVITY_V3", "architecture_v3_128x128", (128, 128), 5.0, 20480)
V4 = ExperimentSpec("V4", "ARCHITECTURE_SENSITIVITY_V4", "architecture_v4_128x128", (128, 128), 3.0, 40960)


def main() -> None:
    args = _parse_args()
    started = time.perf_counter()
    sources = discover_frozen_sources()
    protected = {name: _sha256_file(path / "experiment_manifest.json") for name, path in sources.items()}
    _validate_completed_source(sources["V2"], V2)
    print(f"Protected V1: {sources['V1']}", flush=True)
    print(f"Protected V2: {sources['V2']} (108/108 COMPLETE)", flush=True)
    _print_cpu_diagnostic()

    experiment_roots = dict(sources)
    for spec in (V3, V4):
        freeze_experiment(spec)
        _run_experiment(spec, jobs=args.jobs)
        _validate_new_experiment(spec)
        experiment_roots[spec.name] = spec.root

    build_comparison(experiment_roots)
    for name, original in protected.items():
        current = _sha256_file(sources[name] / "experiment_manifest.json")
        if current != original:
            raise RuntimeError(f"protected {name} manifest changed during execution")
    elapsed = time.perf_counter() - started
    status = _read_json(COMPARISON_ROOT / "comparison_status.json")
    status.update({"status": "COMPLETE", "total_execution_seconds": elapsed})
    _write_json_atomic(COMPARISON_ROOT / "comparison_status.json", status)
    print(f"V3/V4 and V1--V4 comparison complete in {elapsed:.1f}s", flush=True)


def discover_frozen_sources(root: Path = EXPERIMENTS_ROOT) -> dict[str, Path]:
    """Locate exactly one complete V1 and V2 by immutable protocol values."""
    matches: dict[str, list[Path]] = {"V1": [], "V2": []}
    if not root.exists():
        raise RuntimeError(f"experiments root does not exist: {root}")
    for path in root.rglob("experiment_manifest.json"):
        try:
            manifest = _read_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        for name, spec in (("V1", V1), ("V2", V2)):
            if _manifest_matches_spec(manifest, spec):
                matches[name].append(path.parent)
    for name, roots in matches.items():
        if len(roots) != 1:
            raise RuntimeError(f"expected exactly one manifest-defined {name}, found {roots}")
        _validate_completed_source(roots[0], V1 if name == "V1" else V2)
    return {name: roots[0] for name, roots in matches.items()}


def _manifest_matches_spec(manifest: dict[str, Any], spec: ExperimentSpec) -> bool:
    protocol = manifest.get("protocol", {})
    return (
        manifest.get("status") == "FROZEN_BEFORE_OOS_TEST"
        and protocol.get("policy_net_arch") == list(spec.policy_net_arch)
        and float(protocol.get("action_logit_scale", -1)) == spec.action_logit_scale
        and int(protocol.get("total_timesteps", -1)) == spec.total_timesteps
        and protocol.get("seeds") == EXPECTED_SEEDS
        and protocol.get("variants") == EXPECTED_VARIANTS
        and manifest.get("expected_trainings") == 108
    )


def _validate_completed_source(root: Path, spec: ExperimentSpec) -> None:
    manifest = _read_json(root / "experiment_manifest.json")
    if not _manifest_matches_spec(manifest, spec):
        raise RuntimeError(f"{root} does not match {spec.name}")
    if base._manifest_digest(manifest) != manifest.get("manifest_sha256"):
        raise RuntimeError(f"invalid manifest digest: {root}")
    summaries = list((root / "runs").glob("fold_*/ppo_*/seed_*/run_summary.json"))
    valid = 0
    keys: set[tuple[int, str, int]] = set()
    for path in summaries:
        summary = _read_json(path)
        key = (int(summary["fold"]), str(summary["variant"]), int(summary["seed"]))
        if summary.get("status") == "COMPLETE" and summary.get("manifest_sha256") == manifest["manifest_sha256"]:
            valid += 1
            keys.add(key)
    if valid != 108 or len(keys) != 108:
        raise RuntimeError(f"{spec.name} is not complete: valid={valid}, unique={len(keys)}")


def freeze_experiment(spec: ExperimentSpec) -> dict[str, Any]:
    """Freeze one new protocol using only the parquet calendar, never values."""
    config = _expected_config(spec)
    _validate_sensitivity_config(config, spec)
    spec.root.mkdir(parents=True, exist_ok=True)
    snapshot = yaml.safe_dump(config, sort_keys=False)
    if spec.config_path.exists() and spec.config_path.read_text(encoding="utf-8") != snapshot:
        raise RuntimeError(f"refusing to overwrite immutable config: {spec.config_path}")
    if not spec.config_path.exists():
        spec.config_path.write_text(snapshot, encoding="utf-8")

    returns_path = REPO_ROOT / config["data"]["processed_dir"] / "simple_returns.parquet"
    dates = pd.read_parquet(returns_path, columns=[]).index
    folds = generate_walk_forward_folds(
        dates,
        **config["walk_forward"],
        context_window=config["features"]["lookback_window"],
    )
    if len(folds) != 12:
        raise RuntimeError(f"expected 12 folds, found {len(folds)}")
    final = config["rl"]["ppo_final"]
    protocol = {
        "label": spec.label,
        "experiment_condition": spec.name,
        "analysis_role": "post_hoc_architecture_sensitivity_not_model_selection",
        "policy": "MlpPolicy",
        "policy_net_arch": final["policy_net_arch"],
        **{key: final[key] for key in ["learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "total_timesteps", "device"]},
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
        "benchmark_names": ["equal_weight_daily", "buy_and_hold_equal_weight", "static_allocation_daily"],
        "static_weights": config["benchmarks"]["static_weights"],
    }
    relative_config = str(spec.config_path.relative_to(REPO_ROOT))
    implementation_files = [relative_config, *CORE_IMPLEMENTATION_FILES]
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "status": "FROZEN_BEFORE_OOS_TEST",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "test_values_loaded_during_freeze": False,
        "expected_folds": 12,
        "expected_variants": 3,
        "expected_seeds": 3,
        "expected_trainings": 108,
        "protocol": protocol,
        "folds": [fold.to_record() for fold in folds],
        "data": {
            "returns_path": str(returns_path.relative_to(REPO_ROOT)),
            "returns_sha256": _sha256_file(returns_path),
            "calendar_observations": len(dates),
            "calendar_start": dates.min().date().isoformat(),
            "calendar_end": dates.max().date().isoformat(),
        },
        "implementation_sha256": {path: _sha256_file(REPO_ROOT / path) for path in implementation_files},
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "gymnasium": gymnasium.__version__, "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__, "matplotlib": matplotlib.__version__, "cuda_available": torch.cuda.is_available(),
        },
        "git_head": base._git_head(),
    }
    manifest["manifest_sha256"] = base._manifest_digest(manifest)
    if spec.manifest_path.exists():
        existing = _read_json(spec.manifest_path)
        _assert_manifest_spec(existing, spec)
        return existing
    _write_json_atomic(spec.manifest_path, manifest)
    _print_manifest_confirmation(manifest)
    return manifest


def _expected_config(spec: ExperimentSpec) -> dict[str, Any]:
    with (REPO_ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config = deepcopy(config)
    final = config["rl"]["ppo_final"]
    final["label"] = spec.label
    final["policy_net_arch"] = list(spec.policy_net_arch)
    final["total_timesteps"] = spec.total_timesteps
    final["seeds"] = deepcopy(EXPECTED_SEEDS)
    final["variants"] = deepcopy(EXPECTED_VARIANTS)
    final["device"] = "cpu"
    final["observation_normalization"] = False
    final["reward_normalization"] = False
    config["rl"]["action_logit_scale"] = spec.action_logit_scale
    return config


def _validate_sensitivity_config(config: dict[str, Any], spec: ExperimentSpec) -> None:
    final = config["rl"]["ppo_final"]
    expected = {
        "learning_rate": 0.0003, "n_steps": 256, "batch_size": 64, "n_epochs": 5,
        "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.0,
        "vf_coef": 0.5, "max_grad_norm": 0.5, "device": "cpu",
        "observation_normalization": False, "reward_normalization": False,
    }
    mismatches = {key: (final.get(key), value) for key, value in expected.items() if final.get(key) != value}
    if mismatches:
        raise RuntimeError(f"common PPO protocol changed: {mismatches}")
    if final["seeds"] != EXPECTED_SEEDS or final["variants"] != EXPECTED_VARIANTS:
        raise RuntimeError("seeds or reward variants changed")
    if final["policy_net_arch"] != list(spec.policy_net_arch) or final["total_timesteps"] != spec.total_timesteps:
        raise RuntimeError(f"configuration does not match {spec.name}")
    if float(config["rl"]["action_logit_scale"]) != spec.action_logit_scale:
        raise RuntimeError(f"action scale does not match {spec.name}")
    if config["costs"]["baseline_bps"] != 5 or config["risk"] != {"cvar_alpha": 0.05, "cvar_window": 60}:
        raise RuntimeError("cost or CVaR protocol changed")
    if config["walk_forward"] != {"train_years": 5, "validation_years": 1, "test_years": 1, "slide_years": 1}:
        raise RuntimeError("walk-forward protocol changed")


def _assert_manifest_spec(manifest: dict[str, Any], spec: ExperimentSpec) -> None:
    if not _manifest_matches_spec(manifest, spec):
        raise RuntimeError(f"existing manifest does not match {spec.name}")
    if base._manifest_digest(manifest) != manifest.get("manifest_sha256"):
        raise RuntimeError(f"existing {spec.name} manifest failed integrity validation")


def _configure_base(spec: ExperimentSpec) -> None:
    base.CONFIG_PATH = spec.config_path
    base.FINAL_ROOT = spec.root
    base.MANIFEST_PATH = spec.manifest_path


def _worker(task: dict[str, Any], root: str, config_path: str) -> dict[str, Any]:
    base.FINAL_ROOT = Path(root)
    base.MANIFEST_PATH = Path(root) / "experiment_manifest.json"
    base.CONFIG_PATH = Path(config_path)
    return base._execute_one_run(task)


def _run_experiment(spec: ExperimentSpec, *, jobs: int) -> None:
    _configure_base(spec)
    manifest = base._load_and_verify_manifest()
    _print_manifest_confirmation(manifest)
    print(f"{spec.name}: manifest verified; test values may now be loaded.", flush=True)
    config = base._load_config()
    returns = pd.read_parquet(base._returns_path(config))
    folds = generate_walk_forward_folds(returns.index, **config["walk_forward"], context_window=config["features"]["lookback_window"])
    if [fold.to_record() for fold in folds] != manifest["folds"]:
        raise RuntimeError(f"{spec.name} folds differ from frozen manifest")
    tasks = [{"fold": fold.fold, "variant": variant, "seed": seed, "manifest_sha256": manifest["manifest_sha256"]}
             for fold in folds for variant in manifest["protocol"]["variants"] for seed in manifest["protocol"]["seeds"]]
    completed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for task in tasks:
        path = base._run_dir(task) / "run_summary.json"
        if path.exists():
            summary = _read_json(path)
            if summary.get("status") == "COMPLETE" and summary.get("manifest_sha256") == manifest["manifest_sha256"]:
                completed.append(summary)
                continue
        pending.append(task)
    started = time.perf_counter()
    _write_json_atomic(spec.root / "execution_status.json", {
        "status": "RUNNING", "condition": spec.name, "manifest_sha256": manifest["manifest_sha256"],
        "started_at_utc": datetime.now(UTC).isoformat(), "jobs": jobs,
        "completed_before_resume": len(completed), "pending_at_start": len(pending), "total_expected": 108,
    })
    print(f"{spec.name}: starting/resuming {len(pending)} runs with {jobs} CPU workers ({len(completed)} complete).", flush=True)
    if jobs == 1:
        for task in pending:
            summary = _worker(task, str(spec.root), str(spec.config_path))
            completed.append(summary)
            base._progress(len(completed), 108, summary)
    else:
        context = __import__("multiprocessing").get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as executor:
            futures = {executor.submit(_worker, task, str(spec.root), str(spec.config_path)): task for task in pending}
            for future in as_completed(futures):
                summary = future.result()
                completed.append(summary)
                base._progress(len(completed), 108, summary)
    elapsed = time.perf_counter() - started
    _write_json_atomic(spec.root / "execution_status.json", {
        "status": "TRAININGS_COMPLETE", "condition": spec.name, "manifest_sha256": manifest["manifest_sha256"],
        "finished_at_utc": datetime.now(UTC).isoformat(), "jobs": jobs,
        "execution_seconds_this_invocation": elapsed, "completed_runs": len(completed), "total_expected": 108,
    })
    _configure_base(spec)
    base.summarize_experiment()


def _validate_new_experiment(spec: ExperimentSpec) -> dict[str, Any]:
    _configure_base(spec)
    manifest = base._load_and_verify_manifest()
    _assert_manifest_spec(manifest, spec)
    summaries = base._load_all_run_summaries(manifest)
    run_metrics = pd.read_csv(spec.root / "run_metrics.csv")
    daily = pd.read_csv(spec.root / "daily_oos_returns.csv")
    weights = pd.read_csv(spec.root / "portfolio_weights.csv")
    ppo_weights = weights[weights["seed"].notna()].copy()
    weight_columns = [column for column in ppo_weights if column.startswith("weight_")]
    weight_values = ppo_weights[weight_columns].to_numpy(float)
    hhi = np.square(weight_values).sum(axis=1)
    max_weight = weight_values.max(axis=1)
    model_files = list((spec.root / "runs").glob("fold_*/ppo_*/seed_*/ppo_model.zip"))
    numeric_metrics = run_metrics.select_dtypes(include=[np.number]).to_numpy()
    required_daily_columns = [
        "gross_return",
        "net_return",
        "wealth",
        "turnover",
        "cost_fraction",
        "cost_amount",
        "oos_wealth",
        "oos_drawdown",
    ]
    numeric_daily = daily[required_daily_columns].to_numpy(float)
    checks = {
        "manifest_integrity": base._manifest_digest(manifest) == manifest["manifest_sha256"],
        "completed_summaries": len(summaries) == 108,
        "unique_run_rows": len(run_metrics) == 108 and not run_metrics.duplicated(["fold", "variant", "seed"]).any(),
        "saved_models": len(model_files) == 108,
        "finite_run_metrics": bool(np.isfinite(numeric_metrics).all()),
        "finite_daily_numeric": bool(np.isfinite(numeric_daily).all()),
        "weights_finite": bool(np.isfinite(weight_values).all()),
        "weights_nonnegative": bool((weight_values >= -1e-8).all()),
        "weights_sum_to_one": bool(np.allclose(weight_values.sum(axis=1), 1.0, atol=1e-6)),
        "wealth_positive": bool((daily["wealth"] > 0).all() and (daily["oos_wealth"] > 0).all()),
        "expected_fold_variant_seed_matrix": set(map(tuple, run_metrics[["fold", "variant", "seed"]].itertuples(index=False, name=None))) ==
            {(fold, variant["name"], seed) for fold in range(12) for variant in EXPECTED_VARIANTS for seed in EXPECTED_SEEDS},
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "condition": spec.name,
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_sha256": manifest["manifest_sha256"],
        "checks": checks,
        "diagnostics": {
            "mean_hhi": float(hhi.mean()), "max_weight_observed": float(max_weight.max()),
            "fraction_observations_max_weight_ge_0p95": float((max_weight >= 0.95).mean()),
        },
    }
    _write_json_atomic(spec.root / "validation_report.json", report)
    if report["status"] != "PASS":
        raise RuntimeError(f"{spec.name} validation failed: {checks}")
    return report


def build_comparison(roots: dict[str, Path]) -> None:
    COMPARISON_ROOT.mkdir(parents=True, exist_ok=True)
    status = {
        "status": "BUILDING", "created_at_utc": datetime.now(UTC).isoformat(),
        "sources": {name: {"root": str(root.relative_to(REPO_ROOT)), "manifest_file_sha256": _sha256_file(root / "experiment_manifest.json"),
                           "manifest_sha256": _read_json(root / "experiment_manifest.json")["manifest_sha256"]} for name, root in roots.items()},
    }
    _write_json_atomic(COMPARISON_ROOT / "comparison_status.json", status)
    summary_rows: list[dict[str, Any]] = []
    fold_frames: list[pd.DataFrame] = []
    for name in ("V1", "V2", "V3", "V4"):
        root = roots[name]
        manifest = _read_json(root / "experiment_manifest.json")
        concat = pd.read_csv(root / "concatenated_oos_metrics.csv")
        concat = concat[concat["seed"].notna()]
        folds = pd.read_csv(root / "fold_summary.csv")
        folds.insert(0, "experiment", name)
        fold_frames.append(folds)
        weights = pd.read_csv(root / "portfolio_weights.csv")
        weights = weights[weights["seed"].notna()]
        weight_columns = [column for column in weights if column.startswith("weight_")]
        values = weights[weight_columns].to_numpy(float)
        weights = weights.assign(hhi=np.square(values).sum(axis=1), max_weight=values.max(axis=1))
        parameter_count = _trainable_parameter_count(root)
        for strategy, group in concat.groupby("strategy"):
            allocation = weights[weights["strategy"] == strategy]
            row: dict[str, Any] = {
                "experiment": name, "strategy": strategy,
                "policy_net_arch": "x".join(map(str, manifest["protocol"]["policy_net_arch"])),
                "action_logit_scale": manifest["protocol"]["action_logit_scale"],
                "total_timesteps": manifest["protocol"]["total_timesteps"],
                "trainable_parameters": parameter_count, "n_seeds": len(group),
                "mean_hhi": allocation["hhi"].mean(), "std_hhi": allocation["hhi"].std(ddof=1),
                "mean_max_weight": allocation["max_weight"].mean(), "max_weight_observed": allocation["max_weight"].max(),
                "fraction_max_weight_ge_0p95": (allocation["max_weight"] >= 0.95).mean(),
            }
            for metric in base.RUN_METRIC_COLUMNS:
                row[f"{metric}_mean"] = group[metric].mean()
                row[f"{metric}_std_between_seeds"] = group[metric].std(ddof=1)
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(["experiment", "strategy"])
    baseline = summary[summary["strategy"] == "ppo_baseline"].set_index("experiment")
    for index, row in summary.iterrows():
        reference = baseline.loc[row["experiment"]]
        for metric in ["cvar_loss_top_k", "annualised_return", "sharpe_ratio_rf0", "max_drawdown", "total_turnover", "total_cost_paid"]:
            summary.loc[index, f"{metric}_difference_vs_same_experiment_baseline"] = row[f"{metric}_mean"] - reference[f"{metric}_mean"]
    summary.to_csv(COMPARISON_ROOT / "comparison_summary.csv", index=False)
    fold_comparison = pd.concat(fold_frames, ignore_index=True)
    fold_comparison.to_csv(COMPARISON_ROOT / "comparison_fold_metrics.csv", index=False)
    effects = architecture_effects(summary)
    effects.to_csv(COMPARISON_ROOT / "architecture_effects.csv", index=False)
    _make_comparison_figures(summary, fold_comparison, effects)
    _write_comparison_report(summary, effects, roots)
    _write_json_atomic(COMPARISON_ROOT / "figure_chart_map.json", _comparison_chart_map())


def architecture_effects(summary: pd.DataFrame) -> pd.DataFrame:
    contrasts = [
        ("capacity_scale5_steps20480", "V1", "V3"),
        ("capacity_scale3_steps40960", "V2", "V4"),
        ("joint_scale_and_budget_arch64", "V1", "V2"),
        ("joint_scale_and_budget_arch128", "V3", "V4"),
    ]
    metrics = ["annualised_return", "annualised_volatility", "sharpe_ratio_rf0", "sortino_ratio_rf0", "max_drawdown", "var_loss", "cvar_loss_top_k", "total_turnover", "total_cost_paid", "final_wealth", "mean_hhi", "mean_max_weight"]
    indexed = summary.set_index(["experiment", "strategy"])
    rows = []
    for contrast, left, right in contrasts:
        for strategy in EXPECTED_VARIANTS:
            name = strategy["name"]
            for metric in metrics:
                column = metric if metric in {"mean_hhi", "mean_max_weight"} else f"{metric}_mean"
                left_value = float(indexed.loc[(left, name), column])
                right_value = float(indexed.loc[(right, name), column])
                rows.append({"contrast": contrast, "left_experiment": left, "right_experiment": right,
                             "strategy": name, "metric": metric, "left_value": left_value,
                             "right_value": right_value, "difference_right_minus_left": right_value - left_value})
    return pd.DataFrame(rows)


def _trainable_parameter_count(root: Path) -> int:
    model_path = next((root / "runs").glob("fold_*/ppo_*/seed_*/ppo_model.zip"))
    model = stable_baselines3.PPO.load(model_path, device="cpu")
    return sum(parameter.numel() for parameter in model.policy.parameters() if parameter.requires_grad)


def _make_comparison_figures(summary: pd.DataFrame, folds: pd.DataFrame, effects: pd.DataFrame) -> None:
    figure_dir = COMPARISON_ROOT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = {"V1": "#2457A6", "V2": "#729ECE", "V3": "#C06C2B", "V4": "#E4A154"}
    labels = {"ppo_baseline": "Baseline", "ppo_cvar_0p079": "CVaR λ=0,079", "ppo_cvar_0p16": "CVaR λ=0,16"}
    for metric, ylabel, filename in [
        ("annualised_return_mean", "Retorno anualizado", "01_annualised_return"),
        ("cvar_loss_top_k_mean", "CVaR 95 %", "02_cvar"),
        ("sharpe_ratio_rf0_mean", "Sharpe", "03_sharpe"),
    ]:
        _grouped_bar(summary, metric, ylabel, filename, colors, labels, figure_dir)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, metric, ylabel in zip(axes, ["mean_hhi", "mean_max_weight"], ["HHI medio", "Peso máximo medio"], strict=True):
        pivot = summary.pivot(index="strategy", columns="experiment", values=metric).reindex(labels)
        pivot.plot.bar(ax=ax, color=[colors[column] for column in pivot.columns], edgecolor="#333333", linewidth=0.5)
        ax.set_xticklabels([labels[x] for x in pivot.index], rotation=20)
        ax.set_xlabel(""); ax.set_ylabel(ylabel); ax.grid(axis="y", color="#DDDDDD", linewidth=0.6); ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Concentración de cartera OOS", x=0.06, ha="left", fontsize=13)
    _save_figure(fig, figure_dir, "04_allocation_concentration")
    capacity = effects[effects["contrast"].str.startswith("capacity") & effects["metric"].isin(["annualised_return", "cvar_loss_top_k"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, metric, ylabel in zip(axes, ["annualised_return", "cvar_loss_top_k"], ["Δ retorno anualizado", "Δ CVaR 95 %"], strict=True):
        pivot = capacity[capacity["metric"] == metric].pivot(index="strategy", columns="contrast", values="difference_right_minus_left").reindex(labels)
        pivot.plot.bar(ax=ax, color=["#2457A6", "#C06C2B"], edgecolor="#333333", linewidth=0.5)
        ax.axhline(0, color="#333333", linewidth=0.8); ax.set_xlabel(""); ax.set_ylabel(ylabel)
        ax.set_xticklabels([labels[x] for x in pivot.index], rotation=20); ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.legend(["V3−V1", "V4−V2"], frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Efecto descriptivo de ampliar la red a [128, 128]", x=0.06, ha="left", fontsize=13)
    _save_figure(fig, figure_dir, "05_capacity_effects")
    fold_metric = "sharpe_ratio_rf0_mean"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for ax, strategy in zip(axes, labels, strict=True):
        frame = folds[folds["variant"] == strategy]
        for experiment, group in frame.groupby("experiment"):
            ax.plot(group["fold"], group[fold_metric], marker="o", markersize=3, linewidth=1.2, color=colors[experiment], label=experiment)
        ax.axhline(0, color="#333333", linewidth=0.7); ax.set_title(labels[strategy]); ax.set_xlabel("Fold"); ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Sharpe (media entre seeds)"); axes[-1].legend(frameon=False)
    fig.suptitle("Consistencia del Sharpe OOS entre folds", x=0.04, ha="left", fontsize=13)
    _save_figure(fig, figure_dir, "06_sharpe_by_fold")


def _grouped_bar(summary: pd.DataFrame, metric: str, ylabel: str, filename: str, colors: dict[str, str], labels: dict[str, str], directory: Path) -> None:
    pivot = summary.pivot(index="strategy", columns="experiment", values=metric).reindex(labels)
    fig, ax = plt.subplots(figsize=(9.5, 5.3))
    pivot.plot.bar(ax=ax, color=[colors[column] for column in pivot.columns], edgecolor="#333333", linewidth=0.5)
    ax.set_xticklabels([labels[x] for x in pivot.index], rotation=15); ax.set_xlabel(""); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4); ax.set_title(f"Comparación OOS V1–V4: {ylabel}", loc="left", fontsize=13)
    _save_figure(fig, directory, filename)


def _save_figure(fig: Any, directory: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(directory / f"{filename}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{filename}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _write_comparison_report(summary: pd.DataFrame, effects: pd.DataFrame, roots: dict[str, Path]) -> None:
    selected = summary[["experiment", "strategy", "annualised_return_mean", "sharpe_ratio_rf0_mean", "max_drawdown_mean", "cvar_loss_top_k_mean", "total_turnover_mean", "mean_hhi", "mean_max_weight", "trainable_parameters"]]
    capacity = effects[effects["contrast"].str.startswith("capacity") & effects["metric"].isin(["annualised_return", "sharpe_ratio_rf0", "cvar_loss_top_k", "max_drawdown", "total_turnover"])]
    lines = [
        "# Comparison report: PPO V1–V4", "",
        "This is a descriptive post-hoc architecture sensitivity analysis. It does not select a winner, seed or fold, and it does not replace V1.", "",
        "## Frozen sources", "",
        *[f"- {name}: `{root.relative_to(REPO_ROOT)}`; manifest `{_read_json(root / 'experiment_manifest.json')['manifest_sha256']}`." for name, root in roots.items()], "",
        "V3−V1 and V4−V2 isolate the configured network-capacity change. V2−V1 and V4−V3 jointly change action scale and training budget, so those two factors are not separately identifiable.", "",
        "## Concatenated OOS metrics (mean across three seeds)", "", _dataframe_to_markdown(selected), "",
        "## Predefined capacity contrasts", "", _dataframe_to_markdown(capacity), "",
        "## Interpretation limits", "",
        "- All comparisons are descriptive over the same 12 non-overlapping OOS folds.",
        "- Fold models and states restart independently; only realised test returns are concatenated for reporting.",
        "- V3/V4 were specified after V1/V2 and are sensitivity checks, not a second tuning stage.",
        "- Differences across three seeds describe stochastic variability but do not support strong inferential claims.",
        "- A lower return is not automatically a failure when tail-risk is reduced.",
    ]
    (COMPARISON_ROOT / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without an optional tabulate dependency."""
    def render(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6f}"
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(render(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def _comparison_chart_map() -> list[dict[str, str]]:
    return [
        {"figure": "01_annualised_return", "question": "How does OOS return compare across frozen conditions?", "data": "comparison_summary.csv"},
        {"figure": "02_cvar", "question": "How does OOS tail risk compare?", "data": "comparison_summary.csv"},
        {"figure": "03_sharpe", "question": "How does risk-adjusted performance compare?", "data": "comparison_summary.csv"},
        {"figure": "04_allocation_concentration", "question": "Does capacity change allocation concentration?", "data": "comparison_summary.csv"},
        {"figure": "05_capacity_effects", "question": "What are the predefined V3−V1 and V4−V2 differences?", "data": "architecture_effects.csv"},
        {"figure": "06_sharpe_by_fold", "question": "Are effects consistent across folds?", "data": "comparison_fold_metrics.csv"},
    ]


def _print_manifest_confirmation(manifest: dict[str, Any]) -> None:
    protocol = manifest["protocol"]
    print(json.dumps({
        "condition": protocol.get("experiment_condition"), "status": manifest["status"],
        "manifest_sha256": manifest["manifest_sha256"], "policy_net_arch": protocol["policy_net_arch"],
        "action_logit_scale": protocol["action_logit_scale"], "total_timesteps": protocol["total_timesteps"],
        "folds": manifest["expected_folds"], "seeds": protocol["seeds"], "variants": protocol["variants"],
        "expected_trainings": manifest["expected_trainings"], "device": protocol["device"],
        "normalization": {"observations": protocol["observation_normalization"], "rewards": protocol["reward_normalization"]},
    }, indent=2), flush=True)


def _print_cpu_diagnostic() -> None:
    print(json.dumps({"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(), "execution_device": "cpu"}, indent=2), flush=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
    temporary.replace(path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    return args


if __name__ == "__main__":
    main()
