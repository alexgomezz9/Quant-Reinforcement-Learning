"""Build the read-only evidence package used by the TFM LaTeX source.

This script never trains models and never writes below ``outputs/``. It
discovers V1--V4 from manifest contents, validates their frozen protocols and
derives clearly labelled fold-based and concatenated-OOS reporting tables.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_ROOT = REPO_ROOT / "outputs" / "experiments"
GENERATED_ROOT = REPO_ROOT / "memoria" / "generated"
TICKERS = ["SPY", "EFA", "TLT", "IEF", "GLD", "VNQ", "DBC", "SHV"]
SEEDS = [20, 7, 2020]
VARIANTS = ["ppo_baseline", "ppo_cvar_0p079", "ppo_cvar_0p16"]
VARIANT_LABELS = {
    "ppo_baseline": "Baseline",
    "ppo_cvar_0p079": "CVaR 0,079",
    "ppo_cvar_0p16": "CVaR 0,16",
}
METRICS = [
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
]
SPECS = {
    "V1": {"arch": [64, 64], "scale": 5.0, "timesteps": 20480},
    "V2": {"arch": [64, 64], "scale": 3.0, "timesteps": 40960},
    "V3": {"arch": [128, 128], "scale": 5.0, "timesteps": 20480},
    "V4": {"arch": [128, 128], "scale": 3.0, "timesteps": 40960},
}


def main() -> None:
    generated_at = datetime.now(UTC).isoformat()
    roots = discover_experiments()
    audit = audit_experiments(roots, generated_at)
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    (GENERATED_ROOT / "figures").mkdir(parents=True, exist_ok=True)

    protocols = build_protocol_table(roots)
    folds = pd.DataFrame(_read_json(roots["V1"] / "experiment_manifest.json")["folds"])
    fold_results = build_fold_results(roots)
    concatenated = build_concatenated_results(roots)
    consistency = build_fold_consistency(roots)
    seed_variability = build_seed_variability(roots)
    allocations = build_allocations(roots)
    benchmark_fold, benchmark_concat = build_benchmark_tables(roots)
    architecture = pd.read_csv(
        EXPERIMENTS_ROOT / "comparison_v1_v2_v3_v4" / "architecture_effects.csv"
    )

    tables = {
        "experiment_protocols.csv": protocols,
        "walk_forward_folds.csv": folds,
        "main_results_fold_based.csv": fold_results,
        "results_concatenated_oos.csv": concatenated,
        "fold_consistency.csv": consistency,
        "seed_variability.csv": seed_variability,
        "allocations.csv": allocations,
        "benchmark_results_fold_based.csv": benchmark_fold,
        "benchmark_results_concatenated_oos.csv": benchmark_concat,
        "architecture_effects.csv": architecture,
    }
    for filename, frame in tables.items():
        frame.to_csv(GENERATED_ROOT / filename, index=False)

    write_latex_tables(
        protocols=protocols,
        fold_results=fold_results,
        concatenated=concatenated,
        consistency=consistency,
        seed_variability=seed_variability,
        allocations=allocations,
        architecture=architecture,
        benchmark_fold=benchmark_fold,
        generated_at=generated_at,
    )
    figure_sources = copy_selected_figures(roots)
    seed_figure_sources = make_seed_variability_figure(seed_variability)
    figure_sources.update(seed_figure_sources)
    write_readme(roots, generated_at)
    _write_json(GENERATED_ROOT / "audit_v1_v4.json", audit)
    write_provenance(roots, tables, figure_sources, generated_at)
    print(f"Generated thesis evidence package at {GENERATED_ROOT}")


def discover_experiments(root: Path = EXPERIMENTS_ROOT) -> dict[str, Path]:
    matches: dict[str, list[Path]] = {name: [] for name in SPECS}
    for manifest_path in root.rglob("experiment_manifest.json"):
        manifest = _read_json(manifest_path)
        protocol = manifest.get("protocol", {})
        for name, spec in SPECS.items():
            if (
                manifest.get("status") == "FROZEN_BEFORE_OOS_TEST"
                and manifest.get("expected_trainings") == 108
                and protocol.get("policy_net_arch") == spec["arch"]
                and float(protocol.get("action_logit_scale", -1)) == spec["scale"]
                and int(protocol.get("total_timesteps", -1)) == spec["timesteps"]
                and protocol.get("seeds") == SEEDS
            ):
                matches[name].append(manifest_path.parent)
    for name, found in matches.items():
        if len(found) != 1:
            raise RuntimeError(f"expected one manifest-defined {name}, found {found}")
    return {name: found[0] for name, found in matches.items()}


def audit_experiments(
    roots: dict[str, Path], generated_at: str
) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    canonical_folds: list[dict[str, Any]] | None = None
    parameter_counts: dict[str, int] = {}
    expected_common = {
        "policy": "MlpPolicy",
        "learning_rate": 0.0003,
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 5,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "device": "cpu",
        "transaction_cost_bps": 5,
        "cvar_alpha": 0.05,
        "cvar_window": 60,
        "observation_normalization": False,
        "reward_normalization": False,
        "seeds": SEEDS,
    }
    for name, root in roots.items():
        manifest_path = root / "experiment_manifest.json"
        manifest = _read_json(manifest_path)
        protocol = manifest["protocol"]
        for key, expected in expected_common.items():
            if protocol.get(key) != expected:
                raise RuntimeError(
                    f"{name}: {key}={protocol.get(key)!r}, expected {expected!r}"
                )
        if manifest_digest(manifest) != manifest["manifest_sha256"]:
            raise RuntimeError(f"{name}: invalid manifest self-digest")
        if _sha256(REPO_ROOT / manifest["data"]["returns_path"]) != manifest["data"]["returns_sha256"]:
            raise RuntimeError(f"{name}: processed return data changed")
        if canonical_folds is None:
            canonical_folds = manifest["folds"]
        elif manifest["folds"] != canonical_folds:
            raise RuntimeError(f"{name}: folds differ from V1")
        expected_variants = [
            {"name": "ppo_baseline", "reward_mode": "baseline", "cvar_lambda": 0.0},
            {"name": "ppo_cvar_0p079", "reward_mode": "risk_aware", "cvar_lambda": 0.079},
            {"name": "ppo_cvar_0p16", "reward_mode": "risk_aware", "cvar_lambda": 0.16},
        ]
        if protocol["variants"] != expected_variants:
            raise RuntimeError(f"{name}: unexpected reward variants")
        summaries = list((root / "runs").glob("fold_*/ppo_*/seed_*/run_summary.json"))
        models = list((root / "runs").glob("fold_*/ppo_*/seed_*/ppo_model.zip"))
        keys: set[tuple[int, str, int]] = set()
        for path in summaries:
            summary = _read_json(path)
            if summary.get("status") != "COMPLETE" or summary.get("manifest_sha256") != manifest["manifest_sha256"]:
                raise RuntimeError(f"{name}: invalid run summary {path}")
            keys.add((int(summary["fold"]), summary["variant"], int(summary["seed"])))
        expected_keys = {
            (fold, variant, seed)
            for fold in range(12)
            for variant in VARIANTS
            for seed in SEEDS
        }
        if keys != expected_keys or len(models) != 108:
            raise RuntimeError(f"{name}: incomplete 108-run matrix")
        current_mismatches = []
        for relative, expected_hash in manifest["implementation_sha256"].items():
            path = REPO_ROOT / relative
            current_hash = _sha256(path) if path.exists() else None
            if current_hash != expected_hash:
                current_mismatches.append(
                    {
                        "path": relative,
                        "expected_sha256": expected_hash,
                        "current_sha256": current_hash,
                    }
                )
        model = PPO.load(models[0], device="cpu")
        parameter_count = sum(
            parameter.numel()
            for parameter in model.policy.parameters()
            if parameter.requires_grad
        )
        parameter_counts[name] = parameter_count
        reports[name] = {
            "root": str(root.relative_to(REPO_ROOT)),
            "manifest_sha256": manifest["manifest_sha256"],
            "manifest_file_sha256": _sha256(manifest_path),
            "manifest_self_digest_valid": True,
            "data_sha256_valid": True,
            "complete_run_summaries": len(summaries),
            "unique_fold_variant_seed_keys": len(keys),
            "saved_models": len(models),
            "protocol": protocol,
            "trainable_parameters": parameter_count,
            "current_implementation_mismatches": current_mismatches,
        }
    if parameter_counts["V1"] != parameter_counts["V2"] or parameter_counts["V3"] != parameter_counts["V4"]:
        raise RuntimeError("parameter count differs within a shared architecture")
    if parameter_counts["V1"] >= parameter_counts["V3"]:
        raise RuntimeError("128x128 policy should contain more parameters")
    recovered = {}
    for mismatch in reports["V1"]["current_implementation_mismatches"]:
        relative = mismatch["path"]
        blob = subprocess.run(
            ["git", "show", f"ed7a4e3:{relative}"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
        ).stdout
        recovered_hash = hashlib.sha256(blob).hexdigest()
        if recovered_hash != mismatch["expected_sha256"]:
            raise RuntimeError(f"V1 historical source recovery failed for {relative}")
        recovered[relative] = recovered_hash
    reports["V1"]["historical_snapshot_recovery"] = {
        "commit": "ed7a4e3",
        "note": (
            "This later commit contains configs/default.yaml and "
            "scripts/run_final_experiment.py whose hashes exactly match V1."
        ),
        "recovered_sha256": recovered,
    }
    configs = _load_experiment_configs(roots)
    canonical_features = configs["V1"]["features"]
    canonical_risk = {"cvar_alpha": 0.05, "cvar_window": 60}
    for name, config in configs.items():
        if config["features"] != canonical_features:
            raise RuntimeError(f"{name}: feature configuration differs")
        if config["risk"] != canonical_risk:
            raise RuntimeError(f"{name}: risk configuration differs")
        if config["costs"]["baseline_bps"] != 5:
            raise RuntimeError(f"{name}: primary cost differs from 5 bps")
    benchmark_hashes = {
        name: _sha256(root / "benchmark_fold_metrics.csv")
        for name, root in roots.items()
    }
    if len(set(benchmark_hashes.values())) != 1:
        raise RuntimeError("deterministic benchmark fold results differ across V1--V4")
    data_manifest_path = REPO_ROOT / "data" / "processed" / "data_manifest.json"
    data_manifest = _read_json(data_manifest_path)
    if data_manifest["tickers"] != TICKERS:
        raise RuntimeError("processed data ticker order differs from experiment order")
    return {
        "generated_at_utc": generated_at,
        "status": "PASS_WITH_DOCUMENTED_V1_CURRENT_FILE_MISMATCH",
        "experiments": reports,
        "total_complete_run_summaries": sum(
            report["complete_run_summaries"] for report in reports.values()
        ),
        "total_models": sum(report["saved_models"] for report in reports.values()),
        "folds_identical_across_experiments": True,
        "benchmark_fold_file_sha256_by_experiment": benchmark_hashes,
        "benchmark_fold_files_identical": True,
        "processed_data_artifacts": {
            "manifest_sha256": _sha256(data_manifest_path),
            "prices_sha256": _sha256(
                REPO_ROOT / "data" / "processed" / "prices.parquet"
            ),
            "simple_returns_sha256": _sha256(
                REPO_ROOT / "data" / "processed" / "simple_returns.parquet"
            ),
            "price_observations": data_manifest["price_observations"],
            "return_observations": data_manifest["return_observations"],
        },
        "features": canonical_features,
        "risk": canonical_risk,
        "primary_transaction_cost_bps": 5,
    }


def _load_experiment_configs(roots: dict[str, Path]) -> dict[str, dict[str, Any]]:
    v1_blob = subprocess.run(
        ["git", "show", "ed7a4e3:configs/default.yaml"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    with (REPO_ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        current = yaml.safe_load(file)
    configs = {
        "V1": yaml.safe_load(v1_blob),
        "V2": deepcopy(current),
    }
    for name in ("V3", "V4"):
        with (roots[name] / "frozen_config.yaml").open(encoding="utf-8") as file:
            configs[name] = yaml.safe_load(file)
    return configs


def build_protocol_table(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        manifest = _read_json(roots[name] / "experiment_manifest.json")
        protocol = manifest["protocol"]
        rows.append(
            {
                "experiment": name,
                "role": "principal" if name == "V1" else "post_hoc_sensitivity",
                "policy": protocol["policy"],
                "policy_net_arch": "x".join(map(str, protocol["policy_net_arch"])),
                "action_logit_scale": protocol["action_logit_scale"],
                "total_timesteps": protocol["total_timesteps"],
                "rollouts_n_steps_256": protocol["total_timesteps"] // protocol["n_steps"],
                "minibatches_per_epoch": protocol["n_steps"] // protocol["batch_size"],
                "approx_minibatch_updates": protocol["total_timesteps"] // protocol["n_steps"] * protocol["n_epochs"] * protocol["n_steps"] // protocol["batch_size"],
                "learning_rate": protocol["learning_rate"],
                "n_steps": protocol["n_steps"],
                "batch_size": protocol["batch_size"],
                "n_epochs": protocol["n_epochs"],
                "gamma": protocol["gamma"],
                "gae_lambda": protocol["gae_lambda"],
                "clip_range": protocol["clip_range"],
                "ent_coef": protocol["ent_coef"],
                "vf_coef": protocol["vf_coef"],
                "max_grad_norm": protocol["max_grad_norm"],
                "device": protocol["device"],
                "transaction_cost_bps": protocol["transaction_cost_bps"],
                "cvar_alpha": protocol["cvar_alpha"],
                "cvar_window": protocol["cvar_window"],
                "seeds": ",".join(map(str, protocol["seeds"])),
                "folds": manifest["expected_folds"],
                "models": manifest["expected_trainings"],
                "manifest_sha256": manifest["manifest_sha256"],
            }
        )
    return pd.DataFrame(rows)


def build_fold_results(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        aggregate = pd.read_csv(roots[name] / "aggregate_summary.csv")
        ppo = aggregate[aggregate["strategy"].isin(VARIANTS)]
        means = ppo.pivot(index="strategy", columns="metric", values="mean")
        allocation = _fold_based_allocation_summary(roots[name])
        for variant in VARIANTS:
            row: dict[str, Any] = {"experiment": name, "strategy": variant}
            row.update({metric: means.loc[variant, metric] for metric in METRICS})
            row.update(allocation.loc[variant].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def _fold_based_allocation_summary(root: Path) -> pd.DataFrame:
    weights = pd.read_csv(root / "portfolio_weights.csv")
    weights = weights[weights["seed"].notna()].copy()
    columns = [f"weight_{ticker}" for ticker in TICKERS]
    matrix = weights[columns].to_numpy(float)
    weights["hhi"] = np.square(matrix).sum(axis=1)
    weights["row_max_weight"] = matrix.max(axis=1)
    weights["concentration_ge_0p95"] = weights["row_max_weight"] >= 0.95
    run = weights.groupby(["fold", "strategy", "seed"]).agg(
        mean_hhi=("hhi", "mean"),
        mean_max_weight=("row_max_weight", "mean"),
        max_weight_observed=("row_max_weight", "max"),
        concentration_fraction_ge_0p95=("concentration_ge_0p95", "mean"),
    )
    fold = run.groupby(["fold", "strategy"]).mean()
    result = fold.groupby("strategy").mean()
    global_max = weights.groupby("strategy")["row_max_weight"].max()
    result["max_weight_observed"] = global_max
    return result


def build_concatenated_results(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        frame = pd.read_csv(roots[name] / "concatenated_oos_metrics.csv")
        frame = frame[frame["seed"].notna()]
        allocation = _concatenated_allocation_summary(roots[name])
        for strategy, group in frame.groupby("strategy"):
            row: dict[str, Any] = {
                "experiment": name,
                "strategy": strategy,
                "n_seeds": len(group),
                "observations_per_seed": int(group["observations_oos"].iloc[0]),
            }
            for metric in METRICS:
                row[metric] = group[metric].mean()
                row[f"{metric}_std_between_seeds"] = group[metric].std(ddof=1)
            row.update(allocation.loc[strategy].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def _concatenated_allocation_summary(root: Path) -> pd.DataFrame:
    weights = pd.read_csv(root / "portfolio_weights.csv")
    weights = weights[weights["seed"].notna()].copy()
    columns = [f"weight_{ticker}" for ticker in TICKERS]
    matrix = weights[columns].to_numpy(float)
    weights["hhi"] = np.square(matrix).sum(axis=1)
    weights["row_max_weight"] = matrix.max(axis=1)
    weights["concentration_ge_0p95"] = weights["row_max_weight"] >= 0.95
    return weights.groupby("strategy").agg(
        mean_hhi=("hhi", "mean"),
        mean_max_weight=("row_max_weight", "mean"),
        max_weight_observed=("row_max_weight", "max"),
        concentration_fraction_ge_0p95=("concentration_ge_0p95", "mean"),
    )


def build_fold_consistency(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        frame = pd.read_csv(roots[name] / "fold_summary.csv").set_index(
            ["fold", "variant"]
        )
        baseline = frame.xs("ppo_baseline", level="variant")
        for variant in VARIANTS[1:]:
            candidate = frame.xs(variant, level="variant")
            cvar_diff = candidate["cvar_loss_top_k_mean"] - baseline["cvar_loss_top_k_mean"]
            mdd_diff = candidate["max_drawdown_mean"] - baseline["max_drawdown_mean"]
            return_diff = candidate["annualised_return_mean"] - baseline["annualised_return_mean"]
            rows.append(
                {
                    "experiment": name,
                    "strategy": variant,
                    "cvar_absolute_difference_vs_baseline": cvar_diff.mean(),
                    "cvar_relative_difference_vs_baseline": cvar_diff.mean() / baseline["cvar_loss_top_k_mean"].mean(),
                    "folds_cvar_lower": int((cvar_diff < 0).sum()),
                    "folds_total": len(cvar_diff),
                    "max_drawdown_absolute_difference_vs_baseline": mdd_diff.mean(),
                    "max_drawdown_relative_magnitude_improvement": (
                        baseline["max_drawdown_mean"].abs().mean()
                        - candidate["max_drawdown_mean"].abs().mean()
                    ) / baseline["max_drawdown_mean"].abs().mean(),
                    "folds_max_drawdown_better": int((mdd_diff > 0).sum()),
                    "annualised_return_difference_vs_baseline": return_diff.mean(),
                    "folds_annualised_return_higher": int((return_diff > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def build_seed_variability(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        concat = pd.read_csv(roots[name] / "concatenated_oos_metrics.csv")
        concat = concat[concat["seed"].notna()]
        folds = pd.read_csv(roots[name] / "fold_summary.csv")
        for variant in VARIANTS:
            concat_group = concat[concat["strategy"] == variant]
            fold_group = folds[folds["variant"] == variant]
            for metric in METRICS:
                rows.append(
                    {
                        "experiment": name,
                        "strategy": variant,
                        "metric": metric,
                        "concatenated_std_between_seeds": concat_group[metric].std(ddof=1),
                        "mean_within_fold_std_between_seeds": fold_group[f"{metric}_std"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def build_allocations(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in SPECS:
        weights = pd.read_csv(roots[name] / "portfolio_weights.csv")
        weights = weights[weights["seed"].notna()]
        for strategy, group in weights.groupby("strategy"):
            for ticker in TICKERS:
                values = group[f"weight_{ticker}"]
                rows.append(
                    {
                        "experiment": name,
                        "strategy": strategy,
                        "ticker": ticker,
                        "mean_weight": values.mean(),
                        "std_weight_observations": values.std(ddof=1),
                        "min_weight": values.min(),
                        "max_weight": values.max(),
                        "observations": len(values),
                    }
                )
    return pd.DataFrame(rows)


def build_benchmark_tables(
    roots: dict[str, Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = roots["V1"]
    folds = pd.read_csv(source / "benchmark_fold_metrics.csv")
    fold_rows = []
    for strategy, group in folds.groupby("strategy"):
        row: dict[str, Any] = {"strategy": strategy, "n_folds": len(group)}
        for metric in METRICS:
            row[metric] = group[metric].mean()
            row[f"{metric}_std_across_folds"] = group[metric].std(ddof=1)
        fold_rows.append(row)
    concat = pd.read_csv(source / "concatenated_oos_metrics.csv")
    concat = concat[concat["seed"].isna()].copy()
    return pd.DataFrame(fold_rows), concat


def write_latex_tables(**values: Any) -> None:
    generated_at = values["generated_at"]
    _write_latex(
        "table_experiment_protocols.tex",
        _protocol_latex(values["protocols"]),
        "experiment manifests V1--V4",
        "frozen protocol lookup",
        generated_at,
    )
    _write_latex(
        "table_main_results.tex",
        _results_latex(values["fold_results"], "Resultados OOS por folds", "tab:main-results"),
        "aggregate_summary.csv and portfolio_weights.csv for V1--V4",
        "seed mean within fold, then mean across 12 folds",
        generated_at,
    )
    _write_latex(
        "table_concatenated_results.tex",
        _results_latex(values["concatenated"], "Resultados OOS concatenados", "tab:concat-results"),
        "concatenated_oos_metrics.csv and portfolio_weights.csv for V1--V4",
        "chronological OOS return concatenation per seed, then mean across seeds",
        generated_at,
    )
    _write_latex(
        "table_fold_consistency.tex",
        _consistency_latex(values["consistency"]),
        "fold_summary.csv for V1--V4",
        "paired fold differences after seed averaging",
        generated_at,
    )
    _write_latex(
        "table_seed_variability.tex",
        _seed_latex(values["seed_variability"]),
        "concatenated_oos_metrics.csv and fold_summary.csv for V1--V4",
        "sample standard deviation across three seeds",
        generated_at,
    )
    _write_latex(
        "table_allocations.tex",
        _allocations_latex(values["allocations"]),
        "portfolio_weights.csv for V1--V4",
        "mean over all OOS target-weight observations and seeds",
        generated_at,
    )
    _write_latex(
        "table_architecture_sensitivity.tex",
        _architecture_latex(values["architecture"]),
        "comparison_v1_v2_v3_v4/architecture_effects.csv",
        "right experiment minus left experiment on concatenated seed means",
        generated_at,
    )
    _write_latex(
        "table_benchmarks.tex",
        _benchmark_latex(values["benchmark_fold"]),
        "final_v1_frozen/benchmark_fold_metrics.csv",
        "mean across 12 deterministic benchmark folds",
        generated_at,
    )


def _protocol_latex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples():
        rows.append(
            f"{row.experiment} & {row.policy_net_arch} & {row.action_logit_scale:g} & "
            f"{row.total_timesteps:,} & {row.rollouts_n_steps_256} & "
            f"{row.approx_minibatch_updates:,} \\\\".replace(",", "\\,")
        )
    return _table("Experimentos PPO congelados", "tab:protocols", "lrrrrr", "Exp. & Red & Escala & Timesteps & Rollouts & Updates aprox. \\\\ \\midrule", rows)


def _results_latex(frame: pd.DataFrame, caption: str, label: str) -> str:
    rows = []
    for row in frame.itertuples():
        rows.append(
            f"{row.experiment} & {VARIANT_LABELS[row.strategy]} & "
            f"{100*row.annualised_return:.2f} & {100*row.annualised_volatility:.2f} & "
            f"{row.sharpe_ratio_rf0:.2f} & {row.sortino_ratio_rf0:.2f} & "
            f"{100*row.max_drawdown:.2f} & {100*row.var_loss:.2f} & "
            f"{100*row.cvar_loss_top_k:.2f} & {row.total_turnover:.2f} \\\\"
        )
    return _table(caption, label, "llrrrrrrrr", "Exp. & Reward & Ret. (\\%) & Vol. (\\%) & Sharpe & Sortino & MDD (\\%) & VaR (\\%) & CVaR (\\%) & Turnover \\\\ \\midrule", rows, resize=True)


def _consistency_latex(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples():
        rows.append(
            f"{row.experiment} & {VARIANT_LABELS[row.strategy]} & "
            f"{100*row.cvar_absolute_difference_vs_baseline:+.2f} & "
            f"{100*row.cvar_relative_difference_vs_baseline:+.1f} & "
            f"{row.folds_cvar_lower}/12 & "
            f"{100*row.max_drawdown_absolute_difference_vs_baseline:+.2f} & "
            f"{row.folds_max_drawdown_better}/12 \\\\"
        )
    return _table("Consistencia por fold frente al baseline PPO", "tab:fold-consistency", "llrrrrr", "Exp. & Reward & $\\Delta$CVaR (pp) & $\\Delta$CVaR rel. (\\%) & Folds CVaR menor & $\\Delta$MDD (pp) & Folds MDD mejor \\\\ \\midrule", rows, resize=True)


def _seed_latex(frame: pd.DataFrame) -> str:
    metrics = ["annualised_return", "sharpe_ratio_rf0", "cvar_loss_top_k"]
    pivot = frame[frame["metric"].isin(metrics)].pivot(index=["experiment", "strategy"], columns="metric", values="concatenated_std_between_seeds").reset_index()
    rows = []
    for row in pivot.itertuples():
        rows.append(f"{row.experiment} & {VARIANT_LABELS[row.strategy]} & {100*row.annualised_return:.2f} & {row.sharpe_ratio_rf0:.2f} & {100*row.cvar_loss_top_k:.2f} \\\\ ")
    return _table("Variabilidad entre seeds en OOS concatenado", "tab:seed-variability", "llrrr", "Exp. & Reward & $\\sigma$ retorno (pp) & $\\sigma$ Sharpe & $\\sigma$ CVaR (pp) \\\\ \\midrule", rows)


def _allocations_latex(frame: pd.DataFrame) -> str:
    pivot = frame.pivot(index=["experiment", "strategy"], columns="ticker", values="mean_weight").reset_index()
    rows = []
    for row in pivot.itertuples():
        weights = " & ".join(f"{100*getattr(row, ticker):.1f}" for ticker in TICKERS)
        rows.append(f"{row.experiment} & {VARIANT_LABELS[row.strategy]} & {weights} \\\\ ")
    header = "Exp. & Reward & " + " & ".join(TICKERS) + " \\\\ \\midrule"
    return _table("Pesos medios OOS por activo (\\%)", "tab:allocations", "ll" + "r" * len(TICKERS), header, rows, resize=True)


def _architecture_latex(frame: pd.DataFrame) -> str:
    selected = frame[
        frame["contrast"].isin(["capacity_scale5_steps20480", "capacity_scale3_steps40960"])
        & frame["metric"].isin(["annualised_return", "sharpe_ratio_rf0", "max_drawdown", "cvar_loss_top_k", "total_turnover"])
    ]
    pivot = selected.pivot(index=["contrast", "left_experiment", "right_experiment", "strategy"], columns="metric", values="difference_right_minus_left").reset_index()
    rows = []
    for row in pivot.itertuples():
        contrast = f"{row.right_experiment}$-${row.left_experiment}"
        rows.append(f"{contrast} & {VARIANT_LABELS[row.strategy]} & {100*row.annualised_return:+.2f} & {row.sharpe_ratio_rf0:+.2f} & {100*row.max_drawdown:+.2f} & {100*row.cvar_loss_top_k:+.2f} & {row.total_turnover:+.2f} \\\\ ")
    return _table("Sensibilidad a la capacidad de la red", "tab:architecture", "llrrrrr", "Contraste & Reward & $\\Delta$Ret. (pp) & $\\Delta$Sharpe & $\\Delta$MDD (pp) & $\\Delta$CVaR (pp) & $\\Delta$Turnover \\\\ \\midrule", rows, resize=True)


def _benchmark_latex(frame: pd.DataFrame) -> str:
    labels = {"equal_weight_daily": "Equal Weight diario", "buy_and_hold_equal_weight": "Buy \\& Hold EW", "static_allocation_daily": "Static Allocation diario"}
    rows = []
    for row in frame.itertuples():
        rows.append(f"{labels[row.strategy]} & {100*row.annualised_return:.2f} & {100*row.annualised_volatility:.2f} & {row.sharpe_ratio_rf0:.2f} & {row.sortino_ratio_rf0:.2f} & {100*row.max_drawdown:.2f} & {100*row.cvar_loss_top_k:.2f} & {row.total_turnover:.2f} \\\\ ")
    return _table("Benchmarks OOS por folds", "tab:benchmarks", "lrrrrrrr", "Estrategia & Ret. (\\%) & Vol. (\\%) & Sharpe & Sortino & MDD (\\%) & CVaR (\\%) & Turnover \\\\ \\midrule", rows, resize=True)


def _table(caption: str, label: str, columns: str, header: str, rows: list[str], resize: bool = False) -> str:
    tabular = "\n".join([f"\\begin{{tabular}}{{{columns}}}", "\\toprule", header, *rows, "\\bottomrule", "\\end{tabular}"])
    if resize:
        tabular = "\\resizebox{\\textwidth}{!}{%\n" + tabular + "\n}"
    return "\n".join(["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", tabular, "\\end{table}"])


def _write_latex(filename: str, body: str, sources: str, aggregation: str, generated_at: str) -> None:
    header = f"% Generated: {generated_at}\n% Sources: {sources}\n% Aggregation: {aggregation}\n"
    (GENERATED_ROOT / filename).write_text(header + body + "\n", encoding="utf-8")


def copy_selected_figures(roots: dict[str, Path]) -> dict[str, list[str]]:
    comparison = EXPERIMENTS_ROOT / "comparison_v1_v2_v3_v4" / "figures"
    selected = {
        "fig_v1_equity_curve_oos.pdf": roots["V1"] / "figures" / "01_equity_curve_oos.pdf",
        "fig_v1_drawdown_oos.pdf": roots["V1"] / "figures" / "02_drawdown_oos.pdf",
        "fig_v1_cvar_by_strategy.pdf": roots["V1"] / "figures" / "03_cvar_by_strategy.pdf",
        "fig_v1_turnover_costs.pdf": roots["V1"] / "figures" / "06_turnover_costs.pdf",
        "fig_v1_mean_allocation.pdf": roots["V1"] / "figures" / "07_mean_allocation.pdf",
        "fig_v1_v4_cvar.pdf": comparison / "02_cvar.pdf",
        "fig_v1_v4_allocation_concentration.pdf": comparison / "04_allocation_concentration.pdf",
        "fig_v1_v4_capacity_effects.pdf": comparison / "05_capacity_effects.pdf",
        "fig_v1_v4_sharpe_by_fold.pdf": comparison / "06_sharpe_by_fold.pdf",
    }
    result: dict[str, list[str]] = {}
    for destination, source in selected.items():
        target = GENERATED_ROOT / "figures" / destination
        shutil.copy2(source, target)
        result[str(target.relative_to(GENERATED_ROOT))] = [str(source.relative_to(REPO_ROOT))]
    return result


def make_seed_variability_figure(frame: pd.DataFrame) -> dict[str, list[str]]:
    source = frame[frame["metric"].isin(["annualised_return", "cvar_loss_top_k"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    colors = {"ppo_baseline": "#2457A6", "ppo_cvar_0p079": "#D28B26", "ppo_cvar_0p16": "#7A7F2B"}
    for ax, metric, title in zip(axes, ["annualised_return", "cvar_loss_top_k"], ["Retorno anualizado", "CVaR 95 %"], strict=True):
        subset = source[source["metric"] == metric]
        pivot = subset.pivot(index="experiment", columns="strategy", values="concatenated_std_between_seeds")[VARIANTS]
        x = np.arange(len(pivot.index)); width = 0.25
        for offset, strategy in enumerate(VARIANTS):
            ax.bar(x + (offset - 1) * width, 100 * pivot[strategy], width, label=VARIANT_LABELS[strategy], color=colors[strategy], edgecolor="#333333", linewidth=0.5)
        ax.set_xticks(x, pivot.index); ax.set_title(title); ax.set_ylabel("Desviación entre seeds (pp)")
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6); ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Variabilidad entre seeds en las trayectorias OOS concatenadas", x=0.04, ha="left", fontsize=13)
    fig.tight_layout()
    paths = [GENERATED_ROOT / "figures" / "fig_seed_variability.png", GENERATED_ROOT / "figures" / "fig_seed_variability.pdf"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    sources = [str((GENERATED_ROOT / "seed_variability.csv").relative_to(REPO_ROOT))]
    return {str(path.relative_to(GENERATED_ROOT)): sources for path in paths}


def write_readme(roots: dict[str, Path], generated_at: str) -> None:
    lines = [
        "# Paquete de evidencia generado para la memoria", "",
        f"Generado en UTC: `{generated_at}`.", "",
        "Este directorio contiene exclusivamente derivaciones de reporting. No entrena modelos, no modifica `outputs/` y no selecciona retrospectivamente configuraciones, folds o seeds.", "",
        "## Regeneración", "", "```bash", ".venv/bin/python scripts/build_thesis_evidence.py", "```", "",
        "## Fuentes congeladas", "",
    ]
    for name, root in roots.items():
        manifest = _read_json(root / "experiment_manifest.json")
        lines.append(f"- {name}: `{root.relative_to(REPO_ROOT)}`; manifest `{manifest['manifest_sha256']}`.")
    lines.extend([
        "", "## Convenciones de tablas", "",
        "- `main_results_fold_based.csv`: primero media de las tres seeds dentro de cada fold; después media entre los 12 folds.",
        "- `results_concatenated_oos.csv`: concatenación cronológica de los 12 tests por seed; después media y desviación entre tres seeds.",
        "- `fold_consistency.csv`: diferencias emparejadas por fold frente al baseline de la misma versión.",
        "- Los CSV conservan precisión fuente; los fragmentos `.tex` redondean sólo para presentación.",
        "- Las figuras copiadas conservan el contenido original. `fig_seed_variability` es la única figura nueva y usa exclusivamente `seed_variability.csv`.",
        "", "## Uso en LaTeX", "",
        "Los archivos `.tex` son fragmentos autocontenidos de tabla y requieren `booktabs` y `graphicx`, ya presentes en la plantilla. Se pueden incluir con `\\input{generated/table_main_results}` desde `memoria/main.tex` o un capítulo.",
        "", "La carpeta no contiene bibliografía ni prosa final de conclusiones.",
    ])
    (GENERATED_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_provenance(
    roots: dict[str, Path],
    tables: dict[str, pd.DataFrame],
    figure_sources: dict[str, list[str]],
    generated_at: str,
) -> None:
    source_files: set[Path] = {
        REPO_ROOT / "data" / "processed" / "data_manifest.json",
        REPO_ROOT / "data" / "processed" / "prices.parquet",
        REPO_ROOT / "data" / "processed" / "simple_returns.parquet",
    }
    for root in roots.values():
        source_files.update(
            {
                root / "experiment_manifest.json",
                root / "aggregate_summary.csv",
                root / "fold_summary.csv",
                root / "concatenated_oos_metrics.csv",
                root / "portfolio_weights.csv",
                root / "benchmark_fold_metrics.csv",
                root / "anomaly_report.json",
            }
        )
    source_files.add(
        EXPERIMENTS_ROOT
        / "comparison_v1_v2_v3_v4"
        / "architecture_effects.csv"
    )
    source_files.add(
        EXPERIMENTS_ROOT
        / "comparison_v1_v2_v3_v4"
        / "reporting_correction.json"
    )
    outputs = [
        path
        for path in GENERATED_ROOT.rglob("*")
        if path.is_file() and path.name != "provenance.json"
    ]
    all_roots = [str(root.relative_to(REPO_ROOT)) for root in roots.values()]
    table_sources = {
        "experiment_protocols.csv": [
            f"{root}/experiment_manifest.json" for root in all_roots
        ],
        "walk_forward_folds.csv": [f"{all_roots[0]}/experiment_manifest.json"],
        "main_results_fold_based.csv": [
            f"{root}/aggregate_summary.csv" for root in all_roots
        ]
        + [f"{root}/portfolio_weights.csv" for root in all_roots],
        "results_concatenated_oos.csv": [
            f"{root}/concatenated_oos_metrics.csv" for root in all_roots
        ]
        + [f"{root}/portfolio_weights.csv" for root in all_roots],
        "fold_consistency.csv": [
            f"{root}/fold_summary.csv" for root in all_roots
        ],
        "seed_variability.csv": [
            f"{root}/concatenated_oos_metrics.csv" for root in all_roots
        ]
        + [f"{root}/fold_summary.csv" for root in all_roots],
        "allocations.csv": [f"{root}/portfolio_weights.csv" for root in all_roots],
        "benchmark_results_fold_based.csv": [
            f"{all_roots[0]}/benchmark_fold_metrics.csv"
        ],
        "benchmark_results_concatenated_oos.csv": [
            f"{all_roots[0]}/concatenated_oos_metrics.csv"
        ],
        "architecture_effects.csv": [
            "outputs/experiments/comparison_v1_v2_v3_v4/architecture_effects.csv"
        ],
    }
    table_aggregation = {
        "experiment_protocols.csv": "manifest lookup; no metric aggregation",
        "walk_forward_folds.csv": "manifest lookup; no metric aggregation",
        "main_results_fold_based.csv": (
            "seed mean within fold, then mean across 12 folds"
        ),
        "results_concatenated_oos.csv": (
            "metric recomputation on 3018 chronological OOS returns per seed, "
            "then mean and sample standard deviation across seeds"
        ),
        "fold_consistency.csv": (
            "paired candidate-minus-baseline fold differences after seed averaging"
        ),
        "seed_variability.csv": (
            "sample standard deviation across three seeds, for concatenated "
            "metrics and within each fold"
        ),
        "allocations.csv": (
            "descriptive statistics over all OOS target-weight observations and seeds"
        ),
        "benchmark_results_fold_based.csv": (
            "mean and sample standard deviation across 12 deterministic folds"
        ),
        "benchmark_results_concatenated_oos.csv": (
            "metric recomputation on 3018 chronological deterministic benchmark returns"
        ),
        "architecture_effects.csv": (
            "predefined right-minus-left contrasts on concatenated seed means"
        ),
    }
    latex_sources = {
        "table_experiment_protocols.tex": "experiment_protocols.csv",
        "table_main_results.tex": "main_results_fold_based.csv",
        "table_concatenated_results.tex": "results_concatenated_oos.csv",
        "table_fold_consistency.tex": "fold_consistency.csv",
        "table_seed_variability.tex": "seed_variability.csv",
        "table_allocations.tex": "allocations.csv",
        "table_architecture_sensitivity.tex": "architecture_effects.csv",
        "table_benchmarks.tex": "benchmark_results_fold_based.csv",
    }
    figure_aggregation = {
        "figures/fig_v1_equity_curve_oos.pdf": (
            "chronological concatenated OOS trajectory"
        ),
        "figures/fig_v1_drawdown_oos.pdf": (
            "drawdown on chronological concatenated OOS trajectory"
        ),
        "figures/fig_v1_cvar_by_strategy.pdf": "concatenated OOS metrics",
        "figures/fig_v1_turnover_costs.pdf": "concatenated OOS metrics",
        "figures/fig_v1_mean_allocation.pdf": (
            "mean over OOS target-weight observations"
        ),
        "figures/fig_v1_v4_cvar.pdf": "concatenated OOS seed means",
        "figures/fig_v1_v4_allocation_concentration.pdf": (
            "mean over OOS target-weight observations"
        ),
        "figures/fig_v1_v4_capacity_effects.pdf": (
            "predefined right-minus-left contrasts on concatenated seed means"
        ),
        "figures/fig_v1_v4_sharpe_by_fold.pdf": "fold-based seed means",
        "figures/fig_seed_variability.png": (
            "sample standard deviation across three concatenated OOS seed trajectories"
        ),
        "figures/fig_seed_variability.pdf": (
            "sample standard deviation across three concatenated OOS seed trajectories"
        ),
    }
    provenance = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "generator": "scripts/build_thesis_evidence.py",
        "generator_sha256": _sha256(REPO_ROOT / "scripts" / "build_thesis_evidence.py"),
        "experiment_manifests": {
            name: _read_json(root / "experiment_manifest.json")["manifest_sha256"]
            for name, root in roots.items()
        },
        "source_files_sha256": {
            str(path.relative_to(REPO_ROOT)): _sha256(path)
            for path in sorted(source_files)
        },
        "derived_tables": {
            filename: {
                "rows": len(frame),
                "sha256": _sha256(GENERATED_ROOT / filename),
                "source_files": table_sources[filename],
                "aggregation": table_aggregation[filename],
            }
            for filename, frame in tables.items()
        },
        "latex_tables": {
            filename: {
                "source_table": source,
                "aggregation": table_aggregation[source],
                "sha256": _sha256(GENERATED_ROOT / filename),
            }
            for filename, source in latex_sources.items()
        },
        "figure_sources": figure_sources,
        "derived_figures": {
            filename: {
                "source_files": sources,
                "aggregation": figure_aggregation[filename],
                "sha256": _sha256(GENERATED_ROOT / filename),
            }
            for filename, sources in figure_sources.items()
        },
        "output_files_sha256": {
            str(path.relative_to(GENERATED_ROOT)): _sha256(path)
            for path in sorted(outputs)
        },
        "aggregation_definitions": {
            "fold_based": "mean across seeds within each fold, then descriptive summary across 12 folds",
            "concatenated_oos": "chronological concatenation of 12 non-overlapping test return blocks per seed, metric recomputation, then summary across seeds",
        },
    }
    _write_json(GENERATED_ROOT / "provenance.json", provenance)


def manifest_digest(manifest: dict[str, Any]) -> str:
    payload = deepcopy(manifest)
    payload.pop("manifest_sha256", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
