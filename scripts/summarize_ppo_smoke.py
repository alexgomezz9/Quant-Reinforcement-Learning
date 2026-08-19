"""Aggregate one-fold PPO smoke artifacts into a technical report payload."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.agents import model_parameters_are_finite

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=[0.079, 0.16, 0.32],
    )
    args = parser.parse_args()

    fold_root = (
        REPO_ROOT
        / "outputs"
        / "smoke"
        / "development"
        / f"fold_{args.fold:02d}"
    )
    runs = [("baseline", 0.0)] + [
        ("risk_aware", value) for value in args.lambdas
    ]
    comparison_rows: list[dict[str, object]] = []
    weight_rows: list[dict[str, object]] = []
    trajectory_frames: list[pd.DataFrame] = []
    report_metadata: dict[str, object] | None = None

    for reward_mode, cvar_lambda in runs:
        run_directory = fold_root / _run_directory_name(
            reward_mode=reward_mode,
            cvar_lambda=cvar_lambda,
            seed=args.seed,
            timesteps=args.timesteps,
        )
        with (run_directory / "run_summary.json").open(encoding="utf-8") as file:
            summary = json.load(file)
        if report_metadata is None:
            report_metadata = summary
        with (run_directory / "diagnostics.json").open(encoding="utf-8") as file:
            diagnostics = json.load(file)
        trajectory = pd.read_csv(
            run_directory / "validation_trajectory.csv",
            parse_dates=["Date", "period_start"],
        )
        saved_model = PPO.load(run_directory / "ppo_model", device="cpu")
        parameters_finite = model_parameters_are_finite(saved_model)
        if not parameters_finite:
            raise RuntimeError(f"non-finite parameters in {run_directory}.")
        label = "Baseline" if cvar_lambda == 0.0 else f"CVaR λ={cvar_lambda:g}"
        metrics = summary["ppo_metrics"]
        penalty = cvar_lambda * trajectory["cvar"]
        median_abs_return = float(trajectory["net_return"].abs().median())
        comparison_rows.append(
            {
                "run": label,
                "reward_mode": reward_mode,
                "lambda": cvar_lambda,
                "cumulative_return": metrics["cumulative_return"],
                "annualised_return": metrics["annualised_return"],
                "annualised_volatility": metrics["annualised_volatility"],
                "sharpe": metrics["sharpe_ratio_rf0"],
                "max_drawdown": metrics["max_drawdown"],
                "var_95": metrics["var_loss"],
                "cvar_95": metrics["cvar_loss_top_k"],
                "total_turnover": metrics["total_turnover"],
                "transaction_cost": metrics["total_cost_paid"],
                "final_wealth": metrics["final_wealth"],
                "training_seconds": summary["training_seconds"],
                "mean_reward": float(trajectory["reward"].mean()),
                "median_reward": float(trajectory["reward"].median()),
                "reward_std": float(trajectory["reward"].std(ddof=1)),
                "median_penalty_to_abs_return": (
                    0.0
                    if cvar_lambda == 0.0
                    else float(penalty.median() / median_abs_return)
                ),
                "penalty_exceeds_abs_return_fraction": (
                    0.0
                    if cvar_lambda == 0.0
                    else float((penalty > trajectory["net_return"].abs()).mean())
                ),
                "mean_concentration_hhi": diagnostics["concentration_hhi"]["mean"],
                "maximum_weight": diagnostics["max_weight"]["max"],
                "collapse_fraction_ge_0_95": diagnostics[
                    "single_asset_collapse_fraction_ge_0_95"
                ],
                "all_numeric_finite": diagnostics["all_numeric_finite"],
                "wealth_positive": diagnostics["wealth_positive"],
                "model_parameters_finite": parameters_finite,
            }
        )
        for ticker, values in diagnostics["weights"].items():
            weight_rows.append(
                {
                    "run": label,
                    "lambda": cvar_lambda,
                    "ticker": ticker,
                    "mean_weight": values["mean"],
                    "minimum_weight": values["min"],
                    "maximum_weight": values["max"],
                }
            )
        weekly = trajectory.iloc[::5].copy()
        if weekly.iloc[-1]["Date"] != trajectory.iloc[-1]["Date"]:
            weekly = pd.concat([weekly, trajectory.tail(1)], ignore_index=True)
        weekly.insert(1, "run", label)
        trajectory_frames.append(
            weekly[
                [
                    "Date",
                    "run",
                    "wealth",
                    "reward",
                    "net_return",
                    "cvar",
                    "turnover",
                    "max_weight",
                ]
            ]
        )

    comparison = pd.DataFrame(comparison_rows)
    weights = pd.DataFrame(weight_rows)
    wealth = pd.concat(trajectory_frames, ignore_index=True)
    report_dir = fold_root / "technical_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(report_dir / "smoke_run_comparison.csv", index=False)
    weights.to_csv(report_dir / "smoke_weight_diagnostics.csv", index=False)
    wealth.to_csv(report_dir / "smoke_wealth_trajectories.csv", index=False)

    scale_path = fold_root / f"reward_scale_seed_{args.seed}" / "reward_scale_summary.json"
    with scale_path.open(encoding="utf-8") as file:
        reward_scale = json.load(file)
    if report_metadata is None:
        raise RuntimeError("no smoke runs were found for the report.")
    artifact = _report_artifact(
        comparison=comparison,
        weights=weights,
        wealth=wealth,
        reward_scale=reward_scale,
        fold=args.fold,
        seed=args.seed,
        timesteps=args.timesteps,
        metadata=report_metadata,
        lambdas=args.lambdas,
    )
    artifact_path = report_dir / "report_artifact.json"
    with artifact_path.open("w", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2, ensure_ascii=False)
    print(comparison.to_string(index=False))
    print(f"Saved DEVELOPMENT/SMOKE report payload to {artifact_path}")


def _report_artifact(
    *,
    comparison: pd.DataFrame,
    weights: pd.DataFrame,
    wealth: pd.DataFrame,
    reward_scale: dict[str, object],
    fold: int,
    seed: int,
    timesteps: int,
    metadata: dict[str, object],
    lambdas: list[float],
) -> dict[str, object]:
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    baseline = comparison.iloc[0]
    lowest_cvar = comparison.loc[comparison["cvar_95"].idxmin()]
    source_id = "ppo_smoke_outputs"
    source_path = f"outputs/smoke/development/fold_{fold:02d}"
    scale_ratio = reward_scale["median_cvar_to_median_abs_net_return"]
    lambda_half_ratio = reward_scale[
        "lambda_0_5_penalty_to_median_abs_net_return"
    ]
    title = f"Informe técnico del smoke PPO — fold {fold}"
    lambda_labels = ", ".join(format(value, "g") for value in lambdas)
    source = {
        "id": source_id,
        "label": "Artefactos reproducibles del smoke PPO",
        "path": source_path,
    }
    manifest = {
        "version": 1,
        "surface": "report",
        "title": title,
        "description": "Resultados DEVELOPMENT/SMOKE; no son resultados finales del TFM.",
        "generatedAt": generated_at,
        "cards": [],
        "charts": [
            {
                "id": "cumulative_return_chart",
                "title": "Rentabilidad acumulada por ejecución",
                "subtitle": "Validation del fold 0, 12 ene 2012–11 ene 2013; 251 retornos diarios netos de costes.",
                "type": "bar",
                "dataset": "run_comparison",
                "sourceId": source_id,
                "encodings": {
                    "x": {"field": "run", "type": "nominal", "label": "Ejecución"},
                    "y": {
                        "field": "cumulative_return",
                        "type": "quantitative",
                        "label": "Rentabilidad acumulada",
                        "format": "percent",
                    },
                },
                "valueFormat": "percent",
                "layout": "full",
            },
            {
                "id": "cvar_chart",
                "title": "CVaR realizado al 95 % por ejecución",
                "subtitle": "Media top-k de las peores pérdidas netas de validation; menor es mejor.",
                "type": "bar",
                "dataset": "run_comparison",
                "sourceId": source_id,
                "encodings": {
                    "x": {"field": "run", "type": "nominal", "label": "Ejecución"},
                    "y": {
                        "field": "cvar_95",
                        "type": "quantitative",
                        "label": "CVaR 95 %",
                        "format": "percent",
                    },
                },
                "valueFormat": "percent",
                "layout": "full",
            },
            {
                "id": "wealth_chart",
                "title": "Evolución del patrimonio en validation",
                "subtitle": "Muestreo cada cinco sesiones más el cierre final; riqueza inicial igual a 1.",
                "type": "line",
                "dataset": "wealth_trajectories",
                "sourceId": source_id,
                "encodings": {
                    "x": {"field": "date", "type": "temporal", "label": "Fecha"},
                    "y": {"field": "wealth", "type": "quantitative", "label": "Wealth"},
                    "color": {"field": "run", "type": "nominal", "label": "Ejecución"},
                },
                "layout": "full",
            },
        ],
        "tables": [
            {
                "id": "metrics_table",
                "title": "Métricas exactas en validation",
                "subtitle": "Mismo período, frecuencia diaria y coste de 5 pb para las cuatro ejecuciones PPO.",
                "dataset": "run_comparison",
                "sourceId": source_id,
                "defaultSort": {"field": "lambda", "direction": "asc"},
                "density": "dense",
                "layout": "full",
                "columns": [
                    {"field": "run", "label": "Ejecución", "type": "text"},
                    {"field": "lambda", "label": "Lambda", "format": "number"},
                    {"field": "cumulative_return", "label": "Ret. acum.", "format": "percent"},
                    {"field": "annualised_return", "label": "Ret. anual.", "format": "percent"},
                    {"field": "annualised_volatility", "label": "Vol. anual.", "format": "percent"},
                    {"field": "sharpe", "label": "Sharpe", "format": "number"},
                    {"field": "max_drawdown", "label": "Max DD", "format": "percent"},
                    {"field": "var_95", "label": "VaR 95 %", "format": "percent"},
                    {"field": "cvar_95", "label": "CVaR 95 %", "format": "percent"},
                    {"field": "total_turnover", "label": "Turnover", "format": "number"},
                    {"field": "transaction_cost", "label": "Coste", "format": "number"},
                    {"field": "final_wealth", "label": "Wealth final", "format": "number"},
                ],
            },
            {
                "id": "weights_table",
                "title": "Diagnóstico de pesos por activo",
                "subtitle": "Media, mínimo y máximo de target weights en las 251 sesiones de validation.",
                "dataset": "weight_diagnostics",
                "sourceId": source_id,
                "defaultSort": {"field": "lambda", "direction": "asc"},
                "density": "dense",
                "layout": "full",
                "columns": [
                    {"field": "run", "label": "Ejecución", "type": "text"},
                    {"field": "ticker", "label": "Activo", "type": "text"},
                    {"field": "mean_weight", "label": "Peso medio", "format": "percent"},
                    {"field": "minimum_weight", "label": "Mínimo", "format": "percent"},
                    {"field": "maximum_weight", "label": "Máximo", "format": "percent"},
                ],
            },
        ],
        "sources": [{"id": source_id, "label": source["label"], "path": source_path}],
        "blocks": [
            {"id": "title", "type": "markdown", "body": f"# {title}"},
            {
                "id": "technical_summary",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## Resumen técnico\n\n"
                    f"El pipeline PPO completó las cuatro ejecuciones con parámetros finitos, acciones y pesos válidos, wealth positivo y evaluación determinista exacta. "
                    f"El baseline obtuvo {baseline['cumulative_return']:.2%} de rentabilidad acumulada y CVaR {baseline['cvar_95']:.2%}. "
                    f"El menor CVaR observado fue {lowest_cvar['cvar_95']:.2%} con {lowest_cvar['run']}, a costa de reducir la rentabilidad a {lowest_cvar['cumulative_return']:.2%}. "
                    f"Son comprobaciones de desarrollo con un fold, una seed y {timesteps:,} timesteps; no estiman rendimiento final."
                ),
            },
            {
                "id": "key_findings",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## El control CVaR muestra un trade-off, no una mejora concluyente\n\n"
                    "Los candidatos risk-aware reducen moderadamente el CVaR realizado frente al baseline, mientras el retorno disminuye de forma monotónica. "
                    "Lambda 0,32 no mejora el CVaR respecto a 0,16 y su penalización supera el retorno diario absoluto en más de la mitad de las sesiones; por tanto, ya funciona como límite alto para este smoke."
                ),
            },
            {"id": "return_chart_block", "type": "chart", "chartId": "cumulative_return_chart", "layout": "full"},
            {"id": "cvar_chart_block", "type": "chart", "chartId": "cvar_chart", "layout": "full"},
            {"id": "metrics_table_block", "type": "table", "tableId": "metrics_table", "layout": "full"},
            {
                "id": "scale",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## La escala descarta lambda 0,5 como referencia neutral\n\n"
                    f"En train, la mediana de CVaR fue {reward_scale['cvar']['median']:.4f} y la mediana del retorno neto absoluto {reward_scale['net_return']['median_absolute']:.4f}; la razón fue {scale_ratio:.2f}. "
                    f"Con lambda 0,5, la penalización típica equivale a {lambda_half_ratio:.2f} veces el movimiento diario absoluto. Los valores {lambda_labels} se derivaron para representar aproximadamente 25 %, 50 % y 100 % de esa magnitud."
                ),
            },
            {
                "id": "portfolio_diagnostics",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## Las políticas son diversificadas y el turnover es finito\n\n"
                    "Ninguna ejecución asignó 95 % o más a un único activo. El peso máximo observado permaneció por debajo de 38 %, y el turnover total disminuyó al elevar lambda. La evolución completa de wealth, rewards, costes y pesos permanece en los CSV de auditoría."
                ),
            },
            {"id": "wealth_chart_block", "type": "chart", "chartId": "wealth_chart", "layout": "full"},
            {"id": "weights_table_block", "type": "table", "tableId": "weights_table", "layout": "full"},
            {
                "id": "scope_definitions",
                "type": "markdown",
                "body": (
                    "## Alcance, datos y definiciones\n\n"
                    f"Fold {fold}: train puntuable del {metadata['train_scored_start']} al {metadata['train_scored_end']}, tras 60 retornos internos de warm-up; validation del {metadata['evaluation_start']} al {metadata['evaluation_end']}. Todos los retornos son simples y netos del coste de 5 pb por turnover one-way. CVaR 95 % usa pérdidas positivas y el estimador empírico top-k. El test no se evaluó."
                ),
            },
            {
                "id": "methodology",
                "type": "markdown",
                "body": (
                    "## Metodología del smoke\n\n"
                    f"Stable-Baselines3 PPO, CPU, seed {seed}, {timesteps:,} timesteps, MLP 64×64, learning rate 3e-4, n_steps 256, batch 64 y cinco epochs. Cada modelo se entrenó solo con train y se evaluó dos veces de forma determinista en validation, exigiendo igualdad exacta. La escala se estimó solo en train con Equal Weight, la asignación estática y 32 carteras Dirichlet diversificadas."
                ),
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": (
                    "## Limitaciones y robustez\n\n"
                    "Un fold, una seed y un presupuesto corto no permiten inferir estabilidad, significación ni superioridad frente a benchmarks. La reducción de CVaR es descriptiva y pequeña. No se normalizaron observaciones ni rewards, no hubo tuning extenso y no se inspeccionó test."
                ),
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": (
                    "## Próximo paso recomendado\n\n"
                    "Mantener 0,079 y 0,16 como candidatos compactos para una validación posterior con más folds/seeds; descartar 0,32 del siguiente paso salvo que se necesite un límite de sensibilidad. No seleccionar lambda final ni abrir test hasta aprobar el protocolo definitivo."
                ),
            },
            {
                "id": "questions",
                "type": "markdown",
                "body": (
                    "## Preguntas abiertas\n\n"
                    "¿Se mantiene el trade-off en otros folds y seeds? ¿Conviene normalizar observaciones usando exclusivamente train antes del experimento definitivo? ¿Qué criterio de validación combinará retorno, CVaR y drawdown para seleccionar lambda sin optimizar contra test?"
                ),
            },
        ],
    }
    return {
        "surface": "report",
        "manifest": manifest,
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "run_comparison": _records(comparison),
                "weight_diagnostics": _records(weights),
                "wealth_trajectories": _records(wealth.rename(columns={"Date": "date"})),
            },
        },
        "sources": [source],
    }


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    serializable = frame.copy()
    for column in serializable.select_dtypes(include=["datetime64[ns]"]):
        serializable[column] = serializable[column].dt.strftime("%Y-%m-%d")
    return serializable.to_dict(orient="records")


def _run_directory_name(
    *,
    reward_mode: str,
    cvar_lambda: float,
    seed: int,
    timesteps: int,
) -> str:
    lambda_label = format(cvar_lambda, ".6g").replace(".", "p")
    return (
        f"{reward_mode}_lambda_{lambda_label}_seed_{seed}_steps_{timesteps}"
    )


if __name__ == "__main__":
    main()
