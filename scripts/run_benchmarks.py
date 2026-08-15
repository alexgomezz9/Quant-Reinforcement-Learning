"""Run deterministic benchmarks and export comparable tables and figures.

Usage
-----
    python scripts/run_benchmarks.py

Requires ``scripts/build_processed_prices.py`` to have been run first.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from portfolio_rl.benchmarks import (
    buy_and_hold_equal_weight,
    daily_equal_weight,
    daily_static_allocation,
)
from portfolio_rl.data.process import validate_price_matrix
from portfolio_rl.evaluation import benchmark_metrics
from portfolio_rl.metrics import simple_returns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

STRATEGY_LABELS = {
    "equal_weight_daily": "Equal Weight (diario)",
    "buy_and_hold_equal_weight": "Buy & Hold (EW inicial)",
    "static_allocation_daily": "Asignación estática (diaria)",
}
COLORS = {
    "equal_weight_daily": "#2667A8",
    "buy_and_hold_equal_weight": "#D97706",
    "static_allocation_daily": "#6B7D2A",
}
LINESTYLES = {
    "equal_weight_daily": "-",
    "buy_and_hold_equal_weight": "--",
    "static_allocation_daily": "-.",
}


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    tickers: list[str] = cfg["universe"]["tickers"]
    processed_dir = REPO_ROOT / cfg["data"]["processed_dir"]
    prices_path = processed_dir / "prices.parquet"
    returns_path = processed_dir / "simple_returns.parquet"
    if not prices_path.exists() or not returns_path.exists():
        raise FileNotFoundError(
            "Processed prices/returns are missing. Run "
            "scripts/build_processed_prices.py first."
        )

    prices = pd.read_parquet(prices_path)
    returns = pd.read_parquet(returns_path)
    validate_price_matrix(prices, tickers)
    expected_returns = simple_returns(prices)
    pd.testing.assert_frame_equal(returns, expected_returns)

    rate = float(cfg["costs"]["baseline_bps"]) / 10_000.0
    static_weights = pd.Series(cfg["benchmarks"]["static_weights"], dtype=float)
    results = {
        "equal_weight_daily": daily_equal_weight(
            returns, transaction_cost_rate=rate
        ),
        "buy_and_hold_equal_weight": buy_and_hold_equal_weight(
            returns, transaction_cost_rate=rate
        ),
        "static_allocation_daily": daily_static_allocation(
            returns, static_weights, transaction_cost_rate=rate
        ),
    }

    reports_dir = REPO_ROOT / "outputs" / "reports"
    figures_dir = REPO_ROOT / "outputs" / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _write_daily_report(results, prices, reports_dir / "benchmark_returns.csv")
    metrics = _write_metrics_report(
        results,
        alpha=float(cfg["risk"]["cvar_alpha"]),
        period_start=prices.index[0],
        period_end=prices.index[-1],
        transaction_cost_rate=rate,
        output_path=reports_dir / "benchmark_metrics.csv",
    )
    _plot_equity(results, figures_dir / "benchmark_equity_curves.png")
    _plot_drawdowns(results, figures_dir / "benchmark_drawdowns.png")

    logging.info("Benchmarks completed:\n%s", metrics.to_string())


def _write_daily_report(
    results: dict[str, pd.DataFrame],
    prices: pd.DataFrame,
    output_path: Path,
) -> None:
    frames: list[pd.DataFrame] = []
    period_starts = prices.index[:-1]
    for strategy, result in results.items():
        frame = result.reset_index()
        frame.insert(0, "strategy", strategy)
        frame.insert(2, "period_start", period_starts)
        frame.rename(columns={frame.columns[1]: "period_end"}, inplace=True)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(output_path, index=False)
    logging.info("Saved daily benchmark audit trail → %s", output_path)


def _write_metrics_report(
    results: dict[str, pd.DataFrame],
    *,
    alpha: float,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    transaction_cost_rate: float,
    output_path: Path,
) -> pd.DataFrame:
    rows = []
    for strategy, result in results.items():
        row: dict[str, object] = {
            "strategy": strategy,
            "period_start": period_start.date().isoformat(),
            "period_end": period_end.date().isoformat(),
            "transaction_cost_rate": transaction_cost_rate,
            "cvar_alpha": alpha,
        }
        row.update(benchmark_metrics(result, alpha=alpha))
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index("strategy")
    metrics.to_csv(output_path)
    logging.info("Saved benchmark metrics → %s", output_path)
    return metrics


def _plot_equity(results: dict[str, pd.DataFrame], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for strategy, result in results.items():
        ax.plot(
            result.index,
            result["wealth"],
            label=STRATEGY_LABELS[strategy],
            color=COLORS[strategy],
            linestyle=LINESTYLES[strategy],
            linewidth=1.8,
        )
    ax.set_title(
        "Evolución del patrimonio de los benchmarks", loc="left", pad=30
    )
    ax.text(
        0.0,
        1.01,
        "Crecimiento de 1 unidad inicial; rentabilidades ajustadas y costes de 5 pb",
        transform=ax.transAxes,
        color="#555555",
        fontsize=9,
    )
    ax.set_ylabel("Patrimonio acumulado")
    _style_time_axis(ax)
    _finish_figure(fig, ax, output_path)


def _plot_drawdowns(results: dict[str, pd.DataFrame], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for strategy, result in results.items():
        ax.plot(
            result.index,
            result["drawdown"],
            label=STRATEGY_LABELS[strategy],
            color=COLORS[strategy],
            linestyle=LINESTYLES[strategy],
            linewidth=1.6,
        )
    ax.set_title("Drawdown de los benchmarks", loc="left", pad=30)
    ax.text(
        0.0,
        1.01,
        "Caída respecto al máximo histórico previo; patrimonio neto de costes",
        transform=ax.transAxes,
        color="#555555",
        fontsize=9,
    )
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    _style_time_axis(ax)
    _finish_figure(fig, ax, output_path)


def _style_time_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#444444")
    ax.margins(x=0)


def _finish_figure(fig: plt.Figure, ax: plt.Axes, output_path: Path) -> None:
    ax.legend(frameon=False, loc="upper left", ncols=3, fontsize=9)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logging.info("Saved figure → %s", output_path)


if __name__ == "__main__":
    main()
