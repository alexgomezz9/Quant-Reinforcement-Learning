"""Summary reporting for deterministic benchmark audit trails."""

from __future__ import annotations

import pandas as pd

from portfolio_rl.metrics import (
    annualised_return,
    annualised_volatility,
    cvar_historical,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    var_historical,
)


def benchmark_metrics(
    result: pd.DataFrame, *, alpha: float = 0.05
) -> dict[str, float | int]:
    """Calculate comparable metrics from one benchmark result table."""
    required = {
        "net_return",
        "turnover",
        "cost_amount",
        "wealth",
        "wealth_without_costs",
    }
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"benchmark result is missing columns: {sorted(missing)}")
    returns = result["net_return"]
    if returns.empty:
        raise ValueError("benchmark result must be non-empty.")

    final_wealth = float(result["wealth"].iloc[-1])
    final_without_costs = float(result["wealth_without_costs"].iloc[-1])
    return {
        "observations": len(result),
        "cumulative_return": final_wealth - 1.0,
        "annualised_return": annualised_return(returns, returns_type="simple"),
        "annualised_volatility": annualised_volatility(returns),
        "sharpe_ratio_rf0": sharpe_ratio(returns),
        "sortino_ratio_rf0": sortino_ratio(returns),
        "max_drawdown": max_drawdown(returns, returns_type="simple"),
        "var_loss": var_historical(returns, alpha=alpha),
        "cvar_loss_top_k": cvar_historical(returns, alpha=alpha),
        "total_turnover": float(result["turnover"].sum()),
        "total_cost_paid": float(result["cost_amount"].sum()),
        "final_wealth": final_wealth,
        "final_wealth_without_costs": final_without_costs,
        "cost_impact_on_final_wealth": final_without_costs - final_wealth,
    }
