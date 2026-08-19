"""Training-only diagnostics for the scale of net return and CVaR rewards."""

from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_rl.agents.ppo import make_fold_env
from portfolio_rl.evaluation.walk_forward import WalkForwardFold
from portfolio_rl.portfolio import validate_weights


def analyze_reward_scale(
    asset_returns: pd.DataFrame,
    fold: WalkForwardFold,
    *,
    static_weights: pd.Series,
    seed: int,
    random_portfolios: int = 32,
    dirichlet_concentration: float = 2.0,
    cvar_alpha: float = 0.05,
    cvar_window: int = 60,
    transaction_cost_rate: float = 0.0005,
    action_logit_scale: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Measure reward-term magnitudes using diversified constant portfolios.

    Only the training block is used. The sample contains Equal Weight, the
    configured static allocation and seeded Dirichlet portfolios with
    concentration greater than one to avoid intentionally extreme corners.
    """
    portfolios = reasonable_portfolios(
        asset_returns.columns,
        static_weights=static_weights,
        seed=seed,
        random_portfolios=random_portfolios,
        dirichlet_concentration=dirichlet_concentration,
    )
    frames: list[pd.DataFrame] = []
    for name, weights in portfolios.items():
        env = make_fold_env(
            asset_returns,
            fold,
            "train",
            reward_mode="baseline",
            cvar_lambda=0.0,
            cvar_alpha=cvar_alpha,
            cvar_window=cvar_window,
            transaction_cost_rate=transaction_cost_rate,
            action_logit_scale=action_logit_scale,
        )
        action = weights_to_action(weights, action_logit_scale=action_logit_scale)
        _, _ = env.reset(seed=seed)
        rows: list[dict[str, object]] = []
        terminated = False
        while not terminated:
            _, reward, terminated, truncated, info = env.step(action)
            if truncated:
                raise RuntimeError("unexpected truncation during scale analysis.")
            rows.append(
                {
                    "portfolio": name,
                    "period_end": info["period_end"],
                    "net_return": float(info["net_return"]),
                    "abs_net_return": abs(float(info["net_return"])),
                    "cvar": float(info["cvar"]),
                    "baseline_reward": float(reward),
                }
            )
        frames.append(pd.DataFrame(rows))

    samples = pd.concat(frames, ignore_index=True)
    if not np.isfinite(
        samples[["net_return", "abs_net_return", "cvar"]].to_numpy(dtype=float)
    ).all():
        raise RuntimeError("reward-scale samples contain NaN or infinity.")

    abs_return = samples["abs_net_return"]
    cvar = samples["cvar"]
    median_abs_return = float(abs_return.median())
    median_cvar = float(cvar.median())
    if median_abs_return <= 0.0 or median_cvar <= 0.0:
        raise RuntimeError("reward-scale magnitudes must be strictly positive.")
    magnitude_ratio = median_cvar / median_abs_return
    suggestions = [
        {
            "target_penalty_to_abs_return_ratio": target,
            "lambda": _round_significant(target / magnitude_ratio),
        }
        for target in (0.25, 0.50, 1.00)
    ]
    summary: dict[str, object] = {
        "scope": "fold training block only",
        "portfolios": len(portfolios),
        "observations": len(samples),
        "random_portfolios": random_portfolios,
        "dirichlet_concentration": dirichlet_concentration,
        "net_return": _distribution(samples["net_return"], include_absolute=True),
        "cvar": _distribution(cvar, include_absolute=False),
        "median_cvar_to_median_abs_net_return": magnitude_ratio,
        "lambda_0_5_penalty_to_median_abs_net_return": 0.5 * magnitude_ratio,
        "lambda_suggestions": suggestions,
    }
    return samples, summary


def reasonable_portfolios(
    tickers: pd.Index,
    *,
    static_weights: pd.Series,
    seed: int,
    random_portfolios: int,
    dirichlet_concentration: float,
) -> dict[str, np.ndarray]:
    """Return named, reproducible and diversified long-only portfolios."""
    if not isinstance(random_portfolios, int) or random_portfolios < 0:
        raise ValueError("random_portfolios must be a non-negative integer.")
    if not np.isfinite(dirichlet_concentration) or dirichlet_concentration <= 1.0:
        raise ValueError("dirichlet_concentration must be finite and greater than 1.")
    if static_weights.index.has_duplicates or set(static_weights.index) != set(tickers):
        raise ValueError("static weight labels must match tickers exactly.")
    n_assets = len(tickers)
    portfolios = {
        "equal_weight": np.full(n_assets, 1.0 / n_assets),
        "configured_static": validate_weights(
            static_weights.reindex(tickers).to_numpy(dtype=float)
        ),
    }
    rng = np.random.default_rng(seed)
    random_weights = rng.dirichlet(
        np.full(n_assets, dirichlet_concentration),
        size=random_portfolios,
    )
    portfolios.update(
        {
            f"dirichlet_{index:02d}": validate_weights(weights)
            for index, weights in enumerate(random_weights)
        }
    )
    return portfolios


def weights_to_action(
    weights: np.ndarray,
    *,
    action_logit_scale: float,
) -> np.ndarray:
    """Invert the environment softmax for strictly positive target weights."""
    target = validate_weights(weights)
    if np.any(target <= 0.0):
        raise ValueError("inverse softmax requires strictly positive weights.")
    logits = np.log(target)
    action = (logits - logits.mean()) / float(action_logit_scale)
    action = action.astype(np.float32)
    if not np.isfinite(action).all() or np.any(np.abs(action) > 1.0):
        raise ValueError("target weights cannot be represented in the action box.")
    return action


def _distribution(
    values: pd.Series,
    *,
    include_absolute: bool,
) -> dict[str, float]:
    result = {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)),
        "p01": float(values.quantile(0.01)),
        "p05": float(values.quantile(0.05)),
        "p25": float(values.quantile(0.25)),
        "p75": float(values.quantile(0.75)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }
    if include_absolute:
        result["mean_absolute"] = float(values.abs().mean())
        result["median_absolute"] = float(values.abs().median())
    return result


def _round_significant(value: float, digits: int = 2) -> float:
    if value == 0.0:
        return 0.0
    order = int(np.floor(np.log10(abs(value))))
    return float(round(value, digits - order - 1))
