"""Minimal Stable-Baselines3 PPO integration for temporal portfolio folds."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.utils import set_random_seed

from portfolio_rl.env import PortfolioEnv
from portfolio_rl.evaluation.reporting import benchmark_metrics
from portfolio_rl.evaluation.walk_forward import WalkForwardFold
from portfolio_rl.portfolio import validate_weights

EvaluationSplit = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class PPOHyperparameters:
    """Explicit PPO settings used by a reproducible run."""

    learning_rate: float = 3e-4
    n_steps: int = 256
    batch_size: int = 64
    n_epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    policy_net_arch: tuple[int, ...] = (64, 64)
    device: str = "cpu"

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe hyperparameters."""
        values = asdict(self)
        values["policy_net_arch"] = list(self.policy_net_arch)
        return values


def fold_episode_bounds(
    dates: pd.DatetimeIndex,
    fold: WalkForwardFold,
    split: EvaluationSplit,
    *,
    context_window: int = 60,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive scored-return bounds for one fold segment.

    Validation and test use their prior, non-scored context. Training cannot
    use observations before its rolling boundary, so its first
    ``context_window`` rows are internal warm-up and are not transitions.
    """
    if split == "train":
        train_position = _unique_position(dates, fold.train_start)
        scored_position = train_position + context_window
        end_position = _unique_position(dates, fold.train_end)
        if scored_position > end_position:
            raise ValueError("training block is too short after internal warm-up.")
        return dates[scored_position], fold.train_end
    if split == "validation":
        return fold.validation_start, fold.validation_end
    if split == "test":
        return fold.test_start, fold.test_end
    raise ValueError("split must be 'train', 'validation' or 'test'.")


def make_fold_env(
    asset_returns: pd.DataFrame,
    fold: WalkForwardFold,
    split: EvaluationSplit,
    *,
    reward_mode: Literal["baseline", "risk_aware"] = "baseline",
    cvar_lambda: float = 0.0,
    cvar_alpha: float = 0.05,
    cvar_window: int = 60,
    transaction_cost_rate: float = 0.0005,
    action_logit_scale: float = 5.0,
) -> PortfolioEnv:
    """Build a PortfolioEnv whose transitions are confined to one split."""
    episode_start, episode_end = fold_episode_bounds(
        asset_returns.index,
        fold,
        split,
        context_window=cvar_window,
    )
    return PortfolioEnv(
        asset_returns,
        episode_start=episode_start,
        episode_end=episode_end,
        reward_mode=reward_mode,
        cvar_lambda=cvar_lambda,
        cvar_alpha=cvar_alpha,
        cvar_window=cvar_window,
        transaction_cost_rate=transaction_cost_rate,
        action_logit_scale=action_logit_scale,
    )


def create_ppo_model(
    env: PortfolioEnv,
    *,
    seed: int,
    hyperparameters: PPOHyperparameters | None = None,
) -> PPO:
    """Create an SB3 PPO model without training it."""
    settings = hyperparameters or PPOHyperparameters()
    set_reproducible_seed(seed)
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=settings.learning_rate,
        n_steps=settings.n_steps,
        batch_size=settings.batch_size,
        n_epochs=settings.n_epochs,
        gamma=settings.gamma,
        gae_lambda=settings.gae_lambda,
        clip_range=settings.clip_range,
        ent_coef=settings.ent_coef,
        vf_coef=settings.vf_coef,
        max_grad_norm=settings.max_grad_norm,
        policy_kwargs={"net_arch": list(settings.policy_net_arch)},
        seed=seed,
        device=settings.device,
        verbose=0,
    )


def train_ppo(model: PPO, *, total_timesteps: int) -> float:
    """Train for a bounded budget and return elapsed wall-clock seconds."""
    if not isinstance(total_timesteps, int) or total_timesteps <= 0:
        raise ValueError("total_timesteps must be a positive integer.")
    started = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    return time.perf_counter() - started


def model_parameters_are_finite(model: BaseAlgorithm) -> bool:
    """Return whether every learned policy parameter is finite."""
    return all(
        bool(torch.isfinite(parameter).all())
        for parameter in model.policy.parameters()
    )


def evaluate_policy_deterministic(
    model: BaseAlgorithm,
    env: PortfolioEnv,
    *,
    seed: int,
) -> pd.DataFrame:
    """Evaluate one complete episode and return a validated audit trail."""
    observation, _ = env.reset(seed=seed)
    terminated = False
    truncated = False
    previous_wealth = env.initial_wealth
    wealth_without_costs = env.initial_wealth
    rows: list[dict[str, object]] = []

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        action_array = np.asarray(action, dtype=np.float32)
        if not env.action_space.contains(action_array):
            raise RuntimeError("PPO produced an invalid action during evaluation.")
        observation, reward, terminated, truncated, info = env.step(action_array)
        target = validate_weights(info["target_weights"])
        pre_trade = validate_weights(info["pre_trade_weights"])
        wealth_without_costs *= 1.0 + float(info["gross_return"])

        row: dict[str, object] = {
            "period_start": info["period_start"],
            "period_end": info["period_end"],
            "reward": float(reward),
            "gross_return": float(info["gross_return"]),
            "net_return": float(info["net_return"]),
            "cvar": float(info["cvar"]),
            "turnover": float(info["turnover"]),
            "cost_fraction": float(info["transaction_cost"]),
            "cost_amount": previous_wealth * float(info["transaction_cost"]),
            "wealth": float(info["wealth"]),
            "wealth_without_costs": wealth_without_costs,
            "concentration_hhi": float(np.square(target).sum()),
            "max_weight": float(target.max()),
        }
        for ticker, value in zip(env.tickers, action_array, strict=True):
            row[f"action_{ticker}"] = float(value)
        for ticker, value in zip(env.tickers, target, strict=True):
            row[f"weight_{ticker}"] = float(value)
        for ticker, value in zip(env.tickers, pre_trade, strict=True):
            row[f"pre_trade_weight_{ticker}"] = float(value)
        rows.append(row)
        previous_wealth = float(info["wealth"])

    result = pd.DataFrame(rows).set_index("period_end")
    result.index = pd.DatetimeIndex(result.index, name="Date")
    _validate_evaluation_trajectory(result, env.tickers)
    return result


def trajectory_metrics(
    trajectory: pd.DataFrame,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Calculate the common financial metrics for a PPO trajectory."""
    return benchmark_metrics(trajectory, alpha=alpha)


def trajectory_diagnostics(
    trajectory: pd.DataFrame,
    tickers: list[str],
) -> dict[str, object]:
    """Summarise weights, concentration, turnover and reward behaviour."""
    weight_columns = [f"weight_{ticker}" for ticker in tickers]
    weights = trajectory[weight_columns]
    return {
        "observations": len(trajectory),
        "all_numeric_finite": bool(
            np.isfinite(trajectory.select_dtypes(include=[np.number])).all().all()
        ),
        "wealth_positive": bool((trajectory["wealth"] > 0.0).all()),
        "weights": {
            ticker: {
                "mean": float(weights[f"weight_{ticker}"].mean()),
                "min": float(weights[f"weight_{ticker}"].min()),
                "max": float(weights[f"weight_{ticker}"].max()),
            }
            for ticker in tickers
        },
        "concentration_hhi": _descriptive(trajectory["concentration_hhi"]),
        "max_weight": _descriptive(trajectory["max_weight"]),
        "single_asset_collapse_fraction_ge_0_95": float(
            (trajectory["max_weight"] >= 0.95).mean()
        ),
        "turnover": _descriptive(trajectory["turnover"]),
        "total_turnover": float(trajectory["turnover"].sum()),
        "transaction_costs": {
            "total_fraction": float(trajectory["cost_fraction"].sum()),
            "total_amount": float(trajectory["cost_amount"].sum()),
        },
        "reward": _descriptive(trajectory["reward"]),
        "net_return": _descriptive(trajectory["net_return"]),
        "cvar": _descriptive(trajectory["cvar"]),
        "wealth": {
            "initial": 1.0,
            "final": float(trajectory["wealth"].iloc[-1]),
            "minimum": float(trajectory["wealth"].min()),
            "maximum": float(trajectory["wealth"].max()),
        },
    }


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, Torch and Stable-Baselines3 utilities."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    set_random_seed(seed, using_cuda=False)


def _validate_evaluation_trajectory(
    trajectory: pd.DataFrame,
    tickers: list[str],
) -> None:
    if trajectory.empty:
        raise RuntimeError("evaluation trajectory is empty.")
    numeric = trajectory.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise RuntimeError("evaluation trajectory contains NaN or infinity.")
    if (trajectory["wealth"] <= 0.0).any():
        raise RuntimeError("evaluation wealth must remain strictly positive.")
    weights = trajectory[[f"weight_{ticker}" for ticker in tickers]]
    if (weights < 0.0).any().any():
        raise RuntimeError("evaluation contains negative portfolio weights.")
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8, rtol=0.0)


def _descriptive(values: pd.Series) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)),
        "p05": float(values.quantile(0.05)),
        "p25": float(values.quantile(0.25)),
        "p75": float(values.quantile(0.75)),
        "p95": float(values.quantile(0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _unique_position(dates: pd.DatetimeIndex, date: pd.Timestamp) -> int:
    position = dates.get_loc(date)
    if not isinstance(position, int):
        raise ValueError("fold date must resolve to one unique position.")
    return position
