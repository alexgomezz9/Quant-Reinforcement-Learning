"""Causal Gymnasium environment for long-only portfolio allocation.

An episode is specified by inclusive *scored return dates*. If the first
scored return is dated ``t+1``, reset exposes the observation at close ``t``.
The action is transformed to target weights before only that next simple
return is realised.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from portfolio_rl.features import build_market_features
from portfolio_rl.metrics.risk import (
    minimum_sample_size,
    portfolio_cvar_historical,
)
from portfolio_rl.portfolio import (
    market_drift_weights,
    net_portfolio_return,
    portfolio_gross_return,
    portfolio_turnover,
    transaction_cost,
    update_wealth,
    validate_weights,
)

RewardMode = Literal["baseline", "risk_aware"]


def logits_to_weights(logits: np.ndarray | list[float]) -> np.ndarray:
    """Map finite one-dimensional logits to the simplex with stable softmax."""
    values = np.asarray(logits, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("logits must be a non-empty one-dimensional vector.")
    if not np.isfinite(values).all():
        raise ValueError("logits must contain only finite values.")
    shifted = values - values.max()
    exponentials = np.exp(shifted)
    return validate_weights(exponentials / exponentials.sum())


class PortfolioEnv(gym.Env[np.ndarray, np.ndarray]):
    """Daily portfolio environment sharing the validated accounting kernel.

    ``action_space`` is the PPO-friendly Box ``[-1, 1]^N``. Each component is
    multiplied by ``action_logit_scale`` and a numerically stable softmax maps
    the resulting logits to non-negative, fully-invested target weights. The
    observation concatenates four causal features per asset and one pre-trade
    weight per asset.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        asset_returns: pd.DataFrame,
        *,
        episode_start: pd.Timestamp | str,
        episode_end: pd.Timestamp | str,
        reward_mode: RewardMode = "baseline",
        cvar_lambda: float = 0.0,
        cvar_alpha: float = 0.05,
        cvar_window: int = 60,
        transaction_cost_rate: float = 0.0005,
        action_logit_scale: float = 5.0,
        initial_wealth: float = 1.0,
    ) -> None:
        super().__init__()
        self.asset_returns = asset_returns.copy()
        self.features = build_market_features(self.asset_returns)
        self.tickers = self.asset_returns.columns.astype(str).tolist()
        self.n_assets = len(self.tickers)
        self.reward_mode = _validate_reward_mode(reward_mode)
        self.cvar_lambda = _finite_non_negative(cvar_lambda, "cvar_lambda")
        self.cvar_alpha = _valid_alpha(cvar_alpha)
        self.cvar_window = _positive_integer(cvar_window, "cvar_window")
        if self.cvar_window < minimum_sample_size(self.cvar_alpha):
            raise ValueError(
                "cvar_window is too short for the requested cvar_alpha."
            )
        self.transaction_cost_rate = _finite_non_negative(
            transaction_cost_rate, "transaction_cost_rate"
        )
        self.initial_wealth = float(initial_wealth)
        if not np.isfinite(self.initial_wealth) or self.initial_wealth <= 0.0:
            raise ValueError("initial_wealth must be finite and strictly positive.")

        self.action_logit_scale = float(action_logit_scale)
        if not np.isfinite(self.action_logit_scale) or self.action_logit_scale <= 0.0:
            raise ValueError("action_logit_scale must be finite and positive.")
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_assets,),
            dtype=np.float32,
        )

        market_feature_count = self.features.shape[1]
        float_limit = np.finfo(np.float32).max
        observation_low = np.concatenate(
            [np.full(market_feature_count, -float_limit), np.zeros(self.n_assets)]
        ).astype(np.float32)
        observation_high = np.concatenate(
            [np.full(market_feature_count, float_limit), np.ones(self.n_assets)]
        ).astype(np.float32)
        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32,
        )

        self._episode_start = pd.Timestamp(episode_start)
        self._episode_end = pd.Timestamp(episode_end)
        self._start_position, self._end_position = self._validate_episode()
        self._current_position = self._start_position
        self._pre_trade_weights = np.full(self.n_assets, 1.0 / self.n_assets)
        self._wealth = self.initial_wealth
        self._step_count = 0
        self._terminated = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset deterministically to the explicit episode start."""
        super().reset(seed=seed)
        del options
        self._current_position = self._start_position
        self._pre_trade_weights = np.full(self.n_assets, 1.0 / self.n_assets)
        self._wealth = self.initial_wealth
        self._step_count = 0
        self._terminated = False
        info = {
            "date": self.asset_returns.index[self._current_position],
            "pre_trade_weights": self._pre_trade_weights.copy(),
            "wealth": self._wealth,
        }
        return self._observation(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply weights at close t and realise only the return t -> t+1."""
        if self._terminated:
            raise RuntimeError("step() called after episode termination; call reset().")
        action_values = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action_values):
            raise ValueError("action must be finite, correctly shaped and within bounds.")

        period_start = self.asset_returns.index[self._current_position]
        period_end = self.asset_returns.index[self._current_position + 1]
        pre_trade = self._pre_trade_weights.copy()
        target = logits_to_weights(action_values * self.action_logit_scale)

        # The first target is the free initial allocation. All later actions
        # rebalance against holdings after the previous market drift.
        turnover = (
            0.0
            if self._step_count == 0
            else portfolio_turnover(target, pre_trade)
        )
        cost_fraction = transaction_cost(turnover, self.transaction_cost_rate)

        history_start = self._current_position - self.cvar_window + 1
        historical_returns = self.asset_returns.iloc[
            history_start : self._current_position + 1
        ]
        cvar = portfolio_cvar_historical(
            historical_returns, target, alpha=self.cvar_alpha
        )

        next_asset_returns = self.asset_returns.iloc[self._current_position + 1]
        gross_return = portfolio_gross_return(next_asset_returns, target)
        net_return = net_portfolio_return(gross_return, cost_fraction)
        self._wealth = update_wealth(self._wealth, gross_return, cost_fraction)
        post_market_weights = market_drift_weights(target, next_asset_returns)
        reward = net_return
        if self.reward_mode == "risk_aware":
            reward -= self.cvar_lambda * cvar

        info: dict[str, Any] = {
            "date": period_end,
            "period_start": period_start,
            "period_end": period_end,
            "target_weights": target.copy(),
            "pre_trade_weights": pre_trade,
            "post_market_weights": post_market_weights.copy(),
            "turnover": turnover,
            "transaction_cost": cost_fraction,
            "gross_return": gross_return,
            "net_return": net_return,
            "cvar": cvar,
            "cvar_window_start": historical_returns.index[0],
            "cvar_window_end": historical_returns.index[-1],
            "wealth": self._wealth,
        }

        self._pre_trade_weights = post_market_weights
        self._step_count += 1
        self._terminated = self._current_position >= self._end_position
        self._current_position += 1
        return self._observation(), float(reward), self._terminated, False, info

    def _observation(self) -> np.ndarray:
        date = self.asset_returns.index[self._current_position]
        market = self.features.loc[date].to_numpy(dtype=np.float32)
        observation = np.concatenate(
            [market, self._pre_trade_weights.astype(np.float32)]
        ).astype(np.float32)
        if not self.observation_space.contains(observation):
            raise RuntimeError("constructed observation lies outside observation_space.")
        return observation

    def _validate_episode(self) -> tuple[int, int]:
        index = self.asset_returns.index
        if self._episode_start not in index or self._episode_end not in index:
            raise ValueError("episode dates must be members of the return calendar.")
        scored_start_position = index.get_loc(self._episode_start)
        scored_end_position = index.get_loc(self._episode_end)
        if not isinstance(scored_start_position, int) or not isinstance(
            scored_end_position, int
        ):
            raise ValueError("episode dates must resolve to unique positions.")
        if scored_start_position > scored_end_position:
            raise ValueError("episode_start must not be after episode_end.")
        # Bounds refer to scored return end dates. The first decision therefore
        # occurs on the immediately preceding return date.
        decision_start_position = scored_start_position - 1
        decision_end_position = scored_end_position - 1
        if decision_start_position < self.cvar_window - 1:
            raise ValueError(
                f"episode_start requires {self.cvar_window} historical returns "
                "before the first scored return."
            )
        decision_start = index[decision_start_position]
        if decision_start not in self.features.index:
            raise ValueError("episode_start does not have complete feature warm-up.")
        return decision_start_position, decision_end_position


def _validate_reward_mode(reward_mode: str) -> RewardMode:
    if reward_mode not in {"baseline", "risk_aware"}:
        raise ValueError("reward_mode must be 'baseline' or 'risk_aware'.")
    return cast(RewardMode, reward_mode)


def _valid_alpha(value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError("cvar_alpha must be finite and in (0, 1).")
    return result


def _finite_non_negative(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return result


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value
