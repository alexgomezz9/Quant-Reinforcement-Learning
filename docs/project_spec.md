# TFM Project Specification — Risk-Aware RL Portfolio Optimization (CVaR)

Author: Alejandro Gomez Ruiz
Master: MSc in Artificial Intelligence
Topic: Dynamic portfolio allocation under non-stationarity with explicit tail-risk control (CVaR) using Reinforcement Learning

---

## 1) Problem Statement

Real markets are non-stationary and expose portfolios to rare but severe downside events. Classical portfolio optimization approaches often rely on stationarity assumptions and risk proxies such as volatility, which may underestimate tail risk.

This TFM studies whether Reinforcement Learning (RL) can learn dynamic portfolio allocation policies that improve risk-adjusted performance while explicitly controlling tail risk using Conditional Value-at-Risk (CVaR).

**Scope note:** this is a research prototype and evaluation framework. It is not a production trading system.

---

## 2) Core Objectives

1. Implement a reproducible pipeline for multi-asset daily portfolio allocation.
2. Evaluate RL policies under strict out-of-sample testing with walk-forward validation.
3. Incorporate explicit tail-risk control using CVaR at lower-tail probability alpha = 0.05.
4. Compare PPO to classical benchmarks (Equal-Weight and Static; additional methods only if time permits).
5. Analyze robustness under regime shifts(2008 crisis. covid etc) and sensitivity to transaction costs.

---

## 3) Key Research Questions

- Does RL improve downside protection (CVaR / max drawdown) without sacrificing too much return?
- How stable are learned policies under regime changes?
- How does explicit CVaR control shift allocations and turnover?
- How do results change when transaction costs increase (5 bps vs 10 bps)?

---

## 4) Asset Universe & Data

**Assets (8 ETFs, validated universe):**

| Ticker | Description                     | Role in portfolio          |
|--------|---------------------------------|----------------------------|
| SPY    | S&P 500 (US large-cap equity)   | Core equity exposure       |
| EFA    | International developed equity  | Geographic diversification |
| TLT    | US long-term bonds (20+ yr)     | Duration / flight-to-safety|
| IEF    | US intermediate bonds (7-10 yr) | Lower-vol bond exposure    |
| GLD    | Gold                            | Inflation / crisis hedge   |
| VNQ    | US REITs (real estate)          | Real-asset diversification |
| DBC    | Commodities (diversified)       | Commodity cycle exposure   |
| SHV    | Short-term Treasury (cash proxy)| Risk-off / cash allocation |

**SHV rationale:** Including a cash-like asset allows the agent to learn to "take shelter" during stress periods, which directly supports the CVaR-control objective.

**Data source:** Yahoo Finance via `yfinance`.
**Frequency:** Daily.
**Requested download period:** `[2005-01-01, 2025-12-31)` (the yfinance end
date is exclusive). Because SHV is the limiting asset, the validated common
sample contains 4,773 adjusted-price observations from 2007-01-11 through
2025-12-30 and 4,772 simple-return observations.
**Price field:** adjusted close (corporate actions handled).

**Data storage plan**
- `data/raw/`: one parquet per ticker (OHLCV + adjusted close)
- `data/processed/`: aligned prices/features shared across all tickers

**Configuration:** All parameters (tickers, dates, costs, etc.) are centralized in `configs/default.yaml`. Scripts read from this file — no hardcoded values in code.

---

## 5) Non-Negotiable Constraints (Reproducibility & Validity)

- **No leakage:** features at time t can only use information ≤ t.
- **Strict OOS evaluation:** walk-forward / rolling evaluation only.
- **Transaction costs included:** fixed bps per rebalance proportional to turnover.
- **Long-only weights:** initial phase without leverage/shorting.
- **Seeds fixed:** reproducible runs where possible.
- **Benchmarks first:** RL is evaluated only after benchmarks are validated.

---

## 6) Benchmarks (must exist before RL)

Minimum first comparison:
- Equal-Weight (daily rebalance)
- Buy & Hold (initially Equal-Weight, without later rebalancing)
- Static allocation (manual fixed weights)

Optional (if time):
- Risk parity
- Mean-variance (Markowitz) with lookback + constraints

All benchmarks must be evaluated under the same walk-forward protocol and costs.

---

## 7) MDP Formulation (Environment)

### State (Observation)
A flattened vector built from:
- Window of features over W days (e.g., returns, vol, momentum)
- Current portfolio weights
- Portfolio value normalization (optional)

Defaults:
- Lookback window `W = 60` (tunable)
- Features baseline: log-returns, rolling volatility (20d), rolling Sharpe proxy (20d)
- Optional: regime indicator / correlation summary

### Action
Continuous vector in R^N that is transformed to valid weights:
- long-only, weights sum to 1 (simplex)
- implemented via softmax or clipping + renormalization

### Transition
At each step:
1. action -> target weights
2. compute one-way turnover against pre-trade weights after market drift
3. apply transaction cost `0.0005 * turnover` (except the initial allocation)
4. realize next-day simple asset returns
5. update wealth exactly as `W' = W * (1 - cost) * (1 + gross_return)`
6. update weights after market drift

### Reward
Base reward starts as **net daily portfolio return**.

CVaR is represented as a positive loss. At time t, after choosing target
weights `w_t`, its value is computed only from the K historical asset returns
already observable at t:

`historical_portfolio_returns = historical_asset_returns @ w_t`

`reward_t = net_return_(t+1) - λ * CVaR_t(w_t)`

The realized return from t to t+1 must not enter `CVaR_t(w_t)`.

**Normalization note:** `net_return_t` is O(1e-3) daily, while `CVaR_hat` depends on the window and may have a different scale. Care must be taken to normalize or scale λ so that neither term dominates training. This will be addressed during reward tuning in the RL phase.

---

## 8) Tail-Risk Estimation (CVaR)

We use historical empirical CVaR on losses `loss = -return`. VaR and CVaR are
reported as losses, so a larger positive value means more downside risk.

For n losses and lower-tail probability alpha, empirical CVaR uses exactly
`k = ceil(alpha * n)` observations: sort losses from largest to smallest and
average the k largest. This avoids quantile interpolation and tie ambiguity.
With K=60 and alpha=0.05, the estimate averages the three largest losses.

- Lower-tail probability: alpha = 0.05.
- Historical window length: `K = 60`.
- Calculations requiring this window start only after 60 historical returns are
  available. Incomplete windows are never padded or filled with future data.
- Alpha = 0.01 is outside the critical path and is not a primary setting.

---

## 9) Validation Protocol (Walk-Forward)

We evaluate out-of-sample performance using walk-forward splits.

Baseline plan:
- Train window: 5 years
- Test window: 1 year
- Slide: 1 year
- Aggregate OOS returns across windows

**Note on early folds:** The common sample begins on 2007-01-11, not in 2005.
Exact fold boundaries remain pending and must be derived from the processed
common calendar.

We report:
- per-window metrics
- aggregated OOS metrics
- stability and regime discussion

---

## 10) Metrics (Evaluation)

Core metrics:
- Annualized return
- Annualized volatility
- Sharpe ratio
- Sortino ratio (optional)
- Max drawdown
- VaR and CVaR at the 5% lower tail (primary)
- Turnover (proxy for trading intensity)
- Cost impact: gross vs net (optional)

---

## 11) Tracking & Experiment Management

MLflow is optional and outside the minimum critical path. Reproducibility must
not depend on it.

---

## 12) Implementation Principles (Coding Rules)

- Modular design: data / env / agents / evaluation / reporting
- Small increments: implement the smallest runnable slice first (PR-based)
- Tests: minimal unit tests for core math and sanity-checks
- No over-engineering early: only add complexity when baseline is stable
- Configuration via YAML: all tunable parameters in `configs/default.yaml`
- Package structure: installable via `pip install -e .` from `src/portfolio_rl/`
- Code quality: pre-commit hooks (black + ruff) enforce consistent style
- Reproducibility: fixed seeds, deterministic data pipeline, all outputs regenerable from scripts

---
