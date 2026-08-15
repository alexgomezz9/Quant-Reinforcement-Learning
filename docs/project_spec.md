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
- A 5 bps versus 10 bps sensitivity was an initial research question, but the
  closed experiment matrix evaluates only the primary 5 bps setting.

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
A float32 vector of 40 values at close t:

- Four causal, unnormalised features for each of eight assets (32 values):
  latest simple return, cumulative log return over 20 sessions, cumulative log
  return over 60 sessions and daily sample volatility over 20 sessions.
- Eight current pre-trade portfolio weights.

All rolling calculations end at t. The complete 60-return warm-up is required;
there is no zero padding, future filling, global normalisation, rolling Sharpe
or additional technical indicator in the implemented environment.

### Action
The continuous Gymnasium action space is `Box(-1, 1, shape=(8,))`. The action
is multiplied by the experiment's frozen logit scale and transformed with a
numerically stable softmax. V1/V3 use 5.0 and V2/V4 use 3.0. The result is
deterministic, long-only, fully invested and sums to one.

### Transition
At each step:
1. construct the observation at close t using only information through t;
2. transform the action into target weights;
3. compute one-way turnover against pre-trade weights after market drift;
4. apply transaction cost `0.0005 * turnover` (except the initial allocation);
5. compute target-dependent CVaR from exactly the 60 returns ending at t;
6. realise only the next simple asset return `P_(t+1)/P_t - 1`;
7. update wealth exactly as `W' = W * (1 - cost) * (1 + gross_return)`;
8. update weights after market drift and advance to t+1.

### Reward
Base reward starts as **net daily portfolio return**.

CVaR is represented as a positive loss. At time t, after choosing target
weights `w_t`, its value is computed only from the K historical asset returns
already observable at t:

`historical_portfolio_returns = historical_asset_returns @ w_t`

`reward_t = net_return_(t+1) - λ * CVaR_t(w_t)`

The realized return from t to t+1 must not enter `CVaR_t(w_t)`.

**Reward-scale note:** `net_return_t` is O(1e-3) daily, while `CVaR_hat`
depends on the window and may have a different scale. Lambda was therefore
calibrated with a training-only scale analysis. The final experiments use
lambda 0.079 and 0.16 and introduce no observation or reward normalisation.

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
- Validation window: 1 year
- Test window: 1 year
- Slide: 1 year
- Aggregate OOS returns across windows

Training windows are rolling, not expanding. Calendar-year offsets and the
real observed return index determine all boundaries; 252 rows are never
assumed. Lambda and hyperparameters may use validation only. The corresponding
test block remains outside selection.

The 60 observed returns immediately preceding validation/test are available as
non-scored context for the first feature and CVaR calculation. They are not
counted as evaluation returns. Environment episode bounds are the inclusive
dates of scored returns: reset observes the preceding date, and the first
`step` realizes the return ending on the episode start date. The first and last
`period_end` therefore match the walk-forward block exactly. Each training
block reserves its first 60 rows as internal warm-up. Only complete test
calendar years are emitted.

**Note on early folds:** The common sample begins on 2007-01-11, not in 2005.
Exact fold boundaries are generated reproducibly from the processed calendar
by `scripts/show_walk_forward_folds.py`.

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

The implemented PPO development entry point uses Stable-Baselines3, explicit
fold/reward/lambda/seed/timestep parameters, deterministic validation and
auditable trajectory exports. Current one-fold runs are labelled SMOKE and are
not final experiments. Test blocks remain unavailable for parameter selection.

The experimental phase is closed with four complete OOS conditions. Each uses
12 walk-forward folds, seeds 20, 7 and 2020, and three independently trained
reward variants: PPO baseline (lambda 0), PPO+CVaR primary (lambda 0.079) and
PPO+CVaR sensitivity (lambda 0.16). V1 uses 64x64, scale 5.0 and 20,480
timesteps; V2 uses 64x64, scale 3.0 and 40,960; V3 uses 128x128, scale 5.0 and
20,480; V4 uses 128x128, scale 3.0 and 40,960. V1 is principal and V2--V4 are
post-hoc sensitivities. There is no observation/reward normalisation,
cross-fold warm-start or best-seed selection. Validation is diagnostic only
and test evaluation is deterministic. Each condition contains 108 independent
trainings, for 432 total. See Decisions 021--025 and
`docs/THESIS_EVIDENCE.md`.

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
