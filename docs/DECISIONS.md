# TFM — Methodological Decision Log

## Decision 001 — Asset universe

Date: 2026-08-15

Status: FINAL

The universe is SPY, EFA, TLT, IEF, GLD, VNQ, DBC and SHV. No asset is removed.
The validated common adjusted-price sample contains 4,773 observations from
2007-01-11 through 2025-12-30, producing 4,772 simple-return observations.
The data were downloaded on 2026-08-15 UTC from Yahoo Finance via yfinance.

Rationale: all eight raw series and the inner-joined matrix pass checks for
schema, temporal order, duplicate dates, missing values and positive prices.
SHV is the limiting series and begins on 2007-01-11.

Implications: the processed common history must not be described as starting
in 2005. The requested end date is exclusive in yfinance; the last available
observation before 2025-12-31 is 2025-12-30.

---

## Decision 002 — Data and return conventions

Date: 2026-08-15

Status: FINAL

Market observations are daily. Portfolio accounting and wealth updates use
simple returns. Log returns may later be used as features, but never directly
to update portfolio value.

Rationale: this is the approved accounting convention.

Implications: all benchmarks and RL components must share simple-return
accounting. Feature code must label log returns explicitly.

---

## Decision 003 — Portfolio constraints

Date: 2026-08-15

Status: FINAL

- Long-only.
- Fully invested.
- No leverage.
- Weights sum to one.

Rationale: these are the approved constraints for the minimum experiment.

Implications: invalid weights must be rejected, and any explicit normalization
must preserve non-negativity and the simplex.

---

## Decision 004 — RL algorithm scope

Date: 2026-08-15

Status: FINAL

PPO is mandatory. SAC is outside the critical path and will only be considered
after the complete PPO plus CVaR pipeline is stable.

Rationale: the five-day completion window requires a minimal end-to-end scope.

Implications: SAC must not delay PPO, benchmarks, reporting or the thesis.

---

## Decision 005 — VaR/CVaR convention

Date: 2026-08-15

Status: FINAL

For simple returns `r`, losses are `loss = -r`. Historical VaR and CVaR are
expressed in loss units; larger CVaR means greater risk. The primary lower-tail
probability is alpha = 0.05 and the historical window is K = 60. Alpha = 0.01
is outside the critical path.

Rationale: a positive-loss convention makes the direction of the reward
penalty explicit and avoids the previous sign ambiguity.

Implications: the old negative-return VaR/CVaR convention is rejected. Tests
must verify sign, tail severity, NaN handling and sample sufficiency.

---

## Decision 006 — CVaR reward timing

Date: 2026-08-15

Status: FINAL

At time t, after selecting target weights `w_t`, compute hypothetical historical
portfolio returns using only the K asset-return rows observable at t:

`historical_portfolio_returns = historical_asset_returns @ w_t`

Then compute positive-loss `CVaR_t(w_t)`. Only afterwards is the asset return
from t to t+1 observed. The future environment reward is:

`reward_t = net_return_(t+1) - lambda * CVaR_t(w_t)`

Rationale: the CVaR penalty must depend on current target weights without using
the future realized return before the action is chosen.

Implications: portfolio-CVaR functions accept an explicitly supplied historical
window and never fetch or append future observations.

---

## Decision 007 — Turnover and transaction costs

Date: 2026-08-15

Status: FINAL

One-way turnover is:

`turnover = 0.5 * sum(abs(target_weights - pre_trade_weights))`

`pre_trade_weights` are the holdings after the previous market movement and
before the new rebalance. The primary transaction-cost rate is 5 bps, or
0.0005, and:

`cost_fraction = transaction_cost_rate * turnover`

Rationale: this is the approved common accounting convention.

Implications: benchmarks and RL must use the same turnover and cost functions.

---

## Decision 008 — Initial allocation and wealth update

Date: 2026-08-15

Status: FINAL

The initial allocation has no transaction cost. Every later rebalance is
charged under Decision 007. Wealth is updated exactly as:

`new_wealth = old_wealth * (1 - cost_fraction) * (1 + gross_portfolio_return)`

Rationale: this is the approved treatment of costs and compounding.

Implications: the corresponding net return is
`(1 - cost_fraction) * (1 + gross_portfolio_return) - 1`; subtracting cost
linearly from gross return is not an equivalent implementation.

---

## Decision 009 — First-comparison rebalance frequency

Date: 2026-08-15

Status: FINAL

The RL agent may act daily and Equal Weight will rebalance daily in the first
comparison. Both use the same accounting and cost functions. The first
benchmark set also includes Buy & Hold from an initially equal allocation and
the configured static allocation rebalanced daily.

Rationale: the first comparison uses a common decision frequency and common
cost implementation.

Implications: monthly rebalancing is not the primary Equal-Weight setting.
Buy & Hold incurs no turnover or cost after its free initial allocation.

---

## Decision 010 — UAX extension criterion

Date: 2026-08-15

Status: FINAL

The indication of 50,000-60,000 words in the Word template is a confirmed
erratum. The operational criterion is a minimum guideline of approximately 60
pages, excluding appendices and code.

Rationale: confirmation supplied by the Master's programme.

Implications: the word-count discrepancy is resolved and is no longer a
pending requirement question.

---

## Decision 011 — Empirical CVaR estimator

Date: 2026-08-15

Status: FINAL

For n observed losses and lower-tail probability alpha, define
`k = ceil(alpha * n)`, sort losses from largest to smallest and calculate CVaR
as the mean of exactly the k largest losses. With alpha = 0.05 and K = 60,
CVaR is the mean of the three worst losses.

Rationale: this removes ambiguity caused by quantile interpolation and tied
observations.

Implications: CVaR does not select a tail through a quantile threshold. VaR
remains a separately reported quantile metric.

---

## Decision 012 — Historical-window warm-up

Date: 2026-08-15

Status: FINAL

Any future environment or calculation requiring K = 60 historical returns
starts only after all 60 observations exist. Incomplete windows are not padded
with zeros, artificially forward-filled or completed with future information.

Rationale: this is the approved causal warm-up convention.

Implications: callers must delay the first risk-aware decision until the full
historical window is observable; insufficient windows are rejected.

---

## Decision 013 — Backtest transition timing

Date: 2026-08-15

Status: FINAL

The return row dated `t+1` is the simple adjusted-price return
`P_(t+1) / P_t - 1`. Target weights `w_t` are selected at the close of `t`.
Any rebalance cost is charged at `t`, and then `w_t` receives only the return
from `t` to `t+1`. It never receives retrospectively the return ending at `t`.

Rationale: this fixes the action/return alignment and prevents lookahead or a
one-row retrospective attribution error.

Implications: exported benchmark rows contain both `period_start` and
`period_end`; the first return uses the free initial allocation.

---

## Pending

- [ ] Feature set.
- [ ] Lambda values and validation procedure.
- [ ] PPO hyperparameters.
- [ ] Walk-forward and train/validation/test configuration.
- [ ] Final additional benchmark set.
- [ ] Final experiment matrix.
- [ ] Unconfirmed UAX formatting discrepancies recorded in
  `docs/UNIVERSITY_REQUIREMENTS.md`.
