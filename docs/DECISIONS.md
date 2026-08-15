# TFM — Methodological Decision Log

## Decision 001 — Asset universe

Date: 2026-08-15

Status: PROVISIONAL

The provisional universe remains SPY, EFA, TLT, IEF, GLD, VNQ, DBC and SHV.
No asset is removed at this stage. The effective common sample begins
approximately on 2007-01-11 because of historical availability.

Rationale: the universe is retained as approved while final downloaded-data
quality is still to be validated.

Implications: the processed common history must not be described as starting
in 2005. Final universe and exact date range remain subject to data validation.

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
comparison. Both use the same accounting and cost functions. Buy & Hold may be
added later as a passive benchmark.

Rationale: the first comparison uses a common decision frequency and common
cost implementation.

Implications: monthly rebalancing is not the primary Equal-Weight setting.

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

## Pending

- [ ] Exact final historical date range after downloading and validating data.
- [ ] Final asset universe after data-quality validation.
- [ ] Feature set.
- [ ] Lambda values and validation procedure.
- [ ] PPO hyperparameters.
- [ ] Walk-forward and train/validation/test configuration.
- [ ] Final additional benchmark set.
- [ ] Final experiment matrix.
- [ ] Unconfirmed UAX formatting discrepancies recorded in
  `docs/UNIVERSITY_REQUIREMENTS.md`.
