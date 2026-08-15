# TFM — Methodological Decision Log

## Decision 001 — Asset universe

Status: PROVISIONAL

Initial universe:

- SPY
- EFA
- TLT
- IEF
- GLD
- VNQ
- DBC
- SHV

The final universe will be confirmed after checking common historical availability and data quality.

---

## Decision 002 — Data frequency

Status: PROVISIONAL

Daily observations.

---

## Decision 003 — Portfolio constraints

Status: PROVISIONAL

- Long-only.
- Fully invested.
- No leverage.
- Weights sum to one.

---

## Decision 004 — RL algorithm

Status: PROVISIONAL

PPO is mandatory.

SAC will only be implemented if the complete PPO + CVaR experimental pipeline is already stable.

---

## Decision 005 — Tail-risk measure

Status: PROVISIONAL

CVaR at the 5% lower tail will be the primary tail-risk measure.

CVaR at 1% will only be considered as sensitivity analysis if the estimation window is sufficiently large.

---

## Pending

- [ ] Final historical date range.
- [ ] Final asset universe.
- [ ] Feature set.
- [ ] Rebalancing frequency.
- [ ] Transaction-cost formula.
- [ ] VaR/CVaR convention.
- [ ] CVaR rolling window.
- [ ] Exact reward equation.
- [ ] Lambda values.
- [ ] PPO hyperparameters.
- [ ] Walk-forward configuration.
- [ ] Final benchmark set.
- [ ] Final experiment matrix.