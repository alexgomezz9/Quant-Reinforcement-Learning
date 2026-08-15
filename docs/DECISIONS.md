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

## Decision 014 — Causal market feature set

Date: 2026-08-15

Status: FINAL

At close t, each of the eight assets contributes four unnormalised features:
the simple return ending at t, cumulative log return over the last 20 observed
sessions, cumulative log return over the last 60 observed sessions and the
20-session sample standard deviation of simple returns (`ddof=1`, daily and
not annualised). The complete feature vector has 32 values.

Rationale: this is the approved minimal, explainable feature set. Cumulative
log returns are selected consistently with the configured log-return option.

Implications: the first feature row requires 60 complete historical returns.
No global-dataset normalisation or additional technical indicator is used.
Any later normalisation must be fitted using training data only.

---

## Decision 015 — Rolling train/validation/test protocol

Date: 2026-08-15

Status: FINAL

Walk-forward folds use a rolling five-calendar-year training window, followed
by one calendar year of validation and one calendar year of test, with a
one-year slide. Boundaries use the real observed return calendar and
`DateOffset(years=...)`, never an assumed 252 rows per year. Only complete test
years are emitted.

Rationale: validation is required for lambda and hyperparameter selection,
while each test block must remain outside all selection for its fold.

Implications: train, validation and test calendar blocks do not overlap within
a fold, and aggregated test blocks do not overlap across folds. Training is
rolling, not expanding. Its first 60 rows provide internal warm-up and are not
training transitions; validation and test use separate prior context as stated
in Decision 016.

---

## Decision 016 — Context history versus scored periods

Date: 2026-08-15

Status: FINAL

Validation and test each receive exactly the 60 observed return rows preceding
their first scored row as context for features and CVaR. Context rows remain
strictly earlier than the evaluation period and are not counted or scored as
validation/test returns.

Rationale: a causal risk/state window must be available at the first decision
without padding or discarding the beginning of every evaluation block.

Implications: context may come from the immediately preceding temporal block,
but outcomes in the evaluation block cannot affect its first observation or
CVaR. Each training block reserves its first 60 rows as internal warm-up.

---

## Decision 017 — Gymnasium state and action representation

Date: 2026-08-15

Status: FINAL

For eight assets, the observation is a float32 vector of dimension 40: the 32
market features from Decision 014 followed by eight current pre-trade weights.
The action space is the PPO-friendly continuous box `[-1, 1]^8`. Actions are
multiplied by the fixed logit scale 5.0 and transformed deterministically by a
numerically stable softmax:

`w_i = exp(5*a_i - max_j(5*a_j)) / sum_j exp(5*a_j - max_k(5*a_k))`.

Rationale: the representation is simple, bounded, compatible with continuous
control and guarantees a long-only, fully-invested portfolio.

Implications: no clipping or post-hoc weight repair is needed. All target
weights are non-negative and sum to one.

---

## Decision 018 — Gymnasium episode and transition semantics

Date: 2026-08-15

Status: FINAL

Episodes receive explicit inclusive bounds for the dates of the returns to be
scored and never select a random start. If the first scored return ends at
t+1, reset exposes the state at close t using the immediately preceding
60-return context. At reset, wealth is one and pre-trade weights are Equal
Weight. The first target action is the free initial allocation. At each close
t:

1. observe features and pre-trade weights using information through t;
2. transform the action into target weights;
3. calculate turnover and costs (zero for the first allocation);
4. calculate `CVaR_t(w_t)` from exactly the 60 returns ending at t;
5. realise only `P_(t+1)/P_t - 1`;
6. update wealth and market-drifted weights;
7. advance to t+1.

Baseline reward is the net return. Risk-aware reward is
`net_return_(t+1) - lambda * CVaR_t(w_t)`. Lambda remains configurable and is
not final.

Rationale: this directly implements the causal timing in Decisions 006-008 and
013 while reusing the shared accounting and CVaR functions.

Implications: the first and last `period_end` values match the episode's
inclusive start and end bounds exactly, preventing an off-by-one error when a
walk-forward validation/test segment is passed to the environment. Audit
`info` exposes dates, weights, turnover, cost, gross and net returns, CVaR
window, CVaR and wealth only after the step.

---

## Decision 019 — PPO development smoke configuration

Date: 2026-08-15

Status: PROVISIONAL

The first PPO integration check uses Stable-Baselines3 on CPU, fold 0, seed
42 and 4,096 timesteps. PPO uses an MLP with two hidden layers of 64 units,
learning rate 0.0003, rollout length 256, batch size 64, five epochs, gamma
0.99, GAE lambda 0.95, clip range 0.2, entropy coefficient 0, value
coefficient 0.5 and maximum gradient norm 0.5. Evaluation is deterministic
and restricted to validation.

Rationale: this is a moderate, bounded budget for verifying the complete
training/evaluation path, not for estimating final performance.

Implications: these hyperparameters and all resulting metrics are labelled
DEVELOPMENT/SMOKE. They are not final experiment settings. The fold 0 test
period was not evaluated or used for selection.

---

## Decision 020 — Reward-scale smoke candidates

Date: 2026-08-15

Status: PROVISIONAL

On the fold 0 training block, 34 reasonable portfolios (Equal Weight, the
configured static allocation and 32 seeded Dirichlet portfolios with
concentration 2) produced a median CVaR of 0.01391 and median absolute daily
net return of 0.00440. Their ratio was 3.16. Consequently, lambda 0.5 would
produce a typical penalty about 1.58 times the typical absolute daily return.
It is not accepted as a neutral/default value for this smoke phase.

The bounded validation candidates are 0.079, 0.16 and 0.32, targeting penalty
magnitudes of approximately 25%, 50% and 100% of median absolute daily return.

Rationale: candidate scale is derived from training data rather than inherited
unchanged from configuration.

Implications: these are smoke candidates only. No lambda is final, and no test
data may be inspected to choose among them.

---

## Pending

## Decision 021 — Frozen definitive PPO OOS protocol

Date: 2026-08-15

Status: FINAL

Before any test-period evaluation, the definitive experiment is frozen as 12
rolling walk-forward folds, three independently trained seeds (20, 7 and
2020), and three predefined PPO conditions: baseline with lambda 0,
risk-aware primary with lambda 0.079, and risk-aware sensitivity with lambda
0.16. This produces exactly 108 independent trainings. Neither lambda 0.32
nor the legacy provisional lambda 0.5 participates in the definitive OOS
matrix.

Every run uses Stable-Baselines3 `MlpPolicy`, hidden layers [64, 64], learning
rate 0.0003, rollout length 256, batch size 64, five epochs, gamma 0.99, GAE
lambda 0.95, clip range 0.2, entropy coefficient 0, value coefficient 0.5,
maximum gradient norm 0.5 and 20,480 timesteps. Actions retain the fixed
softmax logit scale 5.0 and transaction costs remain 5 bps. No observation or
reward normalisation is introduced. Each fold starts from newly initialised
weights; models are never warm-started from another fold.

Validation is recorded only as a diagnostic. Test is evaluated once with the
deterministic policy and cannot participate in selection or subsequent
hyperparameter changes. All three seeds are reported; no best seed is chosen.
The immutable experiment manifest is written before the runner loads test
returns and records the exact configuration, fold boundaries, data checksum
and implementation checksums.

Rationale: the smoke experiment demonstrated numerical stability without
normalisation. Lambda 0.079 and 0.16 were fixed from training-only scale
analysis, where their typical penalties represented approximately 25% and
50% of the typical absolute daily return. Freezing the complete matrix before
test prevents retrospective tuning and seed selection.

Implications: test results may be used only for final OOS reporting. Poor
performance in a fold is not grounds for changing architecture or parameters.
Any genuine implementation bug must be documented and every affected
condition rerun consistently.

---

## Decision 022 — Definitive benchmark and OOS aggregation protocol

Date: 2026-08-15

Status: FINAL

Each fold test is compared with daily Equal Weight, initially Equal Weight Buy
& Hold, and the configured daily Static Allocation over exactly the same
scored dates and with the shared accounting kernel. Benchmarks are
deterministic and have no artificial seed dimension.

PPO metrics are retained per fold and seed, summarised per fold across the
three seeds, and globally across the 12 fold-level seed means. In addition,
the 12 chronological non-overlapping test return blocks are concatenated per
PPO seed and variant for reporting. Models, environment state and within-fold
wealth restart between folds; only realised OOS return series are concatenated
and recompounded for the reporting trajectory. Benchmarks follow the same
independent-fold convention.

Rationale: this preserves the experimental independence of each rolling fold
while providing a continuous chronological view of all non-overlapping OOS
observations.

Implications: fold summaries and concatenated-series metrics answer different
questions and must be labelled separately. Concatenation must not be described
as continued training or persistent portfolio state.

---

## Pending

## Decision 023 — Post-hoc PPO architecture sensitivity (V3/V4)

Date: 2026-08-15

Status: FINAL

After completing the frozen V1 and V2 experiments, two additional conditions
are predefined as a post-hoc architecture sensitivity analysis. V3 uses hidden
layers [128, 128], action logit scale 5.0 and 20,480 timesteps; V4 uses hidden
layers [128, 128], action logit scale 3.0 and 40,960 timesteps. Each condition
retains the same 12 folds, seeds [20, 7, 2020], three reward variants, feature
set, transaction costs, CVaR definition and strict OOS protocol, yielding 108
independent trainings per condition. Execution is CPU-only, deterministic on
test, without observation or reward normalisation and without cross-fold warm
starts.

The predefined contrasts are V3 minus V1 (capacity at scale 5.0 and 20,480
steps), V4 minus V2 (capacity at scale 3.0 and 40,960 steps), V2 minus V1
(joint scale/training-budget change at [64, 64]) and V4 minus V3 (the same
joint change at [128, 128]). The latter two contrasts cannot identify the
separate causal effects of scale and training budget.

Rationale: V3/V4 test whether conclusions are sensitive to network capacity
without altering the already evaluated V1/V2 protocol or using test outcomes
to select a preferred model.

Implications: V3/V4 are sensitivity analyses, not replacements for V1. No
condition, seed or fold may be selected retrospectively as a winner. All four
conditions and all predefined reward variants must be reported, including
negative or unstable results. V1/V2 artefacts and manifests are read-only
inputs to the comparison.

---

## Decision 024 — Reporting-only correction to capacity-effect legend

Date: 2026-08-15

Status: FINAL

Post-execution visual QA found that figure `05_capacity_effects` contained the
correct bar heights but an incorrect legend handle: the zero reference line
was displayed as the symbol for V3−V1. No numeric table, model, trajectory,
manifest or experimental result was affected. The frozen experiment runner is
left unchanged to preserve its manifest checksums. A separate deterministic
postprocessor regenerates only the PNG/PDF figure from the already exported
`architecture_effects.csv` and records input/output checksums in
`reporting_correction.json`.

Rationale: a misleading visual legend is a genuine reporting defect, while
retraining or modifying frozen experimental code would be unnecessary and
would damage reproducibility.

Implications: the corrected figure must be used in the thesis. The correction
does not constitute tuning, result selection or a new experiment.

---

## Decision 025 — Experimental closure and thesis evidence package

Date: 2026-08-15

Status: FINAL

The experimental phase closes with V1, V2, V3 and V4: 108 independently
trained models per condition and 432 in total. No V5, additional training,
partial 2025 test, retrospective seed/fold/configuration selection or
hyperparameter change is permitted. V1 remains the principal experiment;
V2--V4 remain post-hoc sensitivity conditions and are not replacements chosen
from test performance.

A reporting-only generator, `scripts/build_thesis_evidence.py`, audits the
frozen manifests and 108-run matrices and creates derived tables, selected
figure copies and full file provenance under `memoria/generated/`. It never
trains a model or writes below `outputs/`. `docs/THESIS_EVIDENCE.md` is the
factual source for methodology/results and `docs/THESIS_RESULTS_INDEX.md` maps
the underlying artefacts. Fold-based summaries and concatenated-OOS metrics
remain explicitly separate.

The audit records one provenance peculiarity: V1's manifest hashes for
`configs/default.yaml` and `scripts/run_final_experiment.py` differ from the
current working-tree versions after later reporting work. The exact historical
bytes are recoverable from commit `ed7a4e3` and match the V1 manifest hashes.
No V1 model, trajectory, metric or figure is changed.

Rationale: closing the matrix prevents test-driven iteration, while a hashed,
regenerable reporting layer avoids transcription and aggregation errors in the
thesis.

Implications: future thesis writing must cite the aggregation type and use only
the frozen evidence package or its recorded sources. New experiments require
an explicit reopening decision; they are not part of the present TFM result
set.

---

- [ ] Unconfirmed UAX formatting discrepancies recorded in
  `docs/UNIVERSITY_REQUIREMENTS.md`.
