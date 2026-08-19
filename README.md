<div align="center">

# Risk-Aware Reinforcement Learning for Portfolio Allocation

### Applied AI × Quantitative Finance

**A research-grade Python system for learning dynamic ETF allocations with PPO, explicit CVaR tail-risk control and strict walk-forward evaluation.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-RL-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Environment-0081A5)](https://gymnasium.farama.org/)
[![Stable Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-6C5CE7)](https://stable-baselines3.readthedocs.io/)
![Tests](https://img.shields.io/badge/tests-134%20passing-2EA44F)
![Status](https://img.shields.io/badge/status-research%20prototype-1F6FEB)

[Why it matters](#why-this-project-matters) ·
[System design](#system-design) ·
[Results](#out-of-sample-results) ·
[Run locally](#run-it-locally) ·
[Code map](#code-map)

</div>

---

## The 30-second version

Most portfolio-allocation demos optimise a single historical period and report
the best result. This project takes the harder route:

- decisions are made with **only the information available at that date**;
- transaction costs and post-market weight drift are part of the environment;
- every policy is evaluated on **12 chronological out-of-sample periods**;
- PPO is compared with three deterministic portfolio rules using the **same
  accounting kernel**;
- tail risk is not only measured after training: **CVaR is included directly in
  the reward**;
- stochastic results are reported across seeds instead of selecting the best
  run.

The outcome is intentionally nuanced: stronger CVaR penalties reduced realised
tail risk and drawdown, but also reduced return. A simple static allocation
remained highly competitive. That trade-off is the central result—not a claim
that reinforcement learning always beats classical portfolios.

## Why this project matters

This repository demonstrates the end-to-end skills required to build applied AI
systems in finance:

| Area | What is implemented |
|---|---|
| **Applied machine learning** | PPO actor-critic policies, continuous actions, reproducible seeds and deterministic evaluation |
| **Quantitative finance** | Portfolio accounting, adjusted prices, turnover, transaction costs, wealth paths, Sharpe, Sortino, VaR, CVaR and drawdown |
| **Time-series validation** | Rolling train/validation/test folds, causal warm-up and explicit protection against lookahead bias |
| **Software engineering** | Installable package, modular components, YAML configuration, CLI runners and shared accounting primitives |
| **Experiment design** | Frozen protocols, independent training by fold, classical benchmarks and architecture sensitivity |
| **Quality assurance** | 134 passing unit and integration tests, including synthetic CVaR and anti-leakage checks |

## Project snapshot

| Dimension | Implementation |
|---|---|
| Universe | 8 liquid ETFs: SPY, EFA, TLT, IEF, GLD, VNQ, DBC and SHV |
| Data | Daily adjusted prices; common sample from 2007 to 2025 |
| Observation | 40 dimensions: causal market features plus pre-trade portfolio weights |
| Action | 8 continuous logits mapped to long-only, fully invested weights |
| Agent | PPO with `MlpPolicy` and configurable `[64, 64]` / `[128, 128]` networks |
| Risk control | Historical 95% CVaR over a 60-session window |
| Frictions | Weight drift, one-way turnover and 5 bps transaction costs |
| Evaluation | 12 walk-forward OOS folds × 3 seeds × 3 reward conditions |
| Experimental scale | 108 independent models per experiment; 432 across V1–V4 |
| Benchmarks | Daily Equal Weight, Buy & Hold Equal Weight and Static Allocation |

## System design

```mermaid
flowchart LR
    A[Adjusted ETF prices] --> B[Validation and alignment]
    B --> C[Causal return features]
    C --> D[40-dimensional state]
    D --> E[PPO actor-critic]
    E --> F[Stable softmax]
    F --> G[Target portfolio weights]
    G --> H[Shared portfolio accounting]
    H --> I[Net return and wealth]
    H --> J[Historical CVaR reward term]
    I --> K[Walk-forward OOS evaluation]
    J --> E
    L[Classical benchmarks] --> H
```

The environment follows a strict decision timeline:

```text
information available at t
          │
          ▼
observe state s_t ──► choose target weights w_t ──► pay rebalance cost
                                                        │
                                                        ▼
                                           realise return t → t+1
                                                        │
                                                        ▼
                                      update wealth and pre-trade weights
```

The return from `t-1 → t` is observable in `s_t`, but the new allocation
cannot receive it retrospectively. It is exposed only to the future return from
`t → t+1`.

## What the agent learns

The action vector is transformed into a valid portfolio through a numerically
stable softmax:

```text
continuous PPO action → scaled logits → softmax → non-negative weights summing to 1
```

Two reward families are compared under otherwise identical conditions:

```text
baseline:   reward = net portfolio return
risk-aware: reward = net portfolio return − λ × historical CVaR
```

The tested risk-aware conditions use `λ = 0.079` and `λ = 0.16`. CVaR is
computed exclusively from portfolio returns already known when the action is
selected.

## Out-of-sample results

The table below reports the primary V1 experiment: mean metrics across 12 OOS
folds after averaging the three independent seeds within each fold. Return and
volatility are annualised; drawdown and CVaR are shown as percentages.
Transaction costs are already included.

| Strategy | Ann. return | Ann. volatility | Sharpe | Max drawdown | CVaR 95% | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Static Allocation | **5.54%** | 6.34% | **1.13** | -5.96% | 0.90% | 0.61 |
| Daily Equal Weight | 4.72% | 7.38% | 0.83 | -7.25% | 1.06% | 0.67 |
| PPO baseline | 5.03% | 9.81% | 0.73 | -9.06% | 1.42% | 8.02 |
| PPO + CVaR · λ=0.079 | 3.58% | 6.76% | 0.90 | -6.46% | 0.95% | 6.60 |
| PPO + CVaR · λ=0.16 | 2.72% | **5.33%** | 0.94 | **-5.13%** | **0.73%** | 2.31 |

### What changed when CVaR entered the reward?

- `λ=0.079` reduced mean OOS CVaR by **33.1%** relative to PPO baseline.
- `λ=0.16` reduced mean OOS CVaR by **48.6%**.
- Both reductions appeared in **11 of the 12** V1 test folds.
- Maximum drawdown became shallower, while turnover also fell.
- The protection was not free: annualised return decreased as the penalty
  increased.
- Static Allocation delivered the strongest overall classical risk-return
  profile in this sample.

These are descriptive OOS findings for this universe and protocol. They are not
evidence of universal market outperformance.

## Walk-forward evaluation

```mermaid
flowchart LR
    T1[5-year train] --> V1[1-year validation]
    V1 --> O1[1-year blind test]
    O1 -. slide one year .-> T2[Next 5-year train]
    T2 --> V2[Next validation]
    V2 --> O2[Next blind test]
```

For every fold and seed:

1. a new model is initialised from scratch;
2. the first 60 training observations provide causal warm-up;
3. training uses only the train block;
4. validation is diagnostic;
5. test is evaluated once with a deterministic policy;
6. no weights, normalisation statistics or future observations cross fold
   boundaries.

The 12 non-overlapping test blocks can be concatenated for reporting, but the
models and environment states are still reset between folds.

## Engineering choices that prevent misleading results

- **One accounting kernel:** PPO and all benchmarks share the same turnover,
  cost, wealth and post-market drift implementation.
- **Explicit timing:** features stop at `t`; portfolio P&L uses `t → t+1`.
- **No random train/test split:** all evaluation respects calendar order.
- **No best-seed selection:** all three predefined seeds form the result.
- **Frozen experiment manifests:** protocols are recorded before test access.
- **Numerical guards:** weights, wealth, actions and metrics are checked for
  invalid values.
- **Synthetic financial tests:** CVaR sign conventions, top-k tails, cost
  accounting and drawdowns are verified with known examples.

## Code map

| Path | Purpose |
|---|---|
| [`src/portfolio_rl/env/portfolio_env.py`](src/portfolio_rl/env/portfolio_env.py) | Gymnasium environment and causal transition logic |
| [`src/portfolio_rl/portfolio.py`](src/portfolio_rl/portfolio.py) | Shared weights, turnover, costs, drift and wealth accounting |
| [`src/portfolio_rl/metrics/risk.py`](src/portfolio_rl/metrics/risk.py) | VaR, CVaR, Sortino and drawdown calculations |
| [`src/portfolio_rl/features.py`](src/portfolio_rl/features.py) | Causal multi-asset feature construction |
| [`src/portfolio_rl/agents/ppo.py`](src/portfolio_rl/agents/ppo.py) | PPO configuration, training and deterministic evaluation |
| [`src/portfolio_rl/evaluation/walk_forward.py`](src/portfolio_rl/evaluation/walk_forward.py) | Calendar-based fold generation |
| [`src/portfolio_rl/benchmarks/strategies.py`](src/portfolio_rl/benchmarks/strategies.py) | Deterministic comparison strategies |
| [`scripts/run_final_experiment.py`](scripts/run_final_experiment.py) | Reproducible experiment orchestration and reporting |
| [`tests/`](tests/) | Unit, integration, causality and reproducibility tests |

## Run it locally

Python 3.12 or later is required.

```bash
git clone https://github.com/alexgomezz9/Quant-Reinforcement-Learning.git
cd Quant-Reinforcement-Learning

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,rl]"
```

### 1. Build the market dataset

```bash
python scripts/download_data.py
python scripts/build_processed_prices.py
```

### 2. Validate the implementation

```bash
pytest
pytest -m integration
```

### 3. Run the classical baselines

```bash
python scripts/run_benchmarks.py
python scripts/show_walk_forward_folds.py
```

### 4. Run a small PPO smoke test

```bash
python scripts/run_ppo_smoke.py \
  --fold 0 \
  --reward-mode baseline \
  --cvar-lambda 0 \
  --seed 42 \
  --timesteps 4096
```

### 5. Inspect the full experiment runners

```bash
python scripts/run_final_experiment.py --help
python scripts/run_architecture_sensitivity.py --help
```

Generated datasets, models and experiment outputs stay under `data/` and
`outputs/`; both are intentionally ignored by Git.

## Repository structure

```text
.
├── configs/                  # Reproducible YAML configuration
├── scripts/                  # Data, benchmark and experiment entry points
├── src/portfolio_rl/
│   ├── agents/               # PPO setup and evaluation
│   ├── benchmarks/           # Classical strategies
│   ├── data/                 # Download and processing
│   ├── env/                  # Gymnasium portfolio environment
│   ├── evaluation/           # Walk-forward and reporting
│   ├── metrics/              # Financial and tail-risk metrics
│   ├── features.py           # Causal feature pipeline
│   └── portfolio.py          # Shared accounting kernel
└── tests/                    # 134 unit and integration tests
```

## Scope and limitations

- Historical ETF data cannot reproduce every live-market condition.
- The cost model is linear and does not model spread variation, liquidity limits
  or market impact.
- The action space is long-only and fully invested.
- CVaR is estimated from a finite rolling history.
- Results depend on the selected universe, dates and experimental protocol.
- This is a research system, not a broker-connected production strategy.

## About

Built by [Alejandro Gomez Ruiz](https://github.com/alexgomezz9) as an applied AI
project at the intersection of reinforcement learning, quantitative finance and
reproducible machine-learning engineering.

If you are hiring for **Applied AI, Machine Learning or Quantitative Engineering
roles**, this repository is designed to make the implementation, experimental
reasoning and limitations directly inspectable.

---

<div align="center">

**Research prototype · Not investment advice**

</div>
