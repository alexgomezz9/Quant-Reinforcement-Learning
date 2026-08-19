# Risk-Aware Portfolio Reinforcement Learning

Research prototype for dynamic multi-asset portfolio allocation with
reinforcement learning and explicit tail-risk control through Conditional
Value at Risk (CVaR).

The project implements a causal daily portfolio environment, classical
benchmarks and PPO policies evaluated with chronological walk-forward splits.
It is intended as a reproducible technical portfolio project, not as financial
advice.

## What is included

- Eight liquid ETFs spanning equities, bonds, gold, real estate, commodities
  and a short-duration Treasury proxy.
- Causal market features and portfolio-state observations.
- Long-only, fully invested allocations generated with a stable softmax.
- Weight drift, turnover and configurable transaction costs.
- Equal Weight, Buy & Hold and Static Allocation benchmarks.
- Baseline PPO reward and PPO rewards with an explicit CVaR penalty.
- Calendar-based train, validation and out-of-sample test folds.
- Reproducible seeds, experiment manifests and deterministic evaluation.
- Unit and integration tests for the financial calculations and RL environment.

## Repository structure

```text
configs/              YAML configuration
scripts/              Data, benchmark and experiment entry points
src/portfolio_rl/     Installable Python package
  agents/             PPO construction and validation
  benchmarks/         Deterministic portfolio strategies
  data/               Download and price processing
  env/                Gymnasium portfolio environment
  evaluation/         Walk-forward splits, diagnostics and reporting
  metrics/            Return and risk metrics
tests/                Unit and integration tests
```

Market data, model outputs and private academic documents are intentionally not
stored in the repository. They can be regenerated locally with the supplied
scripts.

## Installation

Python 3.12 or later is required.

```bash
git clone https://github.com/alexgomezz9/Quant-Reinforcement-Learning.git
cd Quant-Reinforcement-Learning

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,rl]"
```

## Quick start

Download and align the adjusted daily prices:

```bash
python scripts/download_data.py
python scripts/build_processed_prices.py
```

Run the deterministic benchmarks and inspect the walk-forward folds:

```bash
python scripts/run_benchmarks.py
python scripts/show_walk_forward_folds.py
```

Run a short PPO smoke test without opening the final test periods:

```bash
python scripts/run_ppo_smoke.py \
  --fold 0 \
  --reward-mode baseline \
  --cvar-lambda 0 \
  --seed 42 \
  --timesteps 4096
```

The larger experiment runners are also available under `scripts/`. They write
their generated artifacts below `outputs/`, which is ignored by Git.

## Validation

Run the fast test suite:

```bash
pytest
```

Integration tests require the locally generated market-data artifacts:

```bash
pytest -m integration
```

Static checks:

```bash
ruff check src scripts tests
black --check src scripts tests
python -m compileall -q src scripts tests
```

## Methodological safeguards

- Observations at time `t` use only information available at or before `t`.
- The allocation selected at `t` is applied only to the future return from
  `t` to `t+1`.
- Financial evaluation is chronological; time-series rows are never shuffled.
- Preprocessing and training do not use future test observations.
- Comparable strategies share the same portfolio accounting and cost model.
- CVaR uses an explicit return/loss convention and is covered by synthetic
  unit tests.

## Disclaimer

This repository is an academic research prototype. It does not provide
investment advice or a production trading system.
