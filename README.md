# Risk-Aware RL Portfolio Optimization (CVaR)

> **Master Thesis (TFM)** — MSc in Artificial Intelligence
> Author: Alejandro Gomez Ruiz

Dynamic multi-asset portfolio allocation using Reinforcement Learning with explicit tail-risk control via Conditional Value-at-Risk (CVaR).

## Objective

Study whether PPO policies can improve downside protection — measured by CVaR
and maximum drawdown — compared to classical benchmarks under strict
out-of-sample evaluation with transaction costs. SAC is optional and outside
the minimum critical path.

## Key Features

- **8-asset universe**: SPY, EFA, TLT, IEF, GLD, VNQ, DBC, SHV (cash proxy)
- **CVaR-penalized reward**: explicit tail-risk control in the RL objective
- **Walk-forward validation**: no lookahead bias, strict OOS evaluation
- **Transaction costs**: included in all strategies (5–10 bps)
- **Classical benchmarks**: Equal-Weight, Buy & Hold, Static allocation
- **Optional MLflow tracking**: not required by the minimum experiment

## Project Structure

```
├── configs/              # YAML configuration (parameters, tickers, etc.)
├── data/
│   ├── raw/              # Per-ticker OHLCV parquet files
│   └── processed/        # Aligned prices, simple returns, data manifest
├── docs/                 # Project specification
├── outputs/
│   ├── figures/          # Equity curves, plots
│   └── reports/          # Metrics tables (CSV)
├── scripts/              # Runnable CLI scripts
├── src/portfolio_rl/     # Installable Python package
│   ├── data/             # Download & processing
│   ├── metrics/          # Returns, Sharpe, CVaR, drawdown
│   ├── benchmarks/       # Classical strategies
│   ├── env/              # Gymnasium RL environment
│   ├── agents/           # PPO wrapper; SAC optional later
│   └── evaluation/       # Walk-forward, reporting
└── tests/                # Unit & integration tests
```

## Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/<your-user>/tfm.git
cd tfm
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ".[environment]"

# CPU-only PPO dependencies (avoids unnecessary CUDA wheels)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install stable-baselines3 --no-deps

# 2. Install pre-commit hooks
pre-commit install

# 3. Download market data
python scripts/download_data.py

# 4. Build processed prices
python scripts/build_processed_prices.py

# 5. Run benchmarks
python scripts/run_benchmarks.py

# 6. Export calendar-based train/validation/test folds
python scripts/show_walk_forward_folds.py

# 7. Training-only reward-scale diagnostic (development artifact)
python scripts/analyze_reward_scale.py --fold 0 --seed 42

# 8. One-fold PPO baseline smoke test; validation only
python scripts/run_ppo_smoke.py --fold 0 --reward-mode baseline \
  --cvar-lambda 0 --seed 42 --timesteps 4096

# 9. Aggregate completed baseline/risk-aware smoke artifacts
python scripts/summarize_ppo_smoke.py --fold 0 --seed 42 --timesteps 4096 \
  --lambdas 0.079 0.16 0.32

# 10. Freeze the definitive protocol before any OOS test evaluation
python scripts/run_final_experiment.py --freeze-manifest

# 11. Execute/resume the 108 definitive trainings and build OOS artifacts
python scripts/run_final_experiment.py --run --jobs 3

# 12. Execute/resume the frozen V3 and V4 architecture sensitivity experiments
#     and build the read-only V1/V2/V3/V4 comparison
python scripts/run_architecture_sensitivity.py --jobs 3
```

The definitive tables and figures are written under
`outputs/experiments/final/`, separately from development smoke artifacts.
The V3/V4 outputs and four-condition comparison are written under
`outputs/experiments/architecture_v3_128x128/`,
`outputs/experiments/architecture_v4_128x128/` and
`outputs/experiments/comparison_v1_v2_v3_v4/`. The orchestrator locates V1 and
V2 by their frozen manifest contents and never rewrites them.

## Configuration

All parameters are centralized in [`configs/default.yaml`](configs/default.yaml):
tickers, date range, CVaR levels, transaction costs, walk-forward splits, etc.

## Development

```bash
# Run tests
pytest

# Format code
black src/ scripts/ tests/

# Lint
ruff check src/ scripts/ tests/
```

## Roadmap

- [x] PR0: Project scaffolding & configuration
- [x] PR1: Data pipeline (download + processing)
- [x] PR2: Financial metrics (Sharpe, CVaR, drawdown)
- [x] PR3: Benchmark strategies
- [x] PR4: Walk-forward evaluation framework
- [x] PR5: RL environment (Gymnasium MDP)
- [x] PR6: PPO agent
- [ ] PR7: SAC agent + comparison
- [ ] PR8: Sensitivity & robustness analysis
- [ ] PR9: Final polish & documentation

## License

MIT

---

*This is a research prototype for academic purposes. Not financial advice.*
