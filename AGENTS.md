# AGENTS.md — TFM Risk-Aware Portfolio Reinforcement Learning

## Project

Master's Thesis (TFM), MSc in Artificial Intelligence, Universidad Alfonso X el Sabio.

Title:

Optimización Cuantitativa Dinámica de Carteras con Control Explícito de Tail-Risk (CVaR) mediante Reinforcement Learning en Mercados No Estacionarios.

This repository contains both the experimental implementation and the thesis source.

## Sources of truth

Before making methodological or architectural decisions, read:

1. docs/project_spec.md
2. docs/propuesta_tfm.pdf
3. docs/sesion_informativa_tfm.pdf
4. docs/plantilla_oficial_uax.docx
5. docs/UNIVERSITY_REQUIREMENTS.md
6. docs/DECISIONS.md
7. configs/default.yaml

The final thesis must describe only what was actually implemented and executed.

## Priorities

There is a very short completion window.

Prioritize:

1. Correctness.
2. No data leakage/lookahead bias.
3. Reproducibility.
4. Complete end-to-end experiments.
5. Clear methodology.
6. Simplicity.

Do not overengineer.

## Minimum viable experiment

Mandatory:

- Multi-asset daily financial data.
- Approximately 8 liquid ETFs.
- Long-only portfolio.
- Weights sum to 1.
- Transaction costs.
- Financial/risk metrics.
- Equal-Weight benchmark.
- At least one additional classical benchmark if feasible.
- Temporal train/test separation.
- Out-of-sample evaluation.
- Gymnasium portfolio environment.
- PPO.
- PPO baseline reward.
- PPO with explicit CVaR penalty.
- Comparison of return/risk trade-offs.
- Exported figures and tables.

Optional only after the above works:

- SAC.
- MLflow.
- Extensive hyperparameter tuning.
- Advanced constrained/Lagrangian CVaR.

## Validity rules

### No lookahead

At decision time t, observations may only contain information available at or before t.

Future returns must never enter features.

Preprocessing must never be fitted using future test data.

### Evaluation

Never randomly shuffle financial time-series data for evaluation.

Do not tune against the final test set.

Maintain strict temporal ordering.

### CVaR

Clearly define:

- returns vs losses convention;
- sign convention;
- alpha convention;
- rolling window;
- when CVaR becomes observable;
- reward equation;
- scaling of the CVaR penalty.

CVaR calculations must have unit tests with synthetic examples.

### Transaction costs

Transaction costs must be applied consistently to comparable strategies.

The exact formula must be documented.

## Coding

Keep the current package structure unless there is a strong reason to change it.

Prefer:

- small modules;
- simple functions;
- tests for financial calculations;
- YAML configuration;
- deterministic/reproducible scripts.

Do not rewrite working components unnecessarily.

## Results

Never fabricate or manually alter experimental results.

Generated results should include:

- performance metrics;
- OOS equity curves;
- drawdowns;
- VaR/CVaR;
- allocation plots;
- turnover/costs;
- walk-forward results when used.

Negative results are valid.

## Thesis

The thesis source is in:

memoria/

Never invent:

- bibliography entries;
- papers;
- DOI values;
- results;
- experiments;
- algorithms that were not executed.

Use verified references only.

Write thesis prose in formal Spanish, normally using an impersonal academic style.

Do not write the final results section until the corresponding experiments have actually been executed.

## Thesis/code consistency

Every claim in the methodology and results chapters must correspond to the final implementation.

Examples:

- If SAC was not run, do not state that SAC was evaluated.
- If only three folds were evaluated, do not claim five.
- If costs were 5 bps, do not report 10 bps unless that experiment exists.
- Do not describe features that were removed from the final model.

## Decision log

Relevant methodological decisions must be recorded in:

docs/DECISIONS.md

Record:

- date;
- decision;
- status (provisional/final/rejected);
- rationale;
- implications.

## Workflow

For significant work:

1. Inspect what already exists.
2. Give a short plan.
3. Implement the smallest functional version.
4. Run tests.
5. Run the corresponding experiment/script.
6. Inspect outputs.
7. Report problems or questionable assumptions.
8. Update DECISIONS.md when appropriate.

When unsure about a methodological assumption, ask rather than silently deciding.