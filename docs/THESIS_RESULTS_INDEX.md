# Índice de resultados y evidencias

Este índice distingue fuentes experimentales congeladas de derivados para la
memoria. `Principal` significa fuente preferente para una afirmación; una
fuente `Complementaria` añade detalle, diagnóstico o una agregación distinta.

## Raíces y manifests

| Experimento | Raíz | Manifest SHA-256 lógico | Rol |
|---|---|---|---|
| V1 | `outputs/experiments/final_v1_frozen/` | `142f7c4ae72f50f6c5816045390e4dc913cd571cce7a9ad5287cc9a0e28f5ecd` | Principal |
| V2 | `outputs/experiments/final/` | `32573252f2b609757197c96547d05705e40f7ecd0b3d2d7f35701682663edeb0` | Sensibilidad post-hoc |
| V3 | `outputs/experiments/architecture_v3_128x128/` | `f202d50a37ec20bf32823c46871bc4662094dda0872036d75324112c87af4e48` | Sensibilidad post-hoc |
| V4 | `outputs/experiments/architecture_v4_128x128/` | `274ca351e77e005acdc08b38b60f74bd8708472c6b6ac369f3a1f10d28635588` | Sensibilidad post-hoc |

Los nombres de archivo que siguen existen en cada una de esas cuatro raíces,
salvo donde se indique. Los benchmarks son idénticos en las cuatro copias
(`SHA-256 5299c64d...`), por lo que se usa V1 como fuente canónica.

## Archivos experimentales V1–V4

| Archivo relativo | Contenido | Agregación | Uso futuro | Prioridad |
|---|---|---|---|---|
| `experiment_manifest.json` | Protocolo congelado, folds, seeds, variantes, hashes de datos/código | Ninguna | Metodología y reproducibilidad | Principal |
| `execution_status.json` | Estado y tiempos de las 108 ejecuciones | Por run/experimento | Auditoría de ejecución | Principal |
| `run_metrics.csv` | Métricas de cada fold × variante × seed | Run individual | Resultados detallados y análisis de dispersión | Principal |
| `fold_summary.csv` | Media y desviación entre tres seeds por fold y variante | Fold-based | Comparación y consistencia entre folds | Principal |
| `aggregate_summary.csv` | Media, mediana, desviación, mínimo y máximo de los 12 valores fold-based | Fold-based | Tabla principal de resultados | Principal |
| `seed_summary.csv` | Resúmenes por seed y variante | Seed | Robustez/variabilidad | Complementaria |
| `pairwise_differences.csv` | Diferencias emparejadas frente a baseline | Fold-based | Trade-off CVaR/retorno/MDD | Principal |
| `concatenated_oos_metrics.csv` | Métricas recalculadas sobre 3018 retornos OOS por seed y benchmarks sin seed | Concatenated OOS | Trayectoria y tabla complementaria | Principal, etiquetada como concatenada |
| `daily_oos_returns.csv` | Trayectoria diaria: fechas, rewards, gross/net return, CVaR, riqueza, turnover y costes | Run diario y trayectoria concatenada | Equity, drawdown, auditoría temporal | Principal |
| `portfolio_weights.csv` | Pesos diarios por activo, fold, variante y seed | Observación OOS | Allocations, HHI y concentración | Principal |
| `allocation_summary.csv` | Pesos, HHI, máximo peso y concentración resumidos | Fold/seed/variante | Diagnóstico de allocations | Complementaria |
| `benchmark_fold_metrics.csv` | Equal Weight diario, Buy & Hold EW y Static diario | 12 folds deterministas | Comparación clásica OOS | Principal |
| `anomaly_report.json` | Flags técnicos y outliers descriptivos | Run | Limitaciones/anomalías | Principal |
| `validation_report.json` | Diagnóstico de validation; existe en V1, V3 y V4 | Validation | Desarrollo, nunca selección test | Complementaria |
| `frozen_config.yaml` | Config congelada; existe en V3 y V4 | Ninguna | Reproducibilidad | Principal |
| `figure_chart_map.json` | Pregunta y dataset de cada figura | Ninguna | Trazabilidad visual | Complementaria |

Cada raíz contiene además el patrón
`runs/fold_XX/<variante>/seed_<seed>/` con `run_summary.json`,
`train_summary.json`, métricas y trayectorias de validation/test, diagnósticos y
`ppo_model.zip`. Son evidencia primaria por ejecución; no es necesario citar
los 432 paths individualmente porque la matriz y su completitud están
verificadas en `memoria/generated/audit_v1_v4.json`.

## Figuras dentro de cada experimento

Cada figura existe en PDF y PNG. PDF es preferente para LaTeX.

| Patrón | Contenido | Agregación | Uso futuro | Prioridad |
|---|---|---|---|---|
| `figures/01_equity_curve_oos.*` | Riqueza OOS recompuesta | Concatenated OOS | Resultados: evolución temporal | Principal en V1; otras versiones complementarias |
| `figures/02_drawdown_oos.*` | Drawdown de la trayectoria OOS | Concatenated OOS | Resultados: riesgo temporal | Principal en V1 |
| `figures/03_cvar_by_strategy.*` | CVaR por PPO y benchmarks | Según mapa de figura | Trade-off tail-risk | Principal en V1 |
| `figures/04_return_vs_cvar.*` | Retorno frente a CVaR | Resumen OOS | Trade-off | Complementaria |
| `figures/05_sharpe_by_fold.*` | Sharpe por fold | Fold-based | Consistencia temporal | Principal |
| `figures/06_turnover_costs.*` | Turnover y costes | Concatenated OOS | Fricciones de negociación | Principal |
| `figures/07_mean_allocation.*` | Asignación media por activo | Observaciones OOS | Interpretación de política | Principal |

## Comparación conjunta V1–V4

Raíz: `outputs/experiments/comparison_v1_v2_v3_v4/`.

| Archivo | Contenido | Agregación | Uso futuro | Prioridad |
|---|---|---|---|---|
| `comparison_status.json` | Estado y fuentes de la comparación | Ninguna | Auditoría | Principal |
| `comparison_summary.csv` | Métricas homogéneas de las 12 condiciones | Concatenated OOS, media entre seeds | Sensibilidad | Principal |
| `comparison_fold_metrics.csv` | Métricas comparables por fold | Fold-based | Heterogeneidad temporal | Principal |
| `architecture_effects.csv` | Contrastes V3−V1, V4−V2 y contrastes conjuntos | Concatenated OOS | Arquitectura | Principal |
| `comparison_report.md` | Resumen técnico, no conclusiones finales | Mixta, etiquetada | Apoyo de redacción | Complementaria |
| `figure_chart_map.json` | Fuente/pregunta de figuras | Ninguna | Procedencia | Complementaria |
| `reporting_correction.json` | Corrección exclusiva de la leyenda de capacidad; hashes antes/después | Ninguna | Auditoría de figura | Principal |
| `figures/01_annualised_return.*` | Retorno anual V1–V4 | Concatenated OOS | Sensibilidad | Complementaria |
| `figures/02_cvar.*` | CVaR V1–V4 | Concatenated OOS | Sensibilidad tail-risk | Principal |
| `figures/03_sharpe.*` | Sharpe V1–V4 | Concatenated OOS | Sensibilidad | Complementaria |
| `figures/04_allocation_concentration.*` | HHI/máximo peso | Observaciones OOS | Allocations/anomalías | Principal |
| `figures/05_capacity_effects.*` | V3−V1 y V4−V2; usar versión corregida | Concatenated OOS | Arquitectura | Principal |
| `figures/06_sharpe_by_fold.*` | Sharpe por fold de las cuatro versiones | Fold-based | Consistencia | Principal |

## Desarrollo/validation previo al test

Raíz: `outputs/smoke/development/fold_00/`. Todo este bloque es DEVELOPMENT,
no resultado final.

| Archivo/patrón | Contenido | Split | Uso futuro | Prioridad |
|---|---|---|---|---|
| `reward_scale_seed_42/reward_scale_summary.json` | Escala TRAIN que justifica 0.079/0.16/0.32 | Train fold 0 | Metodología de lambda | Principal |
| `reward_scale_seed_42/reward_scale_samples.csv` | 34 carteras y observaciones usadas en escala | Train fold 0 | Auditoría | Complementaria |
| `<variant>_seed_42_steps_4096/run_summary.json` | Config y métricas smoke | Validation fold 0 | Estabilidad/determinismo | Complementaria |
| `<variant>_seed_42_steps_4096/validation_metrics.csv` | Métricas smoke | Validation | Desarrollo | Complementaria |
| `<variant>_seed_42_steps_4096/validation_trajectory.csv` | Trayectoria smoke | Validation | Diagnóstico | Complementaria |
| `<variant>_seed_42_steps_4096/diagnostics.json` | Finitud, riqueza, pesos y turnover | Validation | Diagnóstico técnico | Complementaria |
| `technical_report/*.csv` y `report_artifact.json` | Presentación reproducible del smoke | Validation | Apoyo documental, no resultados | Complementaria |

## Paquete derivado para la memoria

Raíz: `memoria/generated/`. Se regenera con
`.venv/bin/python scripts/build_thesis_evidence.py`; el script no entrena ni
escribe bajo `outputs/`.

| Archivo | Contenido/agregación | Uso futuro | Prioridad |
|---|---|---|---|
| `audit_v1_v4.json` | Auditoría de hashes, protocolo, 432 runs/modelos y parámetros | Reproducibilidad | Principal |
| `provenance.json` | Hash de cada fuente y derivado, manifests, fecha y reglas de agregación | Trazabilidad | Principal |
| `experiment_protocols.csv` | Tabla V1–V4, rollouts y updates | Metodología | Principal |
| `walk_forward_folds.csv` | Fechas/contextos y n exactos | Metodología | Principal |
| `main_results_fold_based.csv` | 12 condiciones; seed→fold→12 folds | Resultados principales | Principal |
| `results_concatenated_oos.csv` | 12 condiciones; 3018 retornos por seed | Resultados complementarios | Principal, etiquetada como concatenada |
| `benchmark_results_fold_based.csv` | Tres benchmarks, media/desv. entre folds | Resultados principales | Principal |
| `benchmark_results_concatenated_oos.csv` | Tres benchmarks recompuestos | Resultados complementarios | Principal, etiquetada como concatenada |
| `fold_consistency.csv` | Delta CVaR/MDD/retorno y conteo de folds | Consistencia | Principal |
| `seed_variability.csv` | Desviación entre seeds para 11 métricas | Robustez | Principal |
| `allocations.csv` | Media, desv., mínimo y máximo por activo | Interpretación | Principal |
| `architecture_effects.csv` | Copia tabular de contrastes | Sensibilidad | Principal |
| `table_experiment_protocols.tex` | Protocolo compacto | Metodología LaTeX | Principal |
| `table_main_results.tex` | Resultados fold-based | Resultados LaTeX | Principal |
| `table_concatenated_results.tex` | Resultados concatenados | Anexo/resultados LaTeX | Complementaria |
| `table_benchmarks.tex` | Benchmarks fold-based | Resultados LaTeX | Principal |
| `table_fold_consistency.tex` | Consistencia CVaR/MDD | Resultados LaTeX | Principal |
| `table_seed_variability.tex` | Sigma retorno/Sharpe/CVaR | Robustez LaTeX | Principal |
| `table_allocations.tex` | Pesos medios de 8 activos | Interpretación LaTeX | Principal |
| `table_architecture_sensitivity.tex` | Contrastes de capacidad | Sensibilidad LaTeX | Principal |
| `figures/fig_v1_equity_curve_oos.pdf` | Copia exacta de V1/01 | Resultados | Principal |
| `figures/fig_v1_drawdown_oos.pdf` | Copia exacta de V1/02 | Resultados | Principal |
| `figures/fig_v1_cvar_by_strategy.pdf` | Copia exacta de V1/03 | Resultados | Principal |
| `figures/fig_v1_turnover_costs.pdf` | Copia exacta de V1/06 | Costes | Principal |
| `figures/fig_v1_mean_allocation.pdf` | Copia exacta de V1/07 | Allocations | Principal |
| `figures/fig_v1_v4_cvar.pdf` | Copia de comparación/02 | Sensibilidad | Principal |
| `figures/fig_v1_v4_allocation_concentration.pdf` | Copia de comparación/04 | Allocations | Principal |
| `figures/fig_v1_v4_capacity_effects.pdf` | Copia corregida de comparación/05 | Arquitectura | Principal |
| `figures/fig_v1_v4_sharpe_by_fold.pdf` | Copia de comparación/06 | Consistencia | Principal |
| `figures/fig_seed_variability.{pdf,png}` | Derivada solo de `seed_variability.csv` | Robustez | Complementaria |

`memoria/generated/README.md` explica regeneración y convenciones. Para el hash
completo de cualquier elemento debe consultarse `provenance.json`; los CSV
mantienen precisión fuente y los `.tex` redondean solo para presentación.
