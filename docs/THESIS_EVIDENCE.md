# Fuente factual de evidencia para la memoria

Estado: fase experimental cerrada el 2026-08-15. Este documento registra lo
implementado y ejecutado; no selecciona una configuración ganadora ni contiene
conclusiones finales. Los valores exactos y su procedencia están en
`memoria/generated/`.

## A. Dataset

- Universo: SPY, EFA, TLT, IEF, GLD, VNQ, DBC y SHV.
- Fuente registrada: Yahoo Finance mediante `yfinance`.
- Campo usado: `Adj Close`; frecuencia diaria.
- Solicitud de descarga: `[2005-01-01, 2025-12-31)`. SHV limita la muestra
  común a 4.773 precios ajustados entre 2007-01-11 y 2025-12-30, ambos
  inclusive, y 4.772 retornos simples entre 2007-01-12 y 2025-12-30.
- P&L: retorno simple por activo
  `r_(t+1) = P_(t+1) / P_t - 1`. La contabilidad de cartera no suma retornos
  logarítmicos.
- Transformaciones usadas solo como features: retorno simple de una sesión,
  suma de log-retornos en 20 y 60 sesiones y volatilidad muestral diaria en 20
  sesiones. Todas las ventanas terminan en la fecha de observación.
- Checksums de los datos congelados: precios
  `ee050f...` y retornos `69c251...`; los hashes completos están en los cuatro
  manifests y en `memoria/generated/audit_v1_v4.json`.

## B. Formulación del entorno

- Estado: vector `float32` de dimensión 40. Contiene 4 features causales por
  cada uno de los 8 activos (32 valores) y los 8 pesos pre-trade.
- Features por activo: `return_1d`, `log_return_20d`, `log_return_60d` y
  `volatility_20d`. No se aplicó normalización de observaciones ni rewards.
- Acción: `Box(-1, 1, shape=(8,))`. Los ocho logits se multiplican por
  `action_logit_scale` y pasan por softmax estable.
- Restricciones resultantes: pesos no negativos, suma uno, cartera totalmente
  invertida, sin posiciones cortas y sin apalancamiento.
- Timing: en el cierre de `t`, el agente observa información disponible hasta
  `t` y elige `w_t`; después se realiza exclusivamente el retorno simple de
  `t` a `t+1`.
- Turnover one-way: `T_t = 0.5 * sum_i |w_(t,i) - w_(t,i)^pre|`. Los pesos
  pre-trade incorporan el drift de mercado. La asignación inicial es gratuita.
- Coste: `c_t = 0.0005 * T_t`, es decir, 5 puntos básicos por unidad de
  turnover. La misma contabilidad se usa en PPO y benchmarks.
- Riqueza: `W_(t+1) = W_t * (1 - c_t) * (1 + w_t' r_(t+1))`.

## C. CVaR

- Convención: pérdidas `L = -R`; VaR y CVaR se reportan como pérdidas
  positivas, por lo que un valor menor representa menor tail-risk.
- `alpha = 0.05`, ventana histórica `K = 60` y
  `k = ceil(alpha*K) = 3`. El estimador empírico ordena las pérdidas de mayor a
  menor y promedia exactamente las tres mayores.
- En la reward, para la acción `w_t`, se proyectan sobre `w_t` los 60 retornos
  de activos ya observados hasta `t`. El retorno `t -> t+1` no entra en
  `CVaR_t(w_t)`.
- Reward baseline: `reward_t = net_return_(t+1)`.
- Reward risk-aware:
  `reward_t = net_return_(t+1) - lambda_CVaR * CVaR_t(w_t)`.
- Variantes ejecutadas: `lambda_CVaR = 0`, `0.079` y `0.16`. Este lambda escala
  la penalización de riesgo y no debe confundirse con `gae_lambda = 0.95`, que
  pertenece al estimador de ventajas de PPO.
- El CVaR de reporting se recalcula sobre los retornos netos realizados del
  período puntuable. No es la serie target-dependent de CVaR histórico usada
  dentro de la reward.

## D. PPO

- Implementación: Stable-Baselines3 PPO, `MlpPolicy`, red actor-critic con
  ramas de política y valor.
- Parámetros comunes: `learning_rate=3e-4`, `n_steps=256`, `batch_size=64`,
  `n_epochs=5`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`,
  `ent_coef=0`, `vf_coef=0.5`, `max_grad_norm=0.5`, `device=cpu`.
- 20.480 timesteps equivalen a 80 rollouts de 256 pasos; 40.960 equivalen a
  160 rollouts.
- Cada rollout contiene `256/64 = 4` minibatches por epoch. Con 5 epochs, el
  número aproximado de actualizaciones de minibatch es 1.600 para 20.480
  timesteps y 3.200 para 40.960 timesteps.
- El entorno de TRAIN se reinicia al terminar cada episodio. Por tanto, los
  timesteps son interacciones de entrenamiento con recorridos repetidos de la
  ventana, no días históricos únicos.
- La evaluación de validation y test es determinista. No se continúa el
  entrenamiento sobre validation ni test.

## E. Walk-forward

Protocolo: train móvil de 5 años, validation de 1 año, test de 1 año, slide de
1 año y 60 sesiones de contexto causal no puntuado. Los modelos se inicializan
de nuevo para cada combinación fold/variante/seed; no existe warm-start entre
folds.

| Fold | Train (n) | Validation (n) | Test (n) |
|---:|---|---|---|
| 0 | 2007-01-12–2012-01-11 (1260) | 2012-01-12–2013-01-11 (251) | 2013-01-14–2014-01-10 (251) |
| 1 | 2008-01-14–2013-01-11 (1259) | 2013-01-14–2014-01-10 (251) | 2014-01-13–2015-01-09 (251) |
| 2 | 2009-01-12–2014-01-10 (1259) | 2014-01-13–2015-01-09 (251) | 2015-01-12–2016-01-11 (252) |
| 3 | 2010-01-12–2015-01-09 (1258) | 2015-01-12–2016-01-11 (252) | 2016-01-12–2017-01-11 (253) |
| 4 | 2011-01-12–2016-01-11 (1257) | 2016-01-12–2017-01-11 (253) | 2017-01-12–2018-01-11 (252) |
| 5 | 2012-01-12–2017-01-11 (1258) | 2017-01-12–2018-01-11 (252) | 2018-01-12–2019-01-11 (251) |
| 6 | 2013-01-14–2018-01-11 (1259) | 2018-01-12–2019-01-11 (251) | 2019-01-14–2020-01-10 (251) |
| 7 | 2014-01-13–2019-01-11 (1259) | 2019-01-14–2020-01-10 (251) | 2020-01-13–2021-01-11 (252) |
| 8 | 2015-01-12–2020-01-10 (1259) | 2020-01-13–2021-01-11 (252) | 2021-01-12–2022-01-11 (253) |
| 9 | 2016-01-12–2021-01-11 (1259) | 2021-01-12–2022-01-11 (253) | 2022-01-12–2023-01-11 (251) |
| 10 | 2017-01-12–2022-01-11 (1259) | 2022-01-12–2023-01-11 (251) | 2023-01-12–2024-01-11 (251) |
| 11 | 2018-01-12–2023-01-11 (1258) | 2023-01-12–2024-01-11 (251) | 2024-01-12–2025-01-10 (250) |

Los 12 folds no se fijaron manualmente: son todos los tests de un año completo
emitidos por el protocolo sobre el calendario observado. Los 12 tests suman
3.018 retornos OOS y no se solapan. El tramo restante de 2025 no permite
completar validation y un test anual posterior antes del fin de los datos; no
se creó un test parcial adicional.

## F. Desarrollo y validation

- El análisis de escala se hizo solo con TRAIN del fold 0. Equal Weight, Static
  y 32 carteras Dirichlet (`concentration=2`) produjeron mediana de CVaR
  0.01391 y mediana de retorno neto absoluto 0.00440; el cociente fue 3.16.
- De ese cociente se derivaron candidatos `0.079`, `0.16` y `0.32`, cuyas
  penalizaciones típicas representaban aproximadamente 25 %, 50 % y 100 % del
  retorno absoluto típico. El valor provisional 0.5 habría representado
  aproximadamente 158 %.
- Un smoke de desarrollo usó fold 0, validation, seed 42, 4.096 timesteps y
  lambdas 0/0.079/0.16/0.32. Demostró ejecución finita y determinista; no fue
  una evaluación de test ni una selección por fold.
- Antes de test se congelaron `0.079` como condición primaria y `0.16` como
  sensibilidad. `0.32` quedó descartado del protocolo definitivo. Validation
  se registró como diagnóstico, no se eligió un modelo distinto en cada fold.

## G. Experimentos ejecutados

| Exp. | Rol | Capas | Escala logits | Timesteps | Folds × variantes × seeds | Modelos |
|---|---|---:|---:|---:|---:|---:|
| V1 | Principal | 64×64 | 5 | 20.480 | 12×3×3 | 108 |
| V2 | Sensibilidad post-hoc | 64×64 | 3 | 40.960 | 12×3×3 | 108 |
| V3 | Sensibilidad post-hoc | 128×128 | 5 | 20.480 | 12×3×3 | 108 |
| V4 | Sensibilidad post-hoc | 128×128 | 3 | 40.960 | 12×3×3 | 108 |

Total verificado: 432 summaries completos, 432 claves fold/variante/seed únicas
y 432 modelos guardados. Seeds exactas: `[20, 7, 2020]`; no se selecciona la
mejor seed.

Los contrastes V1–V3 y V2–V4 aíslan la capacidad neuronal, manteniendo escala
y presupuesto. V1–V2 y V3–V4 cambian simultáneamente escala y timesteps; sus
diferencias no pueden atribuirse causalmente a uno de esos factores.

## H. Agregación de resultados

1. **Fold-based (principal):** se calcula la media de las tres seeds dentro de
   cada fold y después el resumen descriptivo entre los 12 folds. Conserva el
   fold como unidad temporal de comparación.
2. **OOS concatenado (complementario):** se concatenan cronológicamente los 12
   bloques de retornos test realizados por cada seed, se recompone una
   trayectoria de 3.018 observaciones y se recalculan sus métricas; finalmente
   se resume entre tres seeds.

Los modelos, pesos, estado del entorno y riqueza del episodio se reinician
entre folds. Solo se concatenan retornos realizados para reporting. Métricas no
lineales o dependientes de la trayectoria —retorno acumulado, Sharpe, Sortino y
drawdown— pueden diferir entre ambas agregaciones sin contradicción. Turnover y
costes fold-based son medias anuales; los concatenados son acumulados sobre los
12 tests.

## I. Resultados V1–V4

### Vista principal fold-based

Medias de las tres seeds por fold y después de los 12 folds. Retorno, vol.,
MDD, VaR y CVaR están en porcentaje; coste es importe acumulado relativo a
riqueza inicial uno dentro del fold medio.

| Exp. | Reward | Ret. | Vol. | Sharpe | Sortino | MDD | VaR | CVaR | Turn. | Coste | HHI | Peso máx. medio | Obs. ≥95 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | Baseline | 5.03 | 9.81 | 0.73 | 1.11 | -9.06 | 0.99 | 1.42 | 8.02 | 0.00402 | 0.414 | 0.550 | 0.03 % |
| V1 | CVaR .079 | 3.58 | 6.76 | 0.90 | 1.41 | -6.46 | 0.66 | 0.95 | 6.60 | 0.00327 | 0.499 | 0.605 | 5.95 % |
| V1 | CVaR .16 | 2.72 | 5.33 | 0.94 | 1.55 | -5.13 | 0.52 | 0.73 | 2.31 | 0.00116 | 0.534 | 0.644 | 2.93 % |
| V2 | Baseline | 5.77 | 9.94 | 0.73 | 1.08 | -9.14 | 0.99 | 1.44 | 3.26 | 0.00167 | 0.341 | 0.445 | 0 % |
| V2 | CVaR .079 | 3.60 | 5.99 | 0.77 | 1.17 | -6.05 | 0.59 | 0.83 | 2.28 | 0.00116 | 0.368 | 0.467 | 0 % |
| V2 | CVaR .16 | 2.63 | 4.24 | 0.77 | 1.21 | -4.20 | 0.41 | 0.57 | 1.39 | 0.00071 | 0.415 | 0.469 | 0 % |
| V3 | Baseline | 6.60 | 10.99 | 0.68 | 1.02 | -9.72 | 1.12 | 1.60 | 16.15 | 0.00853 | 0.553 | 0.665 | 7.34 % |
| V3 | CVaR .079 | 3.08 | 6.80 | 0.58 | 0.91 | -6.91 | 0.70 | 0.98 | 15.60 | 0.00771 | 0.479 | 0.600 | 2.10 % |
| V3 | CVaR .16 | 2.04 | 4.33 | 0.78 | 1.22 | -4.44 | 0.43 | 0.62 | 10.75 | 0.00532 | 0.522 | 0.628 | 5.35 % |
| V4 | Baseline | 5.69 | 10.78 | 0.68 | 1.02 | -9.91 | 1.08 | 1.57 | 11.23 | 0.00570 | 0.360 | 0.473 | 0 % |
| V4 | CVaR .079 | 3.07 | 6.77 | 0.65 | 0.99 | -6.81 | 0.69 | 0.99 | 14.92 | 0.00743 | 0.320 | 0.411 | 0 % |
| V4 | CVaR .16 | 2.81 | 5.07 | 0.86 | 1.38 | -5.17 | 0.49 | 0.71 | 4.13 | 0.00209 | 0.371 | 0.438 | 0.10 % |

Los máximos pesos observados exactos fueron, respectivamente por variante:
V1 0.954/0.983/0.976; V2 0.943/0.808/0.928; V3
0.991/0.980/0.983; V4 0.845/0.787/0.953.

### Vista complementaria OOS concatenada

| Exp. | Reward | Ret. anual | Vol. | Sharpe | Sortino | MDD | VaR | CVaR | Turnover | Coste |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | Baseline | 4.57 | 10.69 | 0.50 | 0.70 | -24.17 | 1.05 | 1.65 | 96.28 | 0.0655 |
| V1 | CVaR .079 | 3.23 | 8.04 | 0.48 | 0.68 | -22.25 | 0.75 | 1.23 | 79.19 | 0.0502 |
| V1 | CVaR .16 | 2.46 | 6.44 | 0.43 | 0.62 | -20.07 | 0.62 | 0.97 | 27.68 | 0.0158 |
| V2 | Baseline | 5.41 | 10.61 | 0.54 | 0.75 | -20.93 | 1.05 | 1.62 | 39.10 | 0.0276 |
| V2 | CVaR .079 | 3.34 | 6.57 | 0.55 | 0.77 | -18.76 | 0.66 | 0.99 | 27.37 | 0.0175 |
| V2 | CVaR .16 | 2.48 | 4.81 | 0.55 | 0.79 | -15.36 | 0.46 | 0.72 | 16.70 | 0.0098 |
| V3 | Baseline | 6.04 | 12.44 | 0.52 | 0.73 | -28.26 | 1.19 | 1.90 | 193.83 | 0.1855 |
| V3 | CVaR .079 | 2.78 | 7.80 | 0.35 | 0.50 | -23.70 | 0.76 | 1.23 | 187.15 | 0.1323 |
| V3 | CVaR .16 | 1.94 | 5.18 | 0.40 | 0.57 | -14.21 | 0.48 | 0.80 | 129.01 | 0.0650 |
| V4 | Baseline | 5.24 | 11.95 | 0.48 | 0.67 | -26.97 | 1.11 | 1.81 | 134.70 | 0.0971 |
| V4 | CVaR .079 | 2.84 | 7.55 | 0.41 | 0.56 | -19.28 | 0.71 | 1.17 | 179.09 | 0.1076 |
| V4 | CVaR .16 | 2.69 | 5.71 | 0.50 | 0.71 | -13.27 | 0.53 | 0.85 | 49.53 | 0.0274 |

### Consistencia emparejada frente al baseline de la misma versión

| Exp. | Lambda | Delta CVaR abs. | Delta CVaR rel. | Folds CVaR menor | Delta MDD | Folds MDD mejor |
|---|---:|---:|---:|---:|---:|---:|
| V1 | .079 | -0.47 pp | -33.1 % | 11/12 | +2.60 pp | 11/12 |
| V1 | .16 | -0.69 pp | -48.6 % | 11/12 | +3.93 pp | 10/12 |
| V2 | .079 | -0.61 pp | -42.1 % | 12/12 | +3.09 pp | 10/12 |
| V2 | .16 | -0.87 pp | -60.6 % | 12/12 | +4.94 pp | 12/12 |
| V3 | .079 | -0.62 pp | -38.7 % | 12/12 | +2.81 pp | 10/12 |
| V3 | .16 | -0.98 pp | -61.5 % | 12/12 | +5.28 pp | 12/12 |
| V4 | .079 | -0.58 pp | -37.0 % | 12/12 | +3.10 pp | 11/12 |
| V4 | .16 | -0.86 pp | -54.7 % | 12/12 | +4.74 pp | 12/12 |

La desviación entre seeds de la trayectoria concatenada se conserva en
`seed_variability.csv`. En las 12 condiciones, la desviación del retorno anual
va de 0.32 pp (V2-.16) a 3.43 pp (V3-baseline); la del Sharpe, de 0.05
(V4-.079) a 0.35 (V3-.079); y la del CVaR, de 0.03 pp (V3-baseline) a 0.31 pp
(V1-.079). La tabla completa contiene 11 métricas.

Benchmarks deterministas fold-based: Buy & Hold EW 4.65 % de retorno, Sharpe
0.83 y CVaR 1.05 %; Equal Weight diario 4.72 %, 0.83 y 1.06 %; Static diario
5.54 %, 1.13 y 0.90 %. Static es un comparador competitivo y no tiene una
dimensión artificial de seeds.

## J. Arquitectura

- 64×64: 14.161 parámetros entrenables reales.
- 128×128: 44.689 parámetros; factor `44.689/14.161 = 3.156` (aprox. 3.16).
- V3−V1, manteniendo escala 5 y 20.480 pasos: el cambio de capacidad modificó
  retorno anual/Sharpe/CVaR/turnover en baseline en +1.47 pp/+0.02/+0.25
  pp/+97.55; en lambda .079, -0.45 pp/-0.13/-0.01 pp/+107.96; y en lambda .16,
  -0.53 pp/-0.03/-0.17 pp/+101.33.
- V4−V2, manteniendo escala 3 y 40.960 pasos: baseline -0.17 pp/-0.06/+0.18
  pp/+95.61; lambda .079 -0.50 pp/-0.14/+0.18 pp/+151.72; lambda .16 +0.21
  pp/-0.04/+0.13 pp/+32.83.

Los signos son heterogéneos según reward y métrica; estos contrastes describen
sensibilidad a capacidad, no justifican declarar una arquitectura ganadora.

## K. Allocations

Los pesos medios exactos sobre todas las observaciones OOS y seeds están en
`memoria/generated/allocations.csv`. En las cuatro versiones, elevar lambda
reduce la exposición media a SPY y aumenta las exposiciones defensivas a IEF y
SHV. Por ejemplo, de baseline a lambda .16: SPY pasa 22.9→7.0 % y SHV
7.4→38.2 % en V1; 23.4→7.2 % y 8.3→42.9 % en V2; 18.8→3.6 % y 10.9→49.2 %
en V3; 19.1→7.2 % y 7.8→37.5 % en V4. TLT también permanece como componente
defensivo, mientras EFA, VNQ y DBC generalmente pierden peso al aumentar
lambda. GLD no muestra una respuesta uniforme entre arquitecturas.

El HHI medio no es monótono en todas las comparaciones: aumenta con lambda en
V1 y V2, es alto en V3, y el mínimo aparece en V4-.079. Por tanto, menor riesgo
realizado no equivale necesariamente a mayor diversificación. Se observaron
pesos ≥95 % en V1, V3 y puntualmente V4-.16; V2 no superó ese umbral.

## L. Anomalías y limitaciones

- Solo hay tres seeds; las dispersiones son descriptivas y no respaldan
  inferencia estadística fuerte.
- Los reportes marcaron 7 runs con algún peso ≥95 % en V1, 0 en V2, 12 en V3
  y 1 en V4. La etiqueta `single_asset_collapse` significa presencia de al
  menos una observación sobre el umbral, no necesariamente colapso durante todo
  el fold.
- Hay outliers de turnover: V1 alcanzó 170.97 (fold 10, baseline, seed 20), V3
  222.93 (fold 11, lambda .079, seed 20) y V4 192.69 (fold 5, lambda .079,
  seed 20). Contribuyen a la alta variabilidad de turnover y costes.
- Las validaciones de ejecución no detectaron NaN/inf ni riqueza no positiva.
- El CVaR de reward es histórico, window 60/top-3; es un estimador de cola muy
  discreto y sensible a pocas observaciones.
- Los costes son lineales y constantes a 5 bps. No hay market impact,
  slippage, spreads variables, restricciones de liquidez ni capacidad.
- V2, V3 y V4 son sensibilidades post-hoc. En V1–V2 y V3–V4 escala y
  presupuesto están confundidos.
- Static Allocation es competitivo frente a varias condiciones PPO.
- No se ejecutaron SAC, Markowitz, MLflow, tuning extensivo ni sensibilidad
  final a costes de 10 bps.
- El CVaR target-dependent de la reward y el CVaR realizado de reporting son
  objetos relacionados pero distintos.
- Los modelos y la riqueza se reinician entre folds; la trayectoria concatenada
  es solo una construcción de reporting OOS.
- El período posterior a 2025-01-10 no se incorporó como test parcial.
- V1 conserva hashes de dos archivos históricos que difieren de la versión
  actual: `configs/default.yaml` y `scripts/run_final_experiment.py`. Sus bytes
  exactos se recuperan en el commit `ed7a4e3` y coinciden con el manifest; es
  una peculiaridad de procedencia, no una modificación de resultados.

## Fuentes reproducibles

- Auditoría de manifests, runs, hashes y parámetros:
  `memoria/generated/audit_v1_v4.json`.
- Cifras exactas y fragmentos LaTeX: `memoria/generated/`.
- Mapa exhaustivo de fuentes: `docs/THESIS_RESULTS_INDEX.md`.
- Regeneración de derivados, sin entrenamiento ni escritura en `outputs/`:
  `.venv/bin/python scripts/build_thesis_evidence.py`.
