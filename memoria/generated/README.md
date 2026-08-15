# Paquete de evidencia generado para la memoria

Generado en UTC: `2026-08-15T19:11:58.107539+00:00`.

Este directorio contiene exclusivamente derivaciones de reporting. No entrena modelos, no modifica `outputs/` y no selecciona retrospectivamente configuraciones, folds o seeds.

## Regeneración

```bash
.venv/bin/python scripts/build_thesis_evidence.py
```

## Fuentes congeladas

- V1: `outputs/experiments/final_v1_frozen`; manifest `142f7c4ae72f50f6c5816045390e4dc913cd571cce7a9ad5287cc9a0e28f5ecd`.
- V2: `outputs/experiments/final`; manifest `32573252f2b609757197c96547d05705e40f7ecd0b3d2d7f35701682663edeb0`.
- V3: `outputs/experiments/architecture_v3_128x128`; manifest `f202d50a37ec20bf32823c46871bc4662094dda0872036d75324112c87af4e48`.
- V4: `outputs/experiments/architecture_v4_128x128`; manifest `274ca351e77e005acdc08b38b60f74bd8708472c6b6ac369f3a1f10d28635588`.

## Convenciones de tablas

- `main_results_fold_based.csv`: primero media de las tres seeds dentro de cada fold; después media entre los 12 folds.
- `results_concatenated_oos.csv`: concatenación cronológica de los 12 tests por seed; después media y desviación entre tres seeds.
- `fold_consistency.csv`: diferencias emparejadas por fold frente al baseline de la misma versión.
- Los CSV conservan precisión fuente; los fragmentos `.tex` redondean sólo para presentación.
- Las figuras copiadas conservan el contenido original. `fig_seed_variability` es la única figura nueva y usa exclusivamente `seed_variability.csv`.

## Uso en LaTeX

Los archivos `.tex` son fragmentos autocontenidos de tabla y requieren `booktabs` y `graphicx`, ya presentes en la plantilla. Se pueden incluir con `\input{generated/table_main_results}` desde `memoria/main.tex` o un capítulo.

La carpeta no contiene bibliografía ni prosa final de conclusiones.
