# Categorías reservadas: AP y soporte

Reservadas significa exclusión de sus recortes etiquetados de la adaptación y selección de checkpoints. Pueden ser conocidas por preentrenamiento, aparecer en fondos y participar como nombres de texto en KL. No es una prueba de conceptos nunca vistos.

Fuente: `results/observed/reserved_support.json` y `final_category_metrics.csv`; trazabilidad en `analysis_provenance_v1.json`. Los conteos de videos por categoría se solapan.

## dev: 88 instancias reservadas

| ID | Categoría | Instancias | Videos | DINO AP (%) | Contexto AP (%) | Máscara AP (%) | Adaptado AP (%) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 142 | bowl | 23 | 20 | 10.68 | 0.53 | 0.56 | 1.89 |
| 196 | car_(automobile) | 13 | 6 | 0.00 | 2.20 | 8.79 | 11.13 |
| 173 | cabinet | 11 | 8 | 15.03 | 6.69 | 11.22 | 1.90 |
| 181 | camera | 11 | 4 | 0.69 | 6.73 | 6.06 | 4.46 |
| 600 | koala | 8 | 7 | 0.00 | 42.76 | 47.05 | 47.05 |
| 675 | microphone | 8 | 5 | 11.58 | 6.33 | 12.87 | 12.99 |
| 784 | pillow | 6 | 5 | 38.32 | 3.79 | 22.10 | 21.40 |
| 346 | dog | 4 | 4 | 15.45 | 28.26 | 62.40 | 62.40 |
| 1095 | towel | 3 | 3 | 15.15 | 9.28 | 6.68 | 16.07 |
| 1097 | toy | 1 | 1 | 0.00 | 0.24 | 0.00 | 0.00 |
| — | **Macro AP reservadas** | **88** | **No sumar videos entre clases** | 10.69 | 10.68 | 17.77 | 17.93 |

## holdout: 58 instancias reservadas

| ID | Categoría | Instancias | Videos | DINO AP (%) | Contexto AP (%) | Máscara AP (%) | Adaptado AP (%) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 142 | bowl | 19 | 13 | 23.85 | 3.47 | 6.24 | 13.37 |
| 1097 | toy | 10 | 6 | 26.08 | 6.52 | 14.38 | 11.46 |
| 196 | car_(automobile) | 6 | 5 | 0.00 | 3.86 | 9.14 | 12.23 |
| 600 | koala | 6 | 5 | 0.00 | 50.40 | 68.61 | 68.91 |
| 1095 | towel | 5 | 5 | 60.40 | 40.59 | 20.79 | 20.79 |
| 173 | cabinet | 4 | 4 | 1.00 | 0.49 | 0.64 | 0.64 |
| 181 | camera | 3 | 2 | 0.00 | 0.00 | 0.00 | 0.00 |
| 346 | dog | 3 | 3 | 0.00 | 17.09 | 27.07 | 20.00 |
| 675 | microphone | 1 | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
| 784 | pillow | 1 | 1 | 80.00 | 40.00 | 80.00 | 80.00 |
| — | **Macro AP reservadas** | **58** | **No sumar videos entre clases** | 19.13 | 16.24 | 22.69 | 22.74 |

En hold-out, bowl aporta 19 de 58 instancias; varias clases tienen una sola instancia. Un AP alto con ese soporte no establece generalización robusta. No se usan estos resultados para volver a seleccionar modelos.
