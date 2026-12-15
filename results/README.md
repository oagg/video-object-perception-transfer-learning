# Evidencia experimental ligera

Los snapshots proceden de ejecuciones reales en H200; no son nuevas inferencias locales. Incluyen **dev completo (418 videos) y hold-out congelado (419 videos)**, además del piloto histórico y la evaluación pareada SAM.

- `summary.json`, `final_summary.json`: estado completo, métricas clave y comprobaciones de procedencia.
- `dev_metrics.json`, `holdout_metrics.json`: métricas exactas, soporte por categoría, emparejamientos y diagnósticos. Se normaliza únicamente la ruta del archivo de anotaciones para publicación.
- `final_category_metrics.csv`: AP por clase con videos/instancias; vacíos significan sin GT evaluable, no cero AP.
- `clip_training.json`: historial y selección de época 7 contra identidad.
- `sam_pilot_metrics.json`: cuatro clasificadores en el piloto con SAM adaptado.
- `pilot_metrics.json`, `comparison_606.json`: piloto histórico con SAM original y tres variantes; no confundir con la comparación final de cuatro clasificadores.
- `sam_pairs.csv`, `sam_paired.json`: pares antes/después e incertidumbre exploratoria por video.
- `category_support.csv`: soporte oficial y muestreo de adaptación.
- `sources.json`: fuentes históricas; `final_sources.json`: hashes de los 103 archivos de la transferencia final y hash de código congelado.

La transferencia se comprobó con CRC, tamaños y SHA256. Se validaron membresía completa de splits, exclusión de etiquetas reservadas de adaptación, geometría emparejada idéntica y código/modelos registrados coherentes con freeze. Los pesos, anotaciones completas, predicciones completas y fuente externa SAM no viajaron en este ZIP; sus hashes registrados no equivalen a una nueva verificación local de esos archivos.

Para reconstruir figuras: `python scripts/build_showcase.py` y `python scripts/build_final_showcase.py`. Para importar otro bundle final extraído: `python scripts/import_final_evidence.py /ruta/privada/evidencia`. Conservar originales y no ajustar modelos según hold-out.

## Revisión descriptiva v1 (sin nuevos modelos)

`weighted_ap.json` resume macro y media de AP ponderada por instancias. `category_comparison_v1.csv` ordena por soporte y conserva AP indefinidos. `reserved_support.json` registra denominadores por clase. `unmatched_diagnostics_v1.json` conserva medianas disponibles y marca como no disponibles las distribuciones que necesitan registros individuales. `ap_uncertainty_status.json` explica por qué no se calculan intervalos de AP. `analysis_provenance_v1.json` registra hashes de entradas, herramientas y salidas. Los snapshots históricos permanecen intactos.

## Archivos de congelación y auditoría
`frozen.json`, `data_manifest.json`, `evaluation_scope_dev.json` y `evaluation_scope_holdout.json` registran la configuración congelada, el manifiesto de datos (seed y splits) y el alcance de evaluación de dev y hold-out. Las copias publicadas solo sustituyen el prefijo de ruta del equipo de ejecución por `<PROJECT_ROOT>`; los tamaños y SHA-256 originales y publicados están en `PROVENANCE.md`. Son registros de auditoría, no entradas para `--frozen`.
