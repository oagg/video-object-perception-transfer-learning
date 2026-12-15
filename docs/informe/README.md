# Esqueleto IEEE en inglés

`main.tex` es un esqueleto de dos columnas, con cifras verificadas y once secciones. Los marcadores **Author completion** deben ser redactados por el autor antes de entregar; no es un artículo terminado. `category_appendix.tex` publica las 200 filas dev/hold-out en tablas de ancho completo y varias páginas, porque no caben legiblemente dentro de una columna IEEE.

Desde esta carpeta, en Overleaf o con una instalación TeX:

```bash
latexmk -pdf main.tex
latexmk -pdf category_appendix.tex
```

Conservar junto a esta carpeta `docs/assets/` y `docs/transfer_learning.png` para resolver las figuras relativas. Las tablas se generan con `python scripts/analyze_recorded_evidence.py` desde la raíz. El ledger `results/observed/analysis_provenance_v1.json` identifica las fuentes por SHA256.

Los intervalos globales AP no están disponibles y no se fabrican. La figura de incertidumbre existente corresponde a IoU SAM. La mejora exploratoria de ranking solo es dev posterior a observar hold-out. La grabación de demo y la presentación quedan a cargo del autor según el alcance solicitado.
