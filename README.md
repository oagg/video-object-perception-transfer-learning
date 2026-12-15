# Video Object Perception

¿Cuándo ayuda adaptar SAM y CLIP en un pipeline de percepción por video?

This experimental study combines Grounding DINO, SAM 2.1, and CLIP for video object perception.
It compares partial SAM decoder fine-tuning and a residual CLIP adapter using recorded LV-VIS experiments.
The repository includes saved results and an audit trail; datasets and model weights are obtained separately.

## Resultado principal

- **419 videos hold-out**, posteriores a la selección en **418 videos dev** y a la congelación de configuración, código y modelos. Las variantes comparten máscaras, trayectorias y puntuaciones de ranking.
- **CLIP adaptado: 15,85 % de video AP**, frente a **14,54 % de CLIP enmascarado**: +1,31 puntos porcentuales en hold-out.
- **DINO lidera la media de AP por categoría ponderada por instancias**: 25,61 %, frente a 21,88 % de CLIP adaptado. Esta agregación descriptiva no reemplaza el AP macro anterior.
- **SAM adaptado mejora la IoU bajo jitter sintético**: de 0,77763 a 0,87514; cambio medio +0,09751 y mediana +0,00385, sobre 1.323 muestras dev de 242 videos. La mejora media es grande, pero la mediana es pequeña; no demuestra mejora con cajas reales del detector.

Fuentes: [resumen](results/observed/summary.json), [evaluación final](results/observed/final_summary.json) y [agregación ponderada](results/observed/weighted_ap.json).

**Limitaciones:** una semilla de entrenamiento; no hay intervalos de AP global. El diagnóstico de ranking fue posterior a observar hold-out y no constituye una nueva evaluación independiente. La independencia de escenas sigue sin verificarse.

## Pipeline y comparación

![Grounding DINO, SAM 2.1 y CLIP: pipeline y política de transferencia](docs/assets/pipeline.svg)

![Comparación final de clasificadores con máscaras y trayectorias compartidas](docs/assets/final_ablation.png)

## Cómo verlo en 1 minuto

Abrir [notebooks/Proyecto_Final_CV.ipynb](notebooks/Proyecto_Final_CV.ipynb): GitHub muestra las salidas ya guardadas y no ejecuta modelos.

El notebook parte en modo lectura, con todos los controles `RUN_* = False`. Las figuras con fotogramas del dataset se omiten en la versión pública; las métricas y los gráficos estadísticos permanecen disponibles.

## Cómo reproducir

Para leer los resultados guardados en GitHub no hace falta instalar dependencias.

La instalación del entorno de ejecución está orientada a **Linux y NVIDIA CUDA 12.4**, con Python 3.10–3.12; se recomienda 3.11. Desde la raíz del repositorio:

```bash
bash scripts/setup_h200.sh
.venv/bin/python -m cv_pipeline.cli doctor
```

El script instala PyTorch y dependencias, fija la revisión de SAM 2 y registra un kernel. La inferencia y la adaptación usan GPU; la lectura de resultados y las comprobaciones estructurales no ejecutan modelos.

Los siguientes comandos descargan anotaciones y el checkpoint base de SAM; el segundo descarga y extrae los videos completos:

```bash
.venv/bin/python scripts/download_assets.py --annotations --sam
.venv/bin/python scripts/download_assets.py --videos both --extract
.venv/bin/python -m cv_pipeline.cli audit
```

La descarga de videos es grande y explícita. Revisar el anidamiento extraído y las rutas de `configs/experiment_100_v1.yaml`. Los pesos de Grounding DINO y CLIP se obtienen al cargar sus modelos.

En una copia que ya contenga los datos preparados y los artefactos experimentales originales, comprobar integridad y presencia de fotogramas sin ejecutar modelos:

```bash
.venv/bin/python -m cv_pipeline.cli verify --media
```

Este último comando necesita archivos excluidos de Git; un clon del repositorio no basta para validar el experimento completo. No se incluyen dataset, pesos adaptados, predicciones completas ni cachés.

El protocolo de preparación, adaptación, selección en dev y evaluación está en [docs/REPRODUCE.md](docs/REPRODUCE.md). Una réplica nueva debe registrar su propia procedencia; el hold-out ya observado no se convierte en un test independiente al repetirlo.

Los JSON de [results/observed/](results/observed/) son evidencia publicada. El `frozen.json` normalizado es un registro de auditoría, no una entrada directa para `--frozen`; consultar [PROVENANCE.md](results/observed/PROVENANCE.md).

## Estructura del repositorio

```text
src/               Paquete cv_pipeline: datos, modelos, adaptación y evaluación.
scripts/           Instalación, descargas, análisis y exportación de evidencia.
tests/             Pruebas del pipeline y de sus contratos experimentales.
configs/           Configuraciones de modelos, datos y experimentos.
notebooks/         Notebook principal con resultados guardados.
docs/              Protocolo, análisis, referencias y figuras.
results/observed/  Métricas, manifiesto, registros de auditoría y procedencia.
```

## Datos y licencias

Los videos y fotogramas de LV-VIS no se redistribuyen en este repositorio público; deben obtenerse de la [fuente oficial](https://github.com/haochenheheda/LVVIS).
Fuente académica: Wang et al., [*Towards Open-Vocabulary Video Instance Segmentation*](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Towards_Open-Vocabulary_Video_Instance_Segmentation_ICCV_2023_paper.html), ICCV 2023.

El código original del autor se distribuye bajo [MIT](LICENSE). Esa licencia no se extiende al dataset, los modelos, el evaluador de terceros ni los recursos derivados. LV-VIS declara condiciones CC BY-NC-SA 4.0 para sus datos.

Grounding DINO, SAM 2 y CLIP conservan sus propias licencias y condiciones. Consultar [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [atribución de recursos](docs/ASSET_ATTRIBUTION.md) y [referencias](docs/REFERENCES.md).

## Autoría

Omar Andrés Gordillo — Universidad San Francisco de Quito (USFQ), 2026.

Estudio experimental como base de tesis de grado.
