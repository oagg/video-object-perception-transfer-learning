# Lectura y reproducción del experimento terminado

## Presentar sin volver a ejecutar modelos

Abrir `notebooks/Proyecto_Final_CV.ipynb` desde el repositorio. Todos los controles `RUN_*` empiezan en `False`. La narrativa, figuras y métricas finales se leen desde `results/observed/`, sin dataset ni checkpoints. No se necesita CUDA. El kernel solo necesita Python e IPython para lectura.

Para validar y guardar outputs de presentación en un entorno con las dependencias de desarrollo:

```bash
python scripts/check_notebook.py --write
python scripts/build_showcase.py
python scripts/build_final_showcase.py
```

`build_showcase.py` conserva el piloto histórico; `build_final_showcase.py` reconstruye las figuras finales. El notebook principal se mantiene editorialmente: ningún generador debe reemplazarlo por una plantilla anterior.

## Distinguir código, evidencia y salida

Una carpeta descomprimida de actualización puede contener el exportador sin contener los datos o los runs. `--root` debe apuntar a la raíz que contiene `data/prepared_100_v1/manifest.json` y `runs/exp100_v1/`. `--output` puede apuntar a cualquier carpeta nueva y no utiliza otro ZIP como entrada.

```bash
python /ruta/al/codigo/scripts/export_final_results.py \
  --root /ruta/al/proyecto-con-datos-y-runs \
  --output /ruta/de/salida/evidencia-nueva.zip
```

El exportador no sobreescribe ZIP existentes. No regenera manifiestos para corregir rutas ni mueve datos/pesos. La transferencia final recibida el 11 de diciembre contiene 103 archivos comprobados. Conservarla en privado: el notebook original y los JSON históricos pueden incluir rutas de sesión.

Para importar un bundle extraído sin modificar los originales:

```bash
python scripts/import_final_evidence.py /ruta/privada/al/bundle
```

El importador comprueba hashes internos, separación/membresía de splits, exclusión de etiquetas reservadas en muestras, código congelado, procedencia de modelos y coincidencia de emparejamientos entre clasificadores. Publica snapshots portables y un ledger de hashes. No recarga checkpoints ni verifica de nuevo archivos grandes ausentes.

## Artefactos que deben conservarse en H200

| Artefacto | Estado y función |
|---|---|
| [`data/prepared_100_v1/manifest.json`](../results/observed/data_manifest.json) | Partición/catálogo; no reemplazar |
| `train_samples.json`, `dev_samples.json` | 13.394 / 1.323 muestras; sin etiquetas reservadas |
| `baseline_dev_5_diverse` | Cinco videos con SAM original |
| `sam_adapt/best.pt` | Decoder seleccionado, época 3 |
| `sam_oracle_before`, `sam_oracle_after` | Evaluación pareada, 1.323 muestras dev |
| `sam_dev_5_diverse` | Piloto con SAM adaptado y reclasificación |
| `crop_features` | Caché con procedencia, arrays y filas; no está en Git |
| `clip_adapt/best.pt` | Adaptador seleccionado, época 7 de 8 |
| `dev_compare_sam_clip` | Referencia real de selección, 418 videos |
| `frozen.json` | Bundle original inmutable, ligado a código/rutas/runtime |
| `final_holdout` | Evaluación final terminada, 419 videos |

Los pesos permanecen en H200. No publicar pesos, dataset, caché, entorno ni credenciales. Algunas copias locales históricas de archivos grandes están truncadas: recuperarlas del servidor si hacen falta; no tratarlas como originales válidos.

## Instalación nueva

Python 3.11 recomendado. Ejecutar desde la raíz:

```bash
bash scripts/setup_h200.sh
.venv/bin/python scripts/download_assets.py --annotations --sam
.venv/bin/python scripts/download_assets.py --videos both --extract
.venv/bin/python -m cv_pipeline.cli audit
```

Comprobar el anidamiento de frames y las rutas en la configuración antes de preparar. Las rutas usadas fueron `data/lvvis/train/train/JPEGImages` y `data/lvvis/val/val/JPEGImages`. Las revisiones HF, commit SAM y versiones de paquetes están fijadas. El setup soporta bootstrap de pip cuando falta `ensurepip`.

El kernel puede ser diferente del Python del proyecto: el notebook carga el helper por ruta y ejecuta modelos mediante `.venv/bin/python`. Para una sesión no estándar, definir `CV_PROJECT_ROOT`, `CV_PYTHON` y `CV_GPU_UUID`. No publicar un UUID fijo. Elegir GPU según la política del servidor; 0 % de utilización no implica reserva exclusiva.

## Reproducción histórica, solo en una copia de trabajo nueva

**El experimento actual ya terminó.** No activar estas etapas para rellenar salidas. Conservar el código congelado y sus versiones antes de actualizar archivos. Modificar `src/cv_pipeline` cambia el hash de código; el freeze original no debe editarse para ocultarlo.

1. Preparar las mismas categorías, partición y muestras con la configuración registrada. Si existe manifiesto, conservarlo. No mezclar generaciones de preparación.
2. Ejecutar los smoke tests SAM/CLIP. Sus checkpoints no son los seleccionados finales.
3. SAM: tres épocas; seleccionar IoU oracle dev. Evaluar las mismas muestras antes/después con oracle y jitter ±8 %.
4. Piloto con SAM adaptado: IDs `[221, 746, 382, 606, 205]`. Inferencia del orden de 3–6 minutos en condiciones parecidas al piloto medido, más evaluación.
5. Caché CLIP completo: del orden de 45 minutos observado. Adaptador residual ocho épocas; selección por macro-F1 dev sobre máscaras SAM de cajas GT perturbadas. No es fine-tuning del encoder ViT. No se registró duración de pared exacta del entrenamiento.
6. Pipeline con SAM/CLIP adaptados, cuatro variantes sobre la misma geometría, todo dev: nombre `dev_compare_sam_clip`. Inferencia terminada aproximadamente a los 110 minutos de la sesión; evaluación CPU superó 54 minutos. Reservar varias horas y no confundir fin de inferencia con fin de evaluación.
7. Seleccionar `sam_clip` según dev. `freeze --reference-run runs/exp100_v1/dev_compare_sam_clip` verifica configuración/código/pesos frente a ese run. No requiere otra ejecución `final_dev`.
8. Hold-out con `--frozen`, sin `--limit` ni `--video-ids`; evaluar y reportar. Conservar resultado sin retocar el pipeline según hold-out.

El bundle freeze es específico a las rutas originales y hashes. Migrarlo no consiste en editar cadenas o hashes: una réplica nueva documenta su entorno y genera su propia procedencia. Una nueva réplica tras conocer este hold-out no equivale a un nuevo test intacto.

## Recuperación y trabajos largos

- Mantener todos los `RUN_*` en `False` al terminar y guardar el notebook.
- Reutilizar resultados existentes: `complete.json` indica inferencia; `metrics.json` evaluación; `report/` presentación. No confundirlos.
- Si no hay progreso de evaluación, comprobar proceso CPU antes de cancelarlo: el evaluador actual puede pasar casi una hora sin imprimir avance.
- Para futuros trabajos largos, lanzar desde `tmux` o el gestor del servidor antes de iniciarlos; cerrar SSH no debe ser parte del mecanismo de ejecución.
- No borrar runs parciales ni manifiestos automáticamente. Investigar o usar nombres nuevos con protocolo documentado.
- Los checkpoints no garantizan restauración exacta del optimizador/RNG; no prometer reanudación idéntica.
