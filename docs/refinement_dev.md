# Prueba de refinamiento sin entrenamiento

Esta fase es exploratoria y posterior a la observación del hold-out original.
Los resultados finales publicados se conservan. Una mejora en dev no constituye
una nueva mejora demostrada en un test independiente.

## Instalar y ejecutar en la H200

Copiar solamente `scripts/refine_dev_predictions.py` a
`/ruta/al/Proyecto_Final_CV/scripts/`. No sustituir `src`, checkpoints,
manifiestos ni resultados originales. Desde la raíz del proyecto:

```bash
cd /ruta/al/Proyecto_Final_CV
.venv/bin/python -u scripts/refine_dev_predictions.py \
  --source runs/exp100_v1/dev_compare_sam_clip \
  --output runs/refinement_dev_v1_screen20 \
  --videos 20 --seed 42 --evaluate \
  2>&1 | tee refinement_dev_v1_screen20.log
```

Estimación preliminar: 5–20 minutos; puede variar por CPU, disco compartido,
número de objetos y evaluación de máscaras. No se carga ningún modelo ni se usa
GPU. Escribir en una carpeta existente produce error deliberadamente.

## Cuatro condiciones comparables

1. `baseline`: predicciones CLIP adaptado originales en los mismos videos.
2. `support`: score medio DINO >= 0,40 y al menos dos detecciones asociadas.
3. `deduplicate`: suprimir trayectorias con IoU temporal de máscaras >= 0,90
   respecto de una de mayor score. Es independiente de la etiqueta.
4. `combined`: ambas condiciones.

Los umbrales son hipótesis explícitas iniciales, no mejoras comprobadas.
La deduplicación usa volumen temporal completo y penaliza frames sin coincidencia.
No se confunde contener un objeto con duplicarlo. La duración propagada por SAM
no cuenta como nuevas confirmaciones de DINO. El soporte se calcula sobre el video
completo: es un método offline, no una solución causal en tiempo real.

No se cambian etiquetas, scores ni máscaras retenidas. Cada candidato se evalúa
por separado con el evaluador existente. Esta comparación evalúa postprocesamiento
de CLIP adaptado; no es una nueva comparación de cuatro clasificadores.

## Leer la evidencia y decidir

Revisar `runs/refinement_dev_v1_screen20/summary.json`: AP total, base y reservadas,
cobertura geométrica y predicciones sin match. Cada subcarpeta contiene métricas
detalladas y `refinement.json` con todas las exclusiones y su motivo.

- Menos predicciones no basta: comprobar AP y pérdida de cobertura.
- Conservar tanto aciertos como fallos y las clases de poco soporte.
- Este subconjunto de 20 videos sirve para descartar ideas, no para una conclusión
  global o por las 100 categorías. Confirmar un candidato en todo dev antes de usarlo.
- Si baja cobertura sustancialmente y no mejora AP, no adoptar el filtro.
- Examinar si son duplicados, mala localización o clasificación; no atribuir todos
  los objetos sin match a falsos positivos, dada la anotación filtrada del catálogo.

Para confirmar, repetir la misma comparación en otra carpeta con `--videos 0`.
La evaluación completa de cuatro condiciones podría tardar varias horas en CPU.
No lanzar esta fase larga antes de revisar el resultado pequeño.

Los MP4 originales siguen mostrando las predicciones originales. Este script no
crea videos ni permite etiquetar un MP4 viejo como refinado. La visualización de
un candidato se implementará después de justificarlo con métricas.

## Si los filtros no bastan

Revisar en dev la distribución de confianza por detección, máscara y clase;
duplicados por evento; fragmentación de IDs y comportamiento de prompts largos.
Probar cambios de inferencia uno a uno, incluyendo umbral y agrupación de prompts,
requiere nueva inferencia dev, no nuevos pesos. El rechazo de regiones ambiguas y
la estabilización causal de etiquetas necesitan calibración: no se garantiza que
un umbral de similitud CLIP sea una probabilidad o detecte categorías desconocidas.

No ajustar ni reejecutar el hold-out observado para presentar una nueva evaluación
independiente. Una validación final nueva exigiría datos aún no utilizados.

## Reproducibilidad

`protocol.json` registra hashes de predicciones de origen, alcance y script, semilla
y videos. Los tiempos heredados de inferencia en las carpetas candidatas no incluyen
refinamiento ni evaluación; `refinement.json` registra el tiempo del filtrado.
No interpretar los FPS heredados como rendimiento del pipeline refinado.
