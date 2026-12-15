# Diagnóstico posterior y mejora del ranking en dev

Se evaluaron 418 videos de dev completos.
El baseline reprodujo el AP original antes de comparar variantes.

| Ordenamiento | AP total | AP base | AP reservadas |
|---|---:|---:|---:|
| baseline | 17.81 % | 17.79 % | 17.93 % |
| clip_relative | 24.22 % | 24.78 % | 19.35 % |
| joint | 26.78 % | 27.32 % | 22.02 % |

La variante conjunta aumenta el AP en 8.97 puntos porcentuales.
Las 4788 trayectorias, etiquetas y máscaras son exactamente las mismas.
No se entrenaron pesos nuevos ni se eliminaron objetos. Cobertura geométrica y F1
de clasificación permanecen iguales por construcción.

## Qué cambió

El score original era la media de confianza de detección DINO de cada trayectoria,
independientemente de la etiqueta elegida por CLIP. Se calculó la media temporal de
similitud CLIP para las 100 clases y su softmax con escala 100, igual a la escala ya
usada durante entrenamiento. El score conjunto es `sqrt(score_DINO * score_CLIP)`.
Softmax expresa preferencia relativa dentro del catálogo, no probabilidad calibrada
de que exista un objeto o de que la etiqueta sea correcta. No se añade rechazo de
desconocidos ni se usa GT para modificar una predicción.

## Qué sigue fallando

Las falsas detecciones, trayectorias fragmentadas, máscaras incorrectas y etiquetas
equivocadas siguen presentes. Ordenarlas mejor no las corrige. DINO tiene localización
agnóstica a clase del 80.07 %
en eventos de detección frente al 48.09 %
si exigimos también la clase correcta. Son diagnósticos de mejor caja por GT, antes
de asignación uno a uno; no son AP o AR oficiales.

## Límite experimental

Esta fase se diseñó después de observar el hold-out original. Es una mejora de dev
exploratoria, no un nuevo resultado de test independiente. El resultado de hold-out
original se conserva. No se ajusta ni reejecuta hold-out para validar esta variante.
El código de modelos congelado y sus checkpoints permanecen sin cambios.

## Visualización y rúbrica

`review_dev_606` descompone entrada, detección y SAM+CLIP con las predicciones finales
originales, sin filtrarlas. El panel de detección muestra el frame del último evento,
identificado en su título. La clasificación es offline: usa la etiqueta final de cada
trayectoria, igual que la evaluación, por lo que no representa latencia causal.
`review_original_holdout_17` es únicamente una representación de las predicciones
originales de hold-out, no la aplicación del nuevo ranking ni una nueva inferencia.

La grabación de pantalla completa de máximo cinco minutos sigue pendiente. Estos
MP4 son material para grabarla. Conservar el notebook principal, entrenamiento SAM y
CLIP, sección ética, informe IEEE y presentación de 15 minutos. Presentar este hallazgo
como análisis adicional y no reemplazar la tabla del test original por métricas dev.

## Reproducir

Desde la raíz, con el entorno del proyecto y los caches originales completos:

```bash
.venv/bin/python scripts/audit_dev_confidence.py \
  --source runs/exp100_v1/dev_compare_sam_clip \
  --output runs/dev_confidence_audit_v1
```

El script rechaza hold-out y carpetas de salida existentes. `protocol.json` registra
hashes de predicciones, métricas, anotaciones, script y archivos de trayectorias.
`notebooks/Diagnostico_Dev.ipynb` solo lee esta evidencia y no lanza procesos GPU.
