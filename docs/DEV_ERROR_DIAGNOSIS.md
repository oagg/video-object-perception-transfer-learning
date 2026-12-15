# Diagnóstico de errores dominantes — dev guardado

Fuente exacta: `results/observed/dev_error_diagnosis_v1.json`, generado por `scripts/diagnose_recorded_dev.py`. Incluye SHA256 de métricas, soporte, configuración y código inspeccionado. No se entrenó, no se ejecutó un evaluador y no se leyó hold-out para este análisis.

## Lo medido

| Unidad | Resultado | Interpretación |
|---|---:|---|
| Predicciones de trayectoria | 4.788, de las que 4.093 no emparejan (85,48 %) | Exceso de predicciones respecto a GT filtrado; no todas prueban objeto inexistente |
| GT emparejado y bien clasificado | 480 / 870 | Recuperación y etiqueta correctas bajo este matching |
| GT emparejado pero mal clasificado | 215 / 870 | Error de etiqueta sobre geometría emparejada |
| GT no emparejado | 175 / 870 | Puede haber omisión, temporalidad o geometría insuficiente |
| Máscaras emparejadas por frame | IoU media 0,84974, Dice 0,90546 | Calidad condicionada a matching diagnóstico IoU ≥0,1; no representa todas las predicciones |
| Adaptador frente a CLIP enmascarado | Corrige 176 etiquetas y estropea 11 sobre los mismos matches | Aprendizaje útil pero no elimina propuestas equivocadas |

Estas cantidades no son una descomposición aditiva de la pérdida de AP: comparan unidades distintas. No existe en la copia ligera una atribución exacta de los no emparejados entre duplicación, asociación, detección espuria y objeto fuera del catálogo.

## Qué permite el código actual

1. Una detección cuya máscara no se asocia con una trayectoria existente crea un ID inmediatamente. No hay confirmación por varios eventos antes de aceptar una nueva trayectoria.
2. La asociación usa IoU de máscaras y asignación húngara. No utiliza reidentificación por apariencia. Una pérdida de solapamiento puede producir otro ID; el conteo de ID switches no está disponible.
3. SAM produce una máscara para la caja recibida y no se usa como clasificador de validez de la detección. El sistema exporta toda trayectoria con alguna máscara.
4. CLIP asigna el argmax entre cien categorías: no existe decisión de desconocido/fondo calibrada. El adaptador se entrena con positivos anotados y máscaras SAM derivadas de cajas GT perturbadas, sin reproducir todo el conjunto de falsas propuestas de inferencia.
5. La evaluación congelada ordena por media del score DINO aunque la etiqueta la decida CLIP. El análisis exploratorio posterior de ranking de dev cambia AP, pero no corrige máscaras, etiquetas ni duplicación y no es una nueva medición de test.

Son observaciones de implementación. No demuestran cuánto error causa individualmente cada decisión. No se encontró en esta revisión estática un error confirmado de intercambio de IDs/categorías; los errores de clasificación no bastan para diagnosticarlo.

## Confusiones y datos

En los matches dev del adaptador destacan person→glove (17), person→trousers (6), person→toy (4), watch→sock (4) y cabinet→refrigerator (4). Pueden contribuir recortes parciales y ambigüedad visual, pero no hay análisis causal de estos recortes en el snapshot.

Para person se seleccionaron 200 de 12.044 muestras elegibles. Ampliar datos puede añadir diversidad útil, pero no demuestra que haya underfitting ni resuelve el nacimiento de trayectorias y el rechazo de propuestas. Las cuotas balancean categorías a costa de descartar muestras de categorías frecuentes.

## Prioridad recomendada

Primero auditar una muestra predefinida de trayectorias sin correspondencia en dev, viendo detección inicial, evolución de máscara y coincidencia con otros IDs. Etiquetar la causa antes de escoger una corrección. Evaluar por separado confirmación de nuevas trayectorias, asociación y rechazo; conservar el baseline. No adoptar automáticamente los filtros simples previamente rechazados por menor AP. Solo después decidir si falta diversidad supervisada para las confusiones restantes. El hold-out ya observado conserva su resultado original.

## Auditoría posterior con anotaciones completas

La muestra fija de veinte videos identifica 18 trayectorias sin match que corresponden a GT fuera del catálogo, 11 con alto solapamiento temporal con otra predicción y 67 con un solo evento de detección. La duplicación no queda demostrada como causa dominante. Consultar [auditoría visual](DEV_TRACK_BIRTH_AUDIT.md); 143 casos quedan sin resolver por los indicadores automáticos.
