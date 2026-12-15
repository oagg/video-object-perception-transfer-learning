# Diagnóstico de calidad

## Detección: qué entra al sistema

El AP de cajas del piloto es 0,281 y el recall está lejos de completo. Un objeto sin propuesta no se recupera entrenando el clasificador. El catálogo se divide en dos prompts desiguales de 253/64 tokens; se usa una política propia de puntuación media por tokens de categoría y deduplicación geométrica. No es una calibración probabilística.

Hipótesis a probar en dev: nombres legibles frente a nombres LV-VIS con guiones bajos/paréntesis, tamaño de grupo, umbral de detección y N. Cada variante debe usar una configuración y ejecución nuevas. No cambiar esas políticas y seguir atribuyendo resultados al baseline observado.

## Segmentación: dado un prompt, qué máscara produce

La adaptación SAM mejora el promedio bajo jitter sintético, pero no todos los ejemplos. Sus gradientes y checkpoint pasaron una prueba real. El piloto con SAM adaptado está medido; falta un baseline completo con SAM original para aislar su contribución global.

No confundir IoU alto de máscaras emparejadas con cobertura: en el piloto 347 de 1.076 instancias-frame no se emparejaron y había 1.142 predicciones-frame sin match. Esas cifras dependen del catálogo filtrado y las anotaciones disponibles.

## Clasificación: qué nombre recibe cada tracklet

DINO supera a CLIP original en AP global del piloto. CLIP enmascarado mejora F1 respecto al contexto, pero no AP. Confusiones observadas incluyen `knife → pencil`, `wheel → shoe/barbell`, `watch → sock/microphone` y `person → glove/watch`. Son ejemplos de una matriz pequeña, no frecuencias poblacionales robustas.

El contexto puede aportar pistas de escena y también distraer; enmascarar puede quitar identidad visual o hacer que el fondo gris domine objetos pequeños. El adaptador debe compararse con CLIP sin adaptar sobre los mismos recortes y luego sobre los mismos tracklets/ranking. El nuevo entrenamiento conserva la identidad como candidato de época 0: si ninguna época supera su F1 dev, no se presenta una adaptación peor como la mejor solución.

El caché usa cajas derivadas de GT y perturbadas para obtener máscaras SAM predichas; **no reproduce toda la distribución de errores del detector DINO**. La transferencia del adaptador al pipeline es una hipótesis que debe medirse.

Fuera del catálogo, el sistema fuerza una etiqueta entre candidatos. El video 6 contiene `jellyfish`, excluida de las 100 categorías. En video 7, LV-VIS anota cuatro `washbasin`, también excluidos, y una persona. Esos dos videos sirvieron para comprobar ejecución, no para validar cien clases. No se añadieron categorías a posteriori a la misma partición.

## Asociación: identidad temporal

La asociación usa IoU y asignación húngara; no hay apariencia ni IDs globales. Máscaras que varían, duplicaciones, oclusiones o nuevos objetos pueden fragmentar trayectorias. El sistema redetecta cada dos frames y expira objetos por eventos de detección fallidos. No se reportan HOTA/MOTA/IDF1 sin un evaluador y protocolo implementados.

El diagnóstico temporal nuevo exporta pares GT/predicción y número de tracklets con solapamiento temporal ≥0,1 por referencia. Es una pista de fragmentación/duplicación, no una métrica oficial de identidad. Comparar visualmente entradas tardías y oclusiones en dev antes de añadir heurísticas.

## Diagnóstico del experimento final

CLIP adaptado lidera AP en dev y hold-out completo, aunque DINO ganaba el piloto. En hold-out, 238 GT no tienen match temporal y 3.983 predicciones no se emparejan; reetiquetar tracklets no puede corregir estas pérdidas ni su geometría. No se equipara todo lo no emparejado a objetos inexistentes: el catálogo y las anotaciones son parciales.

Los recortes de pequeños objetos, las categorías visualmente similares, el fondo y la fragmentación son explicaciones plausibles; no causas demostradas por una sola imagen. La comparación del video 606 muestra múltiples tracklets sobre la papaya: una etiqueta más correcta no resuelve identidad ni duplicación.

Trabajo adicional sin entrenamiento: revisar soporte/AP por categoría, matrices de confusión y pares temporales; documentar aciertos y fallos de dev; auditar duplicados/escenas; comprobar sensibilidad de conclusiones sin reajustar el modelo. Optimizar el evaluador requeriría equivalencia numérica y conservar el código congelado anterior.

No es necesario repetir entrenamientos para presentar este estudio comparativo. Cualquier ajuste guiado por hold-out exige declararlo exploratorio y diseñar otra evaluación independiente.
