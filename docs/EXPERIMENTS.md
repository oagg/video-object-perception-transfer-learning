# Protocolo experimental

## Protocolo histórico (ejecutado; no repetir hold-out)

1. Ejecutar un piloto completo de dos videos de dev con modelos originales. Confirmar alineación temporal, cajas, máscaras y etiquetas visualmente.
2. Medir SAM antes/después de adaptación con cajas reales; después medir el pipeline con cajas predichas. No atribuir al segmentador los errores del detector sin esta separación.
3. Adaptar CLIP con muestras GT/predichas de train. Comparar contexto y máscara en dev; elegir representación sin mirar hold-out.
4. Comparar DINO/CLIP original/CLIP adaptado sobre exactamente los mismos tracklets. El ranking se mantiene constante.
5. Elegir N según video AP y costo en dev. No afirmar que una configuración lenta en H200 servirá en vivo en el robot.
6. Fijar pipeline, ejecutar hold-out una vez como evaluación final y analizar fallos sin retocar el modelo en respuesta.

## Temporalidad y anotaciones

LV-VIS se distribuye como secuencias muestreadas. `file_names` y `segmentations` deben tener la misma longitud. El código no interpola etiquetas ni elimina frames porque una instancia sea ausente. Una máscara nula cuenta como ausencia según el formato oficial; una predicción allí puede aumentar la unión temporal y perjudicar IoU.

El modo causal introduce prompts solo en el fotograma actual y propaga hacia adelante. El predictor oficial precarga frames para videos grabados; esto no significa que el algoritmo use su contenido futuro para predecir el pasado. La API de streaming real y la gestión de memoria acotada se implementarán en una fase posterior.

## Limitaciones que deben declararse

- Train de LV-VIS no es exhaustivo. Solo se usan positivos anotados para adaptación; no se entrena un detector que trate todo lo demás como fondo.
- Las particiones por video/fuente son necesarias, pero revisar duplicados o clips de una misma grabación sigue siendo responsabilidad del análisis de datos.
- El experimento canónico usa cuotas por categoría sin reemplazo: 13.394 muestras train y 1.323 dev. Aun así, las clases con poca disponibilidad siguen teniendo menos muestras; tres categorías base no tienen muestras dev para validar adaptación. Reportar el soporte efectivo y no confundir frames con videos independientes.
- La asociación inicial es geométrica: no incluye reidentificación robusta tras oclusiones largas. No se dispone de IDs globales entre videos.
- La consolidación de cajas entre grupos puede suprimir objetos distintos muy solapados; su umbral debe revisarse en dev.
- Los puntajes de DINO/CLIP no son probabilidades calibradas. Esta versión no implementa rechazo calibrado de desconocidos.
- El adaptador de CLIP no garantiza mantener desempeño en clases reservadas; medirlo.
- La etapa SAM ajusta el decoder en imágenes, no entrena la memoria de video. Puede mejorar IoU por imagen y perjudicar tracking; manda el resultado del pipeline.
- `best.pt` y `last.pt` guardan pesos y metadatos, no un estado completo para reanudar exactamente un entrenamiento interrumpido. Para repetir, usar semilla fija y un nombre de ejecución nuevo.
- El código de reportes genera tablas y figuras, no redacta conclusiones ni inventa resultados. El informe se completa con los experimentos reales.

## Tablas para el informe

| Experimento | Datos | Métrica principal | Comparación controlada |
|---|---|---|---|
| SAM original/adaptado | Dev con cajas reales | IoU / Dice | Mismas instancias |
| CLIP original/adaptado | Dev con recortes | Macro-F1 + cobertura | Mismos recortes |
| DINO vs CLIP | Dev y hold-out | Video AP | Mismos tracklets/ranking |
| Intervalo de detección | Dev | Video AP y latencia | Mismos videos/catálogo |

Registrar versión de entorno, commit del repositorio, GPU, seed, categorías, grupos de prompts, número de videos y limitaciones del muestreo. La herramienta exporta parte de estos metadatos; la independencia de escenas y las restricciones del preentrenamiento se discuten explícitamente.

## Evidencia actual y continuación

Consultar [resultados observados](RESULTS.md) y [reproducción](REPRODUCE.md). CLIP adaptado y el pipeline con SAM adaptado ya fueron medidos. Dev completo y hold-out congelado terminaron; consultar snapshots finales. Los archivos actuales carecen de metadatos de fuente, por lo que el agrupamiento efectivo de dev/hold-out es por ID; no se ha demostrado independencia de escenas.

## Aumento de datos y representaciones efectivamente implementados

Fuente: `src/cv_pipeline/training.py`, `jitter_box`, `train_sam` y `cache_clip_features`; configuración `configs/experiment_100_v1.yaml`.

| Operación | Parámetro exacto | Muestras afectadas | Momento |
|---|---|---|---|
| SAM: reflexión horizontal | Probabilidad 0,5; imagen y máscara juntas; recalcular caja | Solo train | En cada paso de entrenamiento |
| SAM: perturbación de caja | Cuatro coordenadas con ruido uniforme ±0,08 × [ancho, alto, ancho, alto], límites de imagen | Train; dev solo en evaluación `perturbed` | Durante entrenamiento / evaluación pareada |
| CLIP: brillo | Multiplicador uniforme [0,85; 1,15] | Solo train | Una vez al construir el caché; fijo después |
| CLIP: máscara predicha | SAM adaptado con caja GT perturbada ±0,08 | Cachés train y dev | Una vez al construir el caché |
| CLIP: contexto / máscara | Margen 0,1; fondo RGB [127,127,127] en máscara | Cachés train y dev | Representaciones controladas, no nuevas instancias independientes |
| CLIP: mezcla GT / predicción | Probabilidad GT 0,5 | Train del adaptador | Selección del tipo de feature por paso; encoder congelado |

La reflexión conserva la coherencia espacial; el brillo introduce variación fotométrica moderada; el jitter aproxima incertidumbre del prompt. Son decisiones de diseño, no hiperparámetros demostrados óptimos por una ablación. Ni el brillo cacheado ni los frames de la misma trayectoria cuentan como nuevas observaciones independientes. Evaluar SAM con la misma familia de jitter usada en train limita el alcance de su mejora; falta medir el efecto aislado con cajas de DINO.

## Análisis descriptivo final, sin nuevos entrenamientos

`python scripts/analyze_recorded_evidence.py` produce ponderados, soporte, tablas y procedencia desde los snapshots. No llama al evaluador ni a modelos. `scripts/evidence_statistics.py` queda fuera del código congelado. Los intervalos AP quedan no disponibles con la evidencia ligera; no se reemplazan por un bootstrap de medias de AP por video. No ejecutar `run_moredata_v1.py` como parte de esta entrega.
