# Resultados observados y alcance

Estas cifras provienen de ejecuciones reales en H200, importadas sin modificar sus archivos de origen. Los snapshots públicos están en `results/observed/`; `sources.json` identifica las fuentes mediante SHA256. La copia local contiene datos/pesos truncados, por lo que no se ha repetido inferencia ni se han validado aquí los pesos importados. Las métricas ligeras y los pares SAM sí son legibles y consistentes.

## SAM: efecto nulo observable con cajas oracle; ganancia bajo jitter sintético

13.394 muestras train, tres épocas, 1.323 muestras dev de 242 videos. Decoder parcial: 4.190.437 parámetros entrenables de 80.850.178. Cero gradientes en parámetros congelados. Checkpoint seleccionado: época 3, por IoU dev con cajas oracle derivadas de ground truth.

| Política de cajas | IoU original | IoU adaptado | Diferencia (pp) | Dice original | Dice adaptado |
|---|---:|---:|---:|---:|---:|
| Oracle | 0,8830168 | 0,8831043 | +0,0088 | 0,9317049 | 0,9335927 |
| Jitter ±8 % | 0,7776308 | 0,8751364 | +9,7506 | 0,8398196 | 0,9276896 |

**Oracle significa cajas derivadas de ground truth, no propuestas reales de DINO.** Su cambio medio es +0,0000876 IoU, mediana −0,00320 e intervalo que cruza cero. No demuestra mejora con cajas oracle. El jitter ±8 % pertenece a la misma familia usada al entrenar: mide robustez dentro de esa distribución sintética. No es una evaluación externa de perturbaciones ni evidencia de mejora con cajas reales del detector.

![Distribución de cambios](assets/sam_paired.png)

Los pares tienen los mismos IDs de video/instancia/frame/política. Con jitter, 715 muestras mejoran y 608 empeoran; la mediana del cambio es +0,00385 IoU, mucho menor que el promedio +0,09751. Hay corrección de una cola de fallos grandes, no una mejora homogénea. Con cajas oracle, 588 mejoran y 735 empeoran, pese al promedio ligeramente positivo.

Un bootstrap exploratorio por video (2.000 réplicas, seed 42, estadístico medio ponderado por muestras seleccionadas) da un intervalo percentil del cambio IoU de **[+0,0740; +0,1214]** para jitter y **[−0,0078; +0,0087]** para oracle. No es una prueba independiente de significancia: condiciona al checkpoint seleccionado en el mismo dev, a una sola semilla y a una política de perturbación. No captura correlación entre videos de una misma escena ni variabilidad del entrenamiento.

![Historial de entrenamiento](assets/sam_training.png)

La comparación oracle/jitter es controlada con cajas derivadas de máscaras reales. No es AP de video, no evalúa recuperación de objetos no detectados y no demuestra que la memoria temporal mejore.

## Piloto diverso de clasificación

Videos dev `[221, 746, 382, 606, 205]`, seleccionados por cobertura de categorías. No es una muestra aleatoria de dev. 122 frames, 27 categorías anotadas, 45 trayectorias GT. 27 matches temporales con umbral 0,5; 83 predicciones sin correspondencia.

| Variante | AP video | F1 condicionado |
|---|---:|---:|
| DINO | 0,29434 | 0,66667 |
| CLIP contexto | 0,20046 | 0,49825 |
| CLIP enmascarado | 0,19883 | 0,54386 |

Los nombres base/reservadas designan grupos del protocolo de adaptación; no significan categorías desconocidas durante el preentrenamiento. Solo cinco categorías reservadas aparecen en este piloto. El mejor valor de CLIP en ese grupo pequeño no prueba generalización a las diez reservadas.

F1 se calcula en trayectorias emparejadas sin usar categoría para el matching. Las clases predichas incorrectamente sí afectan esos matches; los objetos perdidos y las predicciones sin match no se incorporan como muestras adicionales al F1. El AP oficial excluye categorías sin GT evaluable: `null` no es cero. Por ello se publican las métricas junto con soporte y cobertura, sin llamar a todo lo no emparejado un falso positivo confirmado.

Segmentación emparejada: 729 / 1.076 instancias-frame cubiertas (67,75 %), 1.871 predichas, IoU medio 0,82766, Dice 0,88936. El matching diagnóstico usa IoU ≥0,1; no debe confundirse con los umbrales oficiales de AP.

Detección: AP 0,28096, AP50 0,36824, AR100 0,33291, solo en 62 eventos de detección. AP de cajas no sustituye AP por video al comparar frecuencia N.

## Costo

H200 compartida, dos grupos DINO (253/64 tokens), 201,90 s de pared, 1,30769 s/frame de cómputo medio, p95 4,46979 s y 0,76471 FPS. Pico PyTorch del proceso: 4,37 GiB asignado, 5,90 GiB reservado. No equivale a memoria total de la GPU.

Las sincronizaciones del perfil introducen sobrecosto. Pared incluye inicialización/renderizado; `compute_seconds` excluye carga inicial de modelos y overlay/codificación. No sumar tiempos de métodos como si fueran una partición completa de pared. No extrapolar dos clips cortos o cinco escenas seleccionadas a todo dev o a ejecución en un robot.

## Evaluación completa y congelada

La referencia de selección fue `dev_compare_sam_clip` (418 videos); `frozen.json` fijó código, configuración y hashes de modelos antes de `final_holdout` (419 videos). Las cuatro variantes comparten máscaras, IDs, ranking y emparejamientos. Todas usan SAM adaptado.

| Variante | AP dev (%) | AP hold-out (%) | F1 matches hold-out (%) |
|---|---:|---:|---:|
| DINO | 14,50 | 15,04 | 41,52 |
| CLIP contexto | 14,03 | 12,74 | 46,75 |
| CLIP enmascarado | 15,68 | 14,54 | 45,74 |
| CLIP adaptado | 17,81 | 15,85 | 54,50 |

El adaptador obtiene +1,31 pp de AP global frente a CLIP enmascarado, +1,45 pp base y solo +0,05 pp en reservadas. El efecto depende del grupo y de la métrica; no es una mejora uniforme de cien categorías ni una prueba de significancia. Hay 97 categorías con GT evaluable en dev y 96 en hold-out; las diez reservadas son evaluables en ambos. Las cien permanecen en inferencia. El AP agregado de grupos es macro sobre categorías evaluables, con soportes distintos, y no debe compararse como si base y reservadas fueran poblaciones equivalentes.

En dev hubo 695 matches de 870 GT (79,9 %) y 4.093 predicciones sin match. En hold-out, 744 de 982 (75,8 %), 238 GT sin match y 3.983 predicciones sin correspondencia, de 4.727 predichas. Estas cantidades son iguales entre clasificadores porque cambia la etiqueta, no la geometría. El F1 emparejado no penaliza directamente los 238 objetos perdidos ni las 3.983 predicciones adicionales.

Máscaras hold-out: 16.872 / 19.744 instancias-frame emparejadas (85,45 %), IoU condicionado 0,83128, Dice 0,89386; 49.684 predicciones-frame sin match. El umbral diagnóstico 0,1 es distinto del matching temporal 0,5 para clasificación y de los umbrales oficiales AP.

La figura histórica con subgrupos se conserva como evidencia, acompañada por la [tabla de soporte de reservadas](RESERVED_SUPPORT.md).
![Soporte y heterogeneidad](assets/final_category_deltas.png)

La tabla [por clase](../results/observed/final_category_metrics.csv) incluye todos los IDs, videos e instancias. Las clases sin GT evaluable conservan AP vacío. No se convierten en ceros. Los gráficos de cambios por clase son análisis descriptivos posteriores; no autorizan seleccionar otra configuración usando hold-out.

## Adaptador CLIP: selección y transferencia al pipeline

Ocho épocas con features cacheadas de 13.394 muestras train y 1.323 dev, encoders fijos. Mejor época 7: macro-F1 dev de máscaras predichas 0,51841 frente a 0,43981 inicial. La época 8 bajó a 0,51440 y no reemplazó la mejor. Estas máscaras provienen de SAM con cajas GT perturbadas; no son toda la distribución de propuestas DINO. El AP final confirma una mejora de clasificación sobre tracklets reales en este experimento, sin afirmar que el caché reproduzca todos los errores.

## Atribución y límites

1. El piloto con SAM adaptado mejora AP DINO de 29,43 a 30,41 % y CLIP enmascarado de 19,88 a 23,23 %. Cambian máscaras/tracklets; no es una ablación de solo etiquetas.
2. No existe baseline completo con SAM original en este bundle: no se atribuye la diferencia final global únicamente a SAM. Su evidencia controlada sólida es la robustez a jitter sintético.
3. El piloto diverso favorecía DINO; en dev completo y hold-out lidera CLIP adaptado. Esto demuestra sensibilidad del diagnóstico al subconjunto, no justifica ocultar el piloto.
4. Las reservadas pueden ser conocidas en preentrenamiento, aparecer en fondos y participar como nombres en regularización KL. No constituyen categorías nunca vistas por el sistema.
5. Una semilla; independencia de escenas no verificada. No se reportan significancia ni intervalos de AP sin volver a calcular la métrica con un remuestreo válido.
6. Hold-out ya fue observado: no reajustar prompts, umbrales, checkpoints o asociación a partir de estos resultados y volver a denominarlo intacto.
7. No se ha validado mapa semántico 3D, rechazo de desconocidos, reidentificación global ni tiempo real.

## Procedencia de la transferencia final

ZIP SHA256: `98a73137f6383243900353a861f40c423467ce85f2a0ac45967646439a9a8fc7`. Sus 103 archivos pasaron CRC, tamaños y hashes internos. El código exportado coincide con `5975712aca5e79c1f6c6cfa9ae7fdcb360a4554335f4e64637259cbcc8297463`, compartido por freeze, dev y hold-out. El ledger público es [final_sources.json](../results/observed/final_sources.json); los originales con rutas de sesión permanecen en respaldo privado.

## Sensibilidad al soporte y alcance de la conclusión

| Variante | Dev macro (%) | Dev ponderado (%) | Hold-out macro (%) | Hold-out ponderado (%) |
|---|---:|---:|---:|---:|
| dino | 14.50 | 26.86 | 15.04 | 25.61 |
| clip_context | 14.03 | 11.83 | 12.74 | 9.90 |
| clip_masked | 15.68 | 14.94 | 14.54 | 12.54 |
| clip_adapted | 17.81 | 26.83 | 15.85 | 21.88 |

El ponderado es la media del AP por categoría ponderada por instancias anotadas, **no AP pooled ni una nueva ejecución del evaluador**. Se excluyen AP indefinidos del numerador y denominador. La macro da el mismo peso a cada clase evaluable; el ponderado refleja más las clases frecuentes. DINO supera a CLIP adaptado en ponderado hold-out, mientras el adaptador lidera en macro. En dev ponderado quedan próximos. Por tanto, no hay un ganador universal.

En hold-out hay 96 clases evaluables: el adaptador gana en 43, pierde en 36 y empata en 17 frente a DINO. Hay 82 clases con ≤10 instancias de las 100 del catálogo y una mediana de cinco instancias. Las diferencias por clase son heterogéneas: la figura muestra ganancias y pérdidas, sin imponer una relación causal entre rareza y beneficio.

![Cambio de AP frente al soporte](assets/ap_delta_support_v1.png)

Cálculos exactos: [weighted_ap.json](../results/observed/weighted_ap.json); [tabla ordenada](../results/observed/category_comparison_v1.csv); [procedencia](../results/observed/analysis_provenance_v1.json). El análisis es descriptivo y posterior, sin nueva selección en hold-out.

## Incertidumbre de AP: no disponible

No se dispone de intervalos válidos del AP agregado en los snapshots ligeros. Promediar AP calculado por video cambia el estimando: AP depende del ranking conjunto. Un bootstrap correcto debe remuestrear videos, duplicar GT y predicciones con IDs nuevos y recalcular AP global en cada réplica, usando el mismo remuestreo entre variantes. Eso necesita evidencia completa y recomputar la métrica, fuera de las restricciones de esta revisión. [Estado explícito](../results/observed/ap_uncertainty_status.json).

El helper pareado está implementado y probado con fixtures, pero **no ejecutado sobre dev ni hold-out**. No se concluye significancia ni que el efecto sea indistinguible de ruido a partir de un intervalo inexistente. Los intervalos SAM publicados describen otro estimando (cambio medio de IoU), no el AP.

## Soporte de las reservadas

Las tablas completas de [AP y soporte por clase reservada](RESERVED_SUPPORT.md) muestran conjuntamente los denominadores: 88 instancias en dev y 58 en hold-out. El AP de diez categorías con soporte pequeño no prueba generalización a categorías desconocidas durante preentrenamiento.

## Cuello de botella y predicciones sin correspondencia

En hold-out se emparejan 744 de 982 GT contra 4.727 trayectorias predichas; quedan 3.983 predicciones sin match. El exceso puede incluir duplicados, asociación y objetos fuera del catálogo/anotaciones. No se atribuye todo al detector ni se identifica automáticamente como objeto inexistente.

En el diagnóstico guardado de dev, 7.765 de 9.698 instancias en eventos DINO tienen alguna caja con IoU ≥0,5 (80,07 %); al exigir clase DINO correcta son 4.664 (48,09 %). Es mejor caja por GT antes de matching uno-a-uno: no es recall oficial ni un techo matemático del pipeline. La asociación temporal también puede perder rendimiento.

El audit ligero ofrece medianas por grupo: score relativo CLIP 0,18599 sin match geométrico, 0,57355 con match/clase correcta y 0,20124 con match/clase incorrecta. No contiene registros individuales para una distribución por categoría o histograma de confianza; se declara **no disponible**, sin estimarla a partir de medianas. [Diagnóstico trazable](../results/observed/unmatched_diagnostics_v1.json).

## Ranking exploratorio posterior a hold-out

En dev, manteniendo etiquetas, máscaras e IDs, una puntuación conjunta DINO–CLIP elevó AP de 17,81 % a 26,78 %. Fue diseñada después de observar hold-out; no se aplica retrospectivamente a test ni se mezcla con la evaluación congelada. Mejora el orden de las predicciones; no elimina objetos falsos ni demuestra mejora visual de las máscaras. Detalles en [anexo exploratorio](dev_confidence_v1.md).
