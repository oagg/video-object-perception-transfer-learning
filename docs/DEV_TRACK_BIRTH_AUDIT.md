# Auditoría de nacimiento de trayectorias en dev

Se analizaron veinte videos dev elegidos uniformemente con seed 42, incluyendo todas sus predicciones. Se usaron máscaras y matches guardados, más anotaciones completas de LV-VIS para separar objetos fuera del catálogo. No hubo modelos, entrenamiento ni ejecución del evaluador oficial. Los originales no se modificaron.

## Conteos medidos

| Indicador | Trayectorias |
|---|---:|
| Predicciones en la muestra | 216 |
| Sin match en la evaluación guardada | 179 |
| Sin match, con solapamiento temporal ≥0,5 con GT fuera del catálogo | 18 |
| Sin match, con solapamiento temporal ≥0,5 con GT del catálogo | 5 |
| Sin match, con ≥2 coincidencias locales pero IoU temporal <0,5 con el GT elegido | 8 |
| Sin match, con solapamiento temporal ≥0,5 con otra predicción | 11 |
| Sin match, con un único evento de detección | 67 |

Las banderas se solapan y no se suman como causas excluyentes. Los grupos con prioridad dejan 143 casos sin resolver. No se puede extrapolar su prevalencia al dev completo ni atribuir causalmente todo el AP bajo a estas cantidades.

La hipótesis de que los duplicados dominan no queda demostrada: el indicador de alto solapamiento detecta once candidatos. También puede omitir duplicaciones con poco solapamiento. Los dieciocho matches fuera del catálogo muestran por qué toda predicción sin correspondencia en el catálogo filtrado no equivale a objeto inexistente.

## Lo que muestran los ejemplos

### case_overlaps_outside_catalog_gt_temporally_67_5.jpg

Herramienta anotada chisel fuera del catálogo; predicción knife con IoU temporal 0,9347 frente a esa anotación. Objeto real, etiqueta forzada incorrecta.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_overlaps_outside_catalog_gt_temporally_67_10.jpg

Otro recorte de herramienta anotada chisel fuera del catálogo; predicción person con IoU temporal 0,7459. No se concluye que sea el mismo objeto que otro ID.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_unresolved_67_7.jpg

Región de herramienta etiquetada sock; un evento de detección y ocho frames con máscara. Ilustra persistencia a partir de evidencia única; la atribución exacta de la detección exige revisar el evento inicial.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_local_selected_overlap_without_temporal_match_174_2.jpg

Máscara de mano etiquetada person; IoU temporal 0,4698 con la anotación person. Posible representación parcial de persona; no es objeto inexistente.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_local_selected_overlap_without_temporal_match_174_3.jpg

Otra máscara parcial de person; IoU temporal 0,4891, debajo del umbral de matching 0,5. No prueba por sí sola cambio de identidad.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_overlaps_another_prediction_temporally_613_2.jpg

La máscara asociada a shoe incluye una región muy amplia del fotograma. Solapamiento temporal 0,5126 con otra predicción. La máscara puede contaminar el recorte; no se interpreta el solapamiento como duplicado verdadero confirmado.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

### case_local_selected_overlap_without_temporal_match_360_8.jpg

Región de herramienta etiquetada dustpan; solapamiento frame-local con GT sin coincidencia temporal suficiente. Requiere inspección temporal para distinguir desplazamiento de máscara y asociación.

Figura omitida en el repositorio público por derechos de los videos del dataset; se regenera con scripts/audit_dev_track_births.py a partir de LV-VIS obtenido de la fuente oficial.

## Por qué la salida visual puede ser mala aunque haya máscaras buenas

Las métricas de IoU publicadas condicionan a máscaras emparejadas; no describen las decenas de máscaras incorrectas o no emparejadas. Una propuesta equivocada puede producir una máscara amplia o parcial; luego CLIP debe escoger uno de cien nombres, incluso si ninguno es apropiado. El adaptador aprendió con positivos anotados, sin una decisión explícita de fondo/desconocido. La propagación puede mantener una propuesta con poca evidencia. Este mecanismo es compatible con los ejemplos; falta atribución completa por trayectoria.

El código permite crear un ID en el primer evento y espera más de tres eventos fallidos antes de retirarlo. En el caso 67/7, una observación produce ocho frames con máscara. La asociación geométrica puede perder identidades, pero esta auditoría no calcula ID switches ni prueba que sean la causa principal.

## Corrección que conviene estudiar

Priorizar aceptación/rechazo de propuestas y calidad de recortes, incluyendo una posibilidad de abstenerse cuando el objeto queda fuera del vocabulario. Evaluar por separado nacimiento de tracks y máscaras parciales antes de volver a entrenar CLIP. La confirmación por varios eventos debe comprobarse contra pérdida de objetos reales: el filtro simple anterior redujo AP, por lo que no se adopta automáticamente.

Más datos positivos pueden mejorar algunas etiquetas, pero no enseñan por sí solos a rechazar una propuesta falsa o un objeto fuera del catálogo. Cualquier nueva política se ensaya en dev y se conserva como exploratoria; el hold-out ya observado no se vuelve a utilizar como test intacto.

Fuentes, hashes y filas por trayectoria: `results/exploratory/dev_track_birth_audit_v1/`. `manual_review_v1.json` separa observaciones visuales de indicadores automáticos. Las imágenes muestran la máscara objetivo en rojo y el peer de mayor solapamiento en azul; el azul puede cubrir regiones rojas compartidas. Las imágenes son explicativas, no una muestra representativa de calidad.
