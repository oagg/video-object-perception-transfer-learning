# De proyecto final a línea de tesis

## Pregunta central

¿Cómo se distribuyen los errores de detección, segmentación, clasificación y asociación en un pipeline de Transformers, y qué adaptaciones mejoran la percepción por video bajo prompts imperfectos y vocabulario reservado?

La contribución propuesta es un estudio reproducible de transferencia por etapas y sus interacciones. Integrar tres modelos conocidos no constituye por sí solo una contribución novedosa. La novedad y el alcance de tesis deberán concretarse con revisión bibliográfica y dirección académica.

## Hipótesis y evidencia necesaria

| Hipótesis | Resultado que la apoyaría | Estado |
|---|---|---|
| H1. Adaptar el decoder SAM mejora robustez a cajas imperfectas | Mejora pareada con jitter y cajas reales de detector; sin degradar cobertura/AP | Jitter apoya el promedio; piloto medido, falta baseline completo SAM original |
| H2. Un adaptador residual CLIP mejora etiquetas conservando clases reservadas | Mayor AP con mismos tracklets/ranking, análisis base/reservadas | Medido en dev/hold-out; una semilla, reservadas prácticamente conservadas |
| H3. Contexto y máscara tienen efectos distintos por tipo/tamaño de objeto | Resultados por categoría/tamaño con soporte e incertidumbre | Dev/hold-out completos; heterogeneidad por clase y soporte descriptiva |
| H4. Frecuencia de detección intercambia costo y continuidad | Curvas AP/costo, entradas tardías y fragmentación en las mismas escenas dev | Pendiente |

## Extensión experimental defendible

1. Registrar antes de hold-out hipótesis, catálogo, protocolo, métricas primarias y presupuesto de selección.
2. Auditar duplicados/escenas relacionadas. Los archivos actuales no contienen metadatos de fuente; ID disjunto no prueba independencia.
3. Documentar soporte efectivo por video/instancia/categoría y sensibilidad a cuotas/stride. Las clases reservadas pueden aparecer en fondos y en preentrenamiento; su nombre participa en los prototipos y KL, sin recortes etiquetados supervisados.
4. Añadir varias semillas de entrenamiento y análisis pareado por video. Diferenciar incertidumbre del muestreo, selección de checkpoint y variación entre entrenamientos.
5. Separar evaluación con GT, jitter y propuestas DINO. El caché actual no simula todos los errores del detector.
6. Medir desconocidos y calibración si se propone uso en entornos abiertos. Un argmax sobre 100 nombres no es reconocimiento universal.
7. Comparar contra baselines simples y relevantes, incluyendo DINO sin CLIP y CLIP original. No retirar un baseline porque sea mejor que la adaptación.
8. Congelar una decisión final y usar hold-out una vez. Un test externo adicional requeriría un protocolo propio.

## Hacia un mapa semántico

El pipeline actual exporta máscaras por frame, tracklets locales y evidencia de categoría. Para fusionarlos en un mapa faltan profundidad, intrínsecos, poses, sincronización temporal y asociación persistente entre vistas.

Una interfaz futura debería transportar: identificador de sesión/frame, timestamp, máscara, distribución de similitudes no calibrada, pose e incertidumbre, profundidad/intrínsecos y procedencia del modelo. La fusión debe distinguir una nueva observación de una nueva entidad; los IDs SAM no equivalen a IDs del mapa.

MASt3R-SLAM sería un componente geométrico futuro, no una capacidad presente. Antes de integrar: definir sistema de coordenadas, asociación 2D–3D, manejo de objetos dinámicos, incertidumbre de clase, caducidad y evaluación del mapa. No prometer funcionamiento en tiempo real a partir de una H200 compartida.

## Criterio de cierre de la entrega actual

Un notebook legible con resultados medidos, modelos/checkpoints identificables, limitaciones y pendientes explícitos; un protocolo reproducible; demo breve con aciertos y fallos; y evidencia de que cada afirmación corresponde a una ejecución real. Si una adaptación no mejora, esa conclusión negativa se conserva y se explica.

## Alcance viable sin nuevos entrenamientos

Título de trabajo: **Evaluación de la adaptación parcial y la generalización a categorías reservadas en un sistema de percepción por video**.

El material existente permite una tesis experimental comparativa: protocolo de 100 categorías, 90/10 de adaptación/reserva, auditoría de muestreo, SAM pareado con cajas controladas y cuatro clasificadores sobre la misma geometría en dev/hold-out completo. La contribución es la evidencia reproducible y el diagnóstico de dónde ayudan y dónde no ayudan las adaptaciones; no la invención del adaptador residual ni de los modelos base.

Para fortalecerla sin entrenamiento: revisar literatura con el tutor; justificar métricas y selección histórica; analizar AP/soporte/confusiones y errores por etapa; describir sesgos y dependencia entre escenas; redactar metodología, resultados y discusión; facilitar réplica con snapshots y hashes. No presentar hipótesis redactadas después como preregistradas antes del test. Varias semillas y un conjunto externo se reconocen como límites, sujetos al alcance acordado con la dirección académica.
