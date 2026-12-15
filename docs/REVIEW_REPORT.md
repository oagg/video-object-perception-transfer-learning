# Revisión de la entrega · 10 de diciembre de 2026

## Resultado de la revisión

Se consolidó una entrada principal en `notebooks/Proyecto_Final_CV.ipynb`, con narrativa científica, resultados reales, rutas portables y ejecución por etapas. El notebook distingue el entorno del kernel del entorno que ejecuta modelos. Su modo de lectura funciona sin dataset, checkpoints ni CUDA; usa evidencia ligera y figuras versionadas.

La copia recibida contiene varios archivos grandes truncados. El verificador local rechaza `train.json`, `dev.json`, `holdout.json`, las anotaciones originales y ambos checkpoints SAM. Los hashes de las muestras preparadas y el catálogo sí se pueden comprobar. El fallo local es un diagnóstico esperado de la transferencia; no prueba que los originales de H200 estén dañados. Se conservan los manifiestos y resultados importados.

## Correcciones y controles

- Una configuración canónica con 100 categorías, rutas relativas, revisiones HF fijas y candidatos explícitos baseline/SAM/SAM+CLIP. La selección final se crea aparte y no se sobrescribe silenciosamente.
- Preparación nativa con cuotas por categoría, alternando videos e instancias sin reemplazo. Los scripts usan el mismo código y conservan manifiestos existentes. Las preparaciones nuevas registran hashes de JSON preparados; las antiguas se verifican con la evidencia que contienen, sin reescribirlas.
- Exclusión de etiquetas reservadas en muestras train/dev de adaptación, referencias a anotaciones y comprobación estructural de splits. Se declara que los IDs disjuntos no demuestran independencia de escenas.
- Validación de integridad de pesos y procedencia del caché CLIP. El caché registra pesos, muestras, catálogo, política de recorte/jitter, arrays y filas.
- Identidad CLIP conservada como candidato de época 0; una adaptación que no mejora su F1 dev no reemplaza ese checkpoint.
- Selección nativa de IDs dev y perfil de tiempos/memoria/prompts. Progreso por video/frame y por lotes de muestras SAM para nuevas ejecuciones.
- Comparación de clasificadores con geometría, IDs y ranking idénticos. La evaluación rechaza variantes que alteran esos elementos. Referencias trasladadas requieren el mismo hash de anotaciones.
- Freeze exige dev completo, procedencia de código, catálogo y pesos; hold-out rechaza subconjuntos y permanece desactivado en el notebook.
- README con demo medida, figuras, resultados, soporte de las 100 categorías, reproducción, atribuciones y plan de tesis. Las comparaciones futuras no reciben valores inventados.

## Evidencia analizada

SAM mantiene casi igual el IoU oracle promedio y mejora +9,75 pp con jitter sintético; la mejora es heterogénea. La incertidumbre exploratoria se calcula por video, no suponiendo independencia de frames. DINO supera a CLIP original en AP global del piloto diverso; se muestran también aciertos de CLIP, errores y soporte limitado. El cierre experimental posterior importa CLIP adaptado y el pipeline con SAM adaptado; ver la sección final de este documento.

Las cifras completas y sus límites están en [RESULTS.md](RESULTS.md). Las fuentes de snapshots tienen hashes en `results/observed/sources.json`; no equivalen a reproducir inferencia. El código nuevo no hereda una validación GPU por el hecho de que las ejecuciones históricas hayan terminado.

## Validación local

- **31 pruebas CPU aprobadas**, incluyendo integración sintética de detección periódica/asociación, AP oficial, controles de fuga, caché, identidad CLIP, freeze, selección dev y paquete de actualización.
- **Notebook completo aprobado:** 29 celdas, 13 de código, cero trabajos GPU activos; salidas de lectura guardadas para GitHub.
- Lint y formato Ruff aprobados; compilación de módulos y scripts aprobada.
- Las figuras se reconstruyen desde snapshots; se inspeccionaron diagramas y gráficos principales. La demo procede de un MP4 completo de dev.
- GitHub Actions quedó configurado para pruebas CPU y notebook de lectura; no se afirma que ya se haya ejecutado remotamente.

Entorno de comprobación: Python 3.11, PyTorch 2.6.0 con ejecución CPU; pruebas con datos y backends sintéticos. No se descargaron pesos de modelos ni se ejecutaron entrenamiento o hold-out durante esta revisión.

## Cierre experimental importado el 11 de diciembre

El ZIP final contiene 103 archivos cuyo CRC, tamaño y SHA256 se comprobaron. Se verificaron la membresía completa dev/hold-out, ausencia de etiquetas reservadas en muestras de adaptación, hash del código exportado igual al freeze y metadatos de modelos consistentes entre dev/hold-out. Los cuatro clasificadores comparten pares geométricos.

CLIP fue entrenado durante ocho épocas; época 7 seleccionada. Dev completo y hold-out están terminados. El notebook y README ahora muestran el resultado final, preservan los pilotos y distinguen la evidencia SAM controlada del efecto end-to-end no aislado a escala completa.

Las cifras de las comprobaciones anteriores corresponden a la primera revisión. La validación de esta actualización se registra en `results/observed/review_validation.json`. No se ha ejecutado entrenamiento ni inferencia local en esta revisión. Los hashes de checkpoints y archivos externos ausentes son evidencia registrada, no una recarga local de pesos.

Pendientes científicos: independencia de escenas/duplicados, varias semillas, baseline completo SAM original, validación externa y mapa semántico. No son resultados medidos ni se añaden como promesas de la entrega actual.
