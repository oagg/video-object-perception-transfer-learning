# Uso ético y responsable de la inteligencia artificial

## 1. Transparencia sobre la asistencia de IA

Se utilizó Codex de OpenAI para:
- Realizar el código.
- Consultar documención original de los modelos usados.
- Sugerir documentación tomando en cuenta la documentación propuesta por el desasrrollador
- Organizar el contenido.
- Revisar y analizar los resultados conjuntamente con el desarrollador.
- Asistir en la preparación de este declaración.
- Asistir en la preparación del informe
- Preparar el video de demostración. 

La asistencia generativa debe distinguirse de los modelos que forman parte del sistema evaluado y de las ejecuciones que produjeron los resultados.

| Actividad | Asistencia de IA | Verificación documentada y revisión del autor |
| --- | --- | --- |
| Código y depuración | Implementarelcodgiodelapropuestahechaporeldesarrollador,preguntandocosasrelevantesenterminosdearquitectura.                          | El repositorio registra pruebas CPU, controles de integridad, comprobaciones de particiones, lint y ejecución del notebook en modo lectura. Estas verificaciones no sustituyen la evaluación con modelos reales. |
| Análisis de resultados | En esta revisión, Codex ayudó a identificar el alcance de las métricas y las limitaciones descritas en los archivos. | Contraste con métricas, tablas, manifiestos y registros de procedencia conservados en el proyecto. La revisión actual no repitió entrenamiento ni inferencia. |
| Redacción y figuras | Codex asistió en la redacción de esta sección. Las figuras experimentales existentes proceden de resultados y predicciones del proyecto. | Revisión técnica y editorial final a cargo del autor. Los ejemplos visuales deben conservar su procedencia y distinguirse de las figuras estadísticas. |
| Bibliografía | La asistencia actual incluyó localizar y consultar fuentes oficiales sobre licencias .   | La documentación registra referencias primarias consultadas; corresponde al autor comprobar que cada cita respalde la afirmación asociada. |



## 3. Integridad de la evidencia experimental

Se presentan los resultados medidos, incluidos errores, mejoras limitadas y comparaciones desfavorables. La evaluación final comprende **418 videos de desarrollo y 419 videos de hold-out**, obtenidos mediante una partición de la validación pública de LV-VIS. Este hold-out local no equivale al test oficial del dataset.

La selección de configuraciones y checkpoints se realizó en desarrollo antes de congelar la configuración para evaluar hold-out. Los análisis diseñados después de observar sus resultados se consideran exploratorios. El hold-out ya observado no puede presentarse posteriormente como una nueva evaluación independiente.

Se diferencian las métricas globales de video, como AP, de las métricas condicionadas a objetos emparejados. El F1 sobre trayectorias emparejadas no resume por sí solo las omisiones, las duplicaciones ni las predicciones adicionales. Asimismo, la mejora de SAM con cajas perturbadas sintéticamente no demuestra automáticamente una mejora equivalente con cajas reales de Grounding DINO o en el desempeño integral del sistema.

El catálogo contiene **100 categorías: 90 para adaptación y 10 reservadas**. Las etiquetas reservadas se excluyeron de las muestras utilizadas para actualizar pesos. Sin embargo, los modelos preentrenados podrían haberlas conocido anteriormente; se describen como categorías reservadas para la adaptación, sin afirmar que sean conceptos completamente desconocidos.

Se conservan configuraciones, manifiestos, resultados y huellas SHA256. Los hashes registrados de archivos externos no equivalen a haber vuelto a cargar o verificar localmente todos los checkpoints originales. Se reconoce, además, el uso de una sola semilla y la ausencia de intervalos globales de AP.

## 4. Datos, privacidad y licencias

Se utiliza **LV-VIS**, desarrollado por Haochen Wang y colaboradores. Su repositorio declara los datos bajo **CC BY-NC-SA 4.0** y para investigación no comercial. La disponibilidad pública no autoriza cualquier reutilización o redistribución. [Fuente oficial de LV-VIS](https://github.com/haochenheheda/LVVIS).

Las condiciones se distinguen por componente:

| Recurso | Licencia o condición identificada |
| --- | --- |
| Datos y medios derivados de LV-VIS | CC BY-NC-SA 4.0 y finalidad de investigación no comercial. |
| Código original del proyecto | MIT, según el archivo de licencia del repositorio. |
| Grounding DINO Tiny | Apache 2.0, según su ficha oficial. |
| SAM 2 | Código y checkpoints principales bajo Apache 2.0; componentes de terceros conservan sus avisos específicos. |
| CLIP | Código y pesos bajo MIT, según el repositorio oficial. |
| Evaluador incorporado | Conserva avisos de procedencia COCO/YTVOS y su licencia BSD; el alcance de las modificaciones de LV-VIS requiere revisión antes de una redistribución adicional. |

Fuentes de los modelos: [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2](https://github.com/facebookresearch/sam2) y [CLIP](https://github.com/openai/CLIP).

El paquete de entrega excluye el dataset completo y los checkpoints. Los ejemplos derivados deben identificar LV-VIS, sus autores, las transformaciones realizadas y las condiciones aplicables. La demostración del video 606 corresponde a desarrollo y conserva errores reales; no debe presentarse como evidencia representativa del hold-out.

Antes de divulgar nuevos ejemplos, se revisará su necesidad y la presencia de rostros, matrículas u otros elementos identificables. Se propone seleccionar fragmentos mínimos y aplicar anonimización cuando corresponda. **No se afirma que exista una anonimización sistemática ya implementada y verificada.**

## 5. Sesgos y límites de generalización

La evaluación representa un subconjunto de LV-VIS y un vocabulario fijo de cien categorías. El desbalance de clases condiciona las conclusiones: el hold-out contiene solamente **58 instancias de categorías reservadas**, por lo que sus resultados deben interpretarse con cautela.

Se informan resultados de categorías base y reservadas, junto con sus denominadores. También se distinguen AP macro y AP ponderado por soporte, porque pueden favorecer variantes diferentes. Los resultados indefinidos por falta de ejemplos evaluables no se convierten artificialmente en cero.

El análisis reconoce dificultades con objetos pequeños, ocluidos, visualmente similares y trayectorias fragmentadas o duplicadas. Un catálogo fijo puede asignar etiquetas incorrectas a objetos que no pertenecen a él.

La separación por identificadores de video no demuestra independencia de escenas o grabaciones. Tampoco permite extrapolar el desempeño a robots, cámaras o entornos reales sin validación adicional.

## 6. Riesgos del sistema y medidas de mitigación

| Riesgo | Consecuencia posible | Medidas implementadas y documentadas | Medidas propuestas |
| --- | --- | --- | --- |
| Etiquetas incorrectas | Información semántica errónea | Comparación de clasificadores y conservación de errores en ejemplos. | Calibrar confianza, representar incertidumbre y permitir revisión humana. |
| Objetos omitidos | Representación incompleta de la escena | Evaluación de AP, cobertura y objetos sin correspondencia. | Mejorar recuperación de objetos pequeños u ocluidos. |
| Trayectorias duplicadas | Conteos o mapas inconsistentes | Asociación por IoU y asignación húngara; diagnóstico de duplicaciones. | Incorporar apariencia y mejorar el manejo de reapariciones. |
| Exposición de personas | Afectación de privacidad | El sistema no incorpora reconocimiento de identidad; el paquete excluye el dataset completo. | Revisar y anonimizar ejemplos, y definir plazos de retención. |
| Uso fuera del dominio evaluado | Decisiones poco fiables | Alcance experimental y limitaciones expresamente documentados. | Validar en el nuevo entorno antes de desplegar. |

La existencia de una medida no garantiza que el riesgo esté resuelto. Persisten errores de clasificación, omisiones y duplicaciones. Los scores del sistema tampoco se interpretan como probabilidades calibradas.

## 7. Responsabilidad y futura aplicación al mapa semántico

El prototipo no cuenta con evidencia suficiente para justificar decisiones autónomas de seguridad. Sus resultados permiten estudiar componentes de percepción, pero no acreditan fiabilidad para navegación, vigilancia o interacción física con personas.

Una extensión hacia mapas semánticos requerirá incorporar y validar información espacial, profundidad o poses, consistencia temporal y mecanismos para evitar la acumulación de objetos duplicados o etiquetas incorrectas. También deberá representar incertidumbre, controlar acceso y retención de datos, y permitir supervisión humana y corrección de errores.

Estas condiciones corresponden a trabajo futuro y no se presentan como capacidades actuales.

## 8. Declaración final del autor

> Como autor, reconozco el uso de modelos preentrenados de inteligencia artificial en el sistema y la asistencia de Codex en la preparación de esta declaración. La evidencia experimental procede de las ejecuciones y archivos conservados del proyecto; su documentación registra comprobaciones de integridad, particiones, procedencia y funcionamiento del código, sin que esta revisión haya repetido los experimentos. Reconozco las limitaciones del soporte por categoría, la única semilla utilizada, la independencia de escenas no demostrada y el hold-out ya observado. Asumo la responsabilidad de revisar la entrega, comprobar sus afirmaciones y referencias, respetar las condiciones de los recursos utilizados y comunicar los resultados sin exagerar su alcance.
