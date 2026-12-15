# Procedencia de recursos visuales

- `docs/assets/demo_dev606.gif`: extracto de la ejecución real sobre video 606 del split público de validación LV-VIS. Fuente: Haochen Wang y colaboradores, [LV-VIS](https://github.com/haochenheheda/LVVIS). Modificaciones: inferencia, overlay de máscaras/IDs/etiquetas, reducción de resolución y conversión a GIF. Conserva errores del modelo. No es una grabación del autor ni una escena generada por IA.
- `docs/assets/comparison_four_classifiers.png`: comparación real del piloto con SAM adaptado, video 606/frame 8, exportada por H200. Misma procedencia LV-VIS y condiciones CC BY-NC-SA 4.0; muestra etiquetas finales de trayectoria y fallos visibles.
- `docs/assets/fixed_tracklets.png` y `results/observed/comparison_606.json`: visualización/máscaras predichas derivadas del mismo clip, sin imagen original en la figura; geometría compartida para comparar etiquetas finales.
- Estos recursos derivados del dataset se identifican con [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), conforme a la licencia declarada por [LV-VIS](https://github.com/haochenheheda/LVVIS). Mantener esta atribución y sus condiciones al reutilizarlos. No se incorpora el dataset completo.
- El diagrama `pipeline.svg` y las figuras estadísticas se generan a partir del código y evidencia de este proyecto. Las figuras finales usan métricas medidas de CLIP adaptado y hold-out; se conserva el piloto histórico por separado.

El código original del autor está bajo MIT; esta concesión excluye recursos derivados del dataset y código de terceros; los avisos de dataset, modelos y evaluador permanecen separados. Ver `THIRD_PARTY_NOTICES.md`.

Las imágenes `results/exploratory/dev_track_birth_audit_v1/case_*.jpg` provienen de videos dev LV-VIS (IDs en `protocol.json`). Transformaciones: selección de un frame, overlay de máscaras predichas, reducción de resolución y rótulos de diagnóstico. Se mantienen atribución a Haochen Wang y colaboradores, referencia al [dataset LV-VIS](https://github.com/haochenheheda/LVVIS) y condiciones CC BY-NC-SA 4.0 para estos medios derivados. No son imágenes generadas ni una corrección de las predicciones.
