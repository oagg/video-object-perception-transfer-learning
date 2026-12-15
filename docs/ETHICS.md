# Uso ético de datos y modelos

## Condiciones y atribución

LV-VIS declara sus datos bajo CC BY-NC-SA 4.0 y para investigación no comercial: [repositorio oficial](https://github.com/haochenheheda/LVVIS). Su código upstream y su dataset tienen alcances de licencia diferentes. YouTube-VOS declara CC BY 4.0 para anotaciones y exige uso de investigación no comercial en sus [términos oficiales](https://youtube-vos.org/dataset/term/). La compatibilidad de formato YTVOS no convierte estas licencias en intercambiables ni concede derechos sobre todo video subyacente. Referencias consultadas el 12 de diciembre de 2026.

Los términos de SAM, Grounding DINO, CLIP y el evaluador se conservan en THIRD_PARTY_NOTICES.md. La licencia MIT del código original no relicencia datos, pesos, evaluador ni medios derivados. No se redistribuye el dataset ni los checkpoints dentro del paquete limpio. Los clips y overlays derivados deben conservar atribución y condiciones LV-VIS; véase ASSET_ATTRIBUTION.md.

## Personas y uso previsto

Hay 304 trayectorias anotadas como `person` en hold-out, no necesariamente 304 individuos diferentes. Los videos pueden contener personas identificables. Este proyecto estudia percepción de objetos; no identifica personas, no obtiene consentimiento adicional por disponer del dataset y no valida uso para vigilancia, seguimiento individual o decisiones sensibles. Para publicación de ejemplos se debe minimizar la exposición de personas identificables y revisar necesidad, atribución y condiciones de uso.

## Sesgo del catálogo y errores

El catálogo cerrado de cien nombres puede forzar etiquetas incorrectas para objetos fuera del vocabulario. Los videos iniciales 6 y 7 contienen `jellyfish` y `washbasin`, excluidos del catálogo. Un resultado sin correspondencia en el catálogo filtrado no prueba que no exista un objeto. Duplicaciones, cambios de etiqueta y omisiones pueden contaminar un mapa semántico y producir decisiones robóticas inseguras. No se presenta una demo seleccionada como garantía de fiabilidad ni se interpretan scores relativos como probabilidades calibradas.

## Recursos y límites

El piloto diverso medido consumió 201,90 segundos de pared y un pico de 4,37 GiB asignados por PyTorch en una H200 compartida; no es el costo total de entrenar ni la memoria total de la GPU. No hay medición de energía o huella de carbono: se reportan no disponibles. No se reclaman tiempo real ni viabilidad en un robot a partir del piloto.

## Integridad de la comunicación

Hold-out ya observado: no retocar decisiones y presentarlo como intacto. El ranking posterior que mejora AP en dev es exploratorio y no se traslada al resultado de test. Se informan métricas adversas, soporte pequeño, resultados indefinidos, una sola semilla y falta de independencia de escenas verificada. Los intervalos globales de AP no disponibles no se fabrican.
