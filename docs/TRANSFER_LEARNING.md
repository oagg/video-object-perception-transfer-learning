# Transferencia de aprendizaje y fine-tuning

La transferencia parte de pesos preentrenados. La adaptación se realiza exclusivamente con train; dev selecciona checkpoints e hiperparámetros; hold-out recibe un pipeline ya fijado. Los backbones conservan sus pesos preentrenados; el MLP residual nuevo se entrena desde una inicialización que reproduce la identidad.

| Módulo | Origen | Parámetros fijos durante adaptación | Parámetros entrenables | Supervisión | Checkpoint |
|---|---|---|---|---|---|
| Detección | Grounding DINO Tiny, Hugging Face | Modelo completo | Ninguno | No se adapta el detector; umbrales y N se seleccionan en dev | Revisión inmutable del modelo |
| Segmentación | SAM 2.1 Hiera Base+ | Encoder visual, encoder de prompts, memoria temporal y proyecciones `conv_s0/conv_s1` del decoder | Resto de `sam_mask_decoder`, incluida cabeza de calidad | Caja anotada perturbada → máscara real | `sam_adapt/best.pt` |
| Clasificación | OpenAI CLIP ViT-B/16 | Encoder ViT, encoder textual y proyecciones de CLIP | MLP residual sobre embeddings visuales | Categoría real de la instancia; regularización hacia CLIP original | `clip_adapt/best.pt` |

**CLIP usa adaptación mediante un adaptador, no fine-tuning completo del ViT.** SAM sí usa fine-tuning parcial del decodificador. El código exporta `trainable_parameters.json` con nombres, dimensiones y cantidades, y `first_backward_gradients.json` con evidencia de gradientes del primer backward. Un parámetro habilitado para entrenamiento puede no participar en esa ruta concreta; el inventario de gradientes permite detectarlo.

```mermaid
flowchart LR
  subgraph DET[Detección — transferencia sin ajuste de pesos]
    D[Grounding DINO preentrenado] --> B[Cajas y evidencia de categorías]
  end
  subgraph SEG[Segmentación — fine-tuning parcial]
    I[Encoder visual SAM fijo] --> F[Features sin gradiente]
    P[Encoder de prompts fijo] --> M[Decoder de máscaras entrenable]
    F --> M
    M --> S[Máscara y calidad]
    G[Máscara real de train] --> L[BCE + Dice + pérdida de calidad]
    S --> L
    L -. gradientes .-> M
  end
  subgraph CLS[Clasificación — adaptación de embeddings]
    V[CLIP ViT fijo] --> E[Embedding visual]
    E --> A[Adaptador residual entrenable]
    T[Encoder textual CLIP fijo] --> C[Similitud imagen-texto]
    A --> C
    C --> CE[Entropía cruzada + regularización KL]
    CE -. gradientes .-> A
  end
  B --> P
  S --> V
```

## SAM: objetivo y alcance

Para una imagen y una máscara real, la caja se deriva de la máscara. En train se perturba la caja y se puede invertir horizontalmente imagen y máscara juntas. El encoder visual calcula features bajo `no_grad`; la llamada entrenable al decodificador se realiza fuera del predictor decorado con `no_grad`.

`L = BCE(logits, mask) + (1 - soft_Dice) + 0.1 * MSE(predicted_quality, detached_IoU)`.

La pérdida se calcula a resolución del decoder; la IoU de validación se calcula tras redimensionar a resolución original. Se selecciona el checkpoint por IoU en dev con cajas reales. Esta es una evaluación controlada, no la calidad final del pipeline. La memoria temporal no se entrena; su rendimiento se verifica con AP por video después de integrar.

## CLIP: adaptación que conserva categorías por texto

`z = normalize(CLIP_image(crop))` y `z_adapt = normalize(z + W2(GELU(W1(z))))`.

La última capa del adaptador se inicializa en cero: el estado inicial reproduce el embedding original. Los prototipos textuales se calculan promediando embeddings normalizados de plantillas fijas. No se entrena una cabeza cerrada de C clases.

`L = cross_entropy(100 * z_adapt @ text_base.T, class_id) + λ * KL(softmax(100 * z @ text_all.T) || softmax(100 * z_adapt @ text_all.T))`.

La regularización intenta preservar la distribución original; **no garantiza generalización**. Las categorías reservadas no aportan recortes supervisados ni a SAM ni al adaptador. Sus nombres pueden formar parte del catálogo de texto. La selección de checkpoints se hace con categorías base en dev; el reporte del pipeline puede separar base y reservadas.

Para acelerar entrenamiento, se cachean embeddings de recortes GT y recortes predichos con cajas perturbadas, tanto enmascarados como con contexto. La mezcla GT/pred se muestrea por batch; el muestreo de clases compensa desbalance. Los recortes predichos vacíos se excluyen de la métrica de clasificación sobre predicciones y su cobertura se registra.

## Congelar para hold-out

Tras seleccionar en dev: fijar checkpoints, catálogo, plantillas, umbrales, N, política de asociación y tamaño de recorte. `freeze` registra hashes de datos preparados, pesos y código y fija revisiones de Hugging Face. `run --split holdout --frozen ...` verifica esos hashes antes de comenzar.

La memoria de seguimiento puede evolucionar causalmente durante inferencia. Eso no modifica los pesos. La clasificación de una trayectoria para exportación consolida sus observaciones; la etiqueta del video mostrado solo usa observaciones acumuladas hasta ese instante.


## Salvaguardas del adaptador

El entrenamiento registra CLIP original sobre exactamente los mismos recortes de dev. La identidad es candidata de época 0: si ninguna época mejora el F1 de máscaras predichas de dev, se conserva como `best.pt` y `complete.json` declara que la adaptación no superó el baseline. Los hashes de caché y muestras impiden mezclar embeddings de otra política/configuración. Una mejora en recortes debe confirmarse en AP por video con máscaras e IDs compartidos.
