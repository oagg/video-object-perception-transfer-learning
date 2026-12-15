# Referencias y decisiones de implementación

Fuentes primarias de los modelos y del benchmark:

- Wang et al., **Towards Open-Vocabulary Video Instance Segmentation**, ICCV 2023: [paper](https://arxiv.org/abs/2304.01715), [dataset y protocolo LV-VIS](https://github.com/haochenheheda/LVVIS).
- **Grounding DINO**: [implementación de los autores](https://github.com/IDEA-Research/GroundingDINO), [backend Transformers 4.51.3](https://huggingface.co/docs/transformers/v4.51.3/en/model_doc/grounding-dino).
- **SAM 2**: [repositorio en el commit utilizado](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4), [entrenamiento en ese commit](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/training/README.md).
- Radford et al., **Learning Transferable Visual Models From Natural Language Supervision**: [paper CLIP](https://arxiv.org/abs/2103.00020), [implementación OpenAI](https://github.com/openai/CLIP).

## Decisiones propias del proyecto

El adaptador residual CLIP, las cuotas por categoría, la asociación geométrica y la política de agregación DINO son decisiones del proyecto. No se presentan como reproducción exacta de un paper de adaptación específico ni como protocolo oficial completo de LV-VIS.

Las revisiones HF observadas están fijadas en las configuraciones canónicas. La ruta SAM está fijada a un commit; la extensión CUDA opcional se desactiva. La arquitectura mezcla entrenamiento por imagen para SAM y seguimiento temporal de inferencia, con límites documentados.

El evaluador oficial se conserva en `src/cv_pipeline/vendor`, con procedencia y avisos. Se distingue el AP por video de los diagnósticos propios de matches, contornos y costo.

Para tesis, ampliar la revisión bibliográfica sobre adaptación de modelos vision-language, propuestas abiertas, calibración y segmentación/seguimiento. El documento de hipótesis es una propuesta de investigación, no una afirmación de novedad ya establecida.
