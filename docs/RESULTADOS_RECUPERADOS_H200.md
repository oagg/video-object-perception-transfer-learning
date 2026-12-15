# Resultados recuperados de la H200 — 13 de diciembre de 2026

La copia local de `Proyecto_Final_CV` contiene ahora los resultados completos del servidor. No es necesario descargar de nuevo toda la carpeta.

Se verificaron los checksums de ambos paquetes y de cada archivo antes de incorporarlo. Se recuperaron 2.843 archivos del paquete principal y 10 complementarios. La revisión posterior abrió 1.046 JSON, decodificó íntegramente 853 MP4 y leyó 853 archivos NPZ sin errores; los ocho JSON complementarios también se pudieron leer.

## Dónde están

| Contenido | Carpeta dentro del proyecto |
| --- | --- |
| Dev completo: 418 videos, trayectorias y métricas | `runs/exp100_v1/dev_compare_sam_clip/` |
| Hold-out final: 419 videos, trayectorias y métricas | `runs/exp100_v1/final_holdout/` |
| SAM adaptado, entrenamiento y checkpoint | `runs/exp100_v1/sam_adapt/` |
| CLIP adaptado, entrenamiento y checkpoint | `runs/exp100_v1/clip_adapt/` |
| Características de recortes y pilotos | `runs/exp100_v1/` |
| Resúmenes, tablas y análisis existentes | `results/` |
| Anotaciones preparadas y manifiesto del experimento | `data/prepared_100_v1/` |
| Auditorías y preparación previa | `data/prepared/` y `data/prepared_pilot100/` |
| Checkpoint SAM preentrenado | `checkpoints/` |
| Paquetes originales descargados | `dist/h200_resultados_completos_2026-12-13.zip` y `dist/h200_auditorias_preparacion_2026-12-13.zip` |

Los videos de cada ejecución se llaman `video_<ID>.mp4`. Los MP4 de Downloads con IDs 17, 25, 27 y 30 son idénticos a sus correspondientes archivos de `final_holdout`; esto confirma su procedencia sin ejecutar modelos.

## Preservación y verificación

Las 21 versiones locales distintas sustituidas por el paquete principal se conservaron en `local_backups/h200_results_import_2026-12-13/before_merge/`. Las tres versiones sustituidas por el complemento están en `local_backups/h200_preparation_import_2026-12-13/before_merge/`.

El notebook principal, los dos generadores de video y `docs/ETHICS.md` conservan sus hashes previos. Las configuraciones locales no se sobrescribieron. Los informes detallados son:

- `local_backups/h200_results_import_2026-12-13/IMPORT_REPORT.json`
- `local_backups/h200_results_import_2026-12-13/READABILITY_REPORT.json`
- `local_backups/h200_results_import_2026-12-13/PROTECTED_LOCAL_FILES.json`
- `local_backups/h200_preparation_import_2026-12-13/IMPORT_REPORT.json`

Las métricas originales de dev y hold-out coinciden con `results/observed/final_summary.json`; las anotaciones preparadas coinciden con los hashes registrados en el alcance de evaluación. Se comprobaron los hashes conocidos de SAM preentrenado y adaptado.

No se ejecutaron modelos, entrenamiento, inferencia ni evaluación nueva. No se modificaron ni borraron originales del servidor. No se descargaron de nuevo el entorno ni los frames originales de LV-VIS. Los archivos grandes y respaldos siguen excluidos del seguimiento de Git por la configuración existente; esto no los elimina del disco.

## Checksums de los paquetes

- Principal: `5fccf4fa4354d5d19743a9b0f19bc7595926e276d90a15b6e97a721bfa2ecc96`
- Complementario: `ef9050cb8bdd3706ba2b55dac4db3b3b2d925f7766732b07b8202119317e8b2f`
