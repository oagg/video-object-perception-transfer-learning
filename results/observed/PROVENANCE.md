# Procedencia de los registros publicados

Los tamaños se expresan en bytes y los hashes usan SHA-256. Los originales se identifican mediante `final_sources.json`; no se modificaron los archivos de `runs/` ni `data/`.

| Archivo | Tamaño original | SHA-256 original | Tamaño publicado | SHA-256 publicado | Transformación |
|---|---:|---|---:|---|---|
| `frozen.json` | 12218 | `bbc2693012821fd8ea2fed3187112a209681445968825eb653ad23be79d753fd` | 11038 | `ac65908a1a5ade92521211f1a752951a589b4f410ff2616241ce024740726fda` | Prefijo de ruta del equipo de ejecución sustituido por `<PROJECT_ROOT>`; el contenido restante es idéntico. |
| `data_manifest.json` | 47217 | `79e7bb9fde677d41de4e47426ecff6504b761fadd0cfc8a5abe7984107e3bc38` | 47217 | `79e7bb9fde677d41de4e47426ecff6504b761fadd0cfc8a5abe7984107e3bc38` | Sin cambios; copia idéntica al original. |
| `evaluation_scope_dev.json` | 3996 | `a6c9b8179244d1868c7b95d8bec98c495aedb19d0878252119e420c92c49ebef` | 3976 | `5015a349b1fef6c7e9ecdecc953d1d3eb8cf7050762f0094b14b2de389498a1b` | Prefijo de ruta del equipo de ejecución sustituido por `<PROJECT_ROOT>`; el contenido restante es idéntico. |
| `evaluation_scope_holdout.json` | 4005 | `3b00446fcd82c67b7ce645fe3ebb1a9624f7ac7e674f2e543998edf55ad31947` | 3985 | `07cf12583711659de5f92234cceaf576119111f70b84410c1f81f255355b5ca5` | Prefijo de ruta del equipo de ejecución sustituido por `<PROJECT_ROOT>`; el contenido restante es idéntico. |

Se validó el JSON de las cuatro copias. Invertir la sustitución recupera exactamente los bytes y SHA-256 originales; el diccionario de hashes de `frozen.json` conserva sus claves sin colisiones tras normalizarlas y todos sus valores.

El `frozen.json` publicado es un registro de auditoría y no debe usarse como entrada de `--frozen` sin restaurar las rutas. La normalización también cambia el hash de la configuración serializada: cualquier uso ejecutable debe seguir las comprobaciones de integridad del pipeline.
