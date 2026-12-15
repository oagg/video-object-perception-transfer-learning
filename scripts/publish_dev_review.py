"""Package the completed dev audit as evidence, figure and read-only notebook."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "runs/dev_confidence_audit_v1"
    if not (source / "complete.json").exists():
        raise ValueError("The dev comparison has not completed")
    protocol = read(source / "protocol.json")
    if protocol["scope"]["split"] != "dev" or protocol["scope"]["partial_run"]:
        raise ValueError("Expected full dev comparison")
    dest = root / "results/exploratory/dev_confidence_v1"
    notebook_path = root / "notebooks/Diagnostico_Dev.ipynb"
    report_path = root / "docs/dev_confidence_v1.md"
    archive = root / "dist/dev_review_2026-12-11.zip"
    if any(p.exists() for p in [dest, notebook_path, report_path, archive]):
        raise FileExistsError("Review outputs already exist; nothing is overwritten")
    dest.mkdir(parents=True)
    for name in ["protocol.json", "summary.json", "audit.json", "complete.json"]:
        shutil.copyfile(source / name, dest / name)
    for policy in ["baseline", "clip_relative", "joint"]:
        shutil.copyfile(
            source / policy / "metrics.json", dest / (policy + "_metrics.json")
        )
    for stem in ["review_dev_606", "review_original_holdout_17"]:
        for ext in [".png", ".mp4", ".json"]:
            path = source / (stem + ext)
            if path.exists():
                shutil.copyfile(path, dest / path.name)
    first_screen = root / "runs/refinement_dev_v1_screen20/summary.json"
    if first_screen.exists():
        shutil.copyfile(first_screen, dest / "rejected_filters_screen20.json")
    rows = read(dest / "summary.json")
    audit = read(dest / "audit.json")
    baseline = next(r for r in rows if r["policy"] == "baseline")
    joint = next(r for r in rows if r["policy"] == "joint")
    gain = 100 * (joint["video_AP"] - baseline["video_AP"])
    table = (
        "| Ordenamiento | AP total | AP base | AP reservadas |\n|---|---:|---:|---:|\n"
    )
    table += "\n".join(
        f"| {r['policy']} | {100 * r['video_AP']:.2f} % | {100 * r['base_AP']:.2f} % | {100 * r['reserved_AP']:.2f} % |"
        for r in rows
    )
    report = f"""# Diagnóstico posterior y mejora del ranking en dev

Se evaluaron {len(protocol["scope"]["video_ids"])} videos de dev completos.
El baseline reprodujo el AP original antes de comparar variantes.

{table}

La variante conjunta aumenta el AP en {gain:.2f} puntos porcentuales.
Las {baseline["tracks"]} trayectorias, etiquetas y máscaras son exactamente las mismas.
No se entrenaron pesos nuevos ni se eliminaron objetos. Cobertura geométrica y F1
de clasificación permanecen iguales por construcción.

## Qué cambió

El score original era la media de confianza de detección DINO de cada trayectoria,
independientemente de la etiqueta elegida por CLIP. Se calculó la media temporal de
similitud CLIP para las 100 clases y su softmax con escala 100, igual a la escala ya
usada durante entrenamiento. El score conjunto es `sqrt(score_DINO * score_CLIP)`.
Softmax expresa preferencia relativa dentro del catálogo, no probabilidad calibrada
de que exista un objeto o de que la etiqueta sea correcta. No se añade rechazo de
desconocidos ni se usa GT para modificar una predicción.

## Qué sigue fallando

Las falsas detecciones, trayectorias fragmentadas, máscaras incorrectas y etiquetas
equivocadas siguen presentes. Ordenarlas mejor no las corrige. DINO tiene localización
agnóstica a clase del {100 * audit["localization"]["recall"]["localized_at_0.5"]:.2f} %
en eventos de detección frente al {100 * audit["localization"]["recall"]["localized_with_correct_dino_class_at_0.5"]:.2f} %
si exigimos también la clase correcta. Son diagnósticos de mejor caja por GT, antes
de asignación uno a uno; no son AP o AR oficiales.

## Límite experimental

Esta fase se diseñó después de observar el hold-out original. Es una mejora de dev
exploratoria, no un nuevo resultado de test independiente. El resultado de hold-out
original se conserva. No se ajusta ni reejecuta hold-out para validar esta variante.
El código de modelos congelado y sus checkpoints permanecen sin cambios.

## Visualización y rúbrica

`review_dev_606` descompone entrada, detección y SAM+CLIP con las predicciones finales
originales, sin filtrarlas. El panel de detección muestra el frame del último evento,
identificado en su título. La clasificación es offline: usa la etiqueta final de cada
trayectoria, igual que la evaluación, por lo que no representa latencia causal.
`review_original_holdout_17` es únicamente una representación de las predicciones
originales de hold-out, no la aplicación del nuevo ranking ni una nueva inferencia.

La grabación de pantalla completa de máximo cinco minutos sigue pendiente. Estos
MP4 son material para grabarla. Conservar el notebook principal, entrenamiento SAM y
CLIP, sección ética, informe IEEE y presentación de 15 minutos. Presentar este hallazgo
como análisis adicional y no reemplazar la tabla del test original por métricas dev.

## Reproducir

Desde la raíz, con el entorno del proyecto y los caches originales completos:

```bash
.venv/bin/python scripts/audit_dev_confidence.py \\
  --source runs/exp100_v1/dev_compare_sam_clip \\
  --output runs/dev_confidence_audit_v1
```

El script rechaza hold-out y carpetas de salida existentes. `protocol.json` registra
hashes de predicciones, métricas, anotaciones, script y archivos de trayectorias.
`notebooks/Diagnostico_Dev.ipynb` solo lee esta evidencia y no lanza procesos GPU.
"""
    report_path.write_text(report)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    bars = ax.bar(
        ["DINO score", "CLIP relativo", "DINO + CLIP"],
        [100 * r["video_AP"] for r in rows],
        color=["#a6a6a6", "#557aa4", "#1e3459"],
    )
    ax.set(
        ylabel="Video AP (%)",
        ylim=(0, 35),
        title="Dev completo: mismas máscaras y etiquetas, distinto ranking",
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0,
        -0.22,
        "Exploratorio posterior al hold-out original; no es un nuevo resultado de test.",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.savefig(dest / "dev_ranking.png", dpi=180)
    plt.close(fig)
    cells = []

    def md(text):
        cells.append(
            {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}
        )

    def code(text):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": text.splitlines(True),
            }
        )

    md(
        "# Diagnóstico de dev y ranking de confianza\n\nAnexo del notebook principal. "
        "Solo lectura: no entrena, no ejecuta inferencia ni evalúa hold-out.\n\n"
        "Esta fase es exploratoria y posterior al test original. Se preservan sus resultados."
    )
    code(
        "from pathlib import Path\nimport json, os\nfrom IPython.display import display, Markdown, Image, Video\n"
        "start = Path(os.environ.get('CV_PROJECT_ROOT', Path.cwd())).expanduser()\n"
        "ROOT = next(p for p in [start, *start.parents] if (p/'pyproject.toml').exists())\n"
        "EVIDENCE = ROOT/'results/exploratory/dev_confidence_v1'\n"
        "rows = json.loads((EVIDENCE/'summary.json').read_text())\n"
        "audit = json.loads((EVIDENCE/'audit.json').read_text())\n"
        "print('Evidencia local:', EVIDENCE)"
    )
    md(
        "## Hipótesis y comparación\n\n¿El score DINO sigue siendo adecuado después de reclasificar "
        "una trayectoria con CLIP? Se compara baseline, score CLIP y media geométrica DINO–CLIP. "
        "No cambia ninguna etiqueta, máscara ni ID."
    )
    code(
        "headers = '| Ranking | AP total | AP base | AP reservadas |\\n|---|---:|---:|---:|\\n'\n"
        "body = '\\n'.join(f\"| {r['policy']} | {100*r['video_AP']:.2f} % | {100*r['base_AP']:.2f} % | {100*r['reserved_AP']:.2f} % |\" for r in rows)\n"
        "display(Markdown(headers+body))\ndisplay(Image(filename=str(EVIDENCE/'dev_ranking.png')))"
    )
    md(
        "## Diagnóstico por tarea\n\nLa cobertura agnóstica a clase usa mejor caja disponible por GT "
        "en eventos DINO, antes de matching uno a uno. No confundir con AP o AR. "
        "Las trayectorias sin match no son necesariamente objetos inexistentes: el catálogo y las anotaciones son parciales."
    )
    code(
        "display(audit['localization'])\ndisplay(audit['geometry'])\ndisplay(audit['classification_groups'])"
    )
    md(
        "## Hipótesis descartada\n\nFiltrar por score DINO y número de confirmaciones perdió objetos "
        "correctos en el screen inicial de 20 videos. Eliminar máscaras casi idénticas no cambió su resultado."
    )
    code(
        "path = EVIDENCE/'rejected_filters_screen20.json'\n"
        "if path.exists(): display(json.loads(path.read_text()))"
    )
    md(
        "## Ver las tres etapas\n\nEjemplo dev 606 usado previamente. Se muestran todos los objetos "
        "predichos, incluidos errores. Etiquetas finales offline; no es una evaluación causal."
    )
    code(
        "path=EVIDENCE/'review_dev_606.png'\nif path.exists(): display(Image(filename=str(path)))"
    )
    md(
        "## Material original de hold-out para la demo\n\nLa siguiente vista reutiliza las predicciones "
        "originales del video 17; no aplica el nuevo ranking ni modifica etiquetas o máscaras. "
        "No sustituye la grabación de pantalla completa pedida por la rúbrica."
    )
    code(
        "path=EVIDENCE/'review_original_holdout_17.mp4'\n"
        "if path.exists(): display(Video(filename=str(path), embed=True, width=1100))"
    )
    md(
        "## Conclusión y límite\n\nEl ranking conjunto mejora AP en dev sin reentrenar; "
        "la calidad geométrica y el F1 condicionado a matches no cambian. Persisten detecciones "
        "adicionales y etiquetas erróneas. Para una nueva validación independiente se requieren "
        "datos aún no utilizados.\n\n**Entrega:** notebook principal, IEEE PDF con ética y "
        "discusión honesta, presentación de 15 minutos y grabación de pantalla de máximo cinco "
        "minutos sobre un video del hold-out original."
    )
    notebook = {
        "cells": cells,
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
    }
    notebook_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False))
    copied = sorted(p for p in dest.iterdir() if p.is_file())
    scripts = [
        root / "scripts" / name
        for name in [
            "audit_dev_confidence.py",
            "render_saved_pipeline.py",
            "publish_dev_review.py",
            "refine_dev_predictions.py",
        ]
    ]
    files = [*copied, notebook_path, report_path, *scripts]
    ledger = {
        str(p.relative_to(root)): {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in files
    }
    (dest / "MANIFEST.json").write_text(json.dumps(ledger, indent=2))
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [*files, dest / "MANIFEST.json"]:
            z.write(path, str(path.relative_to(root)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print("READY", notebook_path, report_path, archive, sep="\n", flush=True)


if __name__ == "__main__":
    main()
