"""Build publication figures from recorded evidence; never runs models.

--refresh imports measurements from local runs. Without it, a clean clone uses
only the lightweight, versioned results/observed snapshots.
"""

import argparse
import csv
import json
from pathlib import Path


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image, ImageDraw

    from cv_pipeline.geometry import decode_mask

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        if (root / "results/observed/final_summary.json").exists():
            raise ValueError(
                "La evidencia final ya está importada. Usar import_final_evidence.py para actualizarla; --refresh es solo para el piloto histórico."
            )
        from cv_pipeline.evidence import export_observed

        export_observed(root)
    evidence = root / "results/observed"
    assets = root / "docs/assets"
    assets.mkdir(parents=True, exist_ok=True)
    s = json.loads((evidence / "summary.json").read_text())
    m = json.loads((evidence / "pilot_metrics.json").read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "#fafbfe",
            "axes.facecolor": "#fafbfe",
            "savefig.facecolor": "#fafbfe",
        }
    )
    colors = ["#e38b36", "#4076bb", "#29a18e"]
    keys = ["dino", "clip_context", "clip_masked"]
    labels = ["DINO", "CLIP contexto", "CLIP enmascarado"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    for ax, field, ylabel in [
        (axes[0], "AP", "Video mask AP (%)"),
        (axes[1], "matched_macro_f1", "Macro-F1 emparejado (%)"),
    ]:
        values = [
            100
            * (
                m["variants"][k]["video"][field]
                if field == "AP"
                else m["variants"][k]["classification"][field]
            )
            for k in keys
        ]
        bars = ax.bar(labels, values, color=colors, width=0.6)
        ax.set_ylim(0, 100)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.2f", padding=4, weight="bold")
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_title("DINO lidera el AP del piloto")
    axes[1].set_title("F1 condicionado a 27 matches de 45 GT")
    fig.suptitle(
        "Piloto dev seleccionado · 5 videos · 27 categorías · mismos tracklets/ranking",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.01,
        "Piloto histórico con SAM original y tres variantes; la comparación final está en final_ablation.png.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(assets / "pilot_ablation.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(2)
    width = 0.32
    original = [s["sam"]["before"][k]["iou"] * 100 for k in ["oracle", "perturbed"]]
    adapted = [s["sam"]["after"][k]["iou"] * 100 for k in ["oracle", "perturbed"]]
    a = ax.barh(y + width / 2, original, width, label="Original", color="#7587a4")
    b = ax.barh(
        y - width / 2, adapted, width, label="Decoder adaptado", color="#29a18e"
    )
    ax.bar_label(a, fmt="%.2f", padding=5)
    ax.bar_label(b, fmt="%.2f", padding=5)
    ax.set(
        yticks=y,
        yticklabels=["Cajas reales", "Cajas perturbadas"],
        xlim=(0, 108),
        xlabel="IoU medio (%)",
        title="SAM 2.1 · mismas 1.323 muestras dev / 242 videos",
    )
    ax.legend(loc="center right", frameon=False)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.015,
        "Perturbación sintética ±8 % · un entrenamiento · checkpoint elegido por IoU oracle en dev",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(assets / "sam_robustness.png", dpi=170)
    plt.close(fig)

    rows = list(csv.DictReader((evidence / "sam_pairs.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, policy, title in zip(
        axes, ["oracle", "perturbed"], ["Cajas reales", "Cajas perturbadas"]
    ):
        selected = [r for r in rows if r["prompt"] == policy]
        x = np.array([float(r["before_iou"]) for r in selected])
        y = np.array([float(r["after_iou"]) for r in selected])
        ax.scatter(x, y, s=9, alpha=0.22, color="#247c86", rasterized=True)
        ax.plot([0, 1], [0, 1], color="#788294", lw=1, ls="--")
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="IoU original",
            ylabel="IoU adaptado",
            title=title,
        )
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
    fig.suptitle("El promedio no cuenta toda la historia: cambios por muestra")
    fig.text(
        0.5,
        0.01,
        "Puntos correlacionados dentro de cada video; no son 1.323 observaciones independientes.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(assets / "sam_paired.png", dpi=170)
    plt.close(fig)

    hist = s["sam"]["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, label, color in [
        ("train", "Train (cajas perturbadas)", "#4076bb"),
        ("dev", "Dev (cajas reales)", "#29a18e"),
    ]:
        axes[0].plot(
            [r["epoch"] for r in hist],
            [r[key + "_loss"] for r in hist],
            "-o",
            label=label,
            color=color,
        )
        axes[1].plot(
            [r["epoch"] for r in hist],
            [r[key + "_iou"] for r in hist],
            "-o",
            label=label,
            color=color,
        )
    axes[0].set(ylabel="Pérdida BCE + Dice + calidad", xlabel="Época")
    axes[1].set(ylabel="IoU medio (detalle)", xlabel="Época", ylim=(0.84, 0.90))
    for ax in axes:
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Adaptación parcial SAM · 13.394 muestras train · mejor checkpoint: época 3"
    )
    fig.tight_layout()
    fig.savefig(assets / "sam_training.png", dpi=170)
    plt.close(fig)

    support = list(csv.DictReader((evidence / "category_support.csv").open()))
    support.sort(key=lambda r: int(r["train_selected_samples"]), reverse=True)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    counts = [int(r["train_selected_samples"]) for r in support]
    ax.bar(
        range(len(support)),
        counts,
        color=["#e38b36" if r["reserved"] == "True" else "#4076bb" for r in support],
    )
    ax.set(
        xlabel="100 categorías ordenadas por muestras seleccionadas",
        ylabel="Muestras train",
        title="Cuotas sin reemplazo: 90 categorías adaptables, 10 reservadas con cero muestras",
    )
    ax.axhline(200, color="#788294", ls="--", lw=1)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(assets / "sample_support.png", dpi=170)
    plt.close(fig)

    comparison = json.loads((evidence / "comparison_606.json").read_text())
    names = {c["id"]: c["name"].replace("_", " ") for c in comparison["categories"]}
    tracks = comparison["tracks"]
    h, w = tracks[0]["mask"]["size"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, variant, title in zip(axes, keys, labels):
        canvas = np.full((h, w, 3), 0.075)
        for track in tracks:
            mask = decode_mask(track["mask"], h, w)
            color = np.random.default_rng(track["track_id"]).uniform(0.25, 0.95, 3)
            canvas[mask] = 0.4 * canvas[mask] + 0.6 * color
        ax.imshow(canvas)
        for track in tracks:
            mask = decode_mask(track["mask"], h, w)
            ys, xs = np.where(mask)
            if len(xs):
                ax.text(
                    np.median(xs),
                    np.median(ys),
                    str(track["track_id"]),
                    fontsize=8,
                    color="white",
                    bbox=dict(facecolor="#101827", alpha=0.8, edgecolor="none", pad=1),
                )
        ax.set_title(title)
        ax.axis("off")
        labels_text = "\n".join(
            f"{t['track_id']}: {names[t['labels'][variant]]}" for t in tracks
        )
        ax.text(0, -0.05, labels_text, transform=ax.transAxes, va="top", fontsize=8)
    fig.suptitle(
        "Video 606 / frame 8 · mismas máscaras e IDs · solo cambia la etiqueta final de trayectoria",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.015,
        "Vista de máscaras sin imagen original. Las etiquetas pueden ser incorrectas. CLIP adaptado: aún sin resultados.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(top=0.84, bottom=0.38, wspace=0.08)
    fig.savefig(assets / "fixed_tracklets.png", dpi=170)
    plt.close(fig)

    # The sole complete diverse-pilot clip in this transfer. Preserve its errors.
    demo = root / "runs/exp100_v1/baseline_dev_5_diverse/video_606.mp4"
    if demo.exists():
        import cv2

        cap = cv2.VideoCapture(str(demo))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(
                (640, 360)
            )
            card = Image.new("RGB", (640, 398), "#101827")
            card.paste(frame, (0, 38))
            draw = ImageDraw.Draw(card)
            draw.text(
                (12, 12),
                "DEV PILOT / VIDEO 606 / CLIP MASKED / UNADAPTED",
                fill="white",
            )
            frames.append(card.quantize(colors=96))
        cap.release()
        if len(frames) == 18:
            frames[0].save(
                assets / "demo_dev606.gif",
                save_all=True,
                append_images=frames[1:],
                duration=200,
                loop=0,
                optimize=True,
            )
    print("Figures:", assets)


if __name__ == "__main__":
    main()
