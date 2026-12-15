"""Build final figures from portable measured snapshots; never executes models."""

import json
from pathlib import Path


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    out = root / "docs/assets"
    values = {
        s: json.loads((root / f"results/observed/{s}_metrics.json").read_text())
        for s in ("dev", "holdout")
    }
    keys = ["dino", "clip_context", "clip_masked", "clip_adapted"]
    labels = ["DINO", "CLIP\ncontexto", "CLIP\nenmascarado", "CLIP\nadaptado"]
    colors = ["#bb7134", "#8197b9", "#467bc0", "#168778"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#fafbfe",
            "axes.facecolor": "#fafbfe",
            "savefig.facecolor": "#fafbfe",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, split, title in zip(
        axes, values, ["Dev · 418 videos", "Hold-out · 419 videos"]
    ):
        bars = ax.bar(
            labels,
            [values[split]["variants"][v]["video"]["AP"] * 100 for v in keys],
            color=colors,
            width=0.65,
        )
        ax.bar_label(bars, fmt="%.2f", padding=5, weight="bold")
        ax.set(title=title, ylim=(0, 22), ylabel="Video mask AP (%)")
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Adaptación de clasificación sobre la misma geometría",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.5,
        0.02,
        "SAM adaptado en las cuatro variantes · una semilla · sin intervalos de AP ni afirmación de significancia",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(out / "final_ablation.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, split, title in zip(axes, values, ["Dev", "Hold-out"]):
        m = values[split]
        a = m["variants"]["clip_adapted"]["video"]["per_category_AP"]
        b = m["variants"]["clip_masked"]["video"]["per_category_AP"]
        ids = [k for k in a if a[k] is not None and b[k] is not None]
        x = [m["evaluated_category_support"][k]["instances"] for k in ids]
        y = [(a[k] - b[k]) * 100 for k in ids]
        ax.axhline(0, color="#708090", lw=1)
        ax.scatter(
            x, y, s=30, alpha=0.65, color="#168778", edgecolor="white", linewidth=0.5
        )
        ax.set(
            xscale="log",
            xlabel="Instancias GT por categoría (escala log)",
            ylabel="Cambio AP (puntos porcentuales)",
            title=f"{title} · {len(ids)} clases evaluables",
        )
        ax.grid(alpha=0.15)
        ax.text(
            0.03,
            0.04,
            f"Mejoran: {sum(v > 0 for v in y)} · empeoran: {sum(v < 0 for v in y)}\nSin cambio: {sum(v == 0 for v in y)}",
            transform=ax.transAxes,
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    fig.suptitle(
        "Adaptado − CLIP enmascarado: la ganancia no es uniforme",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Descripción posterior a evaluación; no se seleccionan categorías ni configuración con hold-out.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "final_category_deltas.png", dpi=180)
    plt.close(fig)

    history = json.loads((root / "results/observed/clip_training.json").read_text())
    rows = history["history"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    epochs = np.array([int(r["epoch"]) for r in rows])
    ax.plot(
        epochs,
        [float(r["pred_macro_f1"]) * 100 for r in rows],
        "o-",
        color="#168778",
        label="Dev: máscaras SAM de cajas GT perturbadas",
    )
    ax.axhline(
        history["selection"]["initial_pred_macro_f1"] * 100,
        color="#8197b9",
        ls="--",
        label="CLIP original / identidad",
    )
    ax.axvline(
        history["selection"]["best_epoch"],
        color="#bb7134",
        ls=":",
        label="Época seleccionada: 7",
    )
    ax.set(
        xlabel="Época",
        ylabel="Macro-F1 dev (%)",
        title="CLIP residual · selección sobre el mismo caché",
        xticks=epochs,
    )
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(out / "clip_training.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
