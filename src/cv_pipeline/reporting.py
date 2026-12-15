import csv
from pathlib import Path

import numpy as np

from .common import read_json


def report(run_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path(run_dir)
    out = p / "report"
    out.mkdir(exist_ok=True)
    if (p / "history.csv").exists():
        with (p / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
        columns = [k for k in rows[0] if k != "epoch"]
        fig, axes = plt.subplots(
            len(columns), 1, figsize=(9, 3 * len(columns)), squeeze=False
        )
        for ax, key in zip(axes[:, 0], columns):
            ax.plot(
                [int(r["epoch"]) for r in rows],
                [float(r[key]) for r in rows],
                marker="o",
            )
            ax.set(xlabel="Epoch", ylabel=key)
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "training_curves.png", dpi=160)
        plt.close(fig)
    if not (p / "metrics.json").exists():
        return out
    metrics = read_json(p / "metrics.json")
    rows = []
    for variant, r in metrics["variants"].items():
        rows.append(
            {
                "variant": variant,
                **{k: r["video"][k] for k in ["AP", "AP50", "AP75"]},
                **{
                    k: r["classification"][k]
                    for k in [
                        "matched_macro_f1",
                        "track_coverage",
                        "unmatched_predictions",
                    ]
                },
            }
        )
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([r["variant"] for r in rows], [r["AP"] for r in rows], color="#2264B5")
    ax.set(
        ylabel="Video mask AP (0–1)",
        title="Same tracklets, same detector-based ranking",
    )
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out / "video_ap_ablation.png", dpi=160)
    plt.close(fig)
    for variant, r in metrics["variants"].items():
        cm = np.asarray(r["classification"]["confusion_matrix"])
        labels = r["classification"]["confusion_labels"]
        if not cm.size:
            continue
        # Large vocabularies: plot 30 most supported labels and retain full JSON.
        ix = np.argsort(cm.sum(1))[-30:]
        cm = cm[np.ix_(ix, ix)]
        fig, ax = plt.subplots(figsize=(10, 9))
        artist = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(ix)), [labels[i] for i in ix], rotation=90)
        ax.set_yticks(range(len(ix)), [labels[i] for i in ix])
        ax.set(
            xlabel="Predicted category ID",
            ylabel="True category ID",
            title=f"{variant}: matched tracks only",
        )
        fig.colorbar(artist, ax=ax)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{variant}.png", dpi=160)
        plt.close(fig)
    text = [
        "# Experimental results",
        "",
        f"Split: {metrics['scope']['split']}; partial run: {metrics['scope']['partial_run']}.",
        "",
        "| Variant | Video AP | AP50 | AP75 | Matched macro-F1 | Coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "N/A" if x is None else f"{x:.4f}"

    for r in rows:
        text.append(
            "| "
            + " | ".join(
                [r["variant"]]
                + [
                    fmt(r[k])
                    for k in [
                        "AP",
                        "AP50",
                        "AP75",
                        "matched_macro_f1",
                        "track_coverage",
                    ]
                ]
            )
            + " |"
        )
    text.extend(
        [
            "",
            "Classification metrics are conditional on class-independent matched tracks. Video AP includes misses and false positives.",
            "Timing includes enabled ablations, excludes overlay encoding/model load; see metrics.json for exact scope.",
            "Interpret improvements and failures; these tables do not establish statistical significance.",
        ]
    )
    (out / "results.md").write_text("\n".join(text))
    return out
