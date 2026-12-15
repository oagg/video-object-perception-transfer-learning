"""Render classifier labels on the exact same stored masks, never rerun models."""

from pathlib import Path

import numpy as np
from PIL import Image

from .common import read_json, sha256
from .data import frame_path
from .geometry import decode_mask


def compare_frame(c, run_dir, video_id, frame_index):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run_dir)
    if not (run / "complete.json").exists():
        raise ValueError("Cannot compare an incomplete inference run")
    scope = read_json(run / "evaluation_scope.json")
    if video_id not in scope["video_ids"] or not scope["annotation_file"]:
        raise ValueError("Video is outside this prepared run")
    reference = Path(scope["annotation_file"])
    if not reference.exists():
        if not scope.get("annotation_sha256"):
            raise ValueError(
                "Legacy run lacks a reference hash; restore its original annotation path"
            )
        reference = Path(c["paths"]["prepared"]) / f"{scope['split']}.json"
    if (
        scope.get("annotation_sha256")
        and sha256(reference) != scope["annotation_sha256"]
    ):
        raise ValueError("Reference annotations differ from the recorded run")
    ds = read_json(reference)
    video = next(v for v in ds["videos"] if v["id"] == video_id)
    if not 0 <= frame_index < video["length"]:
        raise ValueError("Frame outside video")
    frames = c["data"]["train_frames" if scope["split"] == "train" else "val_frames"]
    image = np.asarray(
        Image.open(frame_path(frames, video["file_names"][frame_index])).convert("RGB")
    )
    names = {cat["id"]: cat["name"].replace("_", " ") for cat in ds["categories"]}
    variants = ("dino", "clip_context", "clip_masked", "clip_adapted")
    fig, axes = plt.subplots(1, 4, figsize=(19, 6))
    canonical = None
    for ax, variant in zip(axes, variants):
        path = run / f"predictions_{variant}.json"
        ax.axis("off")
        ax.set_title(variant)
        if not path.exists():
            ax.text(
                0.5,
                0.5,
                "Pendiente\nSin resultados de esta variante",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        predictions = [p for p in read_json(path) if p["video_id"] == video_id]
        geometry = [
            (p["track_id"], p["score"], p["segmentations"]) for p in predictions
        ]
        if canonical is None:
            canonical = geometry
        elif geometry != canonical:
            plt.close(fig)
            raise ValueError(
                "Comparison requires identical tracklets, masks, IDs and ranking"
            )
        canvas = image.copy()
        labels = []
        positions = []
        for p in predictions:
            seg = p["segmentations"][frame_index]
            if not seg:
                continue
            mask = decode_mask(seg, video["height"], video["width"])
            color = np.random.default_rng(p["track_id"]).integers(60, 240, 3)
            canvas[mask] = (0.65 * canvas[mask] + 0.35 * color).astype(np.uint8)
            ys, xs = np.where(mask)
            if len(xs):
                positions.append((np.median(xs), np.median(ys), p["track_id"]))
            labels.append(f"{p['track_id']}: {names[p['category_id']]}")
        ax.imshow(canvas)
        for x, y, tid in positions:
            ax.text(
                x,
                y,
                str(tid),
                color="white",
                fontsize=8,
                bbox={
                    "facecolor": "black",
                    "alpha": 0.7,
                    "pad": 1,
                    "edgecolor": "none",
                },
            )
        ax.text(
            0, -0.03, "\n".join(labels), transform=ax.transAxes, va="top", fontsize=8
        )
    fig.suptitle(
        f"Video {video_id}, frame {frame_index}: mismas máscaras/IDs/ranking; etiquetas finales de trayectoria"
    )
    fig.subplots_adjust(bottom=0.40, top=0.87, wspace=0.05)
    output = run / "report" / f"comparison_video_{video_id}_frame_{frame_index}.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output
