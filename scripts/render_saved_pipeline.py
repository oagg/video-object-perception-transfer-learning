"""Render saved predictions as an offline, three-stage review. No inference.

All source masks and final track labels are preserved. No confidence threshold,
top-k filtering, manual correction, or ground truth is applied to predictions.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mu


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def panel(image, title, labels):
    image = cv2.resize(image, (640, 360))
    canvas = np.full((650, 640, 3), 245, np.uint8)
    cv2.rectangle(canvas, (0, 0), (640, 49), (89, 52, 30), -1)
    cv2.putText(
        canvas,
        title,
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    canvas[50:410] = image
    for index, text in enumerate(labels[:10]):
        cv2.putText(
            canvas,
            text[:78],
            (12, 433 + 20 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (35, 35, 35),
            1,
            cv2.LINE_AA,
        )
    if len(labels) > 10:
        cv2.putText(
            canvas,
            f"+{len(labels) - 10} etiquetas en el registro JSON",
            (12, 640),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (35, 35, 35),
            1,
        )
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--video-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(args.output.with_suffix(ext).exists() for ext in [".mp4", ".json", ".png"]):
        raise FileExistsError("The output already exists; select another name")
    if not (args.source / "complete.json").exists():
        raise ValueError("Incomplete source run")
    scope = read(args.source / "evaluation_scope.json")
    if args.video_id not in scope["video_ids"]:
        raise ValueError("Video is outside the saved inference scope")
    config = read(args.source / "config.json")
    prepared = Path(config["paths"]["prepared"])
    annotation_path = prepared / (scope["split"] + ".json")
    if digest(annotation_path) != scope["annotation_sha256"]:
        raise ValueError("Original annotation reference hash mismatch")
    dataset = read(annotation_path)
    video = next(v for v in dataset["videos"] if v["id"] == args.video_id)
    names = {c["id"]: c["name"].replace("_", " ") for c in dataset["categories"]}
    pred_path = args.source / "predictions_clip_adapted.json"
    predictions = [p for p in read(pred_path) if p["video_id"] == args.video_id]
    if any(len(p["segmentations"]) != video["length"] for p in predictions):
        raise ValueError("Invalid prediction temporal length")
    detections = read(args.source / "detections.json")
    root = config["data"]["train_frames" if scope["split"] == "train" else "val_frames"]
    from cv_pipeline.data import frame_path

    frames = [frame_path(root, name) for name in video["file_names"]]
    if not all(p.is_file() for p in frames):
        raise FileNotFoundError("Missing source image frames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(args.source.resolve()),
        "split": scope["split"],
        "video_id": args.video_id,
        "predictions_sha256": digest(pred_path),
        "script_sha256": digest(__file__),
        "annotation_sha256": digest(annotation_path),
        "mode": "offline review of unchanged final trajectory labels and original masks",
        "prediction_filtering": False,
        "new_inference": False,
        "note": "DINO panel holds the most recent detector event, explicitly labeled. The small legend may paginate; JSON contains every label. No masks are hidden.",
        "track_labels": [
            {
                "track_id": p["track_id"],
                "category_id": p["category_id"],
                "name": names[p["category_id"]],
                "score": p["score"],
            }
            for p in predictions
        ],
    }
    ffmpeg = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="pipeline_review_") as tmp:
        raw = Path(tmp) / "render.mp4"
        writer = cv2.VideoWriter(
            str(raw),
            cv2.VideoWriter_fourcc(*"mp4v"),
            config["data"]["fps"],
            (1920, 720),
        )
        if not writer.isOpened():
            raise RuntimeError("Cannot initialize video writer")
        try:
            for t, frame in enumerate(frames):
                image = cv2.imread(str(frame))
                if image is None:
                    raise ValueError(f"Cannot read frame {frame}")
                h, w = image.shape[:2]
                event = t - t % config["detector"]["every_n_frames"]
                ds = [
                    d
                    for d in detections
                    if d["video_id"] == args.video_id and d["frame_index"] == event
                ]
                dino = cv2.imread(str(frames[event]))
                if dino is None:
                    raise ValueError("Cannot read detector-event frame")
                detection_labels = []
                for index, d in enumerate(ds, 1):
                    x1, y1, x2, y2 = map(int, d["box"])
                    cv2.rectangle(dino, (x1, y1), (x2, y2), (60, 190, 240), 2)
                    cv2.putText(
                        dino,
                        str(index),
                        (x1, max(20, y1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2,
                    )
                    cid = int(max(d["class_scores"], key=d["class_scores"].get))
                    detection_labels.append(
                        f"{index}: {names[cid]} | DINO {d['score']:.2f}"
                    )
                masked = image.copy()
                track_labels = []
                for p in predictions:
                    seg = p["segmentations"][t]
                    if not seg:
                        continue
                    mask = mu.decode(seg).astype(bool)
                    if mask.shape != (h, w):
                        raise ValueError("Mask/image shape mismatch")
                    tid = p["track_id"]
                    color = np.random.default_rng(tid).integers(60, 240, 3)
                    masked[mask] = (0.6 * masked[mask] + 0.4 * color).astype(np.uint8)
                    x, y, bw, bh = map(int, mu.toBbox(seg))
                    cv2.rectangle(
                        masked, (x, y), (x + bw, y + bh), tuple(map(int, color)), 2
                    )
                    cv2.putText(
                        masked,
                        str(tid),
                        (x, max(20, y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        3,
                    )
                    cv2.putText(
                        masked,
                        str(tid),
                        (x, max(20, y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        1,
                    )
                    track_labels.append(f"ID {tid}: {names[p['category_id']]}")

                # Cycle a long legend; show all masks and preserve all labels in JSON.
                def page(labels):
                    if len(labels) <= 10:
                        return labels
                    pages = (len(labels) + 8) // 9
                    start = (t // 5 % pages) * 9
                    return [
                        f"Etiquetas {start + 1}-{min(start + 9, len(labels))}/{len(labels)}"
                    ] + labels[start : start + 9]

                canvas = np.full((720, 1920, 3), 255, np.uint8)
                canvas[:650] = np.hstack(
                    [
                        panel(
                            image,
                            "1. Entrada",
                            [
                                f"Video {args.video_id} | {scope['split']}",
                                f"Frame {t + 1}/{video['length']}",
                                "No se muestran anotaciones GT",
                            ],
                        ),
                        panel(
                            dino,
                            f"2. Grounding DINO | evento frame {event + 1}",
                            page(detection_labels),
                        ),
                        panel(
                            masked,
                            "3. SAM adaptado + CLIP adaptado",
                            page(track_labels),
                        ),
                    ]
                )
                cv2.putText(
                    canvas,
                    "REVISION OFFLINE | mascaras y etiquetas finales originales | sin nueva inferencia",
                    (20, 681),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (45, 45, 45),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "Las etiquetas pueden ser incorrectas. Los IDs son trayectorias locales; no identidades globales.",
                    (20, 708),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (45, 45, 45),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(canvas)
                if t == min(8, video["length"] - 1):
                    cv2.imwrite(str(args.output.with_suffix(".png")), canvas)
        finally:
            writer.release()
        if ffmpeg:
            subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-i",
                    str(raw),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(args.output),
                ],
                check=True,
            )
            manifest["codec"] = "H264"
        else:
            shutil.copyfile(raw, args.output)
            manifest["codec"] = (
                "mp4v; may not play in VS Code; open in an external player"
            )
    manifest["video_sha256"] = digest(args.output)
    manifest["frames"] = len(frames)
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
