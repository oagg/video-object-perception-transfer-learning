import os
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .common import read_json, sha256, sync, write_json
from .data import frame_path
from .geometry import crop_instance, encode_mask, mask_box, match_masks


def aggregate_track(track, categories, variant):
    ids = [x["id"] for x in categories]
    values = track["evidence"].get(variant, [])
    if not values:
        values = track["evidence"]["dino"]
    if not values:
        raise ValueError("Track without detection evidence")
    mean = np.asarray(values).mean(axis=0)
    return ids[int(mean.argmax())]


def export_predictions(tracks, categories, variant):
    return [
        {
            "video_id": t["video_id"],
            "category_id": aggregate_track(t, categories, variant),
            "score": float(np.mean(t["detection_scores"])),
            "segmentations": t["segmentations"],
            "track_id": t["track_id"],
        }
        for t in tracks
        if any(t["segmentations"])
    ]


def _overlay(image, masks, tracks, categories, variant):
    import cv2

    arr = np.array(image).copy()
    names = {x["id"]: x["name"] for x in categories}
    for tid, mask in masks.items():
        if not mask.any():
            continue
        color = np.random.default_rng(tid).integers(60, 240, 3).astype(np.uint8)
        arr[mask] = (0.6 * arr[mask] + 0.4 * color).astype(np.uint8)
        x1, y1, x2, y2 = mask_box(mask).astype(int)
        cid = aggregate_track(tracks[tid], categories, variant)
        cv2.rectangle(arr, (x1, y1), (x2, y2), tuple(map(int, color)), 2)
        cv2.putText(
            arr,
            f"{tid}: {names[cid]}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def run(
    c,
    split,
    run_name,
    limit=None,
    render=True,
    freeze_path=None,
    dataset=None,
    frames_root=None,
    video_ids=None,
):
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from .freeze import _code_hash, verify_frozen
    from .models import Clip, Dino, load_sam

    if split == "holdout":
        if video_ids is not None or dataset is not None:
            raise ValueError("Holdout cannot use a custom dataset or video selection")
        if not freeze_path:
            raise ValueError("Holdout requires --frozen bundle.json")
        verify_frozen(c, freeze_path)
        if limit:
            raise ValueError(
                "Do not limit final holdout; create an explicit split before freezing"
            )
    out = Path(c["paths"]["output"]) / run_name
    if out.exists():
        raise FileExistsError(f"Run directory already exists: {out}")
    p = Path(c["paths"]["prepared"])
    categories = read_json(p / "categories.json")
    ds = dataset or read_json(p / f"{split}.json")
    if video_ids is not None:
        if split != "dev" or dataset is not None:
            raise ValueError(
                "Explicit video selection is only supported for prepared dev"
            )
        by_id = {v["id"]: v for v in ds["videos"]}
        if not video_ids or len(set(video_ids)) != len(video_ids):
            raise ValueError("Video IDs must be nonempty and unique")
        if not set(video_ids) <= by_id.keys():
            raise ValueError("Selected ID is outside prepared dev")
        if limit is not None:
            raise ValueError("Use either video_ids or limit")
        videos = [by_id[i] for i in video_ids]
    else:
        videos = ds["videos"][:limit] if limit else ds["videos"]
    root = (
        frames_root or c["data"]["train_frames" if split == "train" else "val_frames"]
    )
    out.mkdir(parents=True)
    write_json(out / "config.json", c)
    write_json(
        out / "evaluation_scope.json",
        {
            "split": split,
            "video_ids": [v["id"] for v in videos],
            "partial_run": bool(limit) or video_ids is not None,
            "annotation_file": str(p / f"{split}.json") if dataset is None else None,
            "selection_method": "explicit_dev_ids"
            if video_ids is not None
            else "prefix_or_full",
            "annotation_sha256": sha256(p / f"{split}.json")
            if dataset is None
            else None,
        },
    )
    dino = Dino(c, categories)
    clip = Clip(c, categories)
    video_model = load_sam(c, video=True)
    image_model = SAM2ImagePredictor(video_model)
    variants = ["dino", "clip_context", "clip_masked"]
    if c["models"].get("clip_adapter"):
        variants.append("clip_adapted")
    write_json(
        out / "model_versions.json",
        {
            "dino_revision": dino.revision,
            "clip_revision": clip.revision,
            "sam_checkpoint_sha256": sha256(c["models"]["sam_checkpoint"]),
            "sam_adapted_sha256": sha256(c["models"]["sam_adapted"])
            if c["models"].get("sam_adapted")
            else None,
            "clip_adapter_sha256": sha256(c["models"]["clip_adapter"])
            if c["models"].get("clip_adapter")
            else None,
            "categories_sha256": sha256(p / "categories.json"),
            "code_sha256": _code_hash(),
            "token_groups": [
                {"prompt": s, "category_ids": [x[2] for x in spans]}
                for s, spans in dino.groups
            ],
        },
    )
    all_tracks = []
    timings = []
    detections = []
    ids = [x["id"] for x in categories]
    for video_number, v in enumerate(videos, 1):
        print(
            f"Video {video_number}/{len(videos)} · ID {v['id']} · {v['length']} frames",
            flush=True,
        )
        tracks = {}
        active = set()
        next_id = 1
        writer = None
        features = {"ids": [], "frames": [], "context": [], "masked": []}
        paths = [frame_path(root, n) for n in v["file_names"]]
        with tempfile.TemporaryDirectory(prefix="sam_frames_") as tmp:
            for i, path in enumerate(paths):
                os.symlink(path.resolve(), Path(tmp) / f"{i:06d}.jpg")
            sync(c["device"])
            load_start = time.perf_counter()
            state = video_model.init_state(
                tmp, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            sync(c["device"])
            init_seconds = time.perf_counter() - load_start
            if render:
                import cv2

                writer = cv2.VideoWriter(
                    str(out / f"video_{v['id']}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    c["data"]["fps"],
                    (v["width"], v["height"]),
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot open MP4 writer")
            try:
                with torch.inference_mode():
                    for t, path in enumerate(paths):
                        sync(c["device"])
                        start = time.perf_counter()
                        im = Image.open(path).convert("RGB")
                        masks = {}
                        if state["obj_ids"]:
                            _, obj_ids, logits = next(
                                video_model.propagate_in_video(
                                    state, start_frame_idx=t, max_frame_num_to_track=0
                                )
                            )
                            masks = {
                                int(i): (logits[j, 0] > 0).cpu().numpy()
                                for j, i in enumerate(obj_ids)
                                if i in active
                            }
                        det_seconds = 0.0
                        is_det = t % c["detector"]["every_n_frames"] == 0
                        if is_det:
                            sync(c["device"])
                            ds_start = time.perf_counter()
                            dets = dino.detect(im)
                            sync(c["device"])
                            det_seconds = time.perf_counter() - ds_start
                            detections.extend(
                                [dict(d, video_id=v["id"], frame_index=t) for d in dets]
                            )
                            image_model.set_image(im)
                            candidates = []
                            valid = []
                            for d in dets:
                                ms, _, _ = image_model.predict(
                                    box=np.asarray(d["box"]), multimask_output=False
                                )
                                mask = ms[0].astype(bool)
                                if mask.sum() >= c["tracking"]["min_mask_pixels"]:
                                    valid.append(d)
                                    candidates.append(mask)
                            matches, _ = match_masks(
                                masks, candidates, c["tracking"]["match_iou"]
                            )
                            matched = set()
                            for j, (d, mask) in enumerate(zip(valid, candidates)):
                                tid = matches.get(j)
                                if tid is None:
                                    tid = next_id
                                    next_id += 1
                                    active.add(tid)
                                    tracks[tid] = {
                                        "video_id": v["id"],
                                        "track_id": tid,
                                        "segmentations": [None] * len(paths),
                                        "detection_scores": [],
                                        "evidence": {key: [] for key in variants},
                                        "missed": 0,
                                    }
                                tr = tracks[tid]
                                tr["missed"] = 0
                                matched.add(tid)
                                tr["detection_scores"].append(d["score"])
                                tr["evidence"]["dino"].append(
                                    [
                                        d["class_scores"].get(str(cid), 0.0)
                                        for cid in ids
                                    ]
                                )
                                video_model.add_new_mask(state, t, tid, mask)
                                masks[tid] = mask
                            for tid in list(active - matched):
                                tracks[tid]["missed"] += 1
                                if (
                                    tracks[tid]["missed"]
                                    > c["tracking"]["max_missed_detection_events"]
                                ):
                                    video_model.remove_object(
                                        state, tid, need_output=False
                                    )
                                    active.remove(tid)
                                    masks.pop(tid, None)
                        masks = {
                            i: m
                            for i, m in masks.items()
                            if m.sum() >= c["tracking"]["min_mask_pixels"]
                        }
                        if t % c["classification"]["every_n_frames"] == 0 or is_det:
                            present = list(masks)
                            for kind in ["context", "masked"]:
                                crops = [
                                    crop_instance(
                                        im,
                                        masks[i],
                                        c["classification"]["crop_margin"],
                                        kind == "masked",
                                        c["classification"]["background"],
                                    )
                                    for i in present
                                ]
                                if not crops:
                                    continue
                                # Reuse embeddings for original and adapted CLIP.
                                emb = []
                                bs = c["classification"]["batch_size"]
                                for b in range(0, len(crops), bs):
                                    emb.append(clip.features(crops[b : b + bs]))
                                emb = torch.cat(emb)
                                scores = (emb @ clip.text.T).cpu().numpy()
                                for i, row in zip(present, scores):
                                    tracks[i]["evidence"]["clip_" + kind].append(
                                        row.tolist()
                                    )
                                features[kind].extend(emb.cpu().numpy())
                                if (
                                    "clip_adapted" in variants
                                    and kind == c["classification"]["adapter_crop"]
                                ):
                                    adapted = (
                                        (clip.adapter(emb) @ clip.text.T).cpu().numpy()
                                    )
                                    for i, row in zip(present, adapted):
                                        tracks[i]["evidence"]["clip_adapted"].append(
                                            row.tolist()
                                        )
                            features["ids"].extend(present)
                            features["frames"].extend([t] * len(present))
                        for tid, mask in masks.items():
                            tracks[tid]["segmentations"][t] = encode_mask(mask)
                        sync(c["device"])
                        elapsed = time.perf_counter() - start
                        timings.append(
                            {
                                "video_id": v["id"],
                                "frame_index": t,
                                "is_detection": is_det,
                                "compute_seconds": elapsed,
                                "detector_seconds": det_seconds,
                                "active_objects": len(active),
                                "initialization_seconds": init_seconds
                                if t == 0
                                else 0.0,
                            }
                        )
                        if (t + 1) % 10 == 0 or t + 1 == len(paths):
                            print(
                                f"  {t + 1}/{len(paths)} frames · {len(active)} objetos activos · "
                                f"último frame {elapsed:.2f} s",
                                flush=True,
                            )
                        if writer:
                            writer.write(
                                _overlay(
                                    im,
                                    masks,
                                    tracks,
                                    categories,
                                    "clip_adapted"
                                    if "clip_adapted" in variants
                                    else "clip_masked",
                                )
                            )
            finally:
                if writer:
                    writer.release()
            for tr in tracks.values():
                tr.pop("missed", None)
            all_tracks.extend(tracks.values())
            np.savez_compressed(
                out / f"features_{v['id']}.npz",
                **{k: np.asarray(val) for k, val in features.items()},
            )
            write_json(out / f"tracks_{v['id']}.json", list(tracks.values()))
            del state
    write_json(out / "tracks.json", all_tracks)
    write_json(out / "detections.json", detections)
    write_json(out / "timings.json", timings)
    for variant in variants:
        write_json(
            out / f"predictions_{variant}.json",
            export_predictions(all_tracks, categories, variant),
        )
    write_json(
        out / "complete.json",
        {"videos": len(videos), "tracks": len(all_tracks), "variants": variants},
    )
    return out


def reclassify(c, run_dir):
    """Reclassify cached embeddings without changing any tracklet or score."""
    import torch

    from .models import Clip

    run_dir = Path(run_dir)
    if not (run_dir / "complete.json").exists():
        raise ValueError("Cannot reclassify an incomplete run")
    if read_json(run_dir / "evaluation_scope.json")["split"] == "holdout":
        raise ValueError(
            "Do not change models after holdout. Reclassification is dev-only."
        )
    if not c["models"].get("clip_adapter"):
        raise ValueError("Set models.clip_adapter")
    categories = read_json(Path(c["paths"]["prepared"]) / "categories.json")
    original_categories = read_json(run_dir / "config.json")["data"]["category_ids"]
    if original_categories and [cat["id"] for cat in categories] != original_categories:
        raise ValueError(
            "Cannot reclassify cached embeddings with another category catalog/order"
        )
    clip = Clip(c, categories)
    original = read_json(run_dir / "model_versions.json")
    if original["clip_revision"] != clip.revision:
        raise ValueError("Cached feature revision mismatch")
    tracks = read_json(run_dir / "tracks.json")
    lookup = {(t["video_id"], t["track_id"]): t for t in tracks}
    for t in tracks:
        t["evidence"]["clip_adapted"] = []
    expected_videos = set(read_json(run_dir / "evaluation_scope.json")["video_ids"])
    feature_paths = sorted(run_dir.glob("features_*.npz"))
    if {int(p.stem.split("_")[-1]) for p in feature_paths} != expected_videos:
        raise ValueError("Missing or unexpected per-video feature caches")
    for path in feature_paths:
        vid = int(path.stem.split("_")[-1])
        cache = np.load(path)
        emb = cache[c["classification"]["adapter_crop"]]
        if (
            cache["ids"].ndim != 1
            or cache["frames"].shape != cache["ids"].shape
            or len(emb) != len(cache["ids"])
        ):
            raise ValueError("Misaligned feature IDs, frames or embeddings")
        if any(
            (vid, int(tid)) not in lookup
            or not 0 <= int(frame) < len(lookup[(vid, int(tid))]["segmentations"])
            for tid, frame in zip(cache["ids"], cache["frames"])
        ):
            raise ValueError("Cached features refer to unknown tracklets or frames")
        if not len(emb):
            continue
        if (
            emb.shape != (len(cache["ids"]), clip.text.shape[1])
            or not np.isfinite(emb).all()
        ):
            raise ValueError("Invalid cached visual embeddings")
        with torch.no_grad():
            scores = (
                (clip.adapter(torch.tensor(emb, device=c["device"])) @ clip.text.T)
                .cpu()
                .numpy()
            )
        for tid, row in zip(cache["ids"], scores):
            lookup[(vid, int(tid))]["evidence"]["clip_adapted"].append(row.tolist())
    write_json(
        run_dir / "predictions_clip_adapted.json",
        export_predictions(tracks, categories, "clip_adapted"),
    )
    write_json(
        run_dir / "reclassification.json",
        {
            "adapter_sha256": sha256(c["models"]["clip_adapter"]),
            "adapter_path": str(c["models"]["clip_adapter"]),
            "crop": c["classification"]["adapter_crop"],
            "categories_sha256": sha256(
                Path(c["paths"]["prepared"]) / "categories.json"
            ),
            "note": "Same tracklets, scores and original visual embeddings. Reclassification cost is not in original timings.",
        },
    )


def extract_video(path, output, fps):
    import cv2

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    cap = cv2.VideoCapture(str(path))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        raise ValueError("Cannot determine source FPS")
    if fps <= 0 or fps > source_fps:
        raise ValueError("Target FPS must be positive and <= source FPS")
    idx = 0
    next_time = 0.0
    names = []
    times = []
    w = h = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = idx / source_fps
            idx += 1
            if timestamp + 1e-9 < next_time:
                continue
            name = f"{len(names):06d}.jpg"
            cv2.imwrite(str(output / name), frame)
            names.append(name)
            times.append(timestamp)
            h, w = frame.shape[:2]
            next_time += 1 / fps
    finally:
        cap.release()
    if not names:
        raise ValueError("No video frames decoded")
    ds = {
        "videos": [
            {
                "id": 1,
                "file_names": names,
                "length": len(names),
                "width": w,
                "height": h,
            }
        ],
        "annotations": [],
        "categories": [],
        "timestamps": times,
        "source_fps": source_fps,
    }
    write_json(output / "video.json", ds)
    return ds
