"""Read-only dev trajectory diagnosis, including annotated outside-catalog objects.

Uses cached masks and existing geometric matches, never inference/evaluation APIs.
Proxy flags are not causal labels or a new benchmark result.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mu


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rle(seg, h, w):
    if not seg:
        return None
    if isinstance(seg, list):
        return mu.merge(mu.frPyObjects(seg, h, w)) if seg else None
    if isinstance(seg["counts"], list):
        return mu.frPyObjects(seg, h, w)
    return seg


def overlap(a, b):
    """Volumetric temporal IoU plus frame-local overlap; absences included."""
    if len(a) != len(b):
        raise ValueError("Temporal lengths differ")
    inter = union = 0.0
    hits = 0
    peak = 0.0
    for x, y in zip(a, b):
        ax = float(mu.area(x)) if x else 0.0
        ay = float(mu.area(y)) if y else 0.0
        ix = float(mu.area(mu.merge([x, y], intersect=True))) if x and y else 0.0
        ux = ax + ay - ix
        iou = ix / ux if ux else 0.0
        inter += ix
        union += ux
        peak = max(peak, iou)
        hits += int(iou >= 0.5)
    return {
        "temporal_iou": inter / union if union else 0.0,
        "frame_hits_at_0_5": hits,
        "peak_frame_iou": peak,
    }


def flags(best_selected, best_outside, best_pred):
    return {
        "overlaps_selected_gt_temporally": best_selected["temporal_iou"] >= 0.5,
        "overlaps_outside_catalog_gt_temporally": best_outside["temporal_iou"] >= 0.5,
        "local_selected_overlap_without_temporal_match": best_selected["temporal_iou"]
        < 0.5
        and best_selected["frame_hits_at_0_5"] >= 2,
        "overlaps_another_prediction_temporally": best_pred["temporal_iou"] >= 0.5,
    }


def panel(root, frames_root, video, record, pred, peer, gt, cats):
    frame = record["birth_frame"]
    name = video["file_names"][frame]
    path = frames_root / name
    if not path.exists():
        from cv_pipeline.data import frame_path

        path = frame_path(frames_root, name)
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image).copy()
    mask = mu.decode(pred["segmentations"][frame]).astype(bool)
    arr[mask] = 0.5 * arr[mask] + 0.5 * np.array([255, 60, 60])
    if peer is not None and peer["segmentations"][frame]:
        mask2 = mu.decode(peer["segmentations"][frame]).astype(bool)
        arr[mask2] = 0.5 * arr[mask2] + 0.5 * np.array([40, 190, 255])
    image = Image.fromarray(arr)
    image.thumbnail((620, 350))
    canvas = Image.new("RGB", (640, 480), "white")
    canvas.paste(image, ((640 - image.width) // 2, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    text = [
        f"Dev {record['video_id']} / track {record['track_id']} / first frame {frame}",
        f"Red: {record['label']}; blue: most overlapping peer {record['peer_track_id']}",
        f"GT best selected: {record['selected_gt_label']} (temporal IoU {record['selected_gt_iou']:.2f})",
        f"GT outside catalog: {record['outside_gt_label']} (IoU {record['outside_gt_iou']:.2f})",
        record["review_reason"],
    ]
    for j, line in enumerate(text):
        draw.text((8, 355 + j * 23), line[:88], fill="black", font=font)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--source", default="runs/exp100_v1/dev_compare_sam_clip")
    parser.add_argument("--output", default="runs/dev_track_birth_audit_v1")
    args = parser.parse_args()
    root = args.root.resolve()
    source, out = root / args.source, root / args.output
    scope = read(source / "evaluation_scope.json")
    if scope["split"] != "dev":
        raise ValueError("Only dev is allowed")
    out.mkdir(exist_ok=False)
    config = read(source / "config.json")
    prepared = Path(config["paths"]["prepared"])
    if not prepared.is_absolute():
        prepared = root / prepared
    dataset_path = prepared / "dev.json"
    ds = read(dataset_path)
    all_path = Path(config["data"]["val_annotations"])
    if not all_path.is_absolute():
        all_path = root / all_path
    official = read(all_path)
    metrics_path = source / "metrics.json"
    metrics = read(metrics_path)["variants"]["clip_adapted"]["classification"]
    matched = {
        (p["video_id"], p["predicted_track_id"]) for p in metrics["matched_pairs"]
    }
    cats = {c["id"]: c["name"] for c in official["categories"]}
    catalog = read(prepared / "categories.json")
    selected_cats = {c["id"] for c in catalog}
    videos = {v["id"]: v for v in ds["videos"]}
    # Uniform fixed video sample, independent of error counts/results; all tracks included.
    selected = sorted(
        np.random.default_rng(42)
        .choice(sorted(videos), size=min(20, len(videos)), replace=False)
        .tolist()
    )
    annotations = {v: [] for v in selected}
    for a in official["annotations"]:
        if a["video_id"] in annotations and not a.get("iscrowd", 0):
            annotations[a["video_id"]].append(a)
    frames = Path(config["data"]["val_frames"])
    if not frames.is_absolute():
        frames = root / frames
    protocol = {
        "split": "dev",
        "seed": 42,
        "sample": "20 uniformly selected video IDs; all their tracks; no outcome-based video selection",
        "video_ids": selected,
        "new_inference": False,
        "new_official_evaluation": False,
        "flags": "Nonexclusive overlap proxies, not verified duplicates or causes. Temporal IoU >=0.5; partial-object proxy >=2 frames with frame IoU >=0.5 but temporal IoU <0.5.",
        "source_hashes": {
            str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha(p)
            for p in (
                source / "evaluation_scope.json",
                source / "config.json",
                metrics_path,
                dataset_path,
                all_path,
                Path(__file__),
            )
        },
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    records, rendered, hashes = [], set(), {}
    total = 0
    empty = {"temporal_iou": 0.0, "frame_hits_at_0_5": 0, "peak_frame_iou": 0.0}
    for vid in selected:
        video = videos[vid]
        h, w = video["height"], video["width"]
        trackpath = source / f"tracks_{vid}.json"
        hashes[str(trackpath.relative_to(root))] = sha(trackpath)
        tracks = read(trackpath)
        for t in tracks:
            t["segmentations"] = [rle(s, h, w) for s in t["segmentations"]]
        gt = [
            dict(a, segmentations=[rle(s, h, w) for s in a["segmentations"]])
            for a in annotations[vid]
        ]
        total += len(tracks)
        for t in tracks:
            if (vid, t["track_id"]) in matched:
                continue
            present = [i for i, s in enumerate(t["segmentations"]) if s]
            if not present:
                continue
            inside, outside = (dict(empty), None), (dict(empty), None)
            for a in gt:
                score = overlap(t["segmentations"], a["segmentations"])
                best = inside if a["category_id"] in selected_cats else outside
                if (score["temporal_iou"], score["frame_hits_at_0_5"]) > (
                    best[0]["temporal_iou"],
                    best[0]["frame_hits_at_0_5"],
                ):
                    if a["category_id"] in selected_cats:
                        inside = (score, a)
                    else:
                        outside = (score, a)
            peer = (dict(empty), None)
            for u in tracks:
                if u["track_id"] == t["track_id"]:
                    continue
                value = overlap(t["segmentations"], u["segmentations"])
                if value["temporal_iou"] > peer[0]["temporal_iou"]:
                    peer = (value, u)
            evidence = t["evidence"]["clip_adapted"]
            label = catalog[int(np.asarray(evidence).mean(axis=0).argmax())]["id"]
            f = flags(inside[0], outside[0], peer[0])
            record = {
                "video_id": vid,
                "track_id": t["track_id"],
                "birth_frame": present[0],
                "visible_frames": len(present),
                "detection_events": len(t["detection_scores"]),
                "mean_dino_score": float(np.mean(t["detection_scores"])),
                "label": cats[label],
                "selected_gt_iou": inside[0]["temporal_iou"],
                "selected_gt_local_hits": inside[0]["frame_hits_at_0_5"],
                "selected_gt_id": inside[1]["id"] if inside[1] else None,
                "selected_gt_label": cats[inside[1]["category_id"]]
                if inside[1]
                else "none",
                "outside_gt_iou": outside[0]["temporal_iou"],
                "outside_gt_label": cats[outside[1]["category_id"]]
                if outside[1]
                else "none",
                "peer_track_id": peer[1]["track_id"] if peer[1] else None,
                "peer_temporal_iou": peer[0]["temporal_iou"],
                **f,
            }
            reason = next(
                (name for name, enabled in f.items() if enabled), "unresolved"
            )
            record["review_reason"] = reason
            records.append(record)
            # First 3 examples of each proxy, deterministic ID order; illustrative, not representative.
            rank = sum(1 for x in rendered if x[0] == reason)
            if rank < 3:
                image = panel(root, frames, video, record, t, peer[1], gt, cats)
                image.save(out / f"case_{reason}_{vid}_{t['track_id']}.jpg", quality=90)
                rendered.add((reason, vid, t["track_id"]))
        print(
            f"DEV {vid}: {len(tracks)} tracks; cumulative unmatched {len(records)}",
            flush=True,
        )
    with (out / "unmatched_tracks.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "sampled_videos": len(selected),
        "sampled_predictions": total,
        "sampled_unmatched": len(records),
        "nonexclusive_flags": {
            name: sum(bool(r[name]) for r in records)
            for name in flags(empty, empty, empty)
        },
        "proxy_priority_groups": dict(Counter(r["review_reason"] for r in records)),
        "unmatched_detection_events": dict(
            Counter(str(r["detection_events"]) for r in records)
        ),
        "interpretation": "Outside-catalog overlap can explain some unmatched predictions. Other flags indicate candidates for manual review, not verified false positives, duplicates, or ID switches. Nonexclusive counts cannot be added. Random 20-video screen is descriptive, not full-dev prevalence.",
        "source_tracks_sha256": hashes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    # Record-ledger before complete; no input run is mutated.
    (out / "complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "files_sha256": {
                    p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()
                },
            },
            indent=2,
        )
    )
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
