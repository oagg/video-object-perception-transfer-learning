import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.optimize import linear_sum_assignment

from .common import read_json, sha256, write_json
from .geometry import decode_mask, mask_box, mask_iou, temporal_iou


def official_video_ap(dataset, predictions, max_dets=100):
    """Use vendored LV-VIS/YTVOS evaluator; only np.float compatibility patched."""
    from .vendor.lvvis import LVVIS
    from .vendor.ytvoseval import YTVOSeval

    if max_dets != 100:
        raise ValueError(
            "Official summarize expects maxDets=100; do not silently change it"
        )
    ds = copy.deepcopy(dataset)
    videos = {v["id"]: v for v in ds["videos"]}
    for a in ds["annotations"]:
        v = videos[a["video_id"]]
        a.setdefault("iscrowd", 0)
        a["areas"] = [
            int(decode_mask(s, v["height"], v["width"]).sum()) if s else None
            for s in a["segmentations"]
        ]
    gt = LVVIS()
    gt.dataset = ds
    gt.createIndex()
    predictions = copy.deepcopy(predictions)
    for p in predictions:
        if p["video_id"] not in videos:
            raise ValueError("Prediction outside evaluated video scope")
        if len(p["segmentations"]) != videos[p["video_id"]]["length"]:
            raise ValueError("Prediction temporal length mismatch")
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = LVVIS()
        dt.dataset = {
            "videos": ds["videos"],
            "categories": ds["categories"],
            "annotations": [],
        }
        dt.createIndex()
    ev = YTVOSeval(gt, dt, "segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    names = [
        "AP",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR1",
        "AR10",
        "AR100",
        "AR_small",
        "AR_medium",
        "AR_large",
    ]
    result = {k: float(x) for k, x in zip(names, ev.stats)}
    precision = ev.eval["precision"][:, :, :, 0, -1]
    result["per_category_AP"] = {
        str(cid): float(precision[:, :, j][precision[:, :, j] >= 0].mean())
        if np.any(precision[:, :, j] >= 0)
        else None
        for j, cid in enumerate(ev.params.catIds)
    }
    return result


def trajectory_diagnostics(ds, predictions, threshold=0.5):
    from sklearn.metrics import confusion_matrix, f1_score

    truth = defaultdict(list)
    pred = defaultdict(list)
    actual = []
    estimated = []
    ious = []
    total_gt = total_pred = 0
    matched_pairs = []
    geometric_support = []
    for a in ds["annotations"]:
        if not a.get("iscrowd", 0) and any(a["segmentations"]):
            truth[a["video_id"]].append(a)
    for p in predictions:
        pred[p["video_id"]].append(p)
    for v in ds["videos"]:
        g, d = truth[v["id"]], pred[v["id"]]
        total_gt += len(g)
        total_pred += len(d)
        if not g or not d:
            geometric_support.extend(
                {
                    "video_id": v["id"],
                    "annotation_id": annotation["id"],
                    "best_temporal_iou": 0.0,
                    "overlapping_tracklets_at_0_1": 0,
                }
                for annotation in g
            )
            continue
        matrix = np.array(
            [
                [
                    temporal_iou(
                        x["segmentations"], y["segmentations"], v["height"], v["width"]
                    )
                    for y in d
                ]
                for x in g
            ]
        )
        for index, annotation in enumerate(g):
            geometric_support.append(
                {
                    "video_id": v["id"],
                    "annotation_id": annotation["id"],
                    "best_temporal_iou": float(matrix[index].max()),
                    "overlapping_tracklets_at_0_1": int((matrix[index] >= 0.1).sum()),
                }
            )
        rows, cols = linear_sum_assignment(
            np.where(matrix >= threshold, 1 - matrix, 1e6)
        )
        for r, col in zip(rows, cols):
            if matrix[r, col] < threshold:
                continue
            actual.append(g[r]["category_id"])
            estimated.append(d[col]["category_id"])
            ious.append(matrix[r, col])
            matched_pairs.append(
                {
                    "video_id": v["id"],
                    "annotation_id": g[r]["id"],
                    "predicted_track_id": d[col].get("track_id", col),
                    "actual_category_id": g[r]["category_id"],
                    "predicted_category_id": d[col]["category_id"],
                    "temporal_iou": float(matrix[r, col]),
                }
            )
    labels = sorted(set(actual + estimated))
    return {
        "matched_tracks": len(actual),
        "ground_truth_tracks": total_gt,
        "predicted_tracks": total_pred,
        "track_coverage": len(actual) / max(total_gt, 1),
        "unmatched_predictions": total_pred - len(actual),
        "unmatched_ground_truth": total_gt - len(actual),
        "matched_pairs": matched_pairs,
        "geometric_support": geometric_support,
        "matched_macro_f1": float(
            f1_score(
                actual,
                estimated,
                labels=sorted(set(actual)),
                average="macro",
                zero_division=0,
            )
        )
        if actual
        else None,
        "matched_accuracy": float(np.mean(np.array(actual) == estimated))
        if actual
        else None,
        "matched_temporal_iou": float(np.mean(ious)) if ious else None,
        "confusion_labels": labels,
        "confusion_matrix": confusion_matrix(actual, estimated, labels=labels).tolist()
        if labels
        else [],
    }


def segmentation_diagnostics(ds, predictions, threshold=0.1):
    pred = defaultdict(list)
    gt = defaultdict(list)
    ious = []
    dices = []
    boundaries = []
    ng = npred = 0
    for p in predictions:
        pred[p["video_id"]].append(p)
    for a in ds["annotations"]:
        if not a.get("iscrowd", 0):
            gt[a["video_id"]].append(a)
    for v in ds["videos"]:
        h, w = v["height"], v["width"]
        for t in range(v["length"]):
            gs = [
                decode_mask(a["segmentations"][t], h, w)
                for a in gt[v["id"]]
                if a["segmentations"][t]
            ]
            ps = [
                decode_mask(a["segmentations"][t], h, w)
                for a in pred[v["id"]]
                if a["segmentations"][t]
            ]
            ng += len(gs)
            npred += len(ps)
            if not gs or not ps:
                continue
            mat = np.array([[mask_iou(g, p) for p in ps] for g in gs])
            rows, cols = linear_sum_assignment(np.where(mat >= threshold, 1 - mat, 1e6))
            for r, k in zip(rows, cols):
                if mat[r, k] < threshold:
                    continue
                g, p = gs[r], ps[k]
                ious.append(float(mat[r, k]))
                dices.append(float(2 * (g & p).sum() / max(g.sum() + p.sum(), 1)))
                gb = g ^ binary_erosion(g)
                pb = p ^ binary_erosion(p)
                tol = max(1, round(0.008 * np.hypot(h, w)))
                precision = (pb & binary_dilation(gb, iterations=tol)).sum() / max(
                    pb.sum(), 1
                )
                recall = (gb & binary_dilation(pb, iterations=tol)).sum() / max(
                    gb.sum(), 1
                )
                boundaries.append(
                    float(2 * precision * recall / max(precision + recall, 1e-12))
                )
    return {
        "matched_frame_instances": len(ious),
        "gt_frame_instances": ng,
        "predicted_frame_instances": npred,
        "unmatched_frame_instances": ng - len(ious),
        "unmatched_frame_predictions": npred - len(ious),
        "coverage": len(ious) / max(ng, 1),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "mean_dice": float(np.mean(dices)) if dices else None,
        "boundary_f": float(np.mean(boundaries)) if boundaries else None,
        "matching_threshold": threshold,
        "boundary_tolerance": "0.008 * image diagonal, rounded, minimum 1 pixel",
    }


def detection_diagnostics(ds, detections, timings):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Evaluate all sampled detector frames, including frames with ZERO detections.
    keys = [(r["video_id"], r["frame_index"]) for r in timings if r["is_detection"]]
    mapping = {k: i + 1 for i, k in enumerate(keys)}
    videos = {v["id"]: v for v in ds["videos"]}
    images = [
        {"id": i, "height": videos[k[0]]["height"], "width": videos[k[0]]["width"]}
        for k, i in mapping.items()
    ]
    annotations = []
    for a in ds["annotations"]:
        v = videos[a["video_id"]]
        for t, s in enumerate(a["segmentations"]):
            key = (v["id"], t)
            if key not in mapping or not s:
                continue
            mask = decode_mask(s, v["height"], v["width"])
            box = mask_box(mask)
            if box is None:
                continue
            x, y, x2, y2 = box
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": mapping[key],
                    "category_id": a["category_id"],
                    "bbox": [x, y, x2 - x, y2 - y],
                    "area": float((x2 - x) * (y2 - y)),
                    "iscrowd": a.get("iscrowd", 0),
                }
            )
    gt = COCO()
    gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": ds["categories"],
        "info": {},
    }
    gt.createIndex()
    preds = []
    for d in detections:
        key = (d["video_id"], d["frame_index"])
        if key not in mapping:
            continue
        x, y, x2, y2 = d["box"]
        cid = int(max(d["class_scores"], key=d["class_scores"].get))
        preds.append(
            {
                "image_id": mapping[key],
                "category_id": cid,
                "bbox": [x, y, x2 - x, y2 - y],
                "score": d["score"],
            }
        )
    if preds:
        dt = gt.loadRes(preds)
    else:
        dt = COCO()
        dt.dataset = {
            "images": images,
            "annotations": [],
            "categories": ds["categories"],
        }
        dt.createIndex()
    ev = COCOeval(gt, dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "AP": float(ev.stats[0]),
        "AP50": float(ev.stats[1]),
        "AR100": float(ev.stats[8]),
        "frames": len(keys),
        "scope": "Only detector event frames; video AP remains primary for comparing detection intervals.",
    }


def evaluate(c, run_dir, prepared_root=None):
    run_dir = Path(run_dir)
    scope = read_json(run_dir / "evaluation_scope.json")
    if not scope["annotation_file"]:
        raise ValueError("External demo video has no reference annotations")
    if not (run_dir / "complete.json").exists():
        raise ValueError("Incomplete run cannot be evaluated")
    reference = Path(scope["annotation_file"])
    if not reference.exists():
        if not scope.get("annotation_sha256"):
            raise ValueError(
                "Legacy run has no annotation hash: restore its original reference path before evaluation"
            )
        reference = (
            Path(prepared_root or c["paths"]["prepared"]) / f"{scope['split']}.json"
        )
    if (
        scope.get("annotation_sha256")
        and sha256(reference) != scope["annotation_sha256"]
    ):
        raise ValueError("Reference annotations differ from the recorded run")
    ds = read_json(reference)
    ids = set(scope["video_ids"])
    ds["videos"] = [v for v in ds["videos"] if v["id"] in ids]
    ds["annotations"] = [a for a in ds["annotations"] if a["video_id"] in ids]
    result = {"scope": scope, "variants": {}}
    result["evaluated_category_support"] = {
        str(cid): {
            "instances": sum(a["category_id"] == cid for a in ds["annotations"]),
            "videos": len(
                {a["video_id"] for a in ds["annotations"] if a["category_id"] == cid}
            ),
        }
        for cid in (cat["id"] for cat in ds["categories"])
    }
    geometry_signature = None
    for file in sorted(run_dir.glob("predictions_*.json")):
        name = file.stem.removeprefix("predictions_")
        pred = read_json(file)
        signature = hashlib.sha256(
            json.dumps(
                [
                    {k: p[k] for k in ("video_id", "score", "segmentations")}
                    | {"track_id": p.get("track_id", i)}
                    for i, p in enumerate(pred)
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if geometry_signature is None:
            geometry_signature = signature
        elif signature != geometry_signature:
            raise ValueError(
                "Classifier ablation changed tracklets, masks, IDs or ranking"
            )
        ap = official_video_ap(ds, pred, c["evaluation"]["max_dets"])
        reserved = set(c["data"]["reserved_category_ids"])
        for label, wanted in [
            ("adaptation_base", set(x["id"] for x in ds["categories"]) - reserved),
            ("adaptation_reserved", reserved),
        ]:
            vals = [
                v
                for cid, v in ap["per_category_AP"].items()
                if int(cid) in wanted and v is not None
            ]
            ap[label + "_AP"] = float(np.mean(vals)) if vals else None
        result["variants"][name] = {
            "video": ap,
            "classification": trajectory_diagnostics(
                ds, pred, c["evaluation"]["match_iou"]
            ),
        }
    if result["variants"]:
        first = read_json(next(iter(sorted(run_dir.glob("predictions_*.json")))))
        result["segmentation"] = segmentation_diagnostics(ds, first)
    timing = read_json(run_dir / "timings.json")
    result["detection"] = detection_diagnostics(
        ds, read_json(run_dir / "detections.json"), timing
    )
    seconds = np.array([x["compute_seconds"] for x in timing])
    init = sum(x["initialization_seconds"] for x in timing)
    result["performance"] = {
        "diagnostic_profile": (
            run_dir.parent / f"{run_dir.name}_profile.json"
        ).exists(),
        "compute_mean_seconds": float(seconds.mean()) if len(seconds) else None,
        "compute_p95_seconds": float(np.percentile(seconds, 95))
        if len(seconds)
        else None,
        "compute_fps": float(len(seconds) / seconds.sum()) if seconds.sum() else None,
        "initialization_seconds": init,
        "scope": "All enabled classifier ablations; excludes model load and overlay/video encoding.",
    }
    write_json(run_dir / "metrics.json", result)
    return result
