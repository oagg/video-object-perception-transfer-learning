"""Dev-only error audit and score-ranking ablation from cached predictions.

No training, model loading, filtering, relabeling, or modification of source runs.
Softmax is a relative score across this catalog, not calibrated correctness.
"""

import argparse
import copy
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mu


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def confidence(evidence, category_ids, expected_category):
    values = np.asarray(evidence, dtype=float)
    if values.ndim != 2 or not len(values) or values.shape[1] != len(category_ids):
        raise ValueError("Empty or misaligned CLIP evidence")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite CLIP evidence")
    mean = values.mean(axis=0)
    index = int(mean.argmax())
    if category_ids[index] != expected_category:
        raise ValueError("Cached evidence does not reproduce the saved label")
    # 100 is the fixed logit scale used during the existing adapter training.
    logits = 100 * (mean - mean.max())
    weights = np.exp(logits)
    relative = float(weights[index] / weights.sum())
    margin = float(mean[index] - np.partition(mean, -2)[-2])
    agreement = float(np.mean(values.argmax(axis=1) == index))
    return {
        "clip_relative_score": relative,
        "cosine_margin": margin,
        "temporal_agreement": agreement,
        "observations": len(values),
    }


def rescore(predictions, features, policy):
    result = []
    for p in predictions:
        q = dict(p)
        relative = features[(p["video_id"], p["track_id"])]["clip_relative_score"]
        if policy == "clip_relative":
            q["score"] = relative
        elif policy == "joint":
            q["score"] = float(np.sqrt(p["score"] * relative))
        elif policy != "baseline":
            raise ValueError("Unknown ranking policy")
        result.append(q)
    return result


def statistics(rows):
    keys = [
        "detector_score",
        "clip_relative_score",
        "cosine_margin",
        "temporal_agreement",
        "detection_events",
    ]
    return {
        "count": len(rows),
        "median": {k: float(np.median([r[k] for r in rows])) for k in keys}
        if rows
        else {},
    }


def boxes_iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a), np.asarray(b)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def localization_audit(dataset, detections, timings):
    annotations = defaultdict(list)
    events = defaultdict(list)
    for a in dataset["annotations"]:
        if not a.get("iscrowd", 0):
            annotations[a["video_id"]].append(a)
    for d in detections:
        events[d["video_id"], d["frame_index"]].append(d)
    totals = Counter()
    for timing in timings:
        if not timing["is_detection"]:
            continue
        vid, frame = timing["video_id"], timing["frame_index"]
        truth, boxes = [], []
        for a in annotations[vid]:
            seg = a["segmentations"][frame]
            if seg:
                x, y, w, h = mu.toBbox(seg)
                boxes.append([x, y, x + w, y + h])
                truth.append(a)
        ds = events[vid, frame]
        ious = boxes_iou(boxes, [d["box"] for d in ds])
        totals["gt_instances_on_detector_events"] += len(truth)
        for row, a in zip(ious, truth):
            best = float(row.max()) if len(row) else 0.0
            for threshold in (0.3, 0.5, 0.75):
                totals[f"localized_at_{threshold}"] += int(best >= threshold)
            correct = any(
                overlap >= 0.5
                and int(max(d["class_scores"], key=d["class_scores"].get))
                == a["category_id"]
                for overlap, d in zip(row, ds)
            )
            totals["localized_with_correct_dino_class_at_0.5"] += int(correct)
    n = totals["gt_instances_on_detector_events"]
    return {
        "counts": dict(totals),
        "recall": {
            k: v / n if n else None
            for k, v in totals.items()
            if k != "gt_instances_on_detector_events"
        },
        "scope": "Best available box per GT on detector events, before one-to-one matching; not official AP/AR.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    scope = read(args.source / "evaluation_scope.json")
    if scope["split"] != "dev" or scope["partial_run"]:
        raise ValueError("Use a complete dev run only; never hold-out")
    if not (args.source / "complete.json").exists():
        raise ValueError("Incomplete source")
    if args.output.exists():
        raise FileExistsError(args.output)
    config = read(args.source / "config.json")
    reference = Path(config["paths"]["prepared"]) / "dev.json"
    if digest(reference) != scope["annotation_sha256"]:
        raise ValueError("Dev annotation hash mismatch")
    dataset = read(reference)
    ids = set(scope["video_ids"])
    dataset["videos"] = [v for v in dataset["videos"] if v["id"] in ids]
    dataset["annotations"] = [a for a in dataset["annotations"] if a["video_id"] in ids]
    categories = [c["id"] for c in dataset["categories"]]
    if categories != config["data"]["category_ids"]:
        raise ValueError("Category order mismatch")
    pred_path = args.source / "predictions_clip_adapted.json"
    predictions = read(pred_path)
    features = {}
    track_hashes = {}
    lookup = {(p["video_id"], p["track_id"]): p for p in predictions}
    if len(lookup) != len(predictions) or any(k[0] not in ids for k in lookup):
        raise ValueError("Duplicate/out-of-scope predictions")
    for vid in sorted(ids):
        path = args.source / f"tracks_{vid}.json"
        track_hashes[path.name] = digest(path)
        for t in read(path):
            key = (vid, t["track_id"])
            if key not in lookup:
                continue
            f = confidence(
                t["evidence"]["clip_adapted"], categories, lookup[key]["category_id"]
            )
            f.update(
                detector_score=lookup[key]["score"],
                detection_events=len(t["detection_scores"]),
            )
            features[key] = f
    if features.keys() != lookup.keys():
        raise ValueError("Some predictions have no evidence")
    metrics_path = args.source / "metrics.json"
    metrics = read(metrics_path)
    diagnostics = metrics["variants"]["clip_adapted"]["classification"]
    pairs = {
        (p["video_id"], p["predicted_track_id"]): p
        for p in diagnostics["matched_pairs"]
    }
    groups = defaultdict(list)
    rows = []
    for key, feature in features.items():
        p = pairs.get(key)
        kind = (
            "no_geometric_match"
            if p is None
            else (
                "correct_class_matched"
                if p["actual_category_id"] == p["predicted_category_id"]
                else "wrong_class_matched"
            )
        )
        groups[kind].append(feature)
        rows.append(dict(video_id=key[0], track_id=key[1], group=kind, **feature))
    args.output.mkdir(parents=True)
    write(
        args.output / "protocol.json",
        {
            "stage": "exploratory_dev_after_original_holdout_observed",
            "source": str(args.source.resolve()),
            "scope": scope,
            "script_sha256": digest(__file__),
            "predictions_sha256": digest(pred_path),
            "annotations_sha256": digest(reference),
            "metrics_sha256": digest(metrics_path),
            "track_files_sha256": track_hashes,
            "policies": ["baseline", "clip_relative", "joint"],
            "temperature_inverse": 100,
            "warning": "Scores are not calibrated correctness probabilities. No new independent test is claimed.",
        },
    )
    write(args.output / "track_confidence.json", rows)
    audit = {
        "classification_groups": {k: statistics(v) for k, v in groups.items()},
        "geometry": {
            k: diagnostics[k]
            for k in [
                "track_coverage",
                "matched_tracks",
                "ground_truth_tracks",
                "unmatched_predictions",
            ]
        },
        "segmentation": metrics["segmentation"],
        "detection": metrics["detection"],
        "localization": localization_audit(
            dataset,
            read(args.source / "detections.json"),
            read(args.source / "timings.json"),
        ),
    }
    write(args.output / "audit.json", audit)
    print(
        "AUDIT",
        json.dumps(
            {
                k: v
                for k, v in audit.items()
                if k in ["classification_groups", "geometry", "localization"]
            }
        ),
        flush=True,
    )
    from cv_pipeline.evaluation import official_video_ap

    reserved = set(config["data"]["reserved_category_ids"])
    summary = []
    for policy in ["baseline", "clip_relative", "joint"]:
        pred = rescore(predictions, features, policy)
        print("Evaluating", policy, flush=True)
        ap = official_video_ap(dataset, pred)
        if policy == "baseline" and not np.isclose(
            ap["AP"],
            metrics["variants"]["clip_adapted"]["video"]["AP"],
            atol=1e-9,
            rtol=0,
        ):
            raise ValueError(
                "Baseline AP did not reproduce; stop before any comparison"
            )
        for label, wanted in [
            ("base", set(categories) - reserved),
            ("reserved", reserved),
        ]:
            values = [
                v
                for cid, v in ap["per_category_AP"].items()
                if int(cid) in wanted and v is not None
            ]
            ap[label + "_AP"] = float(np.mean(values)) if values else None
        out = args.output / policy
        out.mkdir()
        write(out / "predictions_clip_adapted.json", pred)
        write(out / "evaluation_scope.json", scope)
        write(
            out / "metrics.json",
            {
                "video": ap,
                "classification_geometry_reused_from_source": copy.deepcopy(
                    diagnostics
                ),
                "note": "Only scores changed. Masks, IDs, labels, geometric coverage and F1 are unchanged.",
            },
        )
        row = {
            "policy": policy,
            "video_AP": ap["AP"],
            "base_AP": ap["base_AP"],
            "reserved_AP": ap["reserved_AP"],
            "tracks": len(pred),
        }
        summary.append(row)
        write(args.output / "summary.json", summary)
        print("RESULT", row, flush=True)
    write(
        args.output / "complete.json",
        {"policies": len(summary), "seconds": time.perf_counter() - started},
    )
    print("FINISHED", args.output, flush=True)


if __name__ == "__main__":
    main()
