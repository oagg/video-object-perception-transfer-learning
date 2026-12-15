"""Screen inference-only refinements on cached DEV predictions; never edit a run.

Run from the repository root using the project Python. No model is loaded.
The original hold-out has already been observed and is not a fresh test set.
"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def temporal_rle_iou(left, right):
    """Volume IoU, including frames in which only one trajectory is present."""
    from pycocotools import mask as mu

    if len(left) != len(right):
        raise ValueError("Trajectory lengths differ")
    intersection = union = 0.0
    for a, b in zip(left, right):
        if not a and not b:
            continue
        if not a or not b:
            union += float(mu.area(a or b))
            continue
        area_a, area_b = float(mu.area(a)), float(mu.area(b))
        overlap = float(mu.iou([a], [b], [0])[0, 0])
        inter = overlap * (area_a + area_b) / (1 + overlap)
        intersection += inter
        union += area_a + area_b - inter
    return intersection / union if union else 0.0


def refine(predictions, support, threshold=0.0, min_events=1, dedup_iou=None):
    kept, rejected = [], []
    # Detector score order is retained. No class-aware advantage or GT is used.
    for p in sorted(predictions, key=lambda p: -p["score"]):
        key = (p["video_id"], p["track_id"])
        if p["score"] < threshold or support[key] < min_events:
            rejected.append({"key": key, "reason": "weak_detection_support"})
            continue
        duplicate = next(
            (
                q
                for q in kept
                if dedup_iou is not None
                and q["video_id"] == p["video_id"]
                and temporal_rle_iou(q["segmentations"], p["segmentations"])
                >= dedup_iou
            ),
            None,
        )
        if duplicate is not None:
            rejected.append(
                {
                    "key": key,
                    "reason": "near_duplicate_mask_volume",
                    "kept_track_id": duplicate["track_id"],
                }
            )
        else:
            kept.append(p)
    return kept, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="configs/experiment_100_v1_clip.yaml")
    parser.add_argument(
        "--videos",
        type=int,
        default=20,
        help="Seeded dev subset; 0 means all source dev videos",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    scope = read(args.source / "evaluation_scope.json")
    if scope["split"] != "dev":
        raise ValueError("Only dev is allowed. Hold-out must remain untouched.")
    if not (args.source / "complete.json").is_file():
        raise ValueError("Incomplete source run")
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; nothing is overwritten")
    if args.videos < 0:
        raise ValueError("--videos must be nonnegative")
    ids = sorted(scope["video_ids"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate video IDs")
    chosen = (
        sorted(random.Random(args.seed).sample(ids, min(args.videos, len(ids))))
        if args.videos
        else ids
    )
    selected = set(chosen)
    source_file = args.source / "predictions_clip_adapted.json"
    predictions = [p for p in read(source_file) if p["video_id"] in selected]
    support = {}
    for vid in chosen:
        for track in read(args.source / f"tracks_{vid}.json"):
            if track["video_id"] != vid:
                raise ValueError("Per-video track file has inconsistent video IDs")
            scores = track["detection_scores"]
            if not scores or any(not math.isfinite(s) for s in scores):
                raise ValueError("Invalid detection scores")
            support[(vid, track["track_id"])] = len(scores)
    if any((p["video_id"], p["track_id"]) not in support for p in predictions):
        raise ValueError("Prediction has no matching source track")
    keys = [(p["video_id"], p["track_id"]) for p in predictions]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate prediction IDs")
    timings = [
        x for x in read(args.source / "timings.json") if x["video_id"] in selected
    ]
    detections = [
        x for x in read(args.source / "detections.json") if x["video_id"] in selected
    ]
    args.output.mkdir(parents=True)
    write(
        args.output / "protocol.json",
        {
            "source": str(args.source.resolve()),
            "source_predictions_sha256": digest(source_file),
            "source_scope_sha256": digest(args.source / "evaluation_scope.json"),
            "script_sha256": digest(__file__),
            "seed": args.seed,
            "video_ids": chosen,
            "note": "Exploratory dev screening after original hold-out was observed; not a new independent test.",
            "ranking": "Unchanged mean detector scores; no confidence fusion or label changes",
            "runtime": "Child timings are inherited inference-only costs, not refinement/evaluation latency",
        },
    )
    # Small, declared ablation; these values are hypotheses, not tuned improvements.
    policies = [
        ("baseline", {}),
        ("support", {"threshold": 0.4, "min_events": 2}),
        ("deduplicate", {"dedup_iou": 0.9}),
        ("combined", {"threshold": 0.4, "min_events": 2, "dedup_iou": 0.9}),
    ]
    summary = []
    for name, policy in policies:
        started = time.perf_counter()
        kept, removed = refine(predictions, support, **policy)
        out = args.output / name
        out.mkdir()
        write(out / "predictions_clip_adapted.json", kept)
        write(
            out / "evaluation_scope.json",
            dict(
                scope,
                video_ids=chosen,
                partial_run=set(chosen) != set(ids) or scope.get("partial_run", False),
                selection_method="seeded_dev_refinement",
            ),
        )
        write(out / "config.json", read(args.source / "config.json"))
        write(out / "timings.json", timings)
        write(out / "detections.json", detections)
        write(
            out / "complete.json",
            {
                "videos": len(chosen),
                "tracks": len(kept),
                "variants": ["clip_adapted"],
                "stage": "offline_dev_refinement",
            },
        )
        write(
            out / "refinement.json",
            {
                "policy": policy,
                "removed": removed,
                "seconds": time.perf_counter() - started,
                "source": str(args.source.resolve()),
                "note": "No MP4 is produced; original videos are unchanged. Offline full-track support is noncausal.",
            },
        )
        row = {
            "policy": name,
            "input_tracks": len(predictions),
            "kept_tracks": len(kept),
        }
        print(row, flush=True)
        if args.evaluate:
            from cv_pipeline.common import load_config
            from cv_pipeline.evaluation import evaluate

            metrics = evaluate(load_config(args.config), out)
            m = metrics["variants"]["clip_adapted"]
            row.update(
                video_AP=m["video"]["AP"],
                base_AP=m["video"]["adaptation_base_AP"],
                reserved_AP=m["video"]["adaptation_reserved_AP"],
                coverage=m["classification"]["track_coverage"],
                unmatched=m["classification"]["unmatched_predictions"],
            )
            print(row, flush=True)
        summary.append(row)
        write(args.output / "summary.json", summary)
    print("Finished:", args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
