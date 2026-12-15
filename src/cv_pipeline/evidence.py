"""Derive public, lightweight evidence from measured runs without changing them."""

import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .common import read_json, sha256, write_json


def paired_sam(before, after, replicates=2000, seed=42):
    def key(row):
        return (
            row["video_id"],
            row["annotation_id"],
            row["frame_index"],
            row["prompt"],
        )

    b, a = {key(r): r for r in before}, {key(r): r for r in after}
    if len(b) != len(before) or len(a) != len(after) or b.keys() != a.keys():
        raise ValueError(
            "SAM before/after must contain identical unique samples/prompts"
        )
    results = {}
    for policy in ("oracle", "perturbed"):
        groups = defaultdict(list)
        for k in sorted(b):
            if k[-1] == policy:
                groups[k[0]].append(a[k]["iou"] - b[k]["iou"])
        deltas = [v for values in groups.values() for v in values]
        if not deltas:
            raise ValueError(f"No paired samples for {policy}")
        totals = [(sum(v), len(v)) for v in groups.values()]
        rng = random.Random(seed)
        boot = []
        if len(groups) >= 2:
            for _ in range(replicates):
                selected = rng.choices(totals, k=len(totals))
                boot.append(sum(t for t, _ in selected) / sum(n for _, n in selected))
            boot.sort()
        results[policy] = {
            "samples": len(deltas),
            "videos": len(groups),
            "mean_iou_delta": statistics.mean(deltas),
            "median_iou_delta": statistics.median(deltas),
            "improved": sum(v > 0 for v in deltas),
            "worsened": sum(v < 0 for v in deltas),
            "unchanged": sum(v == 0 for v in deltas),
            "video_cluster_bootstrap_95_percentile": [
                boot[int(0.025 * (len(boot) - 1))],
                boot[int(0.975 * (len(boot) - 1))],
            ]
            if boot
            else None,
            "replicates": replicates,
        }
    results["interpretation"] = (
        "Exploratory paired uncertainty conditional on one run, selected checkpoint, "
        "prepared samples and synthetic jitter policy. Videos, not frames, are resampled. "
        "Not independent-test significance; scene independence and training-seed variance are unverified."
    )
    return results


def export_observed(root):
    root = Path(root)
    runs = root / "runs/exp100_v1"
    out = root / "results/observed"
    out.mkdir(parents=True, exist_ok=True)
    sources = {}

    def capture(relative, destination=None):
        path = root / relative
        value = read_json(path)
        sources[str(relative)] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        if destination:
            value_to_write = dict(value)
            if "scope" in value_to_write:
                value_to_write["scope"] = dict(
                    value_to_write["scope"],
                    annotation_file="data/prepared_100_v1/dev.json",
                )
            write_json(out / destination, value_to_write)
        return value

    pilot = capture(
        Path("runs/exp100_v1/baseline_dev_5_diverse/metrics.json"), "pilot_metrics.json"
    )
    profile = capture(Path("runs/exp100_v1/baseline_dev_5_diverse_profile.json"))
    before = capture(Path("runs/exp100_v1/sam_oracle_before/sam_metrics.json"))
    after = capture(Path("runs/exp100_v1/sam_oracle_after/sam_metrics.json"))
    b_rows = capture(Path("runs/exp100_v1/sam_oracle_before/samples.json"))
    a_rows = capture(Path("runs/exp100_v1/sam_oracle_after/samples.json"))
    pairs = paired_sam(b_rows, a_rows)
    by_key = {
        (r["video_id"], r["annotation_id"], r["frame_index"], r["prompt"]): r
        for r in a_rows
    }
    paired_rows = [
        {
            **{
                k: r[k]
                for k in (
                    "video_id",
                    "annotation_id",
                    "frame_index",
                    "category_id",
                    "prompt",
                )
            },
            "before_iou": r["iou"],
            "after_iou": by_key[
                (r["video_id"], r["annotation_id"], r["frame_index"], r["prompt"])
            ]["iou"],
        }
        for r in b_rows
    ]
    with (out / "sam_pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)
    manifest = capture(Path("data/prepared_100_v1/manifest.json"))
    categories = capture(Path("data/prepared_100_v1/categories.json"))
    preparation = capture(Path("data/prepared_100_v1/preparation_report.json"))
    audit = capture(Path("data/prepared/audit.json"))
    audit_categories = {
        s: {r["id"]: r for r in audit[s]["categories"]} for s in ("train", "val")
    }
    versions = capture(
        Path("runs/exp100_v1/baseline_dev_5_diverse/model_versions.json")
    )
    tracks = capture(Path("runs/exp100_v1/baseline_dev_5_diverse/tracks_606.json"))
    from .pipeline import aggregate_track

    frame = 8
    write_json(
        out / "comparison_606.json",
        {
            "video_id": 606,
            "frame_index": frame,
            "scope": "Final trajectory labels on identical stored masks/IDs; no original image; adapted CLIP pending",
            "categories": categories,
            "tracks": [
                {
                    "track_id": t["track_id"],
                    "mask": t["segmentations"][frame],
                    "labels": {
                        v: aggregate_track(t, categories, v)
                        for v in ("dino", "clip_context", "clip_masked")
                    },
                }
                for t in tracks
                if t["segmentations"][frame]
            ],
        },
    )
    for split in ("train", "dev"):
        rows = capture(Path(f"data/prepared_100_v1/{split}_samples.json"))
        assert not {r["category_id"] for r in rows} & set(
            manifest["reserved_category_ids"]
        )
        assert len(rows) == len(
            {(r["video_id"], r["annotation_id"], r["frame_index"]) for r in rows}
        )
    with (runs / "sam_adapt/history.csv").open() as f:
        history = [
            {k: int(v) if k == "epoch" else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    gradients = capture(Path("runs/exp100_v1/sam_adapt/first_backward_gradients.json"))
    params = capture(Path("runs/exp100_v1/sam_adapt/trainable_parameters.json"))
    summary = {
        "schema_version": 1,
        "status": "measured_dev_only",
        "seed": manifest["seed"],
        "catalog": {
            "total": len(categories),
            "adaptable": len(categories) - len(manifest["reserved_category_ids"]),
            "reserved_ids": manifest["reserved_category_ids"],
        },
        "data": {
            "counts": manifest["counts"],
            "sample_counts": manifest["sample_counts"],
            "dev_categories_without_adaptation_samples": preparation["dev"][
                "base_categories_without_samples"
            ],
            "source_metadata_videos": preparation["source_metadata_videos"],
            "dev_holdout_video_ids_disjoint": not set(
                manifest["split_video_ids"]["dev"]
            )
            & set(manifest["split_video_ids"]["holdout"]),
        },
        "pilot": {
            "scope": {
                **pilot["scope"],
                "annotation_file": "data/prepared_100_v1/dev.json",
            },
            "videos": 5,
            "frames": 122,
            "annotated_categories": 27,
            "wall_seconds": profile["wall_seconds"],
            "peak_allocated_gib": profile["process_peak_torch_allocated_bytes"] / 2**30,
            "peak_reserved_gib": profile["process_peak_torch_reserved_bytes"] / 2**30,
            "token_group_count": profile["token_group_count"],
            "prompt_tokens": [g["tokens"] for g in profile["token_groups"]],
            "diagnostic_profile": True,
        },
        "sam": {
            "before": before,
            "after": after,
            "paired": pairs,
            "history": history,
            "selected_epoch": max(history, key=lambda r: r["dev_iou"])["epoch"],
            "parameters": {k: params[k] for k in ("total", "trainable")},
            "trainable_with_nonzero_gradient": sum(
                g["trainable"]
                and g["gradient_norm"] is not None
                and g["gradient_norm"] > 0
                for g in gradients
            ),
            "frozen_with_gradient": sum(
                not g["trainable"] and g["gradient_norm"] is not None for g in gradients
            ),
        },
        "model_revisions": {
            k: versions[k]
            for k in ("dino_revision", "clip_revision", "sam_checkpoint_sha256")
        },
        "pending": [
            "SAM-adapted end-to-end dev pilot",
            "CLIP adapter training/evaluation",
            "full-dev configuration selection",
            "freeze",
            "hold-out",
        ],
        "limits": [
            "Five deliberately selected dev videos, not full dev.",
            "Classification F1 and mean mask IoU are conditional on matching.",
            "AP categories with no evaluable GT are excluded, not assigned zero.",
            "Reserved text names enter KL regularization, but no reserved labeled crops update weights.",
            "Source IDs are absent; near-duplicate/scene independence remains unverified.",
            "Only one seed and one synthetic box-jitter policy; no deployment claim.",
            "Raw data, checkpoints and some videos in the local transfer are truncated; originals remain on H200.",
        ],
    }
    write_json(out / "summary.json", summary)
    write_json(out / "sam_paired.json", pairs)
    write_json(
        out / "sources.json",
        {
            "note": "SHA256 values identify the unmodified imported sources; "
            "published summaries remove machine-specific paths.",
            "files": sources,
        },
    )
    rows = []
    for c in categories:
        cid = c["id"]
        row = {
            "id": cid,
            "name": c["name"],
            "reserved": cid in manifest["reserved_category_ids"],
        }
        for official_split in ("train", "val"):
            source = audit_categories[official_split][cid]
            row.update(
                {
                    f"official_{official_split}_{key}": source[key]
                    for key in ("videos", "instances")
                }
            )
        for split in ("train", "dev"):
            row.update(
                {
                    split + "_" + k: v
                    for r in preparation[split]["per_category"]
                    if r["id"] == cid
                    for k, v in r.items()
                    if k not in ("id", "reserved")
                }
            )
        rows.append(row)
    with (out / "category_support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary
