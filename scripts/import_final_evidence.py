"""Validate an extracted private evidence bundle and publish portable snapshots.

No models, raw annotations or checkpoints are loaded. Originals remain untouched.
The internal SHA ledger proves transfer integrity, not independent correctness of
the upstream measurements. Run export_final_results.py on H200 first.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

RUNS = {"dev": "dev_compare_sam_clip", "holdout": "final_holdout"}
VARIANTS = ("dino", "clip_context", "clip_masked", "clip_adapted")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def validate(source):
    source = Path(source)
    ledger = read(source / "EVIDENCE_MANIFEST.json")
    for name, entry in ledger["files"].items():
        path = source / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe evidence path")
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError("Evidence must stay inside source")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Evidence digest mismatch: {name}")
    manifest = read(source / "data/prepared_100_v1/manifest.json")
    reserved = set(manifest["reserved_category_ids"])
    dev_ids = set(manifest["split_video_ids"]["dev"])
    holdout_ids = set(manifest["split_video_ids"]["holdout"])
    if dev_ids & holdout_ids:
        raise ValueError("Dev/holdout video overlap")
    for split in ("train", "dev"):
        samples = read(source / f"data/prepared_100_v1/{split}_samples.json")
        if any(r["category_id"] in reserved for r in samples):
            raise ValueError("Reserved labeled adaptation samples")
        if any(
            r["video_id"] not in manifest["split_video_ids"][split] for r in samples
        ):
            raise ValueError("Adaptation sample outside its split")
    frozen = read(source / "runs/exp100_v1/frozen.json")
    code = source / "src/cv_pipeline"
    code_hash = hashlib.sha256(
        "".join(
            str(p.relative_to(code)) + digest(p) for p in sorted(code.rglob("*.py"))
        ).encode()
    ).hexdigest()
    if code_hash != frozen["code_sha256"]:
        raise ValueError("Exported source differs from frozen source")
    for path, expected in frozen["files"].items():
        relative = path.split("/Proyecto_Final_CV/", 1)[-1]
        candidate = source / relative
        if candidate.is_file() and digest(candidate) != expected:
            raise ValueError(f"Frozen evidence changed: {relative}")
    reference = source / "runs/exp100_v1/dev_compare_sam_clip/config.json"
    if read(reference) != frozen["config"]:
        raise ValueError("Frozen config differs from dev reference")
    metrics = {}
    for split, run in RUNS.items():
        base = source / "runs/exp100_v1" / run
        scope = read(base / "evaluation_scope.json")
        measured = read(base / "metrics.json")
        expected = set(manifest["split_video_ids"][split])
        if (
            scope["split"] != split
            or scope["partial_run"]
            or len(scope["video_ids"]) != len(expected)
            or set(scope["video_ids"]) != expected
            or measured["scope"] != scope
        ):
            raise ValueError("Incomplete/mismatched evaluation scope")
        if read(base / "config.json") != frozen["config"]:
            raise ValueError("Final run configuration differs from freeze")
        versions = read(base / "model_versions.json")
        if versions["code_sha256"] != code_hash:
            raise ValueError("Final run source provenance differs")
        for key in (
            "categories_sha256",
            "sam_checkpoint_sha256",
            "sam_adapted_sha256",
            "clip_adapter_sha256",
        ):
            if versions[key] != read(reference.parent / "model_versions.json")[key]:
                raise ValueError("Final run model/catalog differs from dev")
        baseline = measured["variants"]["dino"]["classification"]

        def geometry(c):
            return [
                (
                    r["video_id"],
                    r["annotation_id"],
                    r["predicted_track_id"],
                    r["temporal_iou"],
                )
                for r in c["matched_pairs"]
            ]

        for variant in VARIANTS:
            c = measured["variants"][variant]["classification"]
            if (
                geometry(c) != geometry(baseline)
                or c["geometric_support"] != baseline["geometric_support"]
            ):
                raise ValueError(
                    "Classifier comparisons do not share matching geometry"
                )
        metrics[split] = measured
    return ledger, frozen, metrics


def publish(source, root):
    source, root = Path(source), Path(root)
    ledger, frozen, metrics = validate(source)
    out = root / "results/observed"
    summary = read(out / "summary.json")
    summary["schema_version"] = 2
    summary["status"] = "measured_full_dev_and_frozen_holdout"
    summary["pending"] = [
        "Independent scene/duplicate audit",
        "Training-seed variance",
        "External deployment validation",
    ]
    summary["limits"] = [
        x
        for x in summary["limits"]
        if not x.startswith(("Five deliberately", "Raw data, checkpoints"))
    ]
    limit = "Full checkpoints/raw annotations/predictions were not exported; hashes of absent files are recorded rather than locally reverified."
    if limit not in summary["limits"]:
        summary["limits"].append(limit)
    summary["clip"] = read(source / "runs/exp100_v1/clip_adapt/complete.json")
    final = {
        "frozen_code_sha256": frozen["code_sha256"],
        "reference_run": "runs/exp100_v1/dev_compare_sam_clip",
        "validation": {
            "transfer_files_verified": len(ledger["files"]),
            "full_split_membership": True,
            "reserved_labeled_adaptation_samples": 0,
            "matched_geometry_shared": True,
            "frozen_code_and_final_model_provenance": True,
            "note": "Checkpoints, raw annotations, full predictions and external SAM source were not transferred; their recorded hashes are retained, not locally reverified.",
        },
        "splits": {},
    }
    categories = read(source / "data/prepared_100_v1/categories.json")
    rows = []
    for split, value in metrics.items():
        snapshot = json.loads(json.dumps(value))
        snapshot["scope"]["annotation_file"] = f"data/prepared_100_v1/{split}.json"
        write(out / f"{split}_metrics.json", snapshot)
        final["splits"][split] = {
            "videos": len(value["scope"]["video_ids"]),
            "variants": {
                v: {
                    "AP": r["video"]["AP"],
                    "base_AP": r["video"]["adaptation_base_AP"],
                    "reserved_AP": r["video"]["adaptation_reserved_AP"],
                    **{
                        k: r["classification"][k]
                        for k in (
                            "matched_macro_f1",
                            "track_coverage",
                            "matched_tracks",
                            "ground_truth_tracks",
                            "predicted_tracks",
                            "unmatched_predictions",
                        )
                    },
                }
                for v, r in value["variants"].items()
            },
        }
        for category in categories:
            cid = str(category["id"])
            rows.append(
                {
                    "split": split,
                    "id": cid,
                    "name": category["name"],
                    "reserved": int(cid) in summary["catalog"]["reserved_ids"],
                    **value["evaluated_category_support"][cid],
                    **{
                        v + "_AP": value["variants"][v]["video"]["per_category_AP"].get(
                            cid
                        )
                        for v in VARIANTS
                    },
                }
            )
    with (out / "final_category_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary["final"] = final
    write(out / "summary.json", summary)
    write(out / "final_summary.json", final)
    write(
        out / "final_sources.json",
        {
            "created_utc": ledger["created_utc"],
            "files": ledger["files"],
            "code_sha256": frozen["code_sha256"],
        },
    )
    write(
        out / "clip_training.json",
        {
            "selection": summary["clip"],
            "history": list(
                csv.DictReader(
                    (source / "runs/exp100_v1/clip_adapt/history.csv").open()
                )
            ),
        },
    )
    for run, dest in (("sam_dev_5_diverse", "sam_pilot_metrics.json"),):
        value = read(source / f"runs/exp100_v1/{run}/metrics.json")
        value["scope"]["annotation_file"] = "data/prepared_100_v1/dev.json"
        write(out / dest, value)
    asset = (
        source
        / "runs/exp100_v1/sam_dev_5_diverse/report/comparison_video_606_frame_8.png"
    )
    if asset.exists():
        shutil.copyfile(asset, root / "docs/assets/comparison_four_classifiers.png")
    return final["validation"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Private extracted evidence directory"
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    print(json.dumps(publish(args.source, args.root), indent=2))
