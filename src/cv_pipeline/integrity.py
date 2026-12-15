"""Structural checks for transferred artifacts; no inference or hold-out metrics."""

import zipfile
from collections import Counter
from pathlib import Path

from .common import read_json, sha256


def checkpoint_integrity(path, expected_sha256=None):
    path = Path(path)
    if not path.is_file():
        return {"ok": False, "error": "missing", "path": str(path)}
    result = {"path": str(path), "bytes": path.stat().st_size}
    try:
        # Pinned SAM/PyTorch use zip checkpoints. Validate the central directory
        # and CRCs without unpickling executable objects or loading tensors.
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"CRC failed: {bad}")
            if not any(n.endswith("data.pkl") for n in archive.namelist()):
                raise ValueError("Not a PyTorch state archive")
        result["sha256"] = sha256(path)
        if expected_sha256 and result["sha256"] != expected_sha256:
            raise ValueError("SHA256 does not match the recorded checkpoint")
        result["ok"] = True
    except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        result.update(ok=False, error=f"Incomplete/corrupt checkpoint: {exc}")
    return result


def verify_prepared(c, include_media=False):
    """Check manifest, sample hashes, labels and references in the current copy.

    holdout.json is inspected for structural membership only, never evaluated.
    Explicit source IDs are a diagnostic; absent IDs do not prove independence.
    """
    p = Path(c["paths"]["prepared"])
    checks = []

    def check(name, ok, detail=None):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))

    def load(path):
        try:
            value = read_json(path)
            check(str(Path(path).name), True)
            return value
        except (OSError, ValueError) as exc:
            check(str(Path(path).name), False, str(exc))
            return None

    manifest = load(p / "manifest.json")
    categories = load(p / "categories.json")
    if not manifest or not categories:
        return {"ready": False, "checks": checks}
    ids = [x["id"] for x in categories]
    reserved = set(manifest["reserved_category_ids"])
    base = set(ids) - reserved
    check("catalog_matches_manifest", ids == manifest["category_ids"])
    configured = c["data"].get("category_ids")
    check("configured_catalog", configured is None or configured == ids)
    check("configured_reserved", set(c["data"]["reserved_category_ids"]) == reserved)
    dev_ids = set(manifest["split_video_ids"]["dev"])
    hold_ids = set(manifest["split_video_ids"]["holdout"])
    check("dev_holdout_disjoint", not dev_ids & hold_ids)
    datasets = {s: load(p / f"{s}.json") for s in ("train", "dev", "holdout")}
    source_sets = {}
    for split, ds in datasets.items():
        if ds is None:
            continue
        from .data import validate_dataset

        try:
            validate_dataset(ds)
            check(f"{split}_structure", True)
        except (ValueError, KeyError, TypeError) as exc:
            check(f"{split}_structure", False, str(exc))
        check(f"{split}_catalog", ds.get("categories") == categories)
        digest = manifest.get("prepared_sha256", {}).get(split)
        if digest:
            check(f"{split}_prepared_hash", sha256(p / f"{split}.json") == digest)
        v_ids = {v["id"] for v in ds["videos"]}
        check(f"{split}_membership", v_ids == set(manifest["split_video_ids"][split]))
        source_sets[split] = set()
        for v in ds["videos"]:
            for key in ("source_video_id", "youtube_id", "url", "flickr_url"):
                if v.get(key) and str(v[key]).strip():
                    source_sets[split].add(str(v[key]))
                    break
    for a, b in (("train", "dev"), ("train", "holdout"), ("dev", "holdout")):
        if a in source_sets and b in source_sets:
            check(
                f"{a}_{b}_explicit_sources_disjoint",
                not source_sets[a] & source_sets[b],
            )
    distribution = {}
    for split in ("train", "dev"):
        file = p / f"{split}_samples.json"
        rows = load(file)
        if rows is None:
            continue
        counts = Counter(r["category_id"] for r in rows)
        check(f"{split}_no_reserved_labels", not set(counts) & reserved)
        check(f"{split}_known_labels", set(counts) <= base)
        check(
            f"{split}_unique_rows",
            len(rows)
            == len(
                {(r["video_id"], r["annotation_id"], r["frame_index"]) for r in rows}
            ),
        )
        expected = manifest.get("sample_sha256", {}).get(split)
        if expected:
            check(f"{split}_sample_hash", sha256(file) == expected)
        distribution[split] = {
            "samples": len(rows),
            "represented_categories": len(counts),
            "missing_base_categories": sorted(base - counts.keys()),
            "per_category": dict(sorted(counts.items())),
        }
        ds = datasets[split]
        if ds is not None:
            annotations = {a["id"]: a for a in ds["annotations"]}
            videos = {v["id"]: v for v in ds["videos"]}
            references_ok = True
            for r in rows:
                a, v = annotations.get(r["annotation_id"]), videos.get(r["video_id"])
                t = r["frame_index"]
                if (
                    not a
                    or not v
                    or a["video_id"] != r["video_id"]
                    or a["category_id"] != r["category_id"]
                    or a.get("iscrowd", 0)
                    or not 0 <= t < v["length"]
                    or not a["segmentations"][t]
                ):
                    references_ok = False
                    break
            check(f"{split}_sample_references", references_ok)
            if split == "train":
                check(
                    "train_annotations_no_reserved",
                    not any(a["category_id"] in reserved for a in ds["annotations"]),
                )
            if include_media:
                from .data import frame_path

                root = c["data"]["train_frames" if split == "train" else "val_frames"]
                missing = []
                for v in ds["videos"]:
                    for name in v["file_names"]:
                        try:
                            frame_path(root, name)
                        except FileNotFoundError:
                            if len(missing) < 10:
                                missing.append(name)
                check(f"{split}_media", not missing, missing)
    for split, expected in manifest["source_hashes"].items():
        path = Path(c["data"][split + "_annotations"])
        check(
            f"{split}_original_annotations_hash",
            path.is_file() and sha256(path) == expected,
        )
    if "train" in distribution:
        check(
            "all_base_classes_in_train",
            not distribution["train"]["missing_base_categories"],
        )
    return {
        "ready": all(x["ok"] for x in checks),
        "checks": checks,
        "distribution": distribution,
        "explicit_source_ids": {s: len(v) for s, v in source_sets.items()},
        "warning": "Disjoint IDs do not prove scene independence. Original LV-VIS IDs "
        "are namespaced by official split. Background may contain reserved classes.",
    }


def verify_experiment(c, include_media=False):
    report = verify_prepared(c, include_media)
    report["checkpoints"] = {}
    for key in ("sam_checkpoint", "sam_adapted", "clip_adapter"):
        if c["models"].get(key):
            report["checkpoints"][key] = checkpoint_integrity(
                c["models"][key],
                c["models"].get("sam_checkpoint_sha256")
                if key == "sam_checkpoint"
                else None,
            )
    report["ready"] = report["ready"] and all(
        r["ok"] for r in report["checkpoints"].values()
    )
    return report
