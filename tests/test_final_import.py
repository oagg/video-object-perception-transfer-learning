"""A consistent ledger must not conceal leakage or changed matching geometry."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def importer():
    path = Path(__file__).parents[1] / "scripts/import_final_evidence.py"
    spec = importlib.util.spec_from_file_location("final_evidence_import", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def put(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def seal(root):
    entries = {
        str(p.relative_to(root)): {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in root.rglob("*")
        if p.is_file() and p.name != "EVIDENCE_MANIFEST.json"
    }
    put(root, "EVIDENCE_MANIFEST.json", {"files": entries})


def fixture(root):
    put(
        root,
        "data/prepared_100_v1/manifest.json",
        {
            "reserved_category_ids": [2],
            "split_video_ids": {"train": [1], "dev": [3], "holdout": [4]},
        },
    )
    for split, vid in (("train", 1), ("dev", 3)):
        put(
            root,
            f"data/prepared_100_v1/{split}_samples.json",
            [{"video_id": vid, "category_id": 1}],
        )
    code = root / "src/cv_pipeline/__init__.py"
    code.parent.mkdir(parents=True)
    code.write_text("# frozen source\n")
    digest = hashlib.sha256(
        ("__init__.py" + hashlib.sha256(code.read_bytes()).hexdigest()).encode()
    ).hexdigest()
    versions = {
        "code_sha256": digest,
        **{
            k: "same-recorded-hash"
            for k in (
                "categories_sha256",
                "sam_checkpoint_sha256",
                "sam_adapted_sha256",
                "clip_adapter_sha256",
            )
        },
    }
    put(
        root,
        "runs/exp100_v1/frozen.json",
        {"config": {"seed": 42}, "code_sha256": digest, "files": {}},
    )
    for split, run in importer().RUNS.items():
        base = f"runs/exp100_v1/{run}"
        scope = {
            "split": split,
            "partial_run": False,
            "video_ids": [3 if split == "dev" else 4],
        }
        c = {
            "matched_pairs": [
                {
                    "video_id": scope["video_ids"][0],
                    "annotation_id": 1,
                    "predicted_track_id": 2,
                    "temporal_iou": 0.9,
                }
            ],
            "geometric_support": [],
        }
        put(root, f"{base}/evaluation_scope.json", scope)
        put(
            root,
            f"{base}/metrics.json",
            {
                "scope": scope,
                "variants": {v: {"classification": c} for v in importer().VARIANTS},
            },
        )
        put(root, f"{base}/config.json", {"seed": 42})
        put(root, f"{base}/model_versions.json", versions)
    seal(root)


def test_import_checks_frozen_source_beyond_transfer_ledger(tmp_path):
    fixture(tmp_path)
    assert importer().validate(tmp_path)[2]["holdout"]["scope"]["video_ids"] == [4]
    (tmp_path / "src/cv_pipeline/__init__.py").write_text("# source changed\n")
    seal(tmp_path)
    with pytest.raises(ValueError, match="frozen source"):
        importer().validate(tmp_path)


def test_import_rejects_reserved_samples_even_with_consistent_ledger(tmp_path):
    fixture(tmp_path)
    put(
        tmp_path,
        "data/prepared_100_v1/train_samples.json",
        [{"video_id": 1, "category_id": 2}],
    )
    seal(tmp_path)
    with pytest.raises(ValueError, match="Reserved"):
        importer().validate(tmp_path)


def test_import_rejects_relabeling_comparison_with_changed_geometry(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "runs/exp100_v1/final_holdout/metrics.json"
    value = json.loads(path.read_text())
    value["variants"]["clip_adapted"]["classification"]["matched_pairs"][0][
        "predicted_track_id"
    ] = 999
    path.write_text(json.dumps(value))
    seal(tmp_path)
    with pytest.raises(ValueError, match="matching geometry"):
        importer().validate(tmp_path)
