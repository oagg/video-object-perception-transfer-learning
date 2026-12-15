"""Evidence export preserves runs and rejects incomplete or partial final metrics."""

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest


def exporter():
    path = Path(__file__).parents[1] / "scripts/export_final_results.py"
    spec = importlib.util.spec_from_file_location("cv_evidence_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(root):
    def write(relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    write(
        "data/prepared_100_v1/manifest.json",
        {"split_video_ids": {"dev": [1], "holdout": [2]}},
    )
    write(
        "runs/exp100_v1/frozen.json",
        {"reference_run": str(root / "runs/exp100_v1/dev_compare_sam_clip")},
    )
    for name, split, ids in (
        ("dev_compare_sam_clip", "dev", [1]),
        ("final_holdout", "holdout", [2]),
    ):
        prefix = f"runs/exp100_v1/{name}"
        scope = {"split": split, "partial_run": False, "video_ids": ids}
        write(f"{prefix}/complete.json", {})
        write(f"{prefix}/evaluation_scope.json", scope)
        write(
            f"{prefix}/metrics.json",
            {"scope": scope, "variants": {v: {} for v in exporter().VARIANTS}},
        )
        write(f"{prefix}/predictions_clip_adapted.json", {"must_not_export": True})
    write("data/lvvis/train_instances.json", {"must_not_export": True})
    write("runs/exp100_v1/clip_adapt/best.pt", {"must_not_export": True})
    write("runs/exp100_v1/crop_features/train.npz", {"must_not_export": True})


def test_export_excludes_weights_data_arrays_and_verifies_every_included_file(tmp_path):
    fixture(tmp_path)
    source = tmp_path / "runs/exp100_v1/final_holdout/metrics.json"
    before = source.read_bytes()
    module = exporter()
    result = module.export(tmp_path, include_visuals=False)
    with zipfile.ZipFile(result["archive"]) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("EVIDENCE_MANIFEST.json"))
        assert "runs/exp100_v1/final_holdout/metrics.json" in manifest["files"]
        assert not any(
            name.endswith((".pt", ".npz"))
            or "predictions_" in name
            or "data/lvvis/" in name
            for name in archive.namelist()
        )
        for name, expected in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected["sha256"]
    assert source.read_bytes() == before
    with pytest.raises(FileExistsError):
        module.export(tmp_path)


def test_export_refuses_partial_or_mismatched_holdout(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "runs/exp100_v1/final_holdout/metrics.json"
    metrics = json.loads(path.read_text())
    metrics["scope"]["partial_run"] = True
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="partial"):
        exporter().export(tmp_path)
    assert not (tmp_path / "dist/experiment_100_final_evidence.zip").exists()
