import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "dev_confidence", Path(__file__).parents[1] / "scripts/audit_dev_confidence.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_confidence_reproduces_label_and_is_stable_to_offset():
    values = [[0.2, 0.3, 0.1], [0.2, 0.4, 0.1]]
    a = module.confidence(values, [10, 20, 30], 20)
    b = module.confidence(np.asarray(values) + 1000, [10, 20, 30], 20)
    assert a["temporal_agreement"] == 1
    assert a["clip_relative_score"] == pytest.approx(b["clip_relative_score"])
    with pytest.raises(ValueError, match="saved label"):
        module.confidence(values, [10, 20, 30], 10)


def test_reranking_changes_only_score_without_filtering_or_mutating_source():
    predictions = [
        {
            "video_id": 1,
            "track_id": 1,
            "score": 0.36,
            "category_id": 20,
            "segmentations": [None],
        }
    ]
    features = {(1, 1): {"clip_relative_score": 0.81}}
    result = module.rescore(predictions, features, "joint")
    assert result[0]["score"] == pytest.approx(0.54)
    assert predictions[0]["score"] == 0.36
    assert {k: v for k, v in result[0].items() if k != "score"} == {
        k: v for k, v in predictions[0].items() if k != "score"
    }
    assert module.rescore(predictions, features, "baseline") == predictions


def test_nonfinite_or_empty_evidence_fails():
    for evidence in [[], [[float("nan"), 1.0]], [[1.0]]]:
        with pytest.raises(ValueError):
            module.confidence(evidence, [1, 2], 1)


def test_box_matching_is_class_independent_and_does_not_invent_overlap():
    actual = module.boxes_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30]])
    assert actual.tolist() == [[1.0, 0.0]]


def test_offline_renderer_preserves_predictions_and_records_scope(
    tmp_path, monkeypatch
):
    import cv2
    from pycocotools import mask as mu

    renderer_spec = importlib.util.spec_from_file_location(
        "saved_renderer", Path(__file__).parents[1] / "scripts/render_saved_pipeline.py"
    )
    renderer = importlib.util.module_from_spec(renderer_spec)
    renderer_spec.loader.exec_module(renderer)
    monkeypatch.setattr(renderer.shutil, "which", lambda _: None)
    source, prepared, frames = [
        tmp_path / name for name in ["source", "prepared", "frames"]
    ]
    for folder in [source, prepared, frames]:
        folder.mkdir()
    for name in ["00000.jpg", "00001.jpg"]:
        cv2.imwrite(str(frames / name), np.full((32, 32, 3), 150, np.uint8))
    dataset = {
        "videos": [{"id": 3, "length": 2, "file_names": ["00000.jpg", "00001.jpg"]}],
        "categories": [{"id": 314, "name": "cup"}],
    }
    (prepared / "dev.json").write_text(json.dumps(dataset))
    seg = mu.encode(np.asfortranarray(np.ones((32, 32)), dtype=np.uint8))
    seg["counts"] = seg["counts"].decode()
    config = {
        "paths": {"prepared": str(prepared)},
        "data": {"val_frames": str(frames), "fps": 5},
        "detector": {"every_n_frames": 2},
    }
    values = {
        "complete.json": {},
        "config.json": config,
        "evaluation_scope.json": {
            "split": "dev",
            "video_ids": [3],
            "annotation_sha256": renderer.digest(prepared / "dev.json"),
        },
        "predictions_clip_adapted.json": [
            {
                "video_id": 3,
                "track_id": 1,
                "category_id": 314,
                "score": 0.5,
                "segmentations": [seg, seg],
            }
        ],
        "detections.json": [
            {
                "video_id": 3,
                "frame_index": 0,
                "box": [0, 0, 32, 32],
                "class_scores": {"314": 0.5},
                "score": 0.5,
            }
        ],
    }
    for name, value in values.items():
        (source / name).write_text(json.dumps(value))
    prediction_before = (source / "predictions_clip_adapted.json").read_bytes()
    output = tmp_path / "review.mp4"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "renderer",
            "--source",
            str(source),
            "--video-id",
            "3",
            "--output",
            str(output),
        ],
    )
    renderer.main()
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["frames"] == 2
    assert manifest["prediction_filtering"] is False
    assert manifest["new_inference"] is False
    assert manifest["track_labels"][0]["name"] == "cup"
    assert prediction_before == (source / "predictions_clip_adapted.json").read_bytes()
    assert output.is_file() and output.with_suffix(".png").is_file()
