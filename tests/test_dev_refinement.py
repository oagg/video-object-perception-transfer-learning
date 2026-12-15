import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pycocotools import mask as mu

spec = importlib.util.spec_from_file_location(
    "dev_refinement", Path(__file__).parents[1] / "scripts/refine_dev_predictions.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def rle(x):
    result = mu.encode(np.asfortranarray(x, dtype=np.uint8))
    result["counts"] = result["counts"].decode()
    return result


def test_temporal_iou_penalizes_nonoverlapping_frames():
    mask = rle(np.ones((4, 4)))
    assert module.temporal_rle_iou([mask, mask], [mask, None]) == pytest.approx(0.5)
    assert module.temporal_rle_iou([mask], [mask]) == pytest.approx(1)


def test_filter_keeps_real_nested_objects_and_deduplicates_identical_masks():
    big = rle(np.ones((4, 4)))
    small = np.zeros((4, 4))
    small[:2, :2] = 1
    tracks = [
        {
            "video_id": 1,
            "track_id": tid,
            "score": score,
            "segmentations": [mask],
            "category_id": tid,
        }
        for tid, score, mask in [(1, 0.8, big), (2, 0.7, big), (3, 0.6, rle(small))]
    ]
    kept, removed = module.refine(tracks, {(1, i): 3 for i in [1, 2, 3]}, dedup_iou=0.9)
    assert [p["track_id"] for p in kept] == [1, 3]
    assert removed[0]["kept_track_id"] == 1
    assert tracks[1]["category_id"] == 2  # Source labels/masks remain intact.


def test_support_filters_detection_hits_not_propagated_duration():
    tracks = [
        {"video_id": 1, "track_id": 1, "score": 0.7, "segmentations": [None] * 100},
        {"video_id": 1, "track_id": 2, "score": 0.4, "segmentations": [None] * 2},
    ]
    kept, _ = module.refine(tracks, {(1, 1): 1, (1, 2): 2}, threshold=0.4, min_events=2)
    assert [p["track_id"] for p in kept] == [2]


def test_holdout_rejected_before_creating_output(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "evaluation_scope.json").write_text(json.dumps({"split": "holdout"}))
    out = tmp_path / "output"
    monkeypatch.setattr(
        sys, "argv", ["refine", "--source", str(source), "--output", str(out)]
    )
    with pytest.raises(ValueError, match="Only dev"):
        module.main()
    assert not out.exists()


def test_candidate_export_is_separate_and_preserves_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    mask = rle(np.ones((4, 4)))
    values = {
        "evaluation_scope.json": {
            "split": "dev",
            "video_ids": [3],
            "partial_run": False,
            "annotation_file": "dev.json",
        },
        "complete.json": {"videos": 1},
        "config.json": {},
        "timings.json": [],
        "detections.json": [],
        "tracks_3.json": [{"video_id": 3, "track_id": 1, "detection_scores": [0.7]}],
        "predictions_clip_adapted.json": [
            {
                "video_id": 3,
                "track_id": 1,
                "score": 0.7,
                "category_id": 314,
                "segmentations": [mask],
            }
        ],
    }
    for name, value in values.items():
        (source / name).write_text(json.dumps(value))
    original = {p.name: p.read_bytes() for p in source.iterdir()}
    out = tmp_path / "candidates"
    monkeypatch.setattr(
        sys, "argv", ["refine", "--source", str(source), "--output", str(out)]
    )
    module.main()
    rows = json.loads((out / "summary.json").read_text())
    assert [r["kept_tracks"] for r in rows] == [1, 0, 1, 0]
    assert original == {p.name: p.read_bytes() for p in source.iterdir()}
    with pytest.raises(FileExistsError):
        module.main()
