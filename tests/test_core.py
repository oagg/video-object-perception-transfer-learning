import copy

import numpy as np
import pytest
from PIL import Image

from cv_pipeline.common import write_json
from cv_pipeline.data import Samples, prepare, validate_dataset
from cv_pipeline.evaluation import official_video_ap, trajectory_diagnostics
from cv_pipeline.geometry import (
    crop_instance,
    decode_mask,
    encode_mask,
    make_prompt_groups,
    match_masks,
    merge_detections,
    temporal_iou,
)
from cv_pipeline.pipeline import export_predictions


def square(x=1):
    m = np.zeros((8, 8), dtype=bool)
    m[1:4, x : x + 3] = True
    return m


def dataset():
    m = encode_mask(square())
    return {
        "videos": [
            {
                "id": 1,
                "file_names": ["1/0.jpg", "1/1.jpg"],
                "length": 2,
                "height": 8,
                "width": 8,
            }
        ],
        "categories": [{"id": 3, "name": "bag"}, {"id": 9, "name": "person"}],
        "annotations": [
            {
                "id": 1,
                "video_id": 1,
                "category_id": 3,
                "iscrowd": 0,
                "segmentations": [m, m],
            }
        ],
    }


def prediction(cid=3):
    return [
        {
            "video_id": 1,
            "category_id": cid,
            "score": 0.9,
            "segmentations": [encode_mask(square())] * 2,
        }
    ]


def test_rle_round_trip():
    m = square()
    assert np.array_equal(decode_mask(encode_mask(m), 8, 8), m)
    assert not decode_mask(None, 8, 8).any()


def test_temporal_iou_penalizes_false_presence():
    m = encode_mask(square())
    assert temporal_iou([m, m], [m, None], 8, 8) == 0.5
    with pytest.raises(ValueError):
        temporal_iou([m], [m, m], 8, 8)


def test_assignment_is_one_to_one_and_gated():
    matches, new = match_masks({7: square(), 9: square(4)}, [square(4), square()], 0.5)
    assert matches == {0: 9, 1: 7}
    assert new == []
    matches, new = match_masks({7: square()}, [np.ones((8, 8), bool)], 0.5)
    assert not matches and new == [0]


def test_crop_preserves_alignment():
    im = Image.fromarray(np.full((8, 8, 3), 255, np.uint8))
    mask = square()
    crop = crop_instance(im, mask, 0.4, True, (0, 0, 0))
    assert np.asarray(crop).min() == 0 and np.asarray(crop).max() == 255
    assert crop_instance(im, np.zeros((8, 8), bool)) is None


class Tokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [0] * (len(text.split()) + 2)}


def test_token_groups_account_for_special_tokens():
    cats = [
        {"id": 1, "name": "red bag"},
        {"id": 2, "name": "person"},
        {"id": 3, "name": "blue chair"},
    ]
    groups = make_prompt_groups(cats, Tokenizer(), 5)
    assert len(groups) == 2
    assert all(len(Tokenizer()(text)["input_ids"]) <= 5 for text, _ in groups)
    assert [cid for _, spans in groups for _, _, cid in spans] == [1, 2, 3]
    with pytest.raises(ValueError):
        make_prompt_groups([{"id": 1, "name": "too many words here"}], Tokenizer(), 3)


def test_nms_retains_class_evidence():
    ds = [
        {"box": [1, 1, 4, 4], "score": 0.9, "class_scores": {"3": 0.9}},
        {"box": [1, 1, 4, 4], "score": 0.8, "class_scores": {"9": 0.8}},
    ]
    out = merge_detections(ds, 0.5, 10)
    assert len(out) == 1 and set(out[0]["class_scores"]) == {"3", "9"}


def test_official_video_ap_perfect():
    r = official_video_ap(dataset(), prediction())
    assert r["AP"] == pytest.approx(1.0)


def test_official_video_ap_wrong_class_and_empty():
    assert official_video_ap(dataset(), prediction(9))["AP"] == 0
    assert official_video_ap(dataset(), [])["AP"] == 0


def test_official_video_ap_counts_missing_half():
    p = prediction()
    p[0]["segmentations"][1] = None
    r = official_video_ap(dataset(), p)
    assert r["AP50"] == pytest.approx(1.0)
    assert r["AP75"] == 0
    assert r["AP"] == pytest.approx(0.1)


def test_classification_matches_geometry_not_labels():
    r = trajectory_diagnostics(dataset(), prediction(9))
    assert r["track_coverage"] == 1 and r["matched_accuracy"] == 0


def test_prediction_length_rejected():
    p = prediction()
    p[0]["segmentations"].pop()
    with pytest.raises(ValueError):
        official_video_ap(dataset(), p)


def test_ablation_preserves_tracks_and_ranking():
    track = {
        "video_id": 1,
        "track_id": 1,
        "segmentations": [encode_mask(square())],
        "detection_scores": [0.8, 0.6],
        "evidence": {"dino": [[0.9, 0.1]], "clip_masked": [[0.2, 0.8]]},
    }
    cats = dataset()["categories"]
    a = export_predictions([track], cats, "dino")[0]
    b = export_predictions([track], cats, "clip_masked")[0]
    assert a["category_id"] != b["category_id"]
    assert a["score"] == b["score"] and a["segmentations"] == b["segmentations"]


def test_prepare_keeps_videos_disjoint_and_reserved_out(tmp_path):
    ds = dataset()
    val = copy.deepcopy(ds)
    val["videos"] = []
    val["annotations"] = []
    for i in range(4):
        v = copy.deepcopy(ds["videos"][0])
        v["id"] = i + 1
        val["videos"].append(v)
        a = copy.deepcopy(ds["annotations"][0])
        a.update(id=i + 1, video_id=i + 1)
        val["annotations"].append(a)
    ds["annotations"].append(dict(ds["annotations"][0], id=99, category_id=9))
    write_json(tmp_path / "train.json", ds)
    write_json(tmp_path / "val.json", val)
    c = {
        "seed": 42,
        "paths": {"prepared": str(tmp_path / "prepared")},
        "data": {
            "train_annotations": str(tmp_path / "train.json"),
            "val_annotations": str(tmp_path / "val.json"),
            "category_ids": None,
            "reserved_category_ids": [9],
            "dev_fraction": 0.5,
            "sample_stride": 1,
            "max_train_samples": 20,
            "max_dev_samples": 20,
        },
    }
    c["preparation"] = {
        "policy": "per_category_round_robin_videos_then_instances_without_replacement",
        "train_quota_per_category": 1,
        "dev_quota_per_category": 1,
    }
    m = prepare(c)
    from cv_pipeline.common import read_json

    assert m["sample_counts"] == {"train": 1, "dev": 1}
    from cv_pipeline.integrity import verify_prepared

    assert verify_prepared(c)["ready"]
    dev_path = tmp_path / "prepared/dev.json"
    dev_data = read_json(dev_path)
    dev_data["annotations"][0]["segmentations"] = [None, None]
    write_json(dev_path, dev_data)
    assert not verify_prepared(c)["ready"]
    assert not any(
        a["category_id"] == 9
        for a in read_json(tmp_path / "prepared/train.json")["annotations"]
    )
    assert len(read_json(tmp_path / "prepared/categories.json")) == 2
    assert set(m["split_video_ids"]["dev"]).isdisjoint(m["split_video_ids"]["holdout"])
    assert len(m["split_video_ids"]["dev"]) == 2
    with pytest.raises(FileExistsError):
        prepare(c)
    with pytest.raises(ValueError):
        Samples(c, "holdout")


def test_validate_rejects_misaligned_annotations():
    ds = dataset()
    ds["annotations"][0]["segmentations"].pop()
    with pytest.raises(ValueError):
        validate_dataset(ds)
