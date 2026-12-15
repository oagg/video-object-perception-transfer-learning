"""Synthetic CPU integration test; never presented as pretrained-model results."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
from cv_pipeline.common import load_config, read_json, write_json
from cv_pipeline.pipeline import run


def test_periodic_detection_keeps_id_and_discovers_late_object(tmp_path, monkeypatch):
    import cv_pipeline.models as backends

    class Dino:
        def __init__(self, c, cats):
            self.calls = 0
            self.revision = "fixture"
            self.groups = []

        def detect(self, image):
            ds = [
                {
                    "box": [0, 0, 3, 3],
                    "score": 0.9,
                    "class_scores": {"3": 0.9, "9": 0.1},
                }
            ]
            if self.calls:
                ds.append(
                    {
                        "box": [5, 5, 8, 8],
                        "score": 0.8,
                        "class_scores": {"3": 0.1, "9": 0.8},
                    }
                )
            self.calls += 1
            return ds

    class Clip:
        def __init__(self, c, cats):
            self.revision = "fixture"
            self.text = torch.eye(2)
            self.adapter = lambda x: x

        def features(self, crops):
            return torch.tensor([[1.0, 0.0]] * len(crops))

    class Video:
        def init_state(self, *a, **k):
            return {"obj_ids": [], "masks": {}}

        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
            yield (
                start_frame_idx,
                state["obj_ids"],
                torch.stack(
                    [
                        torch.tensor(state["masks"][i]).float() * 2 - 1
                        for i in state["obj_ids"]
                    ]
                )[:, None],
            )

        def add_new_mask(self, state, t, i, mask):
            if i not in state["obj_ids"]:
                state["obj_ids"].append(i)
            state["masks"][i] = mask

        def remove_object(self, state, i, need_output):
            state["obj_ids"].remove(i)
            state["masks"].pop(i)

    class ImagePredictor:
        def __init__(self, model):
            pass

        def set_image(self, im):
            self.shape = np.asarray(im).shape[:2]

        def predict(self, box, multimask_output):
            mask = np.zeros(self.shape, bool)
            x, y, x2, y2 = box.astype(int)
            mask[y:y2, x:x2] = True
            return mask[None], None, None

    monkeypatch.setattr(backends, "Dino", Dino)
    monkeypatch.setattr(backends, "Clip", Clip)
    monkeypatch.setattr(backends, "load_sam", lambda *a, **k: Video())
    module = types.ModuleType("sam2.sam2_image_predictor")
    module.SAM2ImagePredictor = ImagePredictor
    monkeypatch.setitem(sys.modules, "sam2", types.ModuleType("sam2"))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", module)
    config = Path(__file__).parents[1] / "configs/default.yaml"
    c = load_config(config)
    c["device"] = "cpu"
    c["paths"]["prepared"] = str(tmp_path / "prepared")
    c["paths"]["output"] = str(tmp_path / "runs")
    c["tracking"]["min_mask_pixels"] = 1
    c["models"]["sam_checkpoint"] = str(tmp_path / "base.pt")
    (tmp_path / "base.pt").write_bytes(b"fixture")
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(4):
        Image.fromarray(np.full((8, 8, 3), 127, np.uint8)).save(frames / f"{i}.jpg")
    ds = {
        "videos": [
            {
                "id": 1,
                "length": 4,
                "width": 8,
                "height": 8,
                "file_names": [f"{i}.jpg" for i in range(4)],
            }
        ]
    }
    write_json(
        tmp_path / "prepared/categories.json",
        [{"id": 3, "name": "bag"}, {"id": 9, "name": "person"}],
    )
    out = run(c, "external", "fixture", render=False, dataset=ds, frames_root=frames)
    tracks = read_json(out / "tracks.json")
    assert len(tracks) == 2
    assert all(tracks[0]["segmentations"])
    assert tracks[1]["segmentations"][:2] == [None, None]
    assert all(tracks[1]["segmentations"][2:])
    timing = read_json(out / "timings.json")
    assert [r["frame_index"] for r in timing if r["is_detection"]] == [0, 2]
    assert len(read_json(out / "predictions_dino.json")) == 2
    # Run the real evaluator and reporting code on this synthetic fixture.
    from cv_pipeline.evaluation import evaluate
    from cv_pipeline.geometry import encode_mask
    from cv_pipeline.reporting import report

    first = np.zeros((8, 8), bool)
    first[:3, :3] = True
    second = np.zeros((8, 8), bool)
    second[5:, 5:] = True
    ds["categories"] = [{"id": 3, "name": "bag"}, {"id": 9, "name": "person"}]
    ds["annotations"] = [
        {
            "id": 1,
            "video_id": 1,
            "category_id": 3,
            "segmentations": [encode_mask(first)] * 4,
        },
        {
            "id": 2,
            "video_id": 1,
            "category_id": 9,
            "segmentations": [None, None, encode_mask(second), encode_mask(second)],
        },
    ]
    reference = tmp_path / "reference.json"
    write_json(reference, ds)
    write_json(
        out / "evaluation_scope.json",
        {
            "split": "dev",
            "video_ids": [1],
            "partial_run": False,
            "annotation_file": str(reference),
        },
    )
    metrics = evaluate(c, out)
    assert metrics["variants"]["dino"]["video"]["AP"] == pytest.approx(1.0)
    assert metrics["variants"]["clip_masked"]["video"]["AP"] < 1.0
    assert metrics["detection"]["frames"] == 2
    report_path = report(out)
    assert (report_path / "comparison.csv").is_file()
    assert (report_path / "video_ap_ablation.png").is_file()

    # Native dev selection uses prepared references; no custom dataset override.
    c["data"]["val_frames"] = str(frames)
    write_json(tmp_path / "prepared/dev.json", ds)
    chosen = run(c, "dev", "selected", render=False, video_ids=[1])
    scope = read_json(chosen / "evaluation_scope.json")
    assert scope["video_ids"] == [1] and scope["partial_run"]
    assert scope["annotation_sha256"]
    for ids in ([999], [1, 1], []):
        with pytest.raises(ValueError):
            run(c, "dev", "invalid", render=False, video_ids=ids)
    with pytest.raises(ValueError, match="either"):
        run(c, "dev", "invalid", render=False, video_ids=[1], limit=1)
    with pytest.raises(ValueError, match="Holdout"):
        run(c, "holdout", "invalid", render=False, video_ids=[1])
    # A new run can move machines only if the reference content still matches.
    scope["annotation_file"] = str(tmp_path / "former-machine/dev.json")
    write_json(chosen / "evaluation_scope.json", scope)
    assert evaluate(c, chosen)["variants"]["dino"]["video"]["AP"] == pytest.approx(1.0)
    from cv_pipeline.comparison import compare_frame

    assert compare_frame(c, chosen, 1, 0).is_file()
    changed = read_json(chosen / "predictions_clip_masked.json")
    changed[0]["score"] = 0.01
    write_json(chosen / "predictions_clip_masked.json", changed)
    with pytest.raises(ValueError, match="ablation changed"):
        evaluate(c, chosen)
    write_json(tmp_path / "prepared/dev.json", dict(ds, annotations=[]))
    with pytest.raises(ValueError, match="annotations differ"):
        evaluate(c, chosen)
