"""Negative controls for leakage, provenance, geometry and conservative selection."""

from pathlib import Path

import numpy as np
import pytest

from cv_pipeline.common import load_config, read_json, sha256, write_json
from cv_pipeline.data import stratified_samples
from cv_pipeline.evidence import paired_sam
from cv_pipeline.integrity import checkpoint_integrity
from cv_pipeline.workflow import Workflow


def test_sampling_balances_videos_and_instances_without_replacement():
    rows = [
        dict(category_id=3, video_id=v, annotation_id=a, frame_index=t)
        for v, a in [(1, 10), (1, 11), (2, 20)]
        for t in range(100)
    ]
    rows += [dict(category_id=9, video_id=3, annotation_id=30, frame_index=0)]
    picked = stratified_samples(rows, {3}, 12, 42)
    assert len(picked) == 12
    assert sum(r["video_id"] == 1 for r in picked) == 6
    assert sum(r["annotation_id"] == 10 for r in picked) == 3
    assert len({(r["annotation_id"], r["frame_index"]) for r in picked}) == 12
    assert picked == stratified_samples(rows, {3}, 12, 42)
    assert not any(r["category_id"] == 9 for r in picked)


def test_paired_analysis_rejects_mismatched_or_duplicate_samples():
    before = [
        dict(video_id=i, annotation_id=i, frame_index=0, prompt=p, iou=0.5)
        for i in (1, 2)
        for p in ("oracle", "perturbed")
    ]
    after = [dict(r, iou=0.6) for r in before]
    result = paired_sam(before, after, replicates=50)
    assert result["perturbed"]["mean_iou_delta"] == pytest.approx(0.1)
    assert result["oracle"]["videos"] == 2
    with pytest.raises(ValueError):
        paired_sam(before, after[:-1])
    with pytest.raises(ValueError):
        paired_sam(before + [before[0]], after)


def test_incomplete_json_has_actionable_error(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text('{"annotations": [')
    with pytest.raises(ValueError, match="truncated JSON"):
        read_json(p)


def test_zip_checkpoint_integrity_detects_truncation_and_wrong_hash(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "checkpoint.pt"
    torch.save({"decoder": {"weight": torch.ones(3)}}, p)
    assert checkpoint_integrity(p)["ok"]
    assert not checkpoint_integrity(p, "wrong")["ok"]
    p.write_bytes(p.read_bytes()[:100])
    assert not checkpoint_integrity(p)["ok"]


def test_notebook_helper_dry_run_never_starts_a_process(tmp_path, monkeypatch):
    for name in ("CV_PROJECT_ROOT", "CV_GPU_UUID", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "pyproject.toml").write_text("[project]")
    (tmp_path / "src/cv_pipeline").mkdir(parents=True)
    w = Workflow(tmp_path, python="/not/used")
    monkeypatch.setattr(
        "subprocess.Popen", lambda *a, **k: pytest.fail("Unexpected job")
    )
    assert w.cli("train-sam", "--name", "unused") is None
    with pytest.raises(RuntimeError, match="GPU"):
        w.cli("train-sam", "--name", "unused", execute=True, gpu=True)


def _feature_fixture(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import cv_pipeline.training as training
    from cv_pipeline.models import ResidualAdapter

    class FakeClip:
        def __init__(self, c, cats, load_adapter=False):
            self.device = "cpu"
            self.revision = "fixture"
            self.model = torch.nn.Linear(2, 2).requires_grad_(False)
            self.adapter = ResidualAdapter(2, 2)
            self.text = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])

    monkeypatch.setattr(training, "Clip", FakeClip)
    c = load_config(Path(__file__).parents[1] / "configs/default.yaml")
    c["device"] = "cpu"
    c["models"]["clip"] = "fixture"
    c["models"]["sam_adapted"] = None
    c["models"]["sam_checkpoint"] = str(tmp_path / "sam.pt")
    (tmp_path / "sam.pt").write_bytes(b"fake base hash only")
    c["paths"] = {
        "prepared": str(tmp_path / "prepared"),
        "output": str(tmp_path / "runs"),
    }
    c["data"]["reserved_category_ids"] = [9]
    c["training"]["clip"].update(epochs=1, batch_size=2, lr=0.0, adapter_hidden=2)
    prepared = Path(c["paths"]["prepared"])
    cache = tmp_path / "cache"
    cache.mkdir()
    write_json(prepared / "manifest.json", {"fixture": True})
    write_json(
        prepared / "categories.json",
        [{"id": 3, "name": "a"}, {"id": 4, "name": "b"}, {"id": 9, "name": "reserved"}],
    )
    for split in ("train", "dev"):
        rows = [
            dict(
                video_id=1,
                annotation_id=i,
                frame_index=0,
                category_id=cid,
                prediction_valid=True,
            )
            for i, cid in enumerate([3, 4])
        ]
        write_json(prepared / f"{split}_samples.json", rows)
        write_json(cache / f"{split}_rows.json", rows)
        x = np.array([[0, 1], [1, 0]], dtype=np.float32)
        np.savez(
            cache / f"{split}.npz",
            labels=np.array([3, 4]),
            prediction_valid=np.ones(2, dtype=bool),
            gt_masked=x,
            gt_context=x,
            pred_masked=x,
            pred_context=x,
        )
    meta = {
        "clip_model": "fixture",
        "clip_revision": "fixture",
        "manifest_sha256": sha256(prepared / "manifest.json"),
        "categories_sha256": sha256(prepared / "categories.json"),
        "sample_sha256": {
            s: sha256(prepared / f"{s}_samples.json") for s in ("train", "dev")
        },
        "feature_sha256": {s: sha256(cache / f"{s}.npz") for s in ("train", "dev")},
        "row_sha256": {s: sha256(cache / f"{s}_rows.json") for s in ("train", "dev")},
        "sam_checkpoint_sha256": sha256(tmp_path / "sam.pt"),
        "sam_adapted_sha256": None,
        "crop_margin": c["classification"]["crop_margin"],
        "background": c["classification"]["background"],
        "box_jitter": c["training"]["sam"]["box_jitter"],
    }
    write_json(cache / "metadata.json", meta)
    return training, c, cache, meta


def test_clip_keeps_epoch_zero_if_training_does_not_improve(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    training, c, cache, _ = _feature_fixture(tmp_path, monkeypatch)
    out = training.train_clip(c, cache, "test")
    assert read_json(out / "complete.json")["best_epoch"] == 0
    assert not read_json(out / "complete.json")["beats_initial"]
    assert torch.load(out / "best.pt", weights_only=True)["epoch"] == 0
    gradients = read_json(out / "first_backward_gradients.json")
    assert not gradients["backbone_has_gradients"]
    assert any(
        r["gradient_norm"] and r["gradient_norm"] > 0 for r in gradients["adapter"]
    )


def test_clip_refuses_cache_from_changed_sampling_or_corrupted_arrays(
    tmp_path, monkeypatch
):
    training, c, cache, meta = _feature_fixture(tmp_path, monkeypatch)
    meta["sample_sha256"]["train"] = "wrong"
    write_json(cache / "metadata.json", meta)
    with pytest.raises(ValueError, match="provenance mismatch"):
        training.train_clip(c, cache, "bad_samples")
    meta["sample_sha256"]["train"] = sha256(
        Path(c["paths"]["prepared"]) / "train_samples.json"
    )
    write_json(cache / "metadata.json", meta)
    (cache / "train.npz").write_bytes(b"incomplete transfer")
    with pytest.raises((ValueError, OSError)):
        training.train_clip(c, cache, "bad_features")


def test_cli_defaults_to_canonical_config_and_supports_dev_ids():
    from cv_pipeline.cli import parser

    args = parser().parse_args(["run", "--name", "test", "--video-ids", "221", "606"])
    assert args.config == "configs/experiment_100_v1.yaml"
    assert args.video_ids == [221, 606]


def test_public_configs_have_no_machine_specific_paths():
    import yaml

    root = Path(__file__).parents[1]
    for p in (root / "configs").glob("*.yaml"):
        c = yaml.safe_load(p.read_text())
        for section, keys in {
            "data": [
                "train_annotations",
                "val_annotations",
                "train_frames",
                "val_frames",
            ],
            "paths": ["prepared", "output"],
            "models": ["sam_checkpoint", "sam_adapted", "clip_adapter"],
        }.items():
            assert all(
                not c[section].get(k) or not Path(c[section][k]).is_absolute()
                for k in keys
            )


@pytest.mark.parametrize("contaminated", ["train", "dev"])
def test_clip_rejects_reserved_labels_even_in_self_consistent_cache(
    tmp_path, monkeypatch, contaminated
):
    training, c, cache, meta = _feature_fixture(tmp_path, monkeypatch)
    prepared = Path(c["paths"]["prepared"])
    rows = read_json(cache / f"{contaminated}_rows.json")
    rows[0]["category_id"] = 9
    write_json(cache / f"{contaminated}_rows.json", rows)
    write_json(prepared / f"{contaminated}_samples.json", rows)
    data = dict(np.load(cache / f"{contaminated}.npz"))
    data["labels"][0] = 9
    np.savez(cache / f"{contaminated}.npz", **data)
    meta["sample_sha256"][contaminated] = sha256(
        prepared / f"{contaminated}_samples.json"
    )
    meta["feature_sha256"][contaminated] = sha256(cache / f"{contaminated}.npz")
    meta["row_sha256"][contaminated] = sha256(cache / f"{contaminated}_rows.json")
    write_json(cache / "metadata.json", meta)
    with pytest.raises(ValueError, match="Reserved/unknown"):
        training.train_clip(c, cache, "reserved")
