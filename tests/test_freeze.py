import copy

import pytest

from cv_pipeline.common import read_json, sha256, write_json
from cv_pipeline.freeze import _code_hash, freeze, verify_frozen


def test_frozen_bundle_detects_config_or_checkpoint_changes(tmp_path):
    prepared = tmp_path / "data"
    prepared.mkdir()
    for name in [
        "manifest.json",
        "categories.json",
        "train.json",
        "dev.json",
        "holdout.json",
    ]:
        write_json(prepared / name, {})
    checkpoint = tmp_path / "sam.pt"
    checkpoint.write_bytes(b"fixture")
    c = {
        "paths": {"prepared": str(prepared)},
        "models": {
            "sam_checkpoint": str(checkpoint),
            "sam_adapted": None,
            "clip_adapter": None,
            "dino_revision": "main",
            "clip_revision": "main",
        },
        "detector": {"every_n_frames": 2},
    }
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / "evaluation_scope.json", {"split": "dev"})
    write_json(run / "complete.json", {})
    write_json(run / "config.json", c)
    write_json(
        run / "model_versions.json",
        {
            "dino_revision": "abc",
            "clip_revision": "def",
            "code_sha256": _code_hash(),
            "categories_sha256": sha256(prepared / "categories.json"),
            "sam_checkpoint_sha256": sha256(checkpoint),
        },
    )
    bundle = tmp_path / "frozen.json"
    write_json(run / "evaluation_scope.json", {"split": "dev", "partial_run": True})
    with pytest.raises(ValueError, match="full dev"):
        freeze(c, run, bundle)
    assert not bundle.exists()
    write_json(run / "evaluation_scope.json", {"split": "dev", "partial_run": False})
    freeze(c, run, bundle)
    fc = read_json(bundle)["config"]
    verify_frozen(fc, bundle)
    changed = copy.deepcopy(fc)
    changed["detector"]["every_n_frames"] = 3
    with pytest.raises(ValueError):
        verify_frozen(changed, bundle)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_frozen(fc, bundle)
