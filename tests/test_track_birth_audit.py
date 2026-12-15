import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pycocotools import mask as mu

spec = importlib.util.spec_from_file_location(
    "birth_audit", Path(__file__).parents[1] / "scripts/audit_dev_track_births.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_overlap_penalizes_missing_temporal_support():
    mask = mu.encode(np.asfortranarray(np.ones((3, 3), dtype=np.uint8)))
    result = audit.overlap([mask, mask, None, None], [mask] * 4)
    assert result["temporal_iou"] == 0.5
    assert result["frame_hits_at_0_5"] == 2
    assert audit.overlap([mask] * 4, [None] * 4)["temporal_iou"] == 0
    with pytest.raises(ValueError):
        audit.overlap([mask], [])


def test_flags_separate_outside_vocabulary_from_local_fragment_proxies():
    zero = {"temporal_iou": 0, "frame_hits_at_0_5": 0}
    partial = {"temporal_iou": 0.2, "frame_hits_at_0_5": 2}
    whole = {"temporal_iou": 0.8, "frame_hits_at_0_5": 4}
    result = audit.flags(partial, whole, whole)
    assert result["overlaps_outside_catalog_gt_temporally"]
    assert result["overlaps_another_prediction_temporally"]
    assert result["local_selected_overlap_without_temporal_match"]
    assert not result["overlaps_selected_gt_temporally"]
    assert not any(audit.flags(zero, zero, zero).values())
