"""Analytical checks for descriptive AP and paired cluster resampling."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "evidence_stats", ROOT / "scripts/evidence_statistics.py"
)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def test_weighted_ap_excludes_undefined_without_fabricating_zero():
    rows = [
        {"instances": 9, "dino_AP": 0.2},
        {"instances": 1, "dino_AP": 0.8},
        {"instances": 100, "dino_AP": None},
        {"instances": 0, "dino_AP": ""},
    ]
    result = stats.ap_summary(rows, "dino")
    assert result["macro_ap"] == pytest.approx(0.5)
    assert result["instance_weighted_category_ap"] == pytest.approx(0.26)
    assert result["evaluable_instances"] == 10
    assert result["evaluable_categories"] == 2
    assert stats.ap_summary([], "dino")["macro_ap"] is None


@pytest.mark.parametrize(
    "value,support", [(float("nan"), 2), (-0.1, 2), (1.1, 2), (0.2, 0)]
)
def test_ap_rejects_invalid_or_unsupported_values(value, support):
    with pytest.raises(ValueError):
        stats.ap_summary([{"instances": support, "dino_AP": value}], "dino")


def test_bootstrap_pairs_draws_and_recomputes_nonlinear_statistic():
    seen = []

    def recompute(draw):
        seen.append(draw)
        # Nonlinear fixture: callback must see the whole resampled split.
        score = float(np.mean([0.1 if v == 10 else 0.3 for v in draw]) ** 2)
        return {"dino": score, "clip_adapted": score + 0.2}

    a = stats.paired_video_bootstrap(
        [10, 20], recompute, ["dino", "clip_adapted"], replicates=100, seed=42
    )
    assert a["paired_delta_95_percentile"] == pytest.approx([0.2, 0.2])
    assert any(len(set(draw)) == 1 for draw in seen)  # duplicated clusters retained
    assert any(draw == [10, 20] or draw == [20, 10] for draw in seen)
    seen.clear()
    b = stats.paired_video_bootstrap(
        [10, 20], recompute, ["dino", "clip_adapted"], replicates=100, seed=42
    )
    assert a == b


def test_bootstrap_refuses_missing_ap_instead_of_zero_imputation():
    with pytest.raises(ValueError, match="Undefined replicate"):
        stats.paired_video_bootstrap(
            [1],
            lambda draw: {"dino": None, "clip_adapted": 0.1},
            ["dino", "clip_adapted"],
            replicates=2,
        )
    with pytest.raises(ValueError, match="unique videos"):
        stats.paired_video_bootstrap([1, 1], lambda draw: {}, ["dino", "clip_adapted"])


def test_reported_weighted_summary_reproduces_original_macro():
    import csv
    import json

    rows = list(
        csv.DictReader((ROOT / "results/observed/final_category_metrics.csv").open())
    )
    original = json.loads((ROOT / "results/observed/final_summary.json").read_text())
    for split in ("dev", "holdout"):
        for variant, item in original["splits"][split]["variants"].items():
            summary = stats.ap_summary(
                [r for r in rows if r["split"] == split], variant
            )
            assert summary["macro_ap"] == pytest.approx(item["AP"], abs=1e-12)
