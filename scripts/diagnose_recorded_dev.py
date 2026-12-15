"""Count existing dev errors without models, evaluator calls or holdout access."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    metrics_path = ROOT / "results/observed/dev_metrics.json"
    support_path = ROOT / "results/observed/category_support.csv"
    metrics = json.loads(metrics_path.read_text())
    support = list(csv.DictReader(support_path.open()))
    names = {int(r["id"]): r["name"] for r in support}
    selected = metrics["variants"]["clip_adapted"]["classification"]
    pairs = selected["matched_pairs"]
    wrong = [p for p in pairs if p["actual_category_id"] != p["predicted_category_id"]]
    correct = len(pairs) - len(wrong)
    confusion = Counter(
        (p["actual_category_id"], p["predicted_category_id"]) for p in wrong
    )

    def key(p):
        return (p["video_id"], p["annotation_id"], p["predicted_track_id"])

    current = {key(p): p for p in pairs}
    changes = {}
    for variant, item in metrics["variants"].items():
        before = {key(p): p for p in item["classification"]["matched_pairs"]}
        assert before.keys() == current.keys()
        corrected = regressed = 0
        for k, row in current.items():
            old_ok = (
                before[k]["actual_category_id"] == before[k]["predicted_category_id"]
            )
            new_ok = row["actual_category_id"] == row["predicted_category_id"]
            corrected += int(new_ok and not old_ok)
            regressed += int(old_ok and not new_ok)
        changes[variant] = {
            "correct_labels_on_shared_matches": sum(
                p["actual_category_id"] == p["predicted_category_id"]
                for p in before.values()
            ),
            "corrected_by_adapter": corrected,
            "regressed_by_adapter": regressed,
        }
    output = {
        "scope": "Descriptive counts on existing dev matched pairs; no holdout read, no evaluator calls. Not an additive decomposition of AP loss.",
        "sources": [
            {
                "path": str(p.relative_to(ROOT)),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in (
                metrics_path,
                support_path,
                ROOT / "results/exploratory/dev_confidence_v1/audit.json",
                ROOT / "configs/experiment_100_v1_clip.yaml",
                ROOT / "src/cv_pipeline/pipeline.py",
                ROOT / "src/cv_pipeline/training.py",
            )
        ],
        "gt_partition": {
            "total": selected["ground_truth_tracks"],
            "geometrically_matched_correct_label": correct,
            "geometrically_matched_wrong_label": len(wrong),
            "unmatched_gt": selected["unmatched_ground_truth"],
        },
        "prediction_partition": {
            "total": selected["predicted_tracks"],
            "geometrically_matched": len(pairs),
            "unmatched": selected["unmatched_predictions"],
            "unmatched_fraction": selected["unmatched_predictions"]
            / selected["predicted_tracks"],
        },
        "accuracy_conditional_on_geometry": correct / len(pairs),
        "correct_class_matched_gt_fraction": correct / selected["ground_truth_tracks"],
        "top_matched_confusions": [
            {"actual": names[a], "predicted": names[b], "count": n}
            for (a, b), n in confusion.most_common(12)
        ],
        "label_changes_same_geometry": changes,
        "segmentation_conditional": metrics["segmentation"],
        "training_person_support": next(r for r in support if r["name"] == "person"),
        "attribution_limit": "Aggregate evidence cannot distinguish how many unmatched tracks are duplicates, genuinely spurious objects, poor temporal overlap, or objects outside filtered annotations. No ID-switch metric or record-level unmatched class/confidence distribution is present.",
        "code_observations": [
            "A detection not matched by geometric IoU creates a new track immediately; no multi-event birth confirmation.",
            "Association is class-independent mask-IoU Hungarian matching, without appearance reidentification.",
            "All tracks with any mask are exported; no calibrated unknown/background rejection.",
            "Final label is argmax of mean class evidence; there is no unknown category.",
            "All classifier variants use mean DINO detection score for AP ranking, irrespective of CLIP label confidence.",
            "Adapter trains on selected positive GT/SAM-jitter crops, not the full set of false DINO/association proposals at inference.",
        ],
    }
    assert (
        correct + len(wrong) + selected["unmatched_ground_truth"]
        == selected["ground_truth_tracks"]
    )
    path = ROOT / "results/observed/dev_error_diagnosis_v1.json"
    text = json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise FileExistsError("Preserve existing diagnosis; use a new version")
    path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
