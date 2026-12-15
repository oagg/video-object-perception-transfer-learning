"""Prepare the canonical 100-category config without replacing any manifest.

The sampling implementation is shared with `cv-pipeline prepare`. The manifest
and source sample hashes are the authority for an existing experiment.
"""

from pathlib import Path

from cv_pipeline.common import load_config, write_json
from cv_pipeline.data import prepare
from cv_pipeline.integrity import verify_prepared


def main():
    root = Path(__file__).resolve().parents[1]
    c = load_config(root / "configs/experiment_100_v1.yaml")
    if (
        len(c["data"]["category_ids"]) != 100
        or len(c["data"]["reserved_category_ids"]) != 10
    ):
        raise ValueError("Expected 100 inference categories and 10 reserved categories")
    prepared = Path(c["paths"]["prepared"])
    if (prepared / "manifest.json").exists():
        raise FileExistsError(
            "Manifest exists: preserve it. Use verify, not prepare, to check a transfer."
        )
    prepare(c)
    report = verify_prepared(c)
    write_json(prepared / "verification.json", report)
    print("Prepared:", prepared)
    print("Samples:", {s: r["samples"] for s, r in report["distribution"].items()})
    if not report["ready"]:
        raise RuntimeError("Preparation verification failed; inspect verification.json")


if __name__ == "__main__":
    main()
