"""Export final experimental evidence without loading models or changing runs.

Uses only the standard library. Large datasets, checkpoints, feature arrays and
full prediction/track JSON are excluded by an explicit file allowlist.
"""

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

RUN_NAMES = (
    "baseline_dev_5_diverse",
    "sam_dev_5_diverse",
    "dev_compare_sam_clip",
    "final_holdout",
    "sam_adapt",
    "sam_oracle_before",
    "sam_oracle_after",
    "sam_smoke_16train_8dev",
    "clip_smoke_adapt",
    "clip_adapt",
)
RUN_FILES = (
    "config.json",
    "complete.json",
    "evaluation_scope.json",
    "model_versions.json",
    "metrics.json",
    "timings.json",
    "history.csv",
    "baseline_metrics.json",
    "reclassification.json",
    "sam_metrics.json",
    "samples.json",
    "trainable_parameters.json",
    "first_backward_gradients.json",
    "report/comparison.csv",
    "report/results.md",
)
VARIANTS = {"dino", "clip_context", "clip_masked", "clip_adapted"}


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Missing/incomplete evidence: {path}") from exc


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_final_runs(root):
    prepared = root / "data/prepared_100_v1"
    manifest = read(prepared / "manifest.json")
    frozen = read(root / "runs/exp100_v1/frozen.json")
    if Path(frozen.get("reference_run", "")).name != "dev_compare_sam_clip":
        raise ValueError("Frozen reference differs from the completed dev comparison")
    for name, split in (("dev_compare_sam_clip", "dev"), ("final_holdout", "holdout")):
        run = root / "runs/exp100_v1" / name
        read(run / "complete.json")
        scope = read(run / "evaluation_scope.json")
        metrics = read(run / "metrics.json")
        expected = set(manifest["split_video_ids"][split])
        if scope["split"] != split or scope.get("partial_run", True):
            raise ValueError(f"{name} is not a full {split} run")
        if set(scope["video_ids"]) != expected or len(scope["video_ids"]) != len(
            expected
        ):
            raise ValueError(f"{name} video membership differs from the manifest")
        measured = metrics["scope"]
        if measured["split"] != split or measured.get("partial_run", True):
            raise ValueError(f"{name} metrics are partial or from another split")
        if measured["video_ids"] != scope["video_ids"]:
            raise ValueError(f"{name} metric/video scope mismatch")
        if not VARIANTS <= metrics["variants"].keys():
            raise ValueError(f"Missing classifier comparison in {name}")


def export(root, output=None, include_visuals=True):
    root = Path(root).resolve()
    validate_final_runs(root)
    output = Path(output) if output else root / "dist/experiment_100_final_evidence.zip"
    output = output.resolve()
    if output.exists():
        raise FileExistsError(
            f"Archive exists; preserve it or choose --output: {output}"
        )
    candidates = [
        root / name
        for name in (
            "pyproject.toml",
            "requirements-h200.txt",
            "UPDATE_MANIFEST.json",
            "notebooks/Proyecto_Final_CV.ipynb",
            "external/environment.lock.txt",
            "configs/experiment_100_v1.yaml",
            "configs/experiment_100_v1_sam.yaml",
            "configs/experiment_100_v1_clip.yaml",
            "configs/selected.yaml",
            "data/prepared/audit.json",
            "data/prepared_100_v1/manifest.json",
            "data/prepared_100_v1/categories.json",
            "data/prepared_100_v1/preparation_report.json",
            "data/prepared_100_v1/train_samples.json",
            "data/prepared_100_v1/dev_samples.json",
        )
    ]
    experiments = root / "runs/exp100_v1"
    candidates += [experiments / run / name for run in RUN_NAMES for name in RUN_FILES]
    candidates += list(experiments.glob("*_profile.json"))
    candidates += [
        experiments / name
        for name in (
            "frozen.json",
            "clip_smoke_summary.json",
            "sam_smoke_summary.json",
            "verification_after_update.json",
            "crop_features/metadata.json",
            "clip_smoke_features/metadata.json",
        )
    ]
    candidates += [
        p
        for p in (root / "src/cv_pipeline").rglob("*")
        if p.suffix in (".py", ".json", ".txt", ".yaml")
    ]
    if include_visuals:
        candidates += [
            experiments / name
            for name in (
                "sam_dev_5_diverse/report/comparison_video_606_frame_8.png",
                "dev_compare_sam_clip/video_606.mp4",
            )
        ]
    paths = []
    missing = []
    for path in sorted(set(candidates)):
        if not path.is_file():
            missing.append(str(path.relative_to(root)))
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Symlink/outside-root evidence is not accepted: {path}")
        paths.append(path)
    entries = {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in paths
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, str(path.relative_to(root)))
        archive.writestr(
            "EVIDENCE_MANIFEST.json",
            json.dumps(
                {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "note": "Private evidence transfer. Full datasets, weights and feature arrays excluded. "
                    "Notebook may contain session paths/GPU UUID; sanitize before publishing.",
                    "files": entries,
                    "optional_files_absent": missing,
                },
                indent=2,
            ),
        )
    temporary.replace(output)
    return {
        "archive": str(output),
        "files": len(paths),
        "bytes": output.stat().st_size,
        "sha256": digest(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-visuals", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export(args.root, args.output, not args.no_visuals), indent=2))


if __name__ == "__main__":
    main()
