import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "consolidate", Path(__file__).parents[1] / "scripts/consolidate_h200_copies.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_conflicts_and_unique_files_survive_without_changing_frozen_source(tmp_path):
    root = tmp_path / "Proyecto_Final_CV"
    (root / "src/cv_pipeline").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "src/cv_pipeline/a.py").write_text("frozen")
    (root / "configs/a.yaml").write_text("machine-specific")
    (root / "README.md").write_text("old readme")
    for name in module.LEGACY:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "README.md").write_text("old readme")
        (folder / "unique.txt").write_text(name)
    notebook = {
        "nbformat": 4,
        "cells": [
            {
                "cell_type": "code",
                "source": ["RUN_HOLDOUT = False"],
                "outputs": [{"text": "recorded"}],
            }
        ]
        + [{"cell_type": "markdown", "source": ["x"]} for _ in range(20)],
    }
    files = {
        "README.md": b"new readme",
        "src/cv_pipeline/a.py": b"incoming different source",
        "configs/a.yaml": b"portable config",
        "notebooks/Proyecto_Final_CV.ipynb": json.dumps(notebook).encode(),
    }
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        for n, b in files.items():
            z.writestr(n, b)
        z.writestr(
            "UPDATE_MANIFEST.json",
            json.dumps({n: hashlib.sha256(b).hexdigest() for n, b in files.items()}),
        )
    report = module.consolidate(root, bundle)
    assert (root / "src/cv_pipeline/a.py").read_text() == "frozen"
    assert (root / "configs/a.yaml").read_text() == "machine-specific"
    assert (root / "README.md").read_text() == "new readme"
    assert report["legacy_files_preserved_and_verified"] == 4
    assert report["unapplied_source_differences"] == ["src/cv_pipeline/a.py"]
    for name in module.LEGACY:
        assert (tmp_path / name / "unique.txt").exists()
    ledger = json.loads(
        (root / "local_backups/consolidation_2026-12-12/legacy_files.json").read_text()
    )
    assert all(module.sha(root / x["preserved_at"]) == x["sha256"] for x in ledger)
