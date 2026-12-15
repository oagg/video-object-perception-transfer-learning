"""Consolidate verified delivery files and preserve every non-cache legacy file.

No training, evaluation, source-code changes, checkpoint changes or deletions.
The two legacy directories are left in place for explicit removal by the user.
"""

import argparse
import ast
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

EXCLUDE = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".ruff_cache",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "__MACOSX",
    ".DS_Store",
}
LEGACY = ("video-object-perception-update", "video-object-perception-final-2026-12-11")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root):
    for directory, subdirs, files in os.walk(root, followlinks=False):
        subdirs[:] = sorted(x for x in subdirs if x not in EXCLUDE)
        for name in sorted(files):
            if name not in EXCLUDE:
                yield Path(directory) / name


def validate_notebook(path):
    value = json.loads(path.read_text())
    assert value["nbformat"] == 4 and len(value["cells"]) > 20
    flags = {}
    for cell in value["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id.startswith("RUN_"):
                        flags[t.id] = node.value
    assert "RUN_HOLDOUT" in flags
    assert all(isinstance(v, ast.Constant) and v.value is False for v in flags.values())
    assert any(c.get("outputs") for c in value["cells"])
    return {
        "cells": len(value["cells"]),
        "active_jobs": 0,
        "saved_outputs": True,
        "sha256": sha(path),
    }


def consolidate(root, bundle):
    root, bundle = root.resolve(), bundle.resolve()
    assert root.name == "Proyecto_Final_CV", "Keep the original full project"
    backup = root / "local_backups/consolidation_2026-12-12"
    backup.mkdir(parents=True, exist_ok=False)
    protected = {}
    for folder in (root / "src/cv_pipeline", root / "configs"):
        for p in inventory(folder):
            if p.is_file():
                protected[str(p.relative_to(root))] = sha(p)
    important = [
        root / "data/prepared_100_v1/manifest.json",
        root / "checkpoints/sam2.1_hiera_base_plus.pt",
        root / "runs/exp100_v1/frozen.json",
    ]
    for name in ("sam_adapt", "clip_adapt", "dev_compare_sam_clip", "final_holdout"):
        important += [
            root / "runs/exp100_v1" / name / n
            for n in (
                "best.pt",
                "last.pt",
                "metrics.json",
                "complete.json",
                "model_versions.json",
                "config.json",
                "evaluation_scope.json",
            )
        ]
    for p in important:
        if p.is_file():
            protected[str(p.relative_to(root))] = sha(p)
    (backup / "protected_before.json").write_text(json.dumps(protected, indent=2))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read("UPDATE_MANIFEST.json"))
        for name, digest in manifest.items():
            rel = Path(name)
            assert not rel.is_absolute() and ".." not in rel.parts
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
            assert rel.parts[0] not in {"data", "checkpoints", "runs", ".venv"}
        # Back up each active file that will be updated before preserving legacy refs.
        replaced = {}
        for name, digest in manifest.items():
            if Path(name).parts[0] in {"src", "configs"}:
                continue
            dest = root / name
            if dest.exists() and sha(dest) != digest:
                saved = backup / "before_final_update" / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, saved)
                assert sha(dest) == sha(saved)
                replaced[name] = str(saved.relative_to(root))
        # Keep variants only; identical files reference an existing preserved copy.
        preserved, content_store, excluded_symlinks = [], {}, []
        for folder_name in LEGACY:
            source = root.parent / folder_name
            assert source.is_dir()
            for item in inventory(source):
                rel = item.relative_to(source)
                if item.is_symlink():
                    excluded_symlinks.append(
                        {"source": str(item), "target": os.readlink(item)}
                    )
                    raise ValueError("Review legacy symlinks before retiring copies")
                digest = sha(item)
                active = root / rel
                if active.is_file() and sha(active) == digest:
                    target = root / replaced.get(str(rel), str(rel))
                elif digest in content_store:
                    target = root / content_store[digest]
                else:
                    target = backup / "unique_legacy_files" / folder_name / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target)
                assert sha(target) == digest
                content_store[digest] = str(target.relative_to(root))
                preserved.append(
                    {
                        "source": str(item),
                        "sha256": digest,
                        "bytes": item.stat().st_size,
                        "preserved_at": str(target.relative_to(root)),
                    }
                )
        (backup / "legacy_files.json").write_text(json.dumps(preserved, indent=2))
        installed, source_differences, config_differences = [], [], []
        for name, digest in manifest.items():
            rel, dest = Path(name), root / name
            if rel.parts[0] in {"src", "configs"}:
                if not dest.is_file() or sha(dest) != digest:
                    incoming = backup / "incoming_unapplied" / name
                    incoming.parent.mkdir(parents=True, exist_ok=True)
                    incoming.write_bytes(z.read(name))
                    (
                        source_differences
                        if rel.parts[0] == "src"
                        else config_differences
                    ).append(name)
                continue
            if dest.is_file() and sha(dest) == digest:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
            assert sha(dest) == digest
            installed.append(name)
    assert all(sha(root / name) == digest for name, digest in protected.items())
    assert all(sha(root / row["preserved_at"]) == row["sha256"] for row in preserved)
    assert all(sha(row["source"]) == row["sha256"] for row in preserved)
    notebook = validate_notebook(root / "notebooks/Proyecto_Final_CV.ipynb")
    report = {
        "status": "content_consolidated",
        "canonical_root": str(root),
        "bundle_sha256": sha(bundle),
        "legacy_files_preserved_and_verified": len(preserved),
        "protected_files_unchanged": len(protected),
        "installed_files": installed,
        "unapplied_source_differences": source_differences,
        "preserved_machine_specific_configs": config_differences,
        "notebook": notebook,
        "legacy_directories_deleted": False,
        "legacy_directories": [str(root.parent / n) for n in LEGACY],
        "note": "Legacy content mapped by SHA256; caches/environments are reproducible and excluded. No original runs, weights, manifest, model source or configs changed. Runtime/read-only validation still required before removal.",
    }
    (backup / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("installed_files", "preserved_machine_specific_configs")
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    if args.bundle is None:
        args.bundle = args.root / "dist/consolidacion_h200_2026-12-12.zip"
    consolidate(args.root, args.bundle)
