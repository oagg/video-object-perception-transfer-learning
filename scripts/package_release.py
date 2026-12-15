"""Create a code-only update archive. Never includes copied data or checkpoints."""

import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path


def release_files(root):
    root = Path(root)
    top = {
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "CITATION.cff",
        "pyproject.toml",
        "requirements-h200.txt",
        ".gitignore",
        ".env.example",
    }
    dirs = (
        "src",
        "configs",
        "notebooks",
        "scripts",
        "tests",
        "docs",
        "results",
        ".github",
    )
    files = [root / name for name in top if (root / name).is_file()]
    for directory in dirs:
        for p in (root / directory).rglob("*"):
            relative = p.relative_to(root)
            excluded_parts = {
                "__pycache__",
                ".ipynb_checkpoints",
                ".ruff_cache",
                ".pytest_cache",
                "__MACOSX",
                "local_backups",
                "dist",
                ".venv",
                "venv",
                ".cache",
                "node_modules",
            }
            if not p.is_file() or p.is_symlink():
                continue
            if any(
                part in excluded_parts or part.endswith(".egg-info")
                for part in relative.parts
            ):
                continue
            if p.name == ".DS_Store" or p.suffix.lower() in {
                ".pyc",
                ".pyo",
                ".pid",
                ".log",
                ".zip",
                ".pt",
                ".pth",
                ".bin",
                ".tmp",
                ".mp4",
                ".safetensors",
                ".ckpt",
                ".npz",
                ".npy",
                ".aux",
                ".bbl",
                ".blg",
                ".synctex",
                ".gz",
                ".out",
            }:
                continue
            if p.stat().st_size == 0 and p.suffix != ".py":
                continue
            if p == root / "configs/selected.yaml":
                continue
            if p.suffix == ".ipynb":
                validate_notebook(p, principal=p.name == "Proyecto_Final_CV.ipynb")
            files.append(p)
    return sorted(set(files))


def validate_notebook(path, principal=False):
    """Reject truncated notebooks and GPU stages enabled by default."""
    import nbformat

    try:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
    except Exception as exc:
        raise ValueError(f"Invalid/truncated notebook: {path}") from exc
    if principal:
        flags = {}
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            for node in ast.walk(ast.parse(cell.source)):
                if not isinstance(node, ast.Assign):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.startswith("RUN_"):
                        flags[target.id] = node.value
        if "RUN_HOLDOUT" not in flags:
            raise ValueError("Principal notebook lacks explicit holdout control")
        if any(
            not isinstance(v, ast.Constant) or v.value is not False
            for v in flags.values()
        ):
            raise ValueError("Principal notebook enables a job by default")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=root / "dist/video-object-perception-update.zip"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError("Choose a new --output; existing archives are preserved")
    out.parent.mkdir(parents=True, exist_ok=True)
    principal = root / "notebooks/Proyecto_Final_CV.ipynb"
    if not principal.is_file():
        raise FileNotFoundError("Principal notebook required")
    validate_notebook(principal, principal=True)
    files = release_files(root)
    manifest = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, str(p.relative_to(root)))
        archive.writestr("UPDATE_MANIFEST.json", json.dumps(manifest, indent=2))
    print(out)
    print(
        f"{len(files)} files; {out.stat().st_size / 2**20:.2f} MiB; no data, weights, runs or environments"
    )


if __name__ == "__main__":
    main()
