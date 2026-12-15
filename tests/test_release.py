"""The public entry point and update archive remain safe without H200 assets."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_notebook_executes_read_only():
    result = load_script("check_notebook").check(ROOT)
    assert result["active_jobs"] == 0
    assert result["executed_code_cells"] >= 10


def test_update_contains_code_and_evidence_but_no_server_assets():
    paths = [
        p.relative_to(ROOT) for p in load_script("package_release").release_files(ROOT)
    ]
    assert Path("notebooks/Proyecto_Final_CV.ipynb") in paths
    assert Path("results/observed/summary.json") in paths
    assert Path("scripts/verify_transfer.py") in paths
    assert not any(
        p.parts[0] in {"data", "checkpoints", "runs", "external", ".venv"}
        for p in paths
    )
    assert Path("configs/selected.yaml") not in paths


def test_release_rejects_truncated_notebook_and_excludes_runtime_junk(tmp_path):
    import pytest

    release = load_script("package_release")
    root = tmp_path
    for name in (
        "scripts/run.pid",
        "docs/a.log",
        "results/empty.mp4",
        "src/__pycache__/a.pyc",
        "docs/__MACOSX/a.txt",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("junk")
    assert release.release_files(root) == []
    path = root / "notebooks/Proyecto_Final_CV.ipynb"
    path.parent.mkdir()
    path.write_text('{"cells":[')
    with pytest.raises(ValueError, match="Invalid/truncated"):
        release.release_files(root)
