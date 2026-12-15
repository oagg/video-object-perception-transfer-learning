"""Execute the public notebook in read-only mode, without model dependencies."""

import argparse
import ast
import json
import os
import sys
import tempfile
from pathlib import Path


def check(root, write=False):
    import nbformat
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    root = Path(root).resolve()
    path = root / "notebooks/Proyecto_Final_CV.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    flags = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.startswith("RUN_"):
                        if (
                            not isinstance(node.value, ast.Constant)
                            or node.value.value is not False
                        ):
                            raise ValueError(
                                f"Notebook starts an active job: {target.id}"
                            )
                        flags[target.id] = False
    if "RUN_HOLDOUT" not in flags or len(flags) < 10:
        raise ValueError("Missing explicit stage controls")
    with tempfile.TemporaryDirectory(prefix="cv-readonly-") as temporary:
        kernel = Path(temporary) / "kernels/cv-readonly"
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    "display_name": "Read-only validation",
                    "language": "python",
                }
            )
        )
        manager = KernelManager(
            kernel_name="cv-readonly",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel.parent)]),
            connection_file=str(Path(temporary) / "connection.json"),
        )
        env = dict(
            os.environ,
            CV_PROJECT_ROOT=str(root),
            CV_PYTHON="/not-used-in-read-mode/python",
        )
        client = NotebookClient(
            notebook,
            km=manager,
            timeout=120,
            resources={"metadata": {"path": str(root)}},
        )
        client.execute(cleanup_kc=True, cwd=str(root), env=env)
    if write:
        # Keep portable public metadata; outputs contain recorded evidence only.
        nbformat.write(notebook, path)
    return {
        "status": "complete",
        "cells": len(notebook.cells),
        "executed_code_cells": sum(c.cell_type == "code" for c in notebook.cells),
        "active_jobs": 0,
        "outputs_saved": write,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Save validated read-only outputs"
    )
    args = parser.parse_args()
    print(json.dumps(check(Path(__file__).resolve().parents[1], args.write), indent=2))


if __name__ == "__main__":
    main()
