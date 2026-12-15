"""Notebook orchestration using only the standard library.

May be loaded by file path from an unrelated notebook kernel. GPU packages are
only imported by the project's subprocess, never installed in the kernel.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def find_root(start=None):
    def valid(p):
        return (p / "pyproject.toml").is_file() and (p / "src/cv_pipeline").is_dir()

    override = os.environ.get("CV_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not valid(root):
            raise ValueError("CV_PROJECT_ROOT must point to the project root")
        return root
    p = Path(start or Path.cwd()).resolve()
    for candidate in [p, *p.parents, *Path(__file__).resolve().parents]:
        if valid(candidate):
            return candidate
    raise FileNotFoundError(
        "Open the notebook from the repository or set CV_PROJECT_ROOT"
    )


class Workflow:
    def __init__(self, root=None, python=None, gpu=None):
        self.root = find_root(root)
        self.python = str(
            python or os.environ.get("CV_PYTHON") or self.root / ".venv/bin/python"
        )
        self.gpu = (
            gpu
            or os.environ.get("CV_GPU_UUID")
            or os.environ.get("CUDA_VISIBLE_DEVICES")
        )

    def json(self, relative):
        return json.loads((self.root / relative).read_text())

    def cli(
        self, *args, config="configs/experiment_100_v1.yaml", execute=False, gpu=False
    ):
        return self.command(
            [self.python, "-u", "-m", "cv_pipeline.cli", "--config", config, *args],
            execute=execute,
            gpu=gpu,
        )

    def script(self, name, *args, execute=False, gpu=False):
        return self.command(
            [self.python, "-u", self.root / "scripts" / name, *args],
            execute=execute,
            gpu=gpu,
        )

    def command(self, command, execute=False, gpu=False):
        command = [str(x) for x in command]
        print(shlex.join(command), flush=True)
        if not execute:
            print("Vista previa: no se ejecutó ningún trabajo.")
            return None
        env = os.environ.copy()
        if gpu:
            if not self.gpu:
                raise RuntimeError(
                    "Set GPU_UUID/CV_GPU_UUID for this session before a GPU stage"
                )
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        with subprocess.Popen(
            command,
            cwd=self.root,
            env=env,
            text=True,
            bufsize=1,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)
        return status

    def doctor(self):
        self.command(
            [
                self.python,
                "-c",
                "import sys,cv_pipeline; "
                "print('Python:',sys.executable); print('Paquete:',cv_pipeline.__file__)",
            ],
            execute=True,
        )
        self.cli("doctor", execute=True)

    def verify(self, config="configs/experiment_100_v1.yaml", media=False):
        args = ["verify"] + (["--media"] if media else [])
        return self.cli(*args, config=config, execute=True)

    def train_clip_smoke(self, execute=False):
        """Build a bounded crop cache and test adapter gradients and reload."""
        return self.script("run_clip_smoke.py", execute=execute, gpu=True)

    def select_candidate(self, candidate, execute=False):
        choices = {
            "baseline": "configs/experiment_100_v1.yaml",
            "sam": "configs/experiment_100_v1_sam.yaml",
            "sam_clip": "configs/experiment_100_v1_clip.yaml",
        }
        if candidate not in choices:
            raise ValueError("Select baseline, sam or sam_clip after reviewing dev")
        source = self.root / choices[candidate]
        target = self.root / "configs/selected.yaml"
        if execute:
            if target.exists():
                if target.read_bytes() != source.read_bytes():
                    raise FileExistsError(
                        "Selection already exists with different content"
                    )
            else:
                with target.open("xb") as f:
                    f.write(source.read_bytes())
        return "configs/selected.yaml"


def main():
    # Useful when diagnosing notebook kernels: no CUDA import here.
    workflow = Workflow()
    print(
        json.dumps(
            {
                "root": str(workflow.root),
                "python": workflow.python,
                "kernel_python": sys.executable,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
