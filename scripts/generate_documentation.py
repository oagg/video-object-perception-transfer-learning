"""Rebuild evidence figures while preserving the maintained main notebook."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for name in ("build_showcase.py", "build_final_showcase.py"):
        subprocess.run(
            [sys.executable, str(root / "scripts" / name)], cwd=root, check=True
        )
    print(
        "Figuras actualizadas. Se conserva el notebook principal editado y su protocolo final."
    )
