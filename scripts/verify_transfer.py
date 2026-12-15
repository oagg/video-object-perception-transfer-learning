"""Verify an extracted code update using UPDATE_MANIFEST.json (standard library)."""

import hashlib
import json
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "UPDATE_MANIFEST.json"
    if not manifest.exists():
        raise FileNotFoundError("Extract the update at the project root first")
    bad = []
    for relative, expected in json.loads(manifest.read_text()).items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            bad.append(relative)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            bad.append(relative)
    print("Code transfer:", "OK" if not bad else "FAILED")
    for path in bad:
        print(path)
    if bad:
        sys.exit(2)


if __name__ == "__main__":
    main()
