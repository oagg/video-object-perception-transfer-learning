import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml


def read_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Invalid or truncated JSON: {path}. Restore the complete original; "
            "do not regenerate an existing experimental split to repair a transfer."
        ) from exc


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    c = yaml.safe_load(path.read_text())
    root = next(
        (p for p in path.parents if (p / "pyproject.toml").is_file()),
        path.parent.parent,
    )
    for section, keys in {
        "data": ["train_annotations", "val_annotations", "train_frames", "val_frames"],
        "paths": ["prepared", "output"],
        "models": ["sam_checkpoint", "sam_adapted", "clip_adapter"],
    }.items():
        for key in keys:
            val = c[section].get(key)
            if val:
                c[section][key] = str((root / val).resolve())
    if c["detector"]["every_n_frames"] < 1 or c["classification"]["every_n_frames"] < 1:
        raise ValueError("Frame intervals must be >= 1")
    if not 0 < c["data"]["dev_fraction"] < 1:
        raise ValueError("dev_fraction must be in (0,1)")
    c["_root"] = str(root)
    return c


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sync(device):
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
