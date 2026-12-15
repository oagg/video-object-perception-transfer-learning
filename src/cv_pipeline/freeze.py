import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path

from .common import read_json, sha256, write_json


def _code_hash():
    root = Path(__file__).parent
    return hashlib.sha256(
        "".join(
            str(p.relative_to(root)) + sha256(p) for p in sorted(root.rglob("*.py"))
        ).encode()
    ).hexdigest()


def _config_hash(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def _runtime_versions():
    result = {}
    for package in [
        "torch",
        "torchvision",
        "transformers",
        "SAM-2",
        "numpy",
        "pycocotools",
    ]:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def freeze(c, reference_run, output):
    if Path(output).exists():
        raise FileExistsError("A frozen bundle is immutable; choose another filename")
    run = Path(reference_run)
    scope = read_json(run / "evaluation_scope.json")
    if scope["split"] != "dev":
        raise ValueError("Freeze from a dev run, never holdout")
    if scope.get("partial_run", False):
        raise ValueError("Run the full dev split before freezing")
    if not (run / "complete.json").exists():
        raise ValueError("Reference dev run is incomplete")
    original = read_json(run / "config.json")
    # Any final change must first be exercised on dev, not introduced at freeze time.
    if _config_hash(original) != _config_hash(c):
        raise ValueError(
            "Config differs from reference dev run. Run final configuration on dev first."
        )
    versions = read_json(run / "model_versions.json")
    if versions.get("code_sha256") != _code_hash():
        raise ValueError(
            "Code differs from reference dev run or legacy provenance is missing"
        )
    expected_hashes = {
        "categories_sha256": Path(c["paths"]["prepared"]) / "categories.json"
    }
    expected_hashes.update(
        {
            key + "_sha256": Path(c["models"][key])
            for key in ("sam_checkpoint", "sam_adapted", "clip_adapter")
            if c["models"].get(key)
        }
    )
    for key, path in expected_hashes.items():
        if versions.get(key) != sha256(path):
            raise ValueError(f"Weights/catalog differ from reference dev run: {key}")
    frozen = copy.deepcopy(c)
    for name in ["dino", "clip"]:
        revision = versions[name + "_revision"]
        if not revision:
            raise ValueError("Missing immutable Hugging Face revision")
        frozen["models"][name + "_revision"] = revision
    paths = [
        Path(c["paths"]["prepared"]) / name
        for name in [
            "manifest.json",
            "categories.json",
            "train.json",
            "dev.json",
            "holdout.json",
        ]
    ]
    paths.extend(
        Path(c["models"][key])
        for key in ["sam_checkpoint", "sam_adapted", "clip_adapter"]
        if c["models"].get(key)
    )
    paths.extend(
        Path(c["paths"]["prepared"]) / name
        for name in ("train_samples.json", "dev_samples.json")
        if (Path(c["paths"]["prepared"]) / name).exists()
    )
    if c.get("_root"):
        lock = Path(c["_root"]) / "external/environment.lock.txt"
        if lock.exists():
            paths.append(lock)
        # Freeze the installed editable SAM source as well as our own code.
        sam_root = Path(c["_root"]) / "external/sam2/sam2"
        if sam_root.exists():
            paths.extend(sorted(sam_root.rglob("*.py")))
            paths.extend(sorted(sam_root.rglob("*.yaml")))
    bundle = {
        "config": frozen,
        "config_sha256": _config_hash(frozen),
        "code_sha256": _code_hash(),
        "files": {str(p): sha256(p) for p in paths},
        "reference_run": str(run.resolve()),
        "runtime_versions": _runtime_versions(),
        "policy": "No weight, threshold, prompt, N, association or classifier changes after viewing holdout.",
    }
    write_json(output, bundle)
    return Path(output)


def verify_frozen(c, path):
    bundle = read_json(path)
    if _config_hash(c) != bundle["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    if _code_hash() != bundle["code_sha256"]:
        raise ValueError("Source changed after freezing")
    if _runtime_versions() != bundle["runtime_versions"]:
        raise ValueError("Runtime dependencies changed after freezing")
    for name, digest in bundle["files"].items():
        if not Path(name).is_file() or sha256(name) != digest:
            raise ValueError(f"Frozen file changed: {name}")
    return bundle
