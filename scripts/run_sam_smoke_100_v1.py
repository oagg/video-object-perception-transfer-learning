"""One SAM decoder epoch on 16 train instances; evaluate same 8 dev instances.

This is an API/gradient/checkpoint smoke test, not the full adaptation experiment.
The prepared splits and final experiment YAML remain untouched. No holdout read.
"""

import copy
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def pick_distinct_categories(rows, allowed, count, seed):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        if row["category_id"] in allowed:
            grouped[row["category_id"]].append(index)
    categories = sorted(grouped)
    rng.shuffle(categories)
    if len(categories) < count:
        raise ValueError(f"Need {count} supported categories, found {len(categories)}")
    return [rng.choice(grouped[cid]) for cid in categories[:count]]


def main():
    import torch

    from cv_pipeline import training
    from cv_pipeline.common import load_config, read_json, sha256, write_json
    from cv_pipeline.data import Samples

    root = Path(__file__).resolve().parents[1]
    c = load_config(root / "configs/experiment_100_v1.yaml")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if (
        len(c["data"]["category_ids"]) != 100
        or len(c["data"]["reserved_category_ids"]) != 10
    ):
        raise ValueError("Expected the reviewed 100-category experiment")
    c["training"]["sam"]["epochs"] = 1
    c["models"].update(sam_adapted=None, clip_adapter=None)
    output = Path(c["paths"]["output"])
    names = {
        "before": "sam_smoke_before",
        "train": "sam_smoke_16train_8dev",
        "after": "sam_smoke_after",
    }
    summary_path = output / "sam_smoke_summary.json"
    if any((output / n).exists() for n in names.values()) or summary_path.exists():
        raise FileExistsError("Smoke run already exists; no files were overwritten")
    datasets = {s: Samples(c, s) for s in ("train", "dev")}
    reserved = set(c["data"]["reserved_category_ids"])
    base = set(c["data"]["category_ids"]) - reserved
    for ds in datasets.values():
        if any(r["category_id"] not in base for r in ds.rows):
            raise ValueError("Reserved/unknown category in adaptation samples")
    dev_supported = {r["category_id"] for r in datasets["dev"].rows}
    indices = {
        "train": pick_distinct_categories(
            datasets["train"].rows, base & dev_supported, 16, c["seed"]
        )
    }
    train_labels = {datasets["train"].rows[i]["category_id"] for i in indices["train"]}
    indices["dev"] = pick_distinct_categories(
        datasets["dev"].rows, train_labels, 8, c["seed"]
    )
    selected = {s: [datasets[s].rows[i] for i in indices[s]] for s in datasets}
    c["_smoke"] = {
        "purpose": "API, gradients and checkpoint verification only",
        "effective_samples": {s: len(v) for s, v in selected.items()},
        "selected_rows": selected,
        "parent_manifest_sha256": sha256(
            Path(c["paths"]["prepared"]) / "manifest.json"
        ),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    class PilotSamples:
        def __init__(self, config, split):
            if split not in datasets:
                raise ValueError("Smoke test can only use train/dev")
            self.split = split

        def __len__(self):
            return len(indices[self.split])

        def __getitem__(self, i):
            return datasets[self.split][indices[self.split][i]]

    original = training.Samples
    training.Samples = PilotSamples
    print(
        "SAM smoke: 16 train samples, 8 dev samples, 1 epoch, no reserved labels.",
        flush=True,
    )
    try:
        print("1/3: pretrained SAM on the 8 dev samples", flush=True)
        before = training.evaluate_sam(c, names["before"])
        print("2/3: decoder backward/optimizer/checkpoint test", flush=True)
        trained = training.train_sam(c, names["train"])
        gradients = read_json(trained / "first_backward_gradients.json")
        frozen_with_grad = [
            g["name"]
            for g in gradients
            if not g["trainable"] and g["gradient_norm"] is not None
        ]
        positive = [
            g["name"]
            for g in gradients
            if g["trainable"]
            and g["gradient_norm"] is not None
            and g["gradient_norm"] > 0
        ]
        if frozen_with_grad or not positive:
            raise RuntimeError(
                "Unexpected gradient inventory; inspect first_backward_gradients.json"
            )
        checkpoint = torch.load(
            trained / "best.pt", map_location="cpu", weights_only=True
        )
        if not all(torch.isfinite(t).all() for t in checkpoint["decoder"].values()):
            raise RuntimeError("Non-finite decoder checkpoint")
        base_weights = torch.load(
            c["models"]["sam_checkpoint"], map_location="cpu", weights_only=True
        )["model"]
        changed = [
            k
            for k, value in checkpoint["decoder"].items()
            if not torch.equal(value, base_weights["sam_mask_decoder." + k])
        ]
        if not changed:
            raise RuntimeError("Decoder checkpoint did not change")
        del base_weights, checkpoint
        after_config = copy.deepcopy(c)
        after_config["models"]["sam_adapted"] = str(trained / "best.pt")
        print(
            "3/3: reload checkpoint and evaluate exactly the same dev samples",
            flush=True,
        )
        after = training.evaluate_sam(after_config, names["after"])
        summary = {
            "status": "complete",
            "train_samples": 16,
            "dev_samples": 8,
            "epochs": 1,
            "reserved_samples": 0,
            "before": before,
            "after": after,
            "trainable_parameters_with_nonzero_gradient": len(positive),
            "frozen_parameters_with_gradient": len(frozen_with_grad),
            "changed_decoder_tensors": len(changed),
            "training_run": str(trained),
            "note": "Smoke checkpoint is not selected for the full experiment.",
        }
        write_json(summary_path, summary)
        print(json.dumps(summary, indent=2), flush=True)
        print("Summary:", summary_path, flush=True)
    finally:
        training.Samples = original


if __name__ == "__main__":
    main()
