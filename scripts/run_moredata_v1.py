"""Controlled train-data expansion. New outputs only; no hold-out evaluation.

Prepare once with --prepare-only, then --run. Feature extraction is incremental
and resumable. Both small-control and expanded adapters start from identity.
"""

import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from cv_pipeline.common import write_json

    write_json(path, value)


def row_key(row):
    return tuple(
        row[k] for k in ("video_id", "annotation_id", "frame_index", "category_id")
    )


def capped_indices(labels, rng, cap=3):
    """Approximate class-balanced sampling with a hard per-row repetition cap."""
    if cap < 1 or not len(labels):
        raise ValueError("Nonempty labels and a positive repeat cap are required")
    counts = Counter(map(int, labels))
    weights = np.array([1 / counts[int(y)] for y in labels], dtype=float)
    used = np.zeros(len(labels), dtype=int)
    result = []
    while len(result) < len(labels):
        p = weights * (used < cap)
        p /= p.sum()
        batch = rng.choice(len(labels), min(2048, len(labels) - len(result)), p=p)
        for i in batch:
            if used[i] < cap:
                used[i] += 1
                result.append(int(i))
    return np.array(result), used


def prepare(root):
    from cv_pipeline.common import load_config, sha256
    from cv_pipeline.integrity import verify_prepared

    config = load_config(root / "configs/experiment_100_v1_clip.yaml")
    old = Path(config["paths"]["prepared"])
    new = root / "data/prepared_100_moredata_v1"
    out = root / "runs/exp100_moredata_v1"
    cfg_path = root / "configs/experiment_100_moredata_v1.yaml"
    if any(p.exists() for p in (new, out, cfg_path)):
        raise FileExistsError("An experiment output exists; do not replace it")
    manifest = read(old / "manifest.json")
    original = read(old / "train_samples.json")
    ds = read(old / "train.json")
    allowed = set(manifest["category_ids"]) - set(manifest["reserved_category_ids"])
    if len(allowed) != 90 or len(manifest["reserved_category_ids"]) != 10:
        raise ValueError("Expected 90 adaptation and 10 reserved categories")
    stride = config["data"]["sample_stride"]
    candidates = [
        {
            "video_id": a["video_id"],
            "annotation_id": a["id"],
            "frame_index": t,
            "category_id": a["category_id"],
        }
        for a in ds["annotations"]
        if not a.get("iscrowd", 0) and a["category_id"] in allowed
        for t in range(0, len(a["segmentations"]), stride)
        if a["segmentations"][t]
    ]
    lookup = {row_key(r): r for r in candidates}
    old_keys = {row_key(r) for r in original}
    if len(old_keys) != len(original) or not old_keys <= lookup.keys():
        raise ValueError("Old pool is not a unique subset of new train candidates")
    rows = original + [r for r in candidates if row_key(r) not in old_keys]
    if len(rows) <= len(original):
        raise ValueError("No additional training data")
    new.mkdir(parents=True)
    out.mkdir(parents=True)
    for name in (
        "train.json",
        "dev.json",
        "holdout.json",
        "categories.json",
        "dev_samples.json",
    ):
        # Preserve exact datasets and dev samples, including their hashes.
        (new / name).write_bytes((old / name).read_bytes())
    write(new / "train_samples.json", rows)
    expanded_manifest = copy.deepcopy(manifest)
    expanded_manifest["sampling"] = {
        "policy": "all_unique_nonreserved_train_rows_at_original_stride",
        "stride": stride,
        "original_pool_preserved": True,
        "parent_manifest_sha256": sha256(old / "manifest.json"),
    }
    expanded_manifest.setdefault("sample_counts", {})["train"] = len(rows)
    expanded_manifest["sample_sha256"] = {
        s: sha256(new / f"{s}_samples.json") for s in ("train", "dev")
    }
    expanded_manifest["prepared_sha256"] = {
        s: sha256(new / f"{s}.json") for s in ("train", "dev", "holdout")
    }
    write(new / "manifest.json", expanded_manifest)
    config["paths"] = {"prepared": str(new), "output": str(out)}
    config["data"]["max_train_samples"] = len(rows)
    config["training"]["clip"]["epochs"] = 16
    config["training_controls"] = {
        "patience": 4,
        "min_delta_macro_f1": 0.002,
        "max_repeats_per_sample_per_epoch": 3,
        "train_monitor_source": "fixed stratified subset of original train pool",
        "comparison": "small-control vs expanded; same controls and epoch ceiling",
        "sam": "reuse existing adapted checkpoint; not retrained in this data ablation",
        "underfitting": "report gradients, fixed train/dev metrics and whether budget ends while dev improves",
        "warning": "More data implies more steps per epoch. Report steps; this does not isolate data volume from compute.",
    }
    import yaml

    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
    counts_old = Counter(r["category_id"] for r in original)
    counts_new = Counter(r["category_id"] for r in rows)
    names = {r["id"]: r["name"] for r in read(new / "categories.json")}

    def support(pool, cid):
        selected = [r for r in pool if r["category_id"] == cid]
        return {
            "samples": len(selected),
            "videos": len({r["video_id"] for r in selected}),
            "instances": len({r["annotation_id"] for r in selected}),
        }

    distribution = [
        {
            "category_id": cid,
            "name": names[cid],
            "old": support(original, cid),
            "expanded": support(rows, cid),
        }
        for cid in sorted(allowed)
    ]
    report = verify_prepared(config)
    write(out / "verification.json", report)
    if not report["ready"]:
        raise ValueError("Expanded preparation failed integrity checks")
    write(
        out / "data_expansion.json",
        {
            "old_samples": len(original),
            "expanded_samples": len(rows),
            "new_samples": len(rows) - len(original),
            "per_category": distribution,
            "train_category_counts_before": dict(counts_old),
            "train_category_counts_after": dict(counts_new),
            "no_reserved_labels": not (set(counts_new) - allowed),
            "unchanged_dev_samples_sha256": sha256(new / "dev_samples.json"),
            "old_prepared": str(old),
            "old_cache": str(root / "runs/exp100_v1/crop_features"),
            "config": str(cfg_path),
            "original_dev_holdout_unchanged": True,
        },
    )
    print("PREPARED", len(original), "->", len(rows), flush=True)


def build_cache(root, config, out):
    import torch
    from PIL import ImageEnhance
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from cv_pipeline.common import seed_all, sha256
    from cv_pipeline.data import Samples
    from cv_pipeline.geometry import crop_instance, mask_box
    from cv_pipeline.models import Clip, load_sam
    from cv_pipeline.training import jitter_box

    cache = out / "crop_features"
    if (cache / "metadata.json").exists():
        return cache
    cache.mkdir(exist_ok=True)
    previous = root / "runs/exp100_v1/crop_features"
    meta = read(previous / "metadata.json")
    original_config = read(root / "runs/exp100_v1/clip_adapt/config.json")
    for section in ("classification",):
        if config[section] != original_config[section]:
            raise ValueError(
                "Crop/text policy changed; cached comparison would not be controlled"
            )
    for key, expected in {
        "sam_adapted_sha256": sha256(config["models"]["sam_adapted"]),
        "sam_checkpoint_sha256": sha256(config["models"]["sam_checkpoint"]),
        "crop_margin": config["classification"]["crop_margin"],
        "background": config["classification"]["background"],
        "box_jitter": config["training"]["sam"]["box_jitter"],
    }.items():
        if meta[key] != expected:
            raise ValueError("Parent feature-cache policy/model mismatch: " + key)
    for split in ("train", "dev"):
        for label, file in (
            ("feature_sha256", f"{split}.npz"),
            ("row_sha256", f"{split}_rows.json"),
        ):
            if meta[label][split] != sha256(previous / file):
                raise ValueError("Corrupt parent feature cache")
    old_rows = read(previous / "train_rows.json")
    if [row_key(r) for r in old_rows] != [
        row_key(r) for r in read(root / "data/prepared_100_v1/train_samples.json")
    ]:
        raise ValueError("Parent feature rows differ from original pool")
    new_rows = read(Path(config["paths"]["prepared"]) / "train_samples.json")
    if [row_key(r) for r in new_rows[: len(old_rows)]] != [
        row_key(r) for r in old_rows
    ]:
        raise ValueError("Expanded pool did not preserve original feature order")
    if (
        sha256(Path(config["paths"]["prepared"]) / "dev_samples.json")
        != meta["sample_sha256"]["dev"]
    ):
        raise ValueError("Dev samples changed")
    data = Samples(config, "train")
    seed_all(config["seed"])
    clip = Clip(
        config,
        read(Path(config["paths"]["prepared"]) / "categories.json"),
        load_adapter=False,
    )
    if (
        clip.revision != meta["clip_revision"]
        or config["models"]["clip"] != meta["clip_model"]
    ):
        raise ValueError("CLIP cache revision mismatch")
    sam = SAM2ImagePredictor(load_sam(config))
    keys = ["gt_masked", "gt_context", "pred_masked", "pred_context"]
    started = time.perf_counter()
    total_new = len(new_rows) - len(old_rows)
    cache_protocol = {
        "config_sha256": sha256(out / "config.json"),
        "parent_metadata_sha256": sha256(previous / "metadata.json"),
        "rows_sha256": sha256(Path(config["paths"]["prepared"]) / "train_samples.json"),
        "chunk_size": 200,
    }
    if (cache / "resume_protocol.json").exists() and read(
        cache / "resume_protocol.json"
    ) != cache_protocol:
        raise ValueError("Resume configuration changed")
    write(cache / "resume_protocol.json", cache_protocol)
    processed_now = 0
    for start in range(len(old_rows), len(new_rows), 200):
        end = min(start + 200, len(new_rows))
        file = cache / f"chunk_{start}_{end}.npz"
        if file.exists():
            with np.load(file) as chunk:
                if len(chunk["labels"]) != end - start:
                    raise ValueError("Invalid cache chunk length")
            continue
        values = {k: [] for k in keys}
        labels, valid = [], []
        for index in range(start, end):
            image, mask, row = data[index]
            token = (str(config["seed"]) + repr(row_key(row))).encode()
            rng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
            )
            image = ImageEnhance.Brightness(image).enhance(
                float(rng.uniform(0.85, 1.15))
            )
            box = jitter_box(
                mask_box(mask),
                *mask.shape,
                rng,
                config["training"]["sam"]["box_jitter"],
            )
            sam.set_image(image)
            predicted, _, _ = sam.predict(box=box, multimask_output=False)
            predicted = predicted[0].astype(bool)
            good = bool(predicted.any())
            crops = [
                crop_instance(
                    image,
                    m,
                    config["classification"]["crop_margin"],
                    key.endswith("masked"),
                    config["classification"]["background"],
                )
                for key, m in zip(
                    keys,
                    [
                        mask,
                        mask,
                        predicted if good else mask,
                        predicted if good else mask,
                    ],
                )
            ]
            features = clip.features(crops).cpu().numpy()
            for key, value in zip(keys, features):
                values[key].append(value)
            labels.append(row["category_id"])
            valid.append(good)
        temporary = file.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(
                f,
                **{k: np.asarray(v, dtype=np.float32) for k, v in values.items()},
                labels=np.array(labels, dtype=np.int64),
                prediction_valid=np.array(valid),
            )
        temporary.replace(file)
        processed_now += end - start
        elapsed = time.perf_counter() - started
        rate = processed_now / max(elapsed, 1e-9)
        remaining = len(new_rows) - end
        write(
            out / "status.json",
            {
                "stage": "feature_cache",
                "new_done": end - len(old_rows),
                "new_total": total_new,
                "samples_per_second": rate,
                "estimated_remaining_minutes": remaining / rate / 60,
            },
        )
        print(
            "CACHE",
            end - len(old_rows),
            "/",
            total_new,
            "ETA min",
            round(remaining / rate / 60, 1),
            flush=True,
        )
    old = np.load(previous / "train.npz")
    chunks = [
        np.load(cache / f"chunk_{start}_{min(start + 200, len(new_rows))}.npz")
        for start in range(len(old_rows), len(new_rows), 200)
    ]
    merged = {
        k: np.concatenate([old[k], *[chunk[k] for chunk in chunks]])
        for k in [*keys, "labels", "prediction_valid"]
    }
    if merged["labels"].tolist() != [r["category_id"] for r in new_rows]:
        raise ValueError("Merged feature labels do not match the expanded sample pool")
    for key in keys:
        if (
            merged[key].shape != (len(new_rows), clip.text.shape[1])
            or not np.isfinite(merged[key]).all()
        ):
            raise ValueError("Invalid feature vectors in expanded cache")
    np.savez_compressed(cache / "train.npz", **merged)
    write(
        cache / "train_rows.json",
        [
            dict(r, prediction_valid=bool(v))
            for r, v in zip(new_rows, merged["prediction_valid"])
        ],
    )
    for name in ("dev.npz", "dev_rows.json"):
        (cache / name).write_bytes((previous / name).read_bytes())
    new_meta = copy.deepcopy(meta)
    prepared = Path(config["paths"]["prepared"])
    new_meta.update(
        manifest_sha256=sha256(prepared / "manifest.json"),
        sample_sha256={
            s: sha256(prepared / f"{s}_samples.json") for s in ("train", "dev")
        },
        feature_sha256={s: sha256(cache / f"{s}.npz") for s in ("train", "dev")},
        row_sha256={s: sha256(cache / f"{s}_rows.json") for s in ("train", "dev")},
        expansion={
            "reused_train": len(old_rows),
            "additional_train": total_new,
            "new_augmentation_rng": "SHA256(seed, sample identity)",
            "dev_reused_byte_identical": True,
        },
    )
    write(cache / "metadata.json", new_meta)
    del clip, sam
    torch.cuda.empty_cache()
    return cache


def fit_arm(config, cache, out, name, original_count):
    import torch
    from torch.nn import functional as F

    from cv_pipeline.common import seed_all
    from cv_pipeline.data import stratified_samples
    from cv_pipeline.models import Clip
    from cv_pipeline.training import (
        _log,
        _save_torch,
        clip_dev_metrics,
        gradient_inventory,
        parameter_inventory,
    )

    dest = out / name
    if (dest / "complete.json").exists():
        return read(dest / "complete.json")
    dest.mkdir(exist_ok=False)
    seed_all(config["seed"])
    rng = np.random.default_rng(config["seed"])
    cfg = config["training"]["clip"]
    train_file, dev_file = np.load(cache / "train.npz"), np.load(cache / "dev.npz")
    count = original_count if name == "small_control" else len(train_file["labels"])
    train = {k: train_file[k][:count] for k in train_file.files}
    dev = {k: dev_file[k] for k in dev_file.files}
    cats = read(Path(config["paths"]["prepared"]) / "categories.json")
    ids = [c["id"] for c in cats]
    reserved = set(config["data"]["reserved_category_ids"])
    if any(
        int(y) in reserved for y in np.concatenate([train["labels"], dev["labels"]])
    ):
        raise ValueError("Reserved label in adaptation features")
    base = [j for j, cid in enumerate(ids) if cid not in reserved]
    base_map = {ids[j]: i for i, j in enumerate(base)}
    kind, bs = config["classification"]["adapter_crop"], cfg["batch_size"]
    clip = Clip(config, cats, load_adapter=False)
    rows = read(cache / "train_rows.json")[:original_count]
    monitor_rows = stratified_samples(rows, set(ids) - reserved, 20, config["seed"])
    positions = {row_key(r): i for i, r in enumerate(rows)}
    monitor_ix = np.array([positions[row_key(r)] for r in monitor_rows])
    monitor = {k: train_file[k][monitor_ix] for k in train_file.files}
    write(dest / "monitor_rows.json", monitor_rows)
    write(
        dest / "trainable_parameters.json",
        {
            "adapter": parameter_inventory(clip.adapter),
            "backbone": parameter_inventory(clip.model),
        },
    )
    write(dest / "config.json", config)

    def fixed_loss(data):
        losses, sizes = [], []
        with torch.no_grad():
            x_np = np.where(
                data["prediction_valid"][:, None],
                data["pred_" + kind],
                data["gt_" + kind],
            )
            for start in range(0, len(x_np), bs):
                x = torch.tensor(x_np[start : start + bs], device=clip.device)
                y = torch.tensor(
                    [base_map[int(cid)] for cid in data["labels"][start : start + bs]],
                    device=clip.device,
                )
                logits = 100 * clip.adapter(x) @ clip.text.T
                loss = F.cross_entropy(logits[:, base], y) + cfg[
                    "distillation_weight"
                ] * F.kl_div(
                    F.log_softmax(logits, dim=-1),
                    F.softmax(100 * x @ clip.text.T, dim=-1),
                    reduction="batchmean",
                )
                losses.append(float(loss))
                sizes.append(len(x))
        return float(np.average(losses, weights=sizes))

    def checkpoint(epoch, score):
        return {
            "adapter": clip.adapter.state_dict(),
            "model_id": config["models"]["clip"],
            "revision": clip.revision,
            "hidden": cfg["adapter_hidden"],
            "crop": kind,
            "epoch": epoch,
            "dev_macro_f1": score,
            "category_ids": ids,
            "reserved_category_ids": sorted(reserved),
            "text_templates": config["classification"]["templates"],
        }

    initial = clip_dev_metrics(clip, dev, ids, kind, bs)
    best = initial["pred_macro_f1"]
    significant_best, best_epoch, stale, steps = best, 0, 0, 0
    _save_torch(dest / "best.pt", checkpoint(0, best))
    write(dest / "initial.json", initial)
    opt = torch.optim.AdamW(
        clip.adapter.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    logs = []
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        sampled, used = capped_indices(train["labels"], rng, 3)
        losses = []
        clip.adapter.train()
        for start in range(0, len(sampled), bs):
            ix = sampled[start : start + bs]
            use_gt = (rng.random(len(ix)) < cfg["gt_probability"]) | ~train[
                "prediction_valid"
            ][ix]
            x = torch.tensor(
                np.where(
                    use_gt[:, None], train["gt_" + kind][ix], train["pred_" + kind][ix]
                ),
                device=clip.device,
            )
            y = torch.tensor(
                [base_map[int(cid)] for cid in train["labels"][ix]], device=clip.device
            )
            logits = 100 * clip.adapter(x) @ clip.text.T
            loss = F.cross_entropy(logits[:, base], y) + cfg[
                "distillation_weight"
            ] * F.kl_div(
                F.log_softmax(logits, dim=-1),
                F.softmax(100 * x @ clip.text.T, dim=-1),
                reduction="batchmean",
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            opt.zero_grad()
            loss.backward()
            if steps == 0:
                gradients = gradient_inventory(clip.adapter)
                if not any((g["gradient_norm"] or 0) > 0 for g in gradients):
                    raise ValueError("Adapter is not learning: no nonzero gradients")
                if any(p.grad is not None for p in clip.model.parameters()):
                    raise ValueError("Frozen backbone received gradients")
                write(dest / "first_backward_gradients.json", gradients)
            torch.nn.utils.clip_grad_norm_(clip.adapter.parameters(), 1.0)
            opt.step()
            steps += 1
            losses.append(float(loss.detach()))
        clip.adapter.eval()
        dev_metrics = clip_dev_metrics(clip, dev, ids, kind, bs)
        train_metrics = clip_dev_metrics(clip, monitor, ids, kind, bs)
        score = dev_metrics["pred_macro_f1"]
        row = {
            "epoch": epoch,
            "optimizer_steps": steps,
            "train_loss": float(np.mean(losses)),
            "train_monitor_loss": fixed_loss(monitor),
            "dev_loss": fixed_loss(dev),
            "train_monitor_f1": train_metrics["pred_macro_f1"],
            **dev_metrics,
            "train_dev_f1_gap": train_metrics["pred_macro_f1"] - score,
            "unique_samples_seen": int((used > 0).sum()),
            "max_sample_repeats": int(used.max()),
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        logs.append(row)
        _log(dest / "history.csv", logs)
        _save_torch(dest / "last.pt", checkpoint(epoch, score))
        if score > best:
            best, best_epoch = score, epoch
            _save_torch(dest / "best.pt", checkpoint(epoch, score))
        if score > significant_best + 0.002:
            significant_best, stale = score, 0
        else:
            stale += 1
        write(
            out / "status.json",
            {
                "stage": name,
                **row,
                "best_epoch": best_epoch,
                "best_dev_f1": best,
                "patience_used": stale,
                "patience": 4,
            },
        )
        print(name, row, flush=True)
        if stale >= 4:
            break
    result = {
        "train_samples": count,
        "epochs": len(logs),
        "optimizer_steps": steps,
        "best_epoch": best_epoch,
        "initial_pred_macro_f1": initial["pred_macro_f1"],
        "best_pred_macro_f1": best,
        "early_stopped": stale >= 4,
        "overfitting_warning": any(r["train_dev_f1_gap"] > 0.15 for r in logs[-3:]),
        "budget_ended_while_improving": len(logs) == cfg["epochs"] and stale < 2,
        "learning_failure_warning": best <= initial["pred_macro_f1"] + 0.002,
        "warning": "Flags are diagnostics, not proof of over/underfitting. Monitor/dev differ in difficulty.",
    }
    write(dest / "complete.json", result)
    clip = None
    torch.cuda.empty_cache()
    return result


def run(root):
    import torch

    from cv_pipeline.common import load_config

    out = root / "runs/exp100_moredata_v1"
    config = load_config(root / "configs/experiment_100_moredata_v1.yaml")
    if (out / "complete.json").exists():
        raise FileExistsError("Experiment already complete")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    free, _ = torch.cuda.mem_get_info()
    if free < 10 * 1024**3:
        raise RuntimeError("Less than 10 GiB free on selected GPU; not starting models")
    write(out / "config.json", config)
    cache = build_cache(root, config, out)
    old_count = read(out / "data_expansion.json")["old_samples"]
    results = {
        arm: fit_arm(config, cache, out, arm, old_count)
        for arm in ("small_control", "expanded")
    }
    reference = read(root / "runs/exp100_v1/clip_adapt/complete.json")
    results["historical_original"] = reference
    results["expanded_beats_small_control"] = (
        results["expanded"]["best_pred_macro_f1"]
        > results["small_control"]["best_pred_macro_f1"]
    )
    results["expanded_beats_historical"] = (
        results["expanded"]["best_pred_macro_f1"] > reference["best_pred_macro_f1"]
    )
    results["scope"] = (
        "Cached dev crops only; not full-pipeline AP or a new test result. No automatic checkpoint promotion."
    )
    write(out / "complete.json", results)
    write(out / "status.json", {"stage": "complete", **results})
    print("EXPERIMENT COMPLETE", json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-only", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.root.resolve())
    else:
        run(args.root.resolve())


if __name__ == "__main__":
    main()
