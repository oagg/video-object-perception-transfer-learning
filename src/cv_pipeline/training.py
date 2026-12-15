"""Adaptation only on train; selection on dev, never on holdout."""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.nn import functional as F

from .common import read_json, seed_all, sha256, write_json
from .data import Samples, stratified_samples
from .geometry import crop_instance, mask_box, mask_iou
from .models import Clip, load_sam


def jitter_box(box, h, w, rng, amount):
    scale = np.tile(np.maximum(box[2:] - box[:2], 1), 2)
    b = box + rng.uniform(-amount, amount, 4) * scale
    b = np.clip(b, [0, 0, 0, 0], [w, h, w, h])
    if b[2] <= b[0] + 1 or b[3] <= b[1] + 1:
        return box.copy()
    return b


def _new_run(c, name):
    p = Path(c["paths"]["output"]) / name
    p.mkdir(parents=True, exist_ok=False)
    write_json(p / "config.json", c)
    return p


def _save_torch(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _log(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def parameter_inventory(module):
    parameters = [
        {
            "name": n,
            "shape": list(p.shape),
            "count": p.numel(),
            "trainable": p.requires_grad,
        }
        for n, p in module.named_parameters()
    ]
    return {
        "total": sum(p["count"] for p in parameters),
        "trainable": sum(p["count"] for p in parameters if p["trainable"]),
        "parameters": parameters,
    }


def gradient_inventory(module):
    """Evidence from an actual backward pass, distinct from requires_grad flags."""
    return [
        {
            "name": name,
            "trainable": parameter.requires_grad,
            "gradient_norm": float(parameter.grad.detach().norm())
            if parameter.grad is not None
            else None,
        }
        for name, parameter in module.named_parameters()
    ]


def evaluate_sam(c, name):
    """Oracle-box and perturbed-box diagnostics on dev; never holdout."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    out = _new_run(c, name)
    samples = Samples(c, "dev")
    predictor = SAM2ImagePredictor(load_sam(c))
    rng = np.random.default_rng(c["seed"])
    rows = []
    for i in range(len(samples)):
        image, mask, row = samples[i]
        box = mask_box(mask)
        if box is None:
            continue
        predictor.set_image(image)
        for policy in ["oracle", "perturbed"]:
            prompt = (
                box
                if policy == "oracle"
                else jitter_box(
                    box, *mask.shape, rng, c["training"]["sam"]["box_jitter"]
                )
            )
            predicted, _, _ = predictor.predict(box=prompt, multimask_output=False)
            predicted = predicted[0].astype(bool)
            rows.append(
                {
                    **row,
                    "prompt": policy,
                    "iou": mask_iou(predicted, mask),
                    "dice": float(
                        2
                        * (predicted & mask).sum()
                        / max(predicted.sum() + mask.sum(), 1)
                    ),
                }
            )
    write_json(out / "samples.json", rows)
    summary = {
        policy: {
            metric: float(np.mean([r[metric] for r in rows if r["prompt"] == policy]))
            for metric in ["iou", "dice"]
        }
        for policy in ["oracle", "perturbed"]
    }
    write_json(out / "sam_metrics.json", summary)
    return summary


def train_sam(c, name):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    seed_all(c["seed"])
    rng = np.random.default_rng(c["seed"])
    out = _new_run(c, name)
    train, dev = Samples(c, "train"), Samples(c, "dev")
    cfg = c["training"]["sam"]
    model = load_sam(c, adapted=False)
    model.requires_grad_(False)
    model.sam_mask_decoder.requires_grad_(True)
    # These high-resolution projections run inside cached no-grad image features.
    for n, p in model.sam_mask_decoder.named_parameters():
        if n.startswith(("conv_s0.", "conv_s1.")):
            p.requires_grad_(False)
    pred = SAM2ImagePredictor(model)
    write_json(out / "trainable_parameters.json", parameter_inventory(model))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"]
    )
    best = -1.0
    logs = []
    for epoch in range(cfg["epochs"]):
        results = {}
        model.eval()
        for split, data in [("train", train), ("dev", dev)]:
            pass_start = time.perf_counter()
            training = split == "train"
            model.sam_mask_decoder.train(training)
            indices = rng.permutation(len(data)) if training else range(len(data))
            loss_sum = iou_sum = dice_sum = 0.0
            n = 0
            opt.zero_grad()
            for step, i in enumerate(indices):
                im, mask, row = data[int(i)]
                box = mask_box(mask)
                if box is None:
                    raise ValueError("Empty mask in prepared samples")
                if training and rng.random() < 0.5:
                    im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    mask = mask[:, ::-1].copy()
                    box = mask_box(mask)
                if training:
                    box = jitter_box(box, *mask.shape, rng, cfg["box_jitter"])
                # set_image is intentionally no-grad: only the mask decoder is adapted.
                pred.set_image(im)
                with torch.set_grad_enabled(training):
                    b = pred._transforms.transform_boxes(
                        torch.tensor(box, device=c["device"], dtype=torch.float32),
                        normalize=True,
                        orig_hw=mask.shape,
                    )
                    with torch.no_grad():
                        sparse, dense = model.sam_prompt_encoder(
                            points=(
                                b.reshape(-1, 2, 2),
                                torch.tensor([[2, 3]], device=c["device"]),
                            ),
                            boxes=None,
                            masks=None,
                        )
                    logits, quality, _, _ = model.sam_mask_decoder(
                        image_embeddings=pred._features["image_embed"],
                        image_pe=model.sam_prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse,
                        dense_prompt_embeddings=dense,
                        multimask_output=False,
                        repeat_image=False,
                        high_res_features=pred._features["high_res_feats"],
                    )
                    gt = torch.tensor(
                        mask.copy(), device=c["device"], dtype=torch.float32
                    )[None, None]
                    gt_low = F.interpolate(gt, size=logits.shape[-2:], mode="nearest")
                    prob = logits.sigmoid()
                    dice = (2 * (prob * gt_low).sum() + 1) / (
                        prob.sum() + gt_low.sum() + 1
                    )
                    with torch.no_grad():
                        binary = logits > 0
                        target = gt_low > 0
                        qiou = (binary & target).sum().float() / (
                            binary | target
                        ).sum().clamp(min=1)
                    loss = (
                        F.binary_cross_entropy_with_logits(logits, gt_low)
                        + (1 - dice)
                        + 0.1 * F.mse_loss(quality[:, 0], qiou.expand_as(quality[:, 0]))
                    )
                    if training:
                        accum = cfg["grad_accumulation"]
                        group_start = (step // accum) * accum
                        denom = min(accum, len(data) - group_start)
                        (loss / denom).backward()
                        if epoch == 0 and step == 0:
                            write_json(
                                out / "first_backward_gradients.json",
                                gradient_inventory(model),
                            )
                        if (step + 1) % accum == 0 or step + 1 == len(data):
                            torch.nn.utils.clip_grad_norm_(
                                model.sam_mask_decoder.parameters(), 1.0
                            )
                            opt.step()
                            opt.zero_grad()
                with torch.no_grad():
                    output = (
                        F.interpolate(
                            logits.float(),
                            size=mask.shape,
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                        > 0
                    )
                    iou = mask_iou(output.cpu().numpy(), mask)
                loss_sum += float(loss.detach())
                iou_sum += iou
                dice_sum += float(dice.detach())
                n += 1
                if n % cfg.get("log_every", 100) == 0 or n == len(data):
                    elapsed = time.perf_counter() - pass_start
                    print(
                        f"SAM epoch {epoch + 1}/{cfg['epochs']} {split}: "
                        f"{n}/{len(data)} samples; loss={loss_sum / n:.4f}; "
                        f"elapsed={elapsed:.1f}s; ETA pass={elapsed / n * (len(data) - n):.1f}s",
                        flush=True,
                    )
            results[split + "_loss"] = loss_sum / max(n, 1)
            results[split + "_iou"] = iou_sum / max(n, 1)
        logs.append({"epoch": epoch + 1, **results})
        _log(out / "history.csv", logs)
        state = {
            "decoder": model.sam_mask_decoder.state_dict(),
            "epoch": epoch + 1,
            "dev_iou": results["dev_iou"],
            "sam_config": c["models"]["sam_config"],
            "base_sha256": sha256(c["models"]["sam_checkpoint"]),
        }
        _save_torch(out / "last.pt", state)
        if results["dev_iou"] > best:
            best = results["dev_iou"]
            _save_torch(out / "best.pt", state)
        print(logs[-1], flush=True)
    return out


def cache_features(c, name, train_per_category=None, dev_per_category=None):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    seed_all(c["seed"])
    rng = np.random.default_rng(c["seed"])
    out = _new_run(c, name)
    categories = read_json(Path(c["paths"]["prepared"]) / "categories.json")
    clip = Clip(c, categories, load_adapter=False)
    sam = SAM2ImagePredictor(load_sam(c))
    for split in ["train", "dev"]:
        data = Samples(c, split)
        quota = train_per_category if split == "train" else dev_per_category
        if quota is not None:
            allowed = set(c["data"]["category_ids"]) - set(
                c["data"]["reserved_category_ids"]
            )
            data.rows = stratified_samples(data.rows, allowed, quota, c["seed"])
        features = {
            k: [] for k in ["gt_masked", "gt_context", "pred_masked", "pred_context"]
        }
        labels = []
        rows = []
        for i in range(len(data)):
            im, mask, row = data[i]
            box = mask_box(mask)
            if box is None:
                continue
            if split == "train":
                im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.85, 1.15)))
            box = jitter_box(box, *mask.shape, rng, c["training"]["sam"]["box_jitter"])
            sam.set_image(im)
            pred, _, _ = sam.predict(box=box, multimask_output=False)
            pred = pred[0].astype(bool)
            # Empty prediction is a failed sample, not a fabricated mask. Report it.
            if not pred.any():
                pred = None
            crops = []
            keys = []
            for kind, msk in [("gt", mask), ("pred", pred)]:
                for context in ["masked", "context"]:
                    keys.append(kind + "_" + context)
                    crops.append(
                        crop_instance(
                            im,
                            mask if msk is None else msk,
                            c["classification"]["crop_margin"],
                            context == "masked",
                            c["classification"]["background"],
                        )
                    )
            embs = clip.features(crops).cpu().numpy()
            for key, emb in zip(keys, embs):
                features[key].append(emb)
            labels.append(row["category_id"])
            rows.append(dict(row, prediction_valid=pred is not None))
            if (i + 1) % 100 == 0:
                print(f"{split}: {i + 1}/{len(data)} crops", flush=True)
        np.savez_compressed(
            out / f"{split}.npz",
            **{k: np.asarray(v, dtype=np.float32) for k, v in features.items()},
            labels=np.asarray(labels, dtype=np.int64),
            prediction_valid=np.array([r["prediction_valid"] for r in rows]),
        )
        write_json(out / f"{split}_rows.json", rows)
    write_json(
        out / "metadata.json",
        {
            "clip_model": c["models"]["clip"],
            "clip_revision": clip.revision,
            "manifest_sha256": sha256(Path(c["paths"]["prepared"]) / "manifest.json"),
            "sam_adapted_sha256": sha256(c["models"]["sam_adapted"])
            if c["models"].get("sam_adapted")
            else None,
            "sam_checkpoint_sha256": sha256(c["models"]["sam_checkpoint"]),
            "categories_sha256": sha256(
                Path(c["paths"]["prepared"]) / "categories.json"
            ),
            "sample_sha256": {
                s: sha256(Path(c["paths"]["prepared"]) / f"{s}_samples.json")
                for s in ("train", "dev")
            },
            "crop_margin": c["classification"]["crop_margin"],
            "background": c["classification"]["background"],
            "box_jitter": c["training"]["sam"]["box_jitter"],
            "cache_scope": {
                "train_per_category": train_per_category,
                "dev_per_category": dev_per_category,
            },
            "feature_sha256": {s: sha256(out / f"{s}.npz") for s in ("train", "dev")},
            "row_sha256": {s: sha256(out / f"{s}_rows.json") for s in ("train", "dev")},
            "empty_prediction_policy": "GT fallback stored but excluded from predicted-mask validation metrics; train uses GT for these samples.",
        },
    )
    return out


def clip_dev_metrics(clip, dev, ids, kind, batch_size, adapted=True):
    from sklearn.metrics import f1_score

    metrics = {}
    with torch.no_grad():
        for source in ("gt", "pred"):
            valid = (
                np.ones(len(dev["labels"]), dtype=bool)
                if source == "gt"
                else dev["prediction_valid"]
            )
            truth = dev["labels"][valid]
            predictions = []
            x = dev[source + "_" + kind][valid]
            for start in range(0, len(x), batch_size):
                emb = torch.tensor(x[start : start + batch_size], device=clip.device)
                if adapted:
                    emb = clip.adapter(emb)
                columns = (emb @ clip.text.T).argmax(1).cpu().numpy()
                predictions.extend(ids[j] for j in columns)
            metrics[source + "_accuracy"] = (
                float(np.mean(np.asarray(predictions) == truth)) if len(truth) else 0.0
            )
            metrics[source + "_macro_f1"] = (
                float(
                    f1_score(
                        truth,
                        predictions,
                        labels=sorted(set(map(int, truth))),
                        average="macro",
                        zero_division=0,
                    )
                )
                if len(truth)
                else 0.0
            )
        metrics["pred_coverage"] = float(dev["prediction_valid"].mean())
    return metrics


def train_clip(c, cache, name):

    seed_all(c["seed"])
    rng = np.random.default_rng(c["seed"])
    out = _new_run(c, name)
    cache = Path(cache)
    meta = read_json(cache / "metadata.json")
    if meta["manifest_sha256"] != sha256(
        Path(c["paths"]["prepared"]) / "manifest.json"
    ):
        raise ValueError("Feature split mismatch")
    prepared = Path(c["paths"]["prepared"])
    expected = {
        "categories_sha256": sha256(prepared / "categories.json"),
        "sample_sha256": {
            s: sha256(prepared / f"{s}_samples.json") for s in ("train", "dev")
        },
        "crop_margin": c["classification"]["crop_margin"],
        "background": c["classification"]["background"],
        "box_jitter": c["training"]["sam"]["box_jitter"],
        "sam_checkpoint_sha256": sha256(c["models"]["sam_checkpoint"]),
        "sam_adapted_sha256": sha256(c["models"]["sam_adapted"])
        if c["models"].get("sam_adapted")
        else None,
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Cache provenance mismatch; regenerate cache with this config and samples"
        )
    cats = read_json(Path(c["paths"]["prepared"]) / "categories.json")
    clip = Clip(c, cats, load_adapter=False)
    if (
        meta["clip_revision"] != clip.revision
        or meta["clip_model"] != c["models"]["clip"]
    ):
        raise ValueError("Feature backbone mismatch")
    cfg = c["training"]["clip"]
    kind = c["classification"]["adapter_crop"]
    train = np.load(cache / "train.npz")
    dev = np.load(cache / "dev.npz")
    for split, data in (("train", train), ("dev", dev)):
        if meta.get("feature_sha256", {}).get(split) != sha256(cache / f"{split}.npz"):
            raise ValueError("Corrupted/modified feature archive")
        if meta.get("row_sha256", {}).get(split) != sha256(
            cache / f"{split}_rows.json"
        ):
            raise ValueError("Corrupted/modified cache row mapping")
        rows = read_json(cache / f"{split}_rows.json")
        if [r["category_id"] for r in rows] != data["labels"].tolist():
            raise ValueError("Feature labels do not match source rows")
        allowed_rows = {
            (r["video_id"], r["annotation_id"], r["frame_index"], r["category_id"])
            for r in read_json(prepared / f"{split}_samples.json")
        }
        if any(
            (r["video_id"], r["annotation_id"], r["frame_index"], r["category_id"])
            not in allowed_rows
            for r in rows
        ):
            raise ValueError("Cache includes samples outside prepared adaptation split")
    write_json(
        out / "trainable_parameters.json",
        {
            "frozen_clip": parameter_inventory(clip.model),
            "trainable_adapter": parameter_inventory(clip.adapter),
            "method": "Residual feature adapter. No full fine-tuning of the ViT or text encoder.",
        },
    )
    ids = [x["id"] for x in cats]
    cid_to_index = {cid: i for i, cid in enumerate(ids)}
    reserved = set(c["data"]["reserved_category_ids"])
    base = [i for i, cid in enumerate(ids) if cid not in reserved]
    base_map = {col: i for i, col in enumerate(base)}
    for label, data in (("train", train), ("dev", dev)):
        if any(
            int(cid) not in cid_to_index or int(cid) in reserved
            for cid in data["labels"]
        ):
            raise ValueError(f"Reserved/unknown category in {label} adaptation cache")
        n = len(data["labels"])
        if not n or any(
            len(data[k]) != n
            for k in (
                "prediction_valid",
                "gt_masked",
                "gt_context",
                "pred_masked",
                "pred_context",
            )
        ):
            raise ValueError(f"Empty/misaligned {label} feature cache")
        if data["prediction_valid"].dtype.kind != "b":
            raise ValueError("Prediction validity must be a boolean vector")
        for key in ("gt_masked", "gt_context", "pred_masked", "pred_context"):
            if (
                data[key].shape != (n, clip.text.shape[1])
                or not np.isfinite(data[key]).all()
            ):
                raise ValueError(f"Invalid {label} {key} embeddings")
    if not dev["prediction_valid"].any():
        raise ValueError("No valid predicted dev crops for checkpoint selection")
    baseline = {
        crop: clip_dev_metrics(clip, dev, ids, crop, cfg["batch_size"], adapted=False)
        for crop in ("masked", "context")
    }
    write_json(out / "baseline_metrics.json", baseline)
    counts = {
        int(cid): int((train["labels"] == cid).sum())
        for cid in np.unique(train["labels"])
    }
    weights = np.array([1 / counts[int(cid)] for cid in train["labels"]])
    weights /= weights.sum()
    opt = torch.optim.AdamW(
        clip.adapter.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )

    def checkpoint(epoch, score):
        return {
            "adapter": clip.adapter.state_dict(),
            "model_id": c["models"]["clip"],
            "revision": clip.revision,
            "hidden": cfg["adapter_hidden"],
            "crop": kind,
            "epoch": epoch,
            "dev_macro_f1": score,
            "category_ids": ids,
            "reserved_category_ids": sorted(reserved),
            "text_templates": c["classification"]["templates"],
            "cache_metadata_sha256": sha256(cache / "metadata.json"),
        }

    # A trained adapter must beat the identity candidate on the same cached dev
    # crops. Epoch 0 is explicitly preserved if adaptation never improves it.
    best = baseline[kind]["pred_macro_f1"]
    best_epoch = 0
    _save_torch(out / "best.pt", checkpoint(0, best))
    logs = []
    for epoch in range(cfg["epochs"]):
        clip.adapter.train()
        losses = []
        sampled = rng.choice(len(weights), len(weights), replace=True, p=weights)
        for start in range(0, len(sampled), cfg["batch_size"]):
            ix = sampled[start : start + cfg["batch_size"]]
            use_gt = (rng.random(len(ix)) < cfg["gt_probability"]) | ~train[
                "prediction_valid"
            ][ix]
            x = np.where(
                use_gt[:, None], train["gt_" + kind][ix], train["pred_" + kind][ix]
            )
            x = torch.tensor(x, device=c["device"])
            adapted = clip.adapter(x)
            y = torch.tensor(
                [base_map[cid_to_index[int(cid)]] for cid in train["labels"][ix]],
                device=c["device"],
            )
            logits = 100 * adapted @ clip.text.T
            teacher = 100 * x @ clip.text.T
            loss = F.cross_entropy(logits[:, base], y) + cfg[
                "distillation_weight"
            ] * F.kl_div(
                F.log_softmax(logits, dim=-1),
                F.softmax(teacher, dim=-1),
                reduction="batchmean",
            )
            opt.zero_grad()
            loss.backward()
            if epoch == 0 and start == 0:
                write_json(
                    out / "first_backward_gradients.json",
                    {
                        "adapter": gradient_inventory(clip.adapter),
                        "backbone_has_gradients": any(
                            p.grad is not None for p in clip.model.parameters()
                        ),
                    },
                )
            torch.nn.utils.clip_grad_norm_(clip.adapter.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        clip.adapter.eval()
        metrics = clip_dev_metrics(clip, dev, ids, kind, cfg["batch_size"])
        logs.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), **metrics}
        )
        _log(out / "history.csv", logs)
        state = checkpoint(epoch + 1, metrics["pred_macro_f1"])
        _save_torch(out / "last.pt", state)
        if metrics["pred_macro_f1"] > best:
            best = metrics["pred_macro_f1"]
            best_epoch = epoch + 1
            _save_torch(out / "best.pt", state)
        print(logs[-1], flush=True)
    write_json(
        out / "complete.json",
        {
            "epochs": cfg["epochs"],
            "best_epoch": best_epoch,
            "initial_pred_macro_f1": baseline[kind]["pred_macro_f1"],
            "best_pred_macro_f1": best,
            "beats_initial": best > baseline[kind]["pred_macro_f1"],
        },
    )
    return out
