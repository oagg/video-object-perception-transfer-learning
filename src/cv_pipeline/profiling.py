"""Diagnostic GPU method profiling, kept separate from inference semantics."""

import functools
import os
import time
from collections import defaultdict
from pathlib import Path

from .common import write_json


def profiled_run(c, split, name, **kwargs):
    import numpy as np
    import torch
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    from . import models
    from .pipeline import run

    if split != "dev":
        raise ValueError("Diagnostic profiling is dev-only")
    output = Path(c["paths"]["output"])
    profile = output / f"{name}_profile.json"
    if profile.exists() or (output / name).exists():
        raise FileExistsError("Profile/run already exists; choose a new name")
    device = torch.device(c["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU profiling requires CUDA")

    def sync():
        torch.cuda.synchronize(device)

    sync()
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    durations, patches, groups = defaultdict(list), [], []

    def patch(owner, method, label, generator=False):
        original = getattr(owner, method)
        if generator:

            @functools.wraps(original)
            def wrapped(*args, **kw):
                iterator = iter(original(*args, **kw))
                try:
                    while True:
                        sync()
                        start = time.perf_counter()
                        try:
                            item = next(iterator)
                        except StopIteration:
                            return
                        sync()
                        durations[label].append(time.perf_counter() - start)
                        yield item
                finally:
                    if hasattr(iterator, "close"):
                        iterator.close()
        else:

            @functools.wraps(original)
            def wrapped(*args, **kw):
                sync()
                start = time.perf_counter()
                result = original(*args, **kw)
                sync()
                durations[label].append(time.perf_counter() - start)
                if label == "load_dino":
                    detector = args[0]
                    groups.extend(
                        {
                            "prompt": text,
                            "category_ids": [s[2] for s in spans],
                            "tokens": len(
                                detector.processor.tokenizer(text)["input_ids"]
                            ),
                        }
                        for text, spans in detector.groups
                    )
                return result

        setattr(owner, method, wrapped)
        patches.append((owner, method, original))

    for owner, method, label, generator in [
        (models.Dino, "__init__", "load_dino", False),
        (models.Clip, "__init__", "load_clip_and_text_embeddings", False),
        (models, "load_sam", "load_sam", False),
        (models.Dino, "detect", "dino_detect", False),
        (models.Clip, "features", "clip_visual_features", False),
        (SAM2ImagePredictor, "set_image", "sam_image_encoder", False),
        (SAM2ImagePredictor, "predict", "sam_prompt_and_mask_decoder", False),
        (SAM2VideoPredictor, "init_state", "sam_video_initialization", False),
        (SAM2VideoPredictor, "propagate_in_video", "sam_video_propagation", True),
        (SAM2VideoPredictor, "add_new_mask", "sam_add_mask", False),
        (SAM2VideoPredictor, "remove_object", "sam_remove_object", False),
    ]:
        patch(owner, method, label, generator)
    start, status, error = time.perf_counter(), "failed", None
    try:
        result = run(c, split, name, **kwargs)
        status = "complete"
        return result
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for owner, method, original in reversed(patches):
            setattr(owner, method, original)
        summary = {
            "status": status,
            "error": error,
            "split": split,
            "selected_video_ids": kwargs.get("video_ids"),
            "limit": kwargs.get("limit"),
            "wall_seconds": time.perf_counter() - start,
            "gpu": torch.cuda.get_device_name(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_free_before_bytes": free,
            "gpu_total_bytes": total,
            "process_peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(
                device
            ),
            "process_peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "token_group_count": len(groups),
            "token_groups": groups,
            "stages": {
                label: {
                    "calls": len(values),
                    "total_seconds": sum(values),
                    "mean_seconds": float(np.mean(values)),
                    "p95_seconds": float(np.percentile(values, 95)),
                }
                for label, values in durations.items()
            },
            "notes": [
                "Diagnostic CUDA synchronizations add overhead.",
                "Method timings do not partition wall time; CPU crops, association, I/O "
                "and rendering are not isolated. Model load/download is separate.",
                "Peaks cover this process's PyTorch allocator, not all GPU users.",
                "A selected dev pilot is not a full-split throughput benchmark.",
            ],
        }
        write_json(profile, summary)
        print(f"Profile: {profile}", flush=True)
