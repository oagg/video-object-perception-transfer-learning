import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


def decode_mask(seg, height, width):
    if seg is None or (isinstance(seg, list) and not seg):
        return np.zeros((height, width), dtype=bool)
    from pycocotools import mask as mu

    if isinstance(seg, list):
        rle = mu.merge(mu.frPyObjects(seg, height, width))
    elif isinstance(seg.get("counts"), list):
        rle = mu.frPyObjects(seg, height, width)
    else:
        rle = dict(seg)
        if isinstance(rle["counts"], str):
            rle["counts"] = rle["counts"].encode()
    arr = mu.decode(rle)
    if arr.ndim == 3:
        arr = arr.any(axis=2)
    if arr.shape != (height, width):
        raise ValueError(f"Mask shape {arr.shape} != {(height, width)}")
    return arr.astype(bool)


def encode_mask(mask):
    from pycocotools import mask as mu

    rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode()
    return rle


def mask_box(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


def box_iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = np.maximum(hi - lo, 0).prod()
    union = (
        np.maximum(a[2:] - a[:2], 0).prod()
        + np.maximum(b[2:] - b[:2], 0).prod()
        - inter
    )
    return float(inter / union) if union > 0 else 0.0


def mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def temporal_iou(a, b, h, w):
    if len(a) != len(b):
        raise ValueError("Trajectory lengths differ")
    inter = union = 0
    for x, y in zip(a, b):
        ma, mb = decode_mask(x, h, w), decode_mask(y, h, w)
        inter += np.logical_and(ma, mb).sum()
        union += np.logical_or(ma, mb).sum()
    return float(inter / union) if union else 0.0


def match_masks(track_masks, detection_masks, threshold):
    """Gated Hungarian assignment; class-independent to preserve CLIP ablation."""
    ids = list(track_masks)
    if not ids or not detection_masks:
        return {}, list(range(len(detection_masks)))
    matrix = np.array(
        [[mask_iou(track_masks[i], d) for d in detection_masks] for i in ids]
    )
    # Forbidden edges must not displace valid edges during the assignment.
    cost = np.where(matrix >= threshold, 1 - matrix, 1e6)
    rows, cols = linear_sum_assignment(cost)
    matches = {
        int(col): ids[row]
        for row, col in zip(rows, cols)
        if matrix[row, col] >= threshold
    }
    return matches, [i for i in range(len(detection_masks)) if i not in matches]


def crop_instance(image, mask, margin=0.1, masked=True, background=(127, 127, 127)):
    box = mask_box(mask)
    if box is None:
        return None
    h, w = mask.shape
    dx, dy = (box[2:] - box[:2]) * margin
    x1, y1 = np.maximum(np.floor(box[:2] - [dx, dy]), 0).astype(int)
    x2, y2 = np.minimum(np.ceil(box[2:] + [dx, dy]), [w, h]).astype(int)
    arr = np.asarray(image).copy()
    if arr.shape[:2] != mask.shape:
        raise ValueError("Image and mask coordinates differ")
    if masked:
        arr[~mask] = background
    return Image.fromarray(arr[y1:y2, x1:x2])


def make_prompt_groups(categories, tokenizer, max_tokens=256):
    """Token-aware grouping with exact character spans for category scoring."""
    result, current = [], []

    def pack(items):
        text, spans = "", []
        for cat in items:
            name = cat["name"].strip().lower().replace(".", " ")
            start = len(text)
            text += name + ". "
            spans.append((start, start + len(name), int(cat["id"])))
        return text.strip(), spans

    for cat in categories:
        text, _ = pack(current + [cat])
        if len(tokenizer(text, add_special_tokens=True)["input_ids"]) > max_tokens:
            if not current:
                raise ValueError(f"Category exceeds token budget: {cat}")
            result.append(pack(current))
            current = []
        current.append(cat)
        text, _ = pack(current)
        if len(tokenizer(text, add_special_tokens=True)["input_ids"]) > max_tokens:
            raise ValueError(f"Category exceeds token budget: {cat}")
    if current:
        result.append(pack(current))
    return result


def merge_detections(detections, iou_threshold, max_detections):
    """Class-independent greedy deduplication, preserving class evidence."""
    kept = []
    for det in sorted(detections, key=lambda d: d["score"], reverse=True):
        other = next(
            (k for k in kept if box_iou(k["box"], det["box"]) >= iou_threshold), None
        )
        if other is not None:
            for cid, s in det["class_scores"].items():
                other["class_scores"][cid] = max(s, other["class_scores"].get(cid, 0))
        elif len(kept) < max_detections:
            kept.append(dict(det, class_scores=dict(det["class_scores"])))
    return kept
