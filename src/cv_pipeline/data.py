import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from PIL import Image

from .common import read_json, sha256, write_json
from .geometry import decode_mask


def frame_path(root, name):
    root = Path(root)
    parts = str(name).replace("\\", "/").split("/")
    if ".." in parts:
        raise ValueError("Parent traversal in dataset file_names")
    for rel in [Path(*parts), Path(*parts[-2:])]:
        for base in [root, root / "JPEGImages"]:
            path = base / rel
            if path.is_file():
                return path
    raise FileNotFoundError(f"{name} not found under {root}; check *_frames in config")


def validate_dataset(ds):
    if not ds.get("annotations"):
        raise ValueError("Expected public instance annotations, not test metadata")
    videos = {v["id"]: v for v in ds["videos"]}
    if len(videos) != len(ds["videos"]):
        raise ValueError("Duplicate video IDs")
    cats = {c["id"] for c in ds["categories"]}
    aids = set()
    for a in ds["annotations"]:
        if a["id"] in aids:
            raise ValueError("Duplicate annotation IDs")
        aids.add(a["id"])
        v = videos[a["video_id"]]
        if a["category_id"] not in cats:
            raise ValueError("Unknown category ID")
        if (
            len(v["file_names"]) != v["length"]
            or len(a["segmentations"]) != v["length"]
        ):
            raise ValueError(f"Temporal alignment error in annotation {a['id']}")
    return videos


def audit(c):
    report = {}
    for split in ["train", "val"]:
        p = c["data"][split + "_annotations"]
        ds = read_json(p)
        videos = validate_dataset(ds)
        instances = Counter()
        masks = Counter()
        support = defaultdict(set)
        for a in ds["annotations"]:
            cid = a["category_id"]
            instances[cid] += 1
            masks[cid] += sum(bool(s) for s in a["segmentations"])
            support[cid].add(a["video_id"])
        missing = []
        for v in videos.values():
            for name in v["file_names"]:
                try:
                    frame_path(c["data"][split + "_frames"], name)
                except FileNotFoundError:
                    if len(missing) < 20:
                        missing.append(name)
        report[split] = {
            "annotation_sha256": sha256(p),
            "videos": len(videos),
            "frames": sum(v["length"] for v in videos.values()),
            "instances": len(ds["annotations"]),
            "missing_frames_examples": missing,
            "categories": [
                dict(
                    id=x["id"],
                    name=x["name"],
                    instances=instances[x["id"]],
                    masks=masks[x["id"]],
                    videos=len(support[x["id"]]),
                )
                for x in ds["categories"]
            ],
        }
    report["caution"] = (
        "Train is not exhaustively annotated. Null masks are not automatically unannotated frames."
    )
    out = Path(c["paths"]["prepared"]) / "audit.json"
    write_json(out, report)
    return out


def _source_key(v):
    return next(
        (
            str(v[k])
            for k in ["source_video_id", "youtube_id", "url", "flickr_url"]
            if v.get(k) and str(v[k]).strip()
        ),
        str(v["id"]),
    )


def stratified_samples(rows, category_ids, quota, seed):
    """Deterministic category quotas, cycling videos then instances; no replacement."""
    if quota < 1:
        raise ValueError("Per-category quota must be positive")
    rng = random.Random(seed)
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        grouped[row["category_id"]][row["video_id"]][row["annotation_id"]].append(row)
    result = []
    for cid in sorted(category_ids):
        video_queues = {}
        for vid, annotations in sorted(grouped[cid].items()):
            instances = []
            for _, values in sorted(annotations.items()):
                values = list(values)
                rng.shuffle(values)
                instances.append(deque(values))
            rng.shuffle(instances)
            video_queues[vid] = deque(instances)
        vids = list(video_queues)
        rng.shuffle(vids)
        vids = deque(vids)
        picked = 0
        while vids and picked < quota:
            vid = vids.popleft()
            instances = video_queues[vid]
            frames = instances.popleft()
            result.append(frames.popleft())
            picked += 1
            if frames:
                instances.append(frames)
            if instances:
                vids.append(vid)
    rng.shuffle(result)
    return result


def prepare(c):
    out = Path(c["paths"]["prepared"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError(
            "Prepared manifest exists. Use a NEW prepared directory for another split."
        )
    train, val = (
        read_json(c["data"]["train_annotations"]),
        read_json(c["data"]["val_annotations"]),
    )
    validate_dataset(train)
    validate_dataset(val)
    byid = {x["id"]: x for x in val["categories"]}
    train_categories = {x["id"]: x["name"] for x in train["categories"]}
    for cid, cat in byid.items():
        if cid in train_categories and train_categories[cid] != cat["name"]:
            raise ValueError(f"Category ID {cid} has different names in train and val")
    selected = c["data"]["category_ids"] or sorted(byid)
    if not set(selected) <= set(byid):
        raise ValueError("Unknown category_ids")
    reserved = set(c["data"]["reserved_category_ids"])
    if not reserved <= set(selected):
        raise ValueError("Reserved IDs must be in selected categories")
    groups = defaultdict(list)
    for v in val["videos"]:
        groups[_source_key(v)].append(v["id"])
    keys = sorted(groups)
    random.Random(c["seed"]).shuffle(keys)
    if len(keys) < 2:
        raise ValueError("Need at least two independent validation videos")
    n = max(1, min(len(keys) - 1, round(len(keys) * c["data"]["dev_fraction"])))
    dev = {i for k in keys[:n] for i in groups[k]}
    hold = {i for k in keys[n:] for i in groups[k]}
    split_ids = {
        "train": {v["id"] for v in train["videos"]},
        "dev": dev,
        "holdout": hold,
    }
    counts = {}
    for split, ids in split_ids.items():
        ds = train if split == "train" else val
        allowed = set(selected) - reserved if split == "train" else set(selected)
        subset = {
            "videos": [v for v in ds["videos"] if v["id"] in ids],
            "annotations": [
                a
                for a in ds["annotations"]
                if a["video_id"] in ids and a["category_id"] in allowed
            ],
            "categories": [byid[i] for i in selected],
        }
        write_json(out / f"{split}.json", subset)
        counts[split] = dict(
            videos=len(subset["videos"]), instances=len(subset["annotations"])
        )
    write_json(out / "categories.json", [byid[i] for i in selected])
    manifest = {
        "seed": c["seed"],
        "category_ids": selected,
        "reserved_category_ids": sorted(reserved),
        "source_hashes": {
            s: sha256(c["data"][s + "_annotations"]) for s in ["train", "val"]
        },
        "split_video_ids": {s: sorted(ids) for s, ids in split_ids.items()},
        "counts": counts,
        "protocol": "Project split: official train for adaptation, public val split into dev/holdout.",
        "warning": "Grouped by available source ID/URL. Manual near-duplicate review remains necessary.",
    }
    for split in ["train", "dev"]:
        subset = read_json(out / f"{split}.json")
        rows = []
        for a in subset["annotations"]:
            if a.get("iscrowd", 0) or (split == "dev" and a["category_id"] in reserved):
                continue
            for f in range(0, len(a["segmentations"]), c["data"]["sample_stride"]):
                if a["segmentations"][f]:
                    rows.append(
                        {
                            "annotation_id": a["id"],
                            "video_id": a["video_id"],
                            "frame_index": f,
                            "category_id": a["category_id"],
                        }
                    )
        random.Random(c["seed"]).shuffle(rows)
        limit = c["data"][
            "max_train_samples" if split == "train" else "max_dev_samples"
        ]
        policy = c.get("preparation", {})
        if (
            policy.get("policy")
            == "per_category_round_robin_videos_then_instances_without_replacement"
        ):
            rows = stratified_samples(
                rows,
                set(selected) - reserved,
                policy[f"{split}_quota_per_category"],
                c["seed"],
            )
            if limit and len(rows) > limit:
                raise ValueError(
                    "Global sample limit is smaller than stratified quotas"
                )
        elif limit:
            rows = rows[:limit]
        if not rows:
            raise ValueError(
                f"No adaptation samples for {split}; check selected categories"
            )
        write_json(out / f"{split}_samples.json", rows)
    manifest["sampling"] = c.get("preparation", {"policy": "legacy_global_shuffle"})
    manifest["sample_counts"] = {
        s: len(read_json(out / f"{s}_samples.json")) for s in ("train", "dev")
    }
    manifest["sample_sha256"] = {
        s: sha256(out / f"{s}_samples.json") for s in ("train", "dev")
    }
    manifest["prepared_sha256"] = {
        s: sha256(out / f"{s}.json") for s in ("train", "dev", "holdout")
    }
    # A manifest marks successful preparation, not a partially written split.
    write_json(out / "manifest.json", manifest)
    return manifest


class Samples:
    def __init__(self, c, split):
        if split not in ["train", "dev"]:
            raise ValueError("Training utilities cannot access holdout")
        p = Path(c["paths"]["prepared"])
        ds = read_json(p / f"{split}.json")
        self.rows = read_json(p / f"{split}_samples.json")
        self.videos = {v["id"]: v for v in ds["videos"]}
        self.anns = {a["id"]: a for a in ds["annotations"]}
        reserved = set(c["data"].get("reserved_category_ids", []))
        for row in self.rows:
            if row["category_id"] in reserved:
                raise ValueError(f"Reserved label in {split} adaptation samples")
            a = self.anns[row["annotation_id"]]
            if (
                a["category_id"] != row["category_id"]
                or a["video_id"] != row["video_id"]
            ):
                raise ValueError("Prepared sample does not match its annotation")
        self.root = c["data"]["train_frames" if split == "train" else "val_frames"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        v = self.videos[r["video_id"]]
        a = self.anns[r["annotation_id"]]
        im = Image.open(
            frame_path(self.root, v["file_names"][r["frame_index"]])
        ).convert("RGB")
        if im.size != (v["width"], v["height"]):
            raise ValueError("Image dimensions disagree with annotation")
        mask = decode_mask(
            a["segmentations"][r["frame_index"]], v["height"], v["width"]
        )
        return im, mask, r
