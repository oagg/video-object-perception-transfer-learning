"""Explicit opt-in downloads. No large videos downloaded by default."""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

IDS = {
    "train_annotations": "1k-o8gBMD7m1-fghw-a1iNDZCi2ZZgV9g",
    "val_annotations": "1stPD818M3gv7zUV3UIZG1Suru7Tk54jo",
    "train_videos": "1er2lBQLF75TI5O4wzGyur0YYoohMK6C3",
    "val_videos": "1vTYUz_XLOBnYb9e7upJsZM-nQz2S6wDn",
}


EXPECTED_SHA256 = {
    "train_annotations": "17ff02672040ee83f17cb9f9e1c94707769ed6c07ea730421a1185202d7731d5",
    "val_annotations": "fe6e4e025a4cf69f0358d3d14ca6496af33b2f54cf85dac63c8318673109706d",
    "train_videos": "4134387d491df5c9b9637d2b42fa7240ab93a176d79d1f7d38ed803682878324",
    "val_videos": "4bca7a71b0a6f7e4d7cdcc69eae3f159358069d40a896a87a50b05935eaaf0a5",
    "sam": "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
}


def checked_hash(file, key):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if digest != EXPECTED_SHA256[key]:
        raise ValueError(
            f"Incomplete/changed asset: {file}. Restore the original or move the corrupt copy aside explicitly; existing assets are never overwritten."
        )
    return digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", action="store_true")
    p.add_argument("--videos", choices=["train", "val", "both"])
    p.add_argument("--sam", action="store_true")
    p.add_argument("--extract", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "data/lvvis"
    data.mkdir(parents=True, exist_ok=True)
    hashes_path = data / "download_hashes.json"
    manifest = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
    if a.annotations or a.videos:
        import gdown

        chosen = ["train_annotations", "val_annotations"] if a.annotations else []
        if a.videos:
            chosen += [
                s + "_videos"
                for s in (["train", "val"] if a.videos == "both" else [a.videos])
            ]
        for key in chosen:
            split = key.split("_")[0]
            dest = data / (
                split + "_instances.json"
                if key.endswith("annotations")
                else split + ".zip"
            )
            if not dest.exists():
                temp = dest.with_suffix(dest.suffix + ".partial")
                if not gdown.download(id=IDS[key], output=str(temp), quiet=False):
                    raise RuntimeError(f"Download failed: {key}")
                if key.endswith("annotations"):
                    obj = json.loads(temp.read_text())
                    if "annotations" not in obj:
                        raise ValueError("Downloaded file lacks public annotations")
                checked_hash(temp, key)
                temp.replace(dest)
            manifest[str(dest.relative_to(root))] = checked_hash(dest, key)
            if a.extract and dest.suffix == ".zip":
                target = data / split
                target.mkdir(exist_ok=True)
                with zipfile.ZipFile(dest) as z:
                    for item in z.infolist():
                        output = (target / item.filename).resolve()
                        if not output.is_relative_to(target.resolve()):
                            raise ValueError("Unsafe archive path")
                        if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                            raise ValueError("Archive symlink not accepted")
                    z.extractall(target)
                print(
                    "Inspect extracted nesting and verify *_frames in your experiment configuration:",
                    target,
                )
    if a.sam:
        dest = root / "checkpoints/sam2.1_hiera_base_plus.pt"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            temp = dest.with_suffix(".partial")
            urllib.request.urlretrieve(
                "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
                temp,
            )
            checked_hash(temp, "sam")
            temp.replace(dest)
        manifest[str(dest.relative_to(root))] = checked_hash(dest, "sam")
    hashes_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
