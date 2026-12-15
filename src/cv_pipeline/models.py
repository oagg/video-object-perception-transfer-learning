"""GPU backends. APIs target transformers 4.51.3 and pinned SAM 2 source."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import make_prompt_groups, merge_detections


class Dino:
    def __init__(self, c, categories):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = c["device"]
        self.cfg = c["detector"]
        m = c["models"]
        self.processor = AutoProcessor.from_pretrained(
            m["dino"], revision=m["dino_revision"]
        )
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(
                m["dino"], revision=m["dino_revision"]
            )
            .to(self.device)
            .eval()
        )
        self.groups = make_prompt_groups(
            categories, self.processor.tokenizer, min(256, self.cfg["max_tokens"])
        )
        self.revision = getattr(self.model.config, "_commit_hash", None)

    @torch.inference_mode()
    def detect(self, image):
        result = []
        w, h = image.size
        for text, spans in self.groups:
            inputs = self.processor(images=image, text=text, return_tensors="pt").to(
                self.device
            )
            if inputs["input_ids"].shape[1] > 256:
                raise ValueError("Prompt unexpectedly exceeds token budget")
            offsets = self.processor.tokenizer(text, return_offsets_mapping=True)[
                "offset_mapping"
            ]
            out = self.model(**inputs)
            logits = out.logits[0].sigmoid()
            # Map token spans to exact category IDs, avoiding ambiguous decoded phrases.
            scores = []
            for start, end, cid in spans:
                idx = [
                    j
                    for j, (a, b) in enumerate(offsets)
                    if b > a and a < end and b > start
                ]
                if not idx:
                    raise ValueError(f"Empty token span for category {cid}")
                scores.append(logits[:, idx].mean(dim=-1))
            scores = torch.stack(scores, dim=1)
            best = scores.max(dim=1).values
            for q in torch.where(best >= self.cfg["threshold"])[0].tolist():
                cx, cy, bw, bh = out.pred_boxes[0, q].float().cpu().numpy()
                box = np.array(
                    [
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    ]
                )
                box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                result.append(
                    {
                        "box": box.tolist(),
                        "score": float(best[q]),
                        "class_scores": {
                            str(cid): float(scores[q, j])
                            for j, (_, _, cid) in enumerate(spans)
                        },
                    }
                )
        return merge_detections(result, self.cfg["nms_iou"], self.cfg["max_detections"])


def load_sam(c, video=False, adapted=True):
    from sam2.build_sam import build_sam2, build_sam2_video_predictor

    m = c["models"]
    ckpt = Path(m["sam_checkpoint"])
    if not ckpt.is_file():
        raise FileNotFoundError(f"Download SAM checkpoint first: {ckpt}")
    from .integrity import checkpoint_integrity

    integrity = checkpoint_integrity(ckpt, m.get("sam_checkpoint_sha256"))
    if not integrity["ok"]:
        raise ValueError(integrity["error"] + f": {ckpt}")
    model = (build_sam2_video_predictor if video else build_sam2)(
        m["sam_config"], str(ckpt), device=c["device"], apply_postprocessing=False
    )
    if adapted and m.get("sam_adapted"):
        integrity = checkpoint_integrity(m["sam_adapted"])
        if not integrity["ok"]:
            raise ValueError(integrity["error"] + f": {m['sam_adapted']}")
        state = torch.load(m["sam_adapted"], map_location="cpu", weights_only=True)
        from .common import sha256

        if (
            state["base_sha256"] != sha256(ckpt)
            or state["sam_config"] != m["sam_config"]
        ):
            raise ValueError("SAM decoder checkpoint does not match base model/config")
        model.sam_mask_decoder.load_state_dict(state["decoder"])
    return model.eval()


class ResidualAdapter(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.normalize(x + self.net(x), dim=-1)


class Clip:
    def __init__(self, c, categories, load_adapter=True):
        from transformers import CLIPModel, CLIPProcessor

        m = c["models"]
        self.c = c
        self.device = c["device"]
        self.categories = categories
        self.processor = CLIPProcessor.from_pretrained(
            m["clip"], revision=m["clip_revision"]
        )
        self.model = (
            CLIPModel.from_pretrained(m["clip"], revision=m["clip_revision"])
            .to(self.device)
            .eval()
        )
        self.model.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)
        self.adapter = ResidualAdapter(
            self.model.config.projection_dim, c["training"]["clip"]["adapter_hidden"]
        ).to(self.device)
        if load_adapter and m.get("clip_adapter"):
            state = torch.load(m["clip_adapter"], map_location="cpu", weights_only=True)
            if state["model_id"] != m["clip"]:
                raise ValueError("CLIP adapter backbone mismatch")
            if state["revision"] != self.revision:
                raise ValueError("CLIP adapter revision mismatch")
            if state["crop"] != c["classification"]["adapter_crop"]:
                raise ValueError("Adapter crop policy mismatch")
            if state["hidden"] != c["training"]["clip"]["adapter_hidden"]:
                raise ValueError("Adapter hidden dimension mismatch")
            if state.get("category_ids") and state["category_ids"] != [
                x["id"] for x in categories
            ]:
                raise ValueError("Adapter category catalog/order mismatch")
            if (
                state.get("text_templates")
                and state["text_templates"] != c["classification"]["templates"]
            ):
                raise ValueError("Adapter text-template mismatch")
            self.adapter.load_state_dict(state["adapter"])
        self.adapter.eval()
        vectors = []
        with torch.no_grad():
            for cat in categories:
                texts = [
                    t.format(cat["name"].replace("_", " "))
                    for t in c["classification"]["templates"]
                ]
                enc = self.processor(text=texts, return_tensors="pt", padding=True).to(
                    self.device
                )
                emb = F.normalize(self.model.get_text_features(**enc), dim=-1)
                vectors.append(F.normalize(emb.mean(0), dim=-1))
        self.text = torch.stack(vectors)

    @torch.no_grad()
    def features(self, images):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_image_features(**inputs).float(), dim=-1)

    @torch.no_grad()
    def scores(self, images, adapted=False):
        batches = []
        bs = self.c["classification"]["batch_size"]
        for start in range(0, len(images), bs):
            x = self.features(images[start : start + bs])
            if adapted:
                x = self.adapter(x)
            batches.append((x @ self.text.T).cpu().numpy())
        return (
            np.concatenate(batches) if batches else np.empty((0, len(self.categories)))
        )
