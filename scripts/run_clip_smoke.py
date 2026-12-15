"""Bounded CLIP adapter test: <=3 train and <=1 dev samples per base category."""

from pathlib import Path

from cv_pipeline.common import load_config, read_json, write_json
from cv_pipeline.training import cache_features, train_clip


def main():
    root = Path(__file__).resolve().parents[1]
    c = load_config(root / "configs/experiment_100_v1_sam.yaml")
    c["training"]["clip"]["epochs"] = 1
    output = Path(c["paths"]["output"])
    target = output / "clip_smoke_summary.json"
    if target.exists():
        raise FileExistsError(
            "Smoke result already exists; read it instead of rerunning"
        )
    cache = output / "clip_smoke_features"
    if not (cache / "metadata.json").exists():
        cache_features(c, cache.name, train_per_category=3, dev_per_category=1)
    run = train_clip(c, cache, "clip_smoke_adapt")
    inventory = read_json(run / "first_backward_gradients.json")
    if inventory["backbone_has_gradients"]:
        raise RuntimeError("Frozen backbone unexpectedly received gradients")
    positive = sum(
        g["gradient_norm"] is not None and g["gradient_norm"] > 0
        for g in inventory["adapter"]
    )
    if not positive:
        raise RuntimeError("Adapter received no nonzero gradients")
    import torch

    from cv_pipeline.models import ResidualAdapter

    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    adapter = ResidualAdapter(512, state["hidden"])
    adapter.load_state_dict(state["adapter"])
    if not torch.isfinite(adapter(torch.ones(2, 512))).all():
        raise RuntimeError("Nonfinite reloaded adapter output")
    write_json(
        target,
        {
            "status": "complete",
            "adapter_parameters_with_nonzero_gradient": positive,
            "backbone_has_gradients": False,
            "epochs": 1,
            "cache": str(cache.relative_to(root)),
            "training_run": str(run.relative_to(root)),
            "note": "API/gradient test only, not the selected adapter for the full experiment.",
        },
    )
    print(target.read_text())


if __name__ == "__main__":
    main()
