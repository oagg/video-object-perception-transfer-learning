import argparse
import importlib.metadata
import json
from pathlib import Path

from .common import load_config, read_json, seed_all


def parser():
    p = argparse.ArgumentParser(
        description="Video CV pipeline: data, adaptation, inference, evaluation"
    )
    p.add_argument("--config", default="configs/experiment_100_v1.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ["doctor", "audit", "prepare"]:
        sub.add_parser(name)
    s = sub.add_parser(
        "verify", help="Validate copied artifacts without running models"
    )
    s.add_argument("--media", action="store_true", help="Also check frame files")
    s.add_argument("--output")
    for name in ["train-sam", "cache-features", "evaluate-sam"]:
        s = sub.add_parser(name)
        s.add_argument("--name", required=True)
        if name == "cache-features":
            s.add_argument("--train-per-category", type=int)
            s.add_argument("--dev-per-category", type=int)
    s = sub.add_parser("train-clip")
    s.add_argument("--name", required=True)
    s.add_argument("--cache", required=True)
    s = sub.add_parser("run")
    s.add_argument("--split", choices=["train", "dev", "holdout"], default="dev")
    s.add_argument("--name", required=True)
    s.add_argument("--limit", type=int)
    s.add_argument(
        "--video-ids", type=int, nargs="+", help="Explicit dev IDs, never hold-out"
    )
    s.add_argument(
        "--profile", action="store_true", help="Dev-only diagnostic CUDA profile"
    )
    s.add_argument("--no-render", action="store_true")
    s.add_argument("--frozen")
    for name in ["evaluate", "report", "reclassify"]:
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
    s = sub.add_parser("compare", help="Render stored labels with identical masks/IDs")
    s.add_argument("--run", required=True)
    s.add_argument("--video-id", type=int, required=True)
    s.add_argument("--frame", type=int, default=0)
    s = sub.add_parser("freeze")
    s.add_argument("--reference-run", required=True)
    s.add_argument("--output", default="runs/frozen.json")
    s = sub.add_parser("demo")
    s.add_argument("--video", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--fps", type=float, default=5.0)
    return p


def doctor(c):
    import platform

    result = {"python": platform.python_version(), "packages": {}, "paths": {}}
    for name in [
        "torch",
        "torchvision",
        "transformers",
        "SAM-2",
        "pycocotools",
        "numpy",
    ]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = "MISSING"
    for key in ["train_annotations", "val_annotations", "train_frames", "val_frames"]:
        result["paths"][key] = {
            "path": c["data"][key],
            "exists": Path(c["data"][key]).exists(),
        }
    try:
        import torch

        result["cuda"] = torch.cuda.is_available()
        if result["cuda"]:
            result["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        result["cuda"] = False
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    c = load_config(args.config)
    if getattr(args, "frozen", None):
        c = read_json(args.frozen)["config"]
    seed_all(c["seed"])
    cmd = args.command
    if cmd == "doctor":
        result = doctor(c)
    elif cmd == "verify":
        from .common import write_json
        from .integrity import verify_experiment

        result = verify_experiment(c, args.media)
        if args.output:
            write_json(args.output, result)
    elif cmd in ["audit", "prepare"]:
        from . import data

        result = getattr(data, cmd)(c)
    elif cmd in ["train-sam", "cache-features", "train-clip", "evaluate-sam"]:
        from . import training

        if cmd == "evaluate-sam":
            result = training.evaluate_sam(c, args.name)
        elif cmd == "train-sam":
            result = training.train_sam(c, args.name)
        elif cmd == "cache-features":
            result = training.cache_features(
                c, args.name, args.train_per_category, args.dev_per_category
            )
        else:
            result = training.train_clip(c, args.cache, args.name)
    elif cmd == "run":
        from .pipeline import run

        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        if args.profile:
            from .profiling import profiled_run

            run = profiled_run
        result = run(
            c,
            args.split,
            args.name,
            limit=args.limit,
            render=not args.no_render,
            freeze_path=args.frozen,
            video_ids=args.video_ids,
        )
    elif cmd == "reclassify":
        from .pipeline import reclassify

        result = reclassify(c, args.run)
    elif cmd == "evaluate":
        from .evaluation import evaluate

        # Evaluation uses the recorded run config, never current mutable settings.
        result = evaluate(
            read_json(Path(args.run) / "config.json"),
            args.run,
            prepared_root=c["paths"]["prepared"],
        )
    elif cmd == "report":
        from .reporting import report

        result = report(args.run)
    elif cmd == "compare":
        from .comparison import compare_frame

        result = compare_frame(c, args.run, args.video_id, args.frame)
    elif cmd == "freeze":
        from .freeze import freeze

        result = freeze(c, args.reference_run, args.output)
    elif cmd == "demo":
        from .pipeline import extract_video, run

        ds = extract_video(
            args.video, Path(c["paths"]["output"]) / (args.name + "_frames"), args.fps
        )
        c["data"]["fps"] = args.fps
        result = run(
            c,
            "external",
            args.name,
            dataset=ds,
            frames_root=Path(c["paths"]["output"]) / (args.name + "_frames"),
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    if cmd == "verify" and not result["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
