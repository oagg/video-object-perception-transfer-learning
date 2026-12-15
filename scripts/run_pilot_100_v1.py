"""Convenience entry point; inference and profiling live in the package CLI."""

import argparse
from pathlib import Path

from cv_pipeline.cli import main as cli


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_100_v1.yaml")
    parser.add_argument("--video-ids", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", default="baseline_dev_2_profiled")
    args = parser.parse_args()
    command = [
        "--config",
        str(root / args.config),
        "run",
        "--split",
        "dev",
        "--profile",
        "--name",
        args.name,
    ]
    if args.video_ids:
        command.extend(["--video-ids", *map(str, args.video_ids)])
    else:
        command.extend(["--limit", str(args.limit or 2)])
    cli(command)


if __name__ == "__main__":
    main()
