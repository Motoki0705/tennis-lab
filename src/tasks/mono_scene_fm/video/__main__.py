"""3D players and ball from one video. The stages and files are in README.md."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from .source import Video, prepare

CHECKPOINTS = PROJECT_ROOT / "ckpt"
COURT = "court_detection/multiscale_depth3/b863df1f01f0.ckpt"
BALL = "ball_detection/i935-mixed-ft-s42-epoch09.ckpt"
AFLINK = "person_tracking/AFLink_epoch20.pth"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)

    def command(name: str, about: str) -> argparse.ArgumentParser:
        stage = commands.add_parser(name, help=about, description=about)
        stage.add_argument("directory", type=Path, help="files of this one video")
        return stage

    stage = command("prepare", "CPU: the 1920x1080 copy, then the calibration")
    stage.add_argument("video", type=Path)
    stage.add_argument("--court", type=Path, default=CHECKPOINTS / COURT)
    stage = command("observe", "A100: people and ball detections")
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    stage.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    stage.add_argument("--ball", type=Path, default=CHECKPOINTS / BALL)
    stage = command("table", "CPU: the 30 Hz model input")
    stage.add_argument("--observed", type=Path, required=True)
    stage.add_argument("--per-side", type=int, choices=(1, 2), default=1)
    stage.add_argument("--aflink", type=Path, default=CHECKPOINTS / AFLINK)
    stage = command("generate", "A100: video features and 3D scenes")
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--evaluation", type=Path, required=True)
    stage.add_argument("--cache", type=Path, required=True)
    stage.add_argument("--models", nargs="+", required=True)
    stage.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    stage.add_argument("--check", help="also repeat this Web val clip first")
    stage.add_argument("--images", type=Path, help="Web pictures, for --check")
    stage = command("selfcorrect", "A100: 3D scenes of E035, without any detection")
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--evaluation", type=Path, required=True)
    stage.add_argument("--per-side", type=int, choices=(1, 2), default=1)
    stage.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    stage = command("post2", "CPU: the fixed correction of saved scenes")
    stage.add_argument("--scenes", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--ankles", type=Path, required=True)
    stage.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    args = parser.parse_args(argv)

    # Each stage imports only what its machine has.
    if args.stage == "prepare":
        from .court import calibrate

        record = prepare(args.video, args.directory)
        result = calibrate(args.video, record, args.court, args.directory)
        print(json.dumps(dict(record, checks=result["checks"]), indent=2))
        if not result["accepted"]:
            raise SystemExit("The calibration missed a limit. No later stage may run.")
    elif args.stage == "observe":
        from .observe import observe

        args.output.mkdir(parents=True, exist_ok=True)
        done = observe(
            Video(args.directory),
            args.output,
            args.external,
            args.checkpoints,
            args.ball,
        )
        save_json(
            dict(done, job=os.environ.get("LSB_JOBID")), args.output / "observe.json"
        )
    elif args.stage == "table":
        from .table import build

        done = build(args.directory, args.observed, args.aflink, per_side=args.per_side)
        print(json.dumps({k: done[k] for k in ("frames", "choices", "ball_share")}))
    elif args.stage == "generate":
        from ..scripts.flow import gpu_device
        from .generate import generate

        generate(
            args.directory,
            args.evaluation,
            args.models,
            args.seeds,
            args.output,
            cache=args.cache,
            device=gpu_device(),
            images=args.images,
            check=args.check,
        )
    elif args.stage == "selfcorrect":
        from ..scripts.flow import gpu_device
        from .selfcorrect import run

        run(
            args.directory,
            args.evaluation,
            args.seeds,
            args.output,
            per_side=args.per_side,
            device=gpu_device(),
        )
    else:
        from .post import correct

        correct(args.directory, args.scenes, args.output, args.checkpoints, args.ankles)


if __name__ == "__main__":
    main()
