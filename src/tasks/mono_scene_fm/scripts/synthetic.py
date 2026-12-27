"""Explicit E021 stages. No video loading or validation split."""

import argparse
from pathlib import Path

import torch

from src.utils.io import save_json

from ..generate_dataset.synthetic_views import build
from ..training.pilot import COUNT, check_inputs, config, load, score, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    gen = stages.add_parser("generate")
    gen.add_argument("--count", type=int, default=COUNT)
    fit = stages.add_parser("train")
    check = stages.add_parser("check")
    check.add_argument("--digest", required=True)
    for sub in (fit, check):
        sub.add_argument("--dataset", type=Path, required=True)
        sub.add_argument("--resume", type=Path)
    evaluate = stages.add_parser("score")
    for sub in (evaluate, check):
        sub.add_argument("--teacher-dir", type=Path)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    for sub in (gen, fit, evaluate):
        sub.add_argument("--output", type=Path, required=True)
    for sub in (gen, evaluate, check):
        sub.add_argument("--data", type=Path, default=Path("data"))
        sub.add_argument("--ball-dir", type=Path, required=True)
    for sub in (fit, evaluate):
        sub.add_argument("--device", choices=["cpu", "cuda"], required=True)
    for sub in (fit, evaluate, check):
        sub.add_argument("--ball-ray", action="store_true")
        sub.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    args = parser.parse_args()
    if args.stage == "generate":
        torch.set_num_threads(1)
        result = build(args.data, args.ball_dir, args.output, args.count)
        print(f"{len(result['clips'])} clips, {args.count} intervals")
    elif args.stage == "check":
        check_inputs(
            args.dataset,
            args.digest,
            args.data,
            args.ball_dir,
            args.teacher_dir,
            args.ckpt,
            args.resume,
            ball_ray=args.ball_ray,
        )
    elif args.stage == "train":
        examples, digest = load(args.dataset)
        print(
            train(
                examples,
                digest,
                args.output,
                torch.device(args.device),
                args.ckpt,
                cfg=config(ball_ray=args.ball_ray),
                resume=args.resume,
            )
        )
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = score(
            args.checkpoint,
            args.data,
            args.ball_dir,
            torch.device(args.device),
            args.ckpt,
            teacher_dir=args.teacher_dir,
            ball_ray=args.ball_ray,
        )
        print(save_json(result, args.output))


if __name__ == "__main__":
    main()
