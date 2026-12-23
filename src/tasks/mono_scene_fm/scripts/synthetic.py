"""Explicit E021 stages. No video loading or validation split."""

import argparse
from pathlib import Path

import torch

from src.utils.io import save_json

from ..generate_dataset.synthetic_views import build
from ..training.pilot import COUNT, config, load, score, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    gen = stages.add_parser("generate")
    gen.add_argument("--count", type=int, default=COUNT)
    fit = stages.add_parser("train")
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--resume", type=Path)
    evaluate = stages.add_parser("score")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    for sub in (gen, fit, evaluate):
        sub.add_argument("--output", type=Path, required=True)
    for sub in (gen, evaluate):
        sub.add_argument("--data", type=Path, default=Path("data"))
        sub.add_argument("--ball-dir", type=Path, required=True)
    for sub in (fit, evaluate):
        sub.add_argument("--device", choices=["cpu", "cuda"], required=True)
        sub.add_argument("--ckpt", type=Path, default=Path("ckpt"))
    args = parser.parse_args()
    if args.stage == "generate":
        torch.set_num_threads(1)
        result = build(args.data, args.ball_dir, args.output, args.count)
        print(f"{len(result['clips'])} clips, {args.count} intervals")
    elif args.stage == "train":
        examples, digest = load(args.dataset)
        print(
            train(
                examples,
                digest,
                args.output,
                torch.device(args.device),
                args.ckpt,
                cfg=config(),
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
        )
        print(save_json(result, args.output))


if __name__ == "__main__":
    main()
