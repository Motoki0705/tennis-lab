"""Verify every file and camera-clip in a source dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.tasks.ball_detection.data.datasets.reader import BallDataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--dataset", choices=("web", "tracknet", "meiji"), required=True
    )
    parser.add_argument("--expected-digest")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    dataset = BallDataset(args.root, args.dataset, expected_digest=args.expected_digest)
    dataset.verify(workers=args.workers)
    print(
        json.dumps(
            {
                "dataset": dataset.dataset,
                "digest": dataset.digest,
                "files": dataset.file_count,
                "camera_clips": len(dataset.clips),
            }
        )
    )


if __name__ == "__main__":
    main()
